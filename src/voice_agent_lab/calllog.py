"""A record of calls: what was said, how each turn ended and how long it took.

:class:`CallLog` reads and writes a PostgreSQL database, or a SQLite file for
development and tests. The schema lives in numbered files in ``migrations/``.
:class:`LogWriter` keeps the database off the audio path: it queues writes and
performs them on its own thread, so a slow or dead database costs records, never
a pause on the call.

::

    log = CallLog.postgres()          # reads DATABASE_URL; needs psycopg
    log.migrate()
    writer = LogWriter(log)
    app = create_app(factory, authorize=..., log=writer)
    ...
    writer.close()                    # write what is still queued

Command line: ``python -m voice_agent_lab.calllog --help``.

Transcripts are personal data. Runs of four or more digits are masked before
they are stored (:func:`redact_numbers`), and :meth:`CallLog.delete_call` and
:meth:`CallLog.purge_before` remove records.

Known limits:

* Masking does not catch numbers spelled as words, names, addresses or emails.
  It does catch harmless numbers such as years.
* Records queued when the process dies are lost, as are records that arrive
  while the queue is full or the database is down. There is no retry.
* One connection and one writer thread.
* A migration file is split at semicolons, so it cannot hold one inside a
  string or a function body.
* Only forward migrations; there is no rollback to an earlier schema.
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import re
import sqlite3
import sys
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from .latency import STAGES, StageStats, percentile
from .pipeline import FinishedTurn

logger = logging.getLogger(__name__)

MIGRATIONS = Path(__file__).parent / "migrations"
_MIGRATION_LOCK = 7_316_001  # any number that other users of the database do not take
_STAGE_COLUMNS = tuple(f"{stage}_ms" for stage in STAGES)
_DIGITS = re.compile(r"\d(?:[ \-()]{0,2}\d)*")


def redact_numbers(text: str) -> str:
    """Mask runs of four or more digits: cards, phones, account and one-time codes."""

    def mask(match: re.Match) -> str:
        found = match.group()
        return "[number]" if sum(c.isdigit() for c in found) >= 4 else found

    return _DIGITS.sub(mask, text)


@dataclass(frozen=True)
class StoredCall:
    call_id: str
    external_id: str | None
    started_at: datetime
    ended_at: datetime | None
    end_reason: str | None
    turns: tuple[FinishedTurn, ...]


@dataclass(frozen=True)
class CallSummary:
    call_id: str
    external_id: str | None
    started_at: datetime
    ended_at: datetime | None
    end_reason: str | None
    turns: int


class CallLog:
    """Use :meth:`sqlite` or :meth:`postgres`. Safe to share between threads.

    Times must carry a time zone and come back in UTC.
    """

    def __init__(self, connect: Callable[[], Any], dialect: str) -> None:
        if dialect not in ("sqlite", "postgres"):
            raise ValueError(f"unknown dialect: {dialect!r}")
        self._connect = connect  # must return a connection in autocommit mode
        self._dialect = dialect
        self._lock = threading.RLock()
        self._connection = connect()

    @classmethod
    def sqlite(cls, path: str | os.PathLike) -> CallLog:
        def connect() -> sqlite3.Connection:
            connection = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
            connection.execute("PRAGMA foreign_keys = ON")
            return connection

        return cls(connect, "sqlite")

    @classmethod
    def postgres(cls, url: str | None = None, connect: Callable[..., Any] | None = None) -> CallLog:
        """``url`` defaults to ``DATABASE_URL``. ``connect`` defaults to ``psycopg.connect``."""
        url = url or os.environ.get("DATABASE_URL")
        if not url:
            raise ValueError("set DATABASE_URL or pass a url")
        if connect is None:
            try:
                import psycopg
            except ImportError as error:
                raise RuntimeError('PostgreSQL needs: pip install "voice-agent-lab[postgres]"') from error
            connect = psycopg.connect

        def open_connection() -> Any:
            connection = connect(url, autocommit=True, connect_timeout=5)
            connection.execute("SET statement_timeout = '5s'")
            return connection

        return cls(open_connection, "postgres")

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    # -- schema ---------------------------------------------------------------

    def migrate(self, directory: str | os.PathLike = MIGRATIONS) -> list[int]:
        """Apply the migrations not yet applied and return their numbers.

        Each runs in its own transaction. Instances starting at once take turns.
        """
        applied = []
        for version, path in _migrations(Path(directory)):
            with self._transaction(exclusive=True):
                if self._dialect == "postgres":
                    self._execute(f"SELECT pg_advisory_xact_lock({_MIGRATION_LOCK})")
                self._execute(
                    "CREATE TABLE IF NOT EXISTS schema_migrations "
                    "(version integer PRIMARY KEY, name text NOT NULL, "
                    "applied_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP)"
                )
                if self._rows("SELECT 1 FROM schema_migrations WHERE version = ?", version):
                    continue
                for statement in _statements(path.read_text(encoding="utf-8")):
                    self._execute(statement)
                self._execute(
                    "INSERT INTO schema_migrations (version, name) VALUES (?, ?)", version, path.name
                )
            applied.append(version)
        return applied

    # -- writing --------------------------------------------------------------

    def start_call(self, call_id: str, started_at: datetime, external_id: str | None = None) -> None:
        with self._lock:
            self._execute(
                "INSERT INTO calls (call_id, external_id, started_at) VALUES (?, ?, ?) "
                "ON CONFLICT (call_id) DO NOTHING",
                call_id,
                _clean(external_id),
                self._time(started_at),
            )

    def add_turn(
        self,
        call_id: str,
        turn: FinishedTurn,
        at: datetime,
        started_at: datetime,
        external_id: str | None = None,
    ) -> None:
        """Store one turn. Writing the same turn number again changes nothing.

        The call is created too if its start was never written.
        """
        columns = ("call_id", "turn_no", "recorded_at", "outcome", "user_text", "agent_text")
        columns += _STAGE_COLUMNS + ("total_ms",)
        values = (
            call_id,
            turn.turn_id,
            self._time(at),
            turn.outcome,
            _clean(turn.user_text),
            _clean(turn.agent_text),
            *(turn.stages_ms.get(stage) for stage in STAGES),
            turn.total_ms,
        )
        with self._transaction():
            self.start_call(call_id, started_at, external_id)
            self._execute(
                f"INSERT INTO turns ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' * len(columns))}) "
                "ON CONFLICT (call_id, turn_no) DO NOTHING",
                *values,
            )

    def end_call(
        self,
        call_id: str,
        ended_at: datetime,
        reason: str,
        started_at: datetime,
        external_id: str | None = None,
    ) -> None:
        with self._transaction():
            self.start_call(call_id, started_at, external_id)
            self._execute(
                "UPDATE calls SET ended_at = ?, end_reason = ? WHERE call_id = ?",
                self._time(ended_at),
                reason,
                call_id,
            )

    def delete_call(self, call_id: str) -> bool:
        """Remove a call and its turns. ``False`` if there was none."""
        with self._lock:
            return self._execute("DELETE FROM calls WHERE call_id = ?", call_id).rowcount > 0

    def purge_before(self, cutoff: datetime) -> int:
        """Remove calls that started before ``cutoff``; return how many."""
        with self._lock:
            return self._execute(
                "DELETE FROM calls WHERE started_at < ?", self._time(cutoff)
            ).rowcount

    # -- reading --------------------------------------------------------------

    def get_call(self, call_id: str) -> StoredCall | None:
        with self._lock:
            calls = self._rows(
                "SELECT external_id, started_at, ended_at, end_reason FROM calls WHERE call_id = ?",
                call_id,
            )
            if not calls:
                return None
            rows = self._rows(
                "SELECT turn_no, outcome, user_text, agent_text, total_ms, "
                f"{', '.join(_STAGE_COLUMNS)} FROM turns WHERE call_id = ? ORDER BY turn_no",
                call_id,
            )
        external_id, started_at, ended_at, end_reason = calls[0]
        turns = tuple(
            FinishedTurn(number, outcome, user, agent, _stages(stages), total)
            for number, outcome, user, agent, total, *stages in rows
        )
        return StoredCall(
            call_id, external_id, _read_time(started_at), _read_time(ended_at), end_reason, turns
        )

    def find_calls(self, external_id: str) -> list[str]:
        """Ids of the calls with this provider id, oldest first."""
        with self._lock:
            rows = self._rows(
                "SELECT call_id FROM calls WHERE external_id = ? ORDER BY started_at, call_id",
                external_id,
            )
        return [call_id for (call_id,) in rows]

    def recent_calls(self, limit: int = 20) -> list[CallSummary]:
        with self._lock:
            # counted per call: a join with GROUP BY reads every turn before the LIMIT
            rows = self._rows(
                "SELECT c.call_id, c.external_id, c.started_at, c.ended_at, c.end_reason, "
                "(SELECT count(*) FROM turns t WHERE t.call_id = c.call_id) "
                "FROM calls c ORDER BY c.started_at DESC, c.call_id LIMIT ?",
                limit,
            )
        return [
            CallSummary(call_id, external, _read_time(start), _read_time(end), reason, turns)
            for call_id, external, start, end, reason, turns in rows
        ]

    def latency_since(self, cutoff: datetime) -> dict[str, StageStats]:
        """p50 and p95 per stage over turns that played audio since ``cutoff``."""
        with self._lock:
            rows = self._rows(
                f"SELECT total_ms, {', '.join(_STAGE_COLUMNS)} FROM turns "
                "WHERE recorded_at >= ? AND total_ms IS NOT NULL",
                self._time(cutoff),
            )
        stats = {}
        for name, column in zip(("total", *STAGES), zip(*rows)):
            values = [value for value in column if value is not None]
            if values:
                stats[name] = StageStats(
                    len(values), percentile(values, 50), percentile(values, 95), max(values)
                )
        return stats

    # -- plumbing -------------------------------------------------------------

    def _execute(self, sql: str, *params: Any) -> Any:
        """Run one statement written with ``?`` placeholders."""
        if self._dialect == "postgres":
            sql = sql.replace("?", "%s")  # no statement here has a literal "?"
        if getattr(self._connection, "closed", False):
            self._connection = self._connect()  # the server dropped the last one
        return self._connection.execute(sql, params)

    def _rows(self, sql: str, *params: Any) -> list[tuple]:
        return self._execute(sql, *params).fetchall()

    @contextmanager
    def _transaction(self, exclusive: bool = False) -> Iterator[None]:
        with self._lock:
            immediate = exclusive and self._dialect == "sqlite"  # lock before reading
            self._execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            try:
                yield
                self._execute("COMMIT")
            except BaseException:
                if not getattr(self._connection, "closed", False):
                    self._execute("ROLLBACK")
                raise

    def _time(self, value: datetime) -> datetime | str:
        if value.tzinfo is None:
            raise ValueError("times must have a time zone")
        value = value.astimezone(timezone.utc)
        if self._dialect == "sqlite":  # text, at a fixed width so that it sorts by time
            return value.isoformat(timespec="microseconds")
        return value


def _read_time(value: datetime | str | None) -> datetime | None:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    return None if value is None else value.astimezone(timezone.utc)


def _clean(text: str | None) -> str | None:
    return None if text is None else text.replace("\x00", "")  # PostgreSQL refuses NUL


def _stages(values: list[float | None]) -> dict[str, float]:
    return {stage: value for stage, value in zip(STAGES, values) if value is not None}


def _migrations(directory: Path) -> list[tuple[int, Path]]:
    found: dict[int, Path] = {}
    for path in directory.glob("*.sql"):
        match = re.fullmatch(r"(\d+)_\w+\.sql", path.name)
        if not match:
            raise ValueError(f"migration names look like 0001_name.sql, not {path.name!r}")
        version = int(match[1])
        if version in found:
            raise ValueError(f"two migrations are numbered {version}")
        found[version] = path
    if not found:
        raise ValueError(f"no migrations in {directory}")
    return sorted(found.items())


def _statements(script: str) -> Iterator[str]:
    code = "\n".join(line.split("--", 1)[0] for line in script.splitlines())
    return (part.strip() for part in code.split(";") if part.strip())


class LogWriter:
    """Writes to a :class:`CallLog` from a background thread.

    Nothing here blocks the caller. ``dropped`` counts records refused because
    the queue was full or the writer closed; ``failed`` counts records the
    database did not take. Watch both. ``redact=None`` stores text as it is.
    """

    def __init__(
        self,
        log: CallLog,
        max_queued: int = 1000,
        redact: Callable[[str], str] | None = redact_numbers,
    ) -> None:
        if max_queued <= 0:
            raise ValueError("max_queued must be positive")
        self.dropped = 0
        self.failed = 0
        self._log = log
        self._redact = redact
        self._jobs: queue.Queue = queue.Queue(max_queued)
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="call-log", daemon=True)
        self._thread.start()

    def call(
        self,
        external_id: str | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> CallRecorder:
        """Start recording one call."""
        return CallRecorder(self, external_id, now)

    def close(self, timeout: float = 10.0) -> bool:
        """Write what is queued. ``False`` if that did not finish in ``timeout``."""
        with self._lock:
            self._closed = True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _submit(self, method: str, *args: Any) -> None:
        with self._lock:
            if not self._closed:
                try:
                    self._jobs.put_nowait((method, args))
                    return
                except queue.Full:
                    pass
            self.dropped += 1

    def _run(self) -> None:
        while True:
            try:
                method, args = self._jobs.get(timeout=0.05)
            except queue.Empty:
                if self._closed:
                    return
                continue
            try:
                getattr(self._log, method)(*args)
            except Exception as error:
                self.failed += 1
                # the type only: database errors quote the row, which holds transcripts
                logger.warning("call log %s failed: %s", method, type(error).__name__)


class CallRecorder:
    """One call's records. Pass :meth:`on_turn` to the pipeline."""

    def __init__(
        self, writer: LogWriter, external_id: str | None, now: Callable[[], datetime]
    ) -> None:
        self.call_id = uuid.uuid4().hex
        self._writer = writer
        self._external_id = external_id
        self._now = now
        self._started_at = now()
        writer._submit("start_call", self.call_id, self._started_at, external_id)

    def on_turn(self, turn: FinishedTurn) -> None:
        if redact := self._writer._redact:
            turn = replace(
                turn, user_text=redact(turn.user_text), agent_text=redact(turn.agent_text)
            )
        self._writer._submit(
            "add_turn", self.call_id, turn, self._now(), self._started_at, self._external_id
        )

    def close(self, reason: str) -> None:
        self._writer._submit(
            "end_call", self.call_id, self._now(), reason, self._started_at, self._external_id
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m voice_agent_lab.calllog")
    parser.add_argument("--sqlite", metavar="FILE", help="use this file, not DATABASE_URL")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create or update the tables")
    commands.add_parser("recent", help="list the latest calls")
    commands.add_parser("show", help="print one call").add_argument("call_id")
    commands.add_parser("latency", help="p50 and p95 per stage").add_argument(
        "--hours", type=float, default=24
    )
    commands.add_parser("purge", help="delete old calls").add_argument(
        "--older-than-days", type=float, required=True
    )
    args = parser.parse_args(argv)

    log = CallLog.sqlite(args.sqlite) if args.sqlite else CallLog.postgres()
    try:
        now = datetime.now(timezone.utc)
        if args.command == "migrate":
            print("applied:", ", ".join(map(str, log.migrate())) or "nothing")
        elif args.command == "recent":
            for call in log.recent_calls():
                print(f"{call.started_at:%Y-%m-%d %H:%M:%S}  {call.call_id}  "
                      f"turns={call.turns}  {call.end_reason or 'open'}")
        elif args.command == "show":
            call = log.get_call(args.call_id)
            if not call:
                print("no such call", file=sys.stderr)
                return 1
            for turn in call.turns:
                took = "" if turn.total_ms is None else f", {turn.total_ms:.0f} ms"
                print(f"turn {turn.turn_id} ({turn.outcome}{took})")
                print(f"  caller: {turn.user_text}\n  agent:  {turn.agent_text}")
        elif args.command == "latency":
            print(f"{'stage':<20}{'turns':>7}{'p50_ms':>9}{'p95_ms':>9}")
            for name, s in log.latency_since(now - timedelta(hours=args.hours)).items():
                print(f"{name:<20}{s.count:>7}{s.p50:>9.0f}{s.p95:>9.0f}")
        else:
            print("deleted calls:", log.purge_before(now - timedelta(days=args.older_than_days)))
    finally:
        log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
