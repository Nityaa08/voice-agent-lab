"""The call log. The database tests run on SQLite, and on PostgreSQL when
``TEST_DATABASE_URL`` is set and psycopg is installed."""

import importlib.util
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from voice_agent_lab.calllog import (
    CallLog,
    LogWriter,
    main,
    redact_numbers,
)
from voice_agent_lab.pipeline import FinishedTurn

NOW = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
POSTGRES_URL = os.environ.get("TEST_DATABASE_URL")


def turn(number=1, **changes):
    values = dict(
        turn_id=number,
        outcome="response_finished",
        user_text="where is my order",
        agent_text="It shipped.",
        stages_ms={"endpoint": 300.0, "stt": 120.0},
        total_ms=900.0,
    )
    return FinishedTurn(**{**values, **changes})


@pytest.fixture(params=["sqlite", "postgres"])
def log(request):
    if request.param == "sqlite":
        store = CallLog.sqlite(":memory:")
        store.migrate()
        yield store
        store.close()
        return
    if not POSTGRES_URL or not importlib.util.find_spec("psycopg"):
        if os.environ.get("REQUIRE_POSTGRES"):
            pytest.fail("PostgreSQL tests were required but cannot run")
        pytest.skip("needs TEST_DATABASE_URL and psycopg")
    import psycopg

    schema = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(POSTGRES_URL, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {schema}")
        try:
            store = CallLog.postgres(
                POSTGRES_URL,
                connect=lambda url, **kw: psycopg.connect(
                    url, options=f"-c search_path={schema}", **kw
                ),
            )
            store.migrate()
            yield store
            store.close()
        finally:
            admin.execute(f"DROP SCHEMA {schema} CASCADE")


def test_a_call_and_its_turns_can_be_read_back(log):
    log.start_call("c1", NOW, external_id="CA123")
    log.add_turn("c1", turn(1), NOW + timedelta(seconds=3), NOW, "CA123")
    log.add_turn("c1", turn(2, outcome="interrupted"), NOW + timedelta(seconds=9), NOW, "CA123")
    log.end_call("c1", NOW + timedelta(seconds=30), "completed", NOW, "CA123")

    call = log.get_call("c1")

    assert (call.call_id, call.external_id, call.end_reason) == ("c1", "CA123", "completed")
    assert call.started_at == NOW
    assert call.ended_at == NOW + timedelta(seconds=30)
    assert [t.turn_id for t in call.turns] == [1, 2]
    assert call.turns[0] == turn(1)
    assert call.turns[1].outcome == "interrupted"


def test_an_unknown_call_is_none(log):
    assert log.get_call("nope") is None


def test_missing_timings_stay_missing(log):
    silent = turn(outcome="no_words", user_text="", agent_text="", stages_ms={}, total_ms=None)
    log.add_turn("c1", silent, NOW, NOW)

    assert log.get_call("c1").turns == (silent,)


def test_a_turn_is_kept_even_if_the_start_of_its_call_was_never_written(log):
    log.add_turn("c1", turn(), NOW + timedelta(seconds=3), NOW, "CA9")

    call = log.get_call("c1")

    assert (call.started_at, call.external_id, call.ended_at) == (NOW, "CA9", None)


def test_writing_the_same_turn_twice_keeps_one_row(log):
    log.add_turn("c1", turn(), NOW, NOW)
    log.add_turn("c1", turn(agent_text="changed"), NOW, NOW)

    assert [t.agent_text for t in log.get_call("c1").turns] == ["It shipped."]


def test_text_is_stored_as_data_not_run_as_sql(log):
    nasty = "'); DROP TABLE turns; -- नमस्ते %s ?"
    log.add_turn("c1", turn(user_text=nasty), NOW, NOW)

    assert log.get_call("c1").turns[0].user_text == nasty


def test_nul_characters_are_removed_because_postgres_refuses_them(log):
    log.add_turn("c1", turn(user_text="a\x00b"), NOW, NOW)

    assert log.get_call("c1").turns[0].user_text == "ab"


def test_recent_calls_are_newest_first_with_turn_counts(log):
    for name, minutes in (("old", 0), ("new", 10), ("middle", 5)):
        log.start_call(name, NOW + timedelta(minutes=minutes))
    log.add_turn("new", turn(1), NOW, NOW)
    log.add_turn("new", turn(2), NOW, NOW)

    assert [(c.call_id, c.turns) for c in log.recent_calls(2)] == [("new", 2), ("middle", 0)]


def test_times_in_other_zones_are_compared_as_the_same_instant(log):
    india = timezone(timedelta(hours=5, minutes=30))
    log.start_call("earlier", datetime(2026, 3, 1, 17, 0, tzinfo=india))  # 11:30 UTC
    log.start_call("later", NOW)  # 12:00 UTC

    assert [c.call_id for c in log.recent_calls()] == ["later", "earlier"]


def test_latency_is_summarised_over_answered_turns_since_a_time(log):
    log.add_turn("c1", turn(1, total_ms=5000.0), NOW - timedelta(days=2), NOW)
    for number, total in ((2, 800.0), (3, 900.0), (4, 2000.0)):
        log.add_turn("c1", turn(number, total_ms=total), NOW, NOW)
    log.add_turn("c1", turn(5, total_ms=None), NOW, NOW)

    stats = log.latency_since(NOW - timedelta(days=1))

    assert (stats["total"].count, stats["total"].p50, stats["total"].p95) == (3, 900.0, 2000.0)
    assert stats["stt"].count == 3
    assert "playout" not in stats


def test_purging_removes_old_calls_and_their_turns(log):
    log.add_turn("old", turn(), NOW - timedelta(days=40), NOW - timedelta(days=40))
    log.add_turn("new", turn(), NOW, NOW)

    assert log.purge_before(NOW - timedelta(days=30)) == 1
    assert log.get_call("old") is None
    assert log.latency_since(NOW - timedelta(days=365))["total"].count == 1


def test_one_call_can_be_deleted(log):
    log.add_turn("c1", turn(), NOW, NOW)

    assert log.delete_call("c1") is True
    assert log.delete_call("c1") is False
    assert log.get_call("c1") is None


def test_a_time_without_a_zone_is_refused(log):
    with pytest.raises(ValueError, match="time zone"):
        log.start_call("c1", datetime(2026, 3, 1))


def test_migrating_again_changes_nothing(log):
    assert log.migrate() == []


def test_a_new_database_applies_every_migration_in_order(tmp_path):
    (tmp_path / "0002_b.sql").write_text("ALTER TABLE a ADD COLUMN extra text;")
    (tmp_path / "0001_a.sql").write_text("-- a comment; with a semicolon\nCREATE TABLE a (x text);")
    log = CallLog.sqlite(":memory:")

    assert log.migrate(tmp_path) == [1, 2]
    (tmp_path / "0003_c.sql").write_text("CREATE TABLE c (x text);")
    assert log.migrate(tmp_path) == [3]


def test_a_migration_that_fails_leaves_no_half_change(tmp_path):
    (tmp_path / "0001_a.sql").write_text("CREATE TABLE a (x text); CREATE TABLE b (;")
    log = CallLog.sqlite(":memory:")

    with pytest.raises(sqlite3.OperationalError):
        log.migrate(tmp_path)
    (tmp_path / "0001_a.sql").write_text("CREATE TABLE a (x text);")

    assert log.migrate(tmp_path) == [1]  # "a" was rolled back, so this can create it


@pytest.mark.parametrize("names", [["1_a.sql", "0001_b.sql"], ["first.sql"]])
def test_bad_migration_names_are_refused(tmp_path, names):
    for name in names:
        (tmp_path / name).write_text("CREATE TABLE t (x text);")

    with pytest.raises(ValueError):
        CallLog.sqlite(":memory:").migrate(tmp_path)


def test_an_empty_migration_folder_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no migrations"):
        CallLog.sqlite(":memory:").migrate(tmp_path)


def test_the_database_file_survives_a_restart(tmp_path):
    path = tmp_path / "calls.db"
    first = CallLog.sqlite(path)
    first.migrate()
    first.add_turn("c1", turn(), NOW, NOW)
    first.close()

    second = CallLog.sqlite(path)

    assert second.migrate() == []
    assert len(second.get_call("c1").turns) == 1


class FakeConnection:
    def __init__(self):
        self.statements = []
        self.closed = False
        self.broken = False

    def execute(self, sql, params=()):
        if self.broken:
            self.closed = True
            raise ConnectionError("server went away")
        self.statements.append((sql, tuple(params)))
        return self

    def fetchall(self):
        return []

    rowcount = 0

    def close(self):
        self.closed = True


def test_postgres_reads_the_url_from_the_environment(monkeypatch):
    made = []

    def connect(url, **options):
        made.append((url, options))
        return FakeConnection()

    monkeypatch.setenv("DATABASE_URL", "postgresql://db.example/calls")

    CallLog.postgres(connect=connect)

    assert made == [("postgresql://db.example/calls", {"autocommit": True, "connect_timeout": 5})]


def test_postgres_without_a_url_is_refused(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(ValueError, match="DATABASE_URL"):
        CallLog.postgres(connect=lambda url, **options: FakeConnection())


def test_postgres_limits_statement_time_and_uses_its_placeholders():
    connection = FakeConnection()
    log = CallLog.postgres("postgresql://x", connect=lambda url, **options: connection)

    log.start_call("c1", NOW)

    assert connection.statements[0][0] == "SET statement_timeout = '5s'"
    sql, params = connection.statements[-1]
    assert "%s" in sql and "?" not in sql
    assert params == ("c1", None, NOW)


def test_a_dropped_connection_is_replaced_on_the_next_write():
    connections = []

    def connect(url, **options):
        connections.append(FakeConnection())
        return connections[-1]

    log = CallLog.postgres("postgresql://x", connect=connect)
    connections[0].broken = True

    with pytest.raises(ConnectionError):
        log.start_call("c1", NOW)
    log.start_call("c2", NOW)

    assert len(connections) == 2
    assert connections[1].statements[-1][1][0] == "c2"


@pytest.mark.parametrize(
    "said, stored",
    [
        ("my card is 4111 1111 1111 1111 thanks", "my card is [number] thanks"),
        ("call 98765-43210", "call [number]"),
        ("the code is 4821.", "the code is [number]."),
        ("I ordered 2 of item 315", "I ordered 2 of item 315"),
        ("four eight two one", "four eight two one"),  # words are not caught
    ],
)
def test_long_numbers_are_masked(said, stored):
    assert redact_numbers(said) == stored


def recorded(writer_log, **options):
    writer = LogWriter(writer_log, **options)
    recorder = writer.call("CA1", now=lambda: NOW)
    recorder.on_turn(turn(user_text="my number is 9876543210"))
    recorder.close("completed")
    assert writer.close()
    return writer, recorder.call_id


def test_the_writer_stores_a_redacted_call_from_another_thread():
    log = CallLog.sqlite(":memory:")
    log.migrate()

    writer, call_id = recorded(log)

    call = log.get_call(call_id)
    assert (call.external_id, call.end_reason, call.ended_at) == ("CA1", "completed", NOW)
    assert call.turns[0].user_text == "my number is [number]"
    assert (writer.dropped, writer.failed) == (0, 0)


def test_redaction_can_be_turned_off():
    log = CallLog.sqlite(":memory:")
    log.migrate()

    _, call_id = recorded(log, redact=None)

    assert log.get_call(call_id).turns[0].user_text == "my number is 9876543210"


class StuckLog:
    """A database that does not answer until told to."""

    def __init__(self, error=None):
        self.release = threading.Event()
        self.reached = threading.Event()
        self.written = []
        self._error = error

    def _write(self, *args):
        self.reached.set()
        self.release.wait(5)
        if self._error:
            raise self._error
        self.written.append(args)

    start_call = add_turn = end_call = _write


def test_a_slow_database_never_blocks_the_caller_and_overflow_is_counted():
    log = StuckLog()
    writer = LogWriter(log, max_queued=2)
    recorder = writer.call(now=lambda: NOW)  # the thread takes this one and sticks
    assert log.reached.wait(5)

    for number in (1, 2, 3, 4):
        recorder.on_turn(turn(number))

    assert writer.dropped == 2
    assert writer.close(timeout=0.05) is False
    log.release.set()
    assert writer.close()
    assert len(log.written) == 3


def test_a_failing_database_is_counted_without_logging_what_was_said(caplog):
    log = StuckLog(error=RuntimeError("row contains: my secret words"))
    log.release.set()
    writer = LogWriter(log)
    recorder = writer.call(now=lambda: NOW)
    recorder.on_turn(turn())

    assert writer.close()

    assert writer.failed == 2
    assert "RuntimeError" in caplog.text and "secret" not in caplog.text


def test_nothing_is_accepted_after_the_writer_closes():
    log = StuckLog()
    log.release.set()
    writer = LogWriter(log)
    assert writer.close()

    writer.call(now=lambda: NOW)

    assert (writer.dropped, log.written) == (1, [])


def test_the_command_line_migrates_and_lists_calls(tmp_path, capsys):
    path = str(tmp_path / "calls.db")
    assert main(["--sqlite", path, "migrate"]) == 0
    log = CallLog.sqlite(path)
    log.add_turn("c1", turn(), datetime.now(timezone.utc), NOW)
    log.close()

    assert main(["--sqlite", path, "recent"]) == 0
    assert main(["--sqlite", path, "show", "c1"]) == 0
    assert main(["--sqlite", path, "latency"]) == 0
    assert main(["--sqlite", path, "show", "nope"]) == 1

    out = capsys.readouterr().out
    assert "applied: 1" in out
    assert "where is my order" in out
    assert "total" in out


def test_calls_can_be_found_by_the_provider_id(log):
    log.start_call("second", NOW + timedelta(minutes=1), external_id="CA7")
    log.start_call("first", NOW, external_id="CA7")
    log.start_call("other", NOW, external_id="CA8")

    assert log.find_calls("CA7") == ["first", "second"]
    assert log.find_calls("nope") == []
