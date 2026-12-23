"""A scripted call, run with the real pipeline and fake providers, as JSON.

:func:`run_simulation` holds a call between a scripted caller and the real
pipeline: the voice activity detector, turn manager, sentence chunker, latency
tracer and cost meter are the ones the rest of the package uses. Only the
providers are fakes (:class:`FakeSTT`, :class:`FakeLLM`, :class:`FakeTTS`), so
the call needs no network, no keys and costs nothing.

``application`` is a WSGI app around it for a small web demo. It is written
with the standard library only, so it runs under any WSGI server and under
Vercel's Python runtime without extra dependencies.

What the numbers mean (they are repeated in every response):

* The speech, transcripts and replies are scripted. The "voice" is a tone.
* Latency is measured on this machine, with fake providers that take no time.
  It shows the pipeline's own overhead and the endpointing delay, not what a
  speech or language model service would add.
* Prices are illustrative placeholders, not any vendor's.
* A call runs faster than real time (``SPEED``) to fit a request time limit.
  Times in the timeline and waveform are call time; stage latencies are wall
  clock and so are only indicative.

Known limits:

* The rate limiter and the concurrency cap live in one process. On a platform
  that runs several instances, each has its own.
* The client address comes from proxy headers when ``TRUST_PROXY`` is on; a
  client that can reach the app directly could forge them.
"""

from __future__ import annotations

import asyncio
import json
import math
import mimetypes
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from .adaptive_vad import AdaptiveVADConfig, make_vad
from .cost import MeteredLLM, MeteredSTT, MeteredTTS, Rates, UsageMeter
from .latency import LatencyTracer
from .live import LiveChat, LiveError
from .llm import FakeLLM
from .pipeline import PipelineConfig, PipelineEvent
from .simulate import Agent, CallerTurn, Scenario, simulate_call
from .stt import FakeSTT
from .tts import FakeTTS
from .vad import VADConfig, rms_dbfs

SPEED = 6.0  # simulated calls run this many times faster than real time
CALL_TIMEOUT_S = 20.0
MAX_BODY_BYTES = 2048
MAX_PATH_CHARS = 200
MAX_WAVEFORM_POINTS = 240
NOISE_DB_RANGE = (-80.0, -12.0)
DETECTORS = ("fixed", "adaptive")
LEAD_IN_MS = 400

# illustrative only: these are NOT any vendor's prices
RATES = Rates(
    stt_per_minute=0.01,
    llm_input_per_million_tokens=1.0,
    llm_output_per_million_tokens=3.0,
    tts_per_million_characters=10.0,
    telephony_per_minute=0.01,
)

NOTICE = (
    "Every voice, transcript and reply here is a scripted fake. The pipeline, "
    "voice activity detector, turn manager and meters are real; no speech or "
    "language service was called."
)


@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    title: str
    summary: str
    turns: tuple[CallerTurn, ...]
    replies: tuple[str, ...]
    reply_ms_per_char: int = 25

    def heard(self) -> list[str]:
        # what the scripted speech-to-text returns for each line
        return [turn.says for turn in self.turns]


_LONG = (
    "Our return policy has several parts, and I will read every one of them to you "
    "slowly. First, items may be returned within thirty days. Second, they must be "
    "unused. Third, refunds go to the original payment method."
)

SCENARIOS: dict[str, ScenarioSpec] = {
    spec.id: spec
    for spec in (
        ScenarioSpec(
            "order-status",
            "Order status",
            "Two short turns: ask where an order is, then say thanks.",
            (
                CallerTurn("where is my order"),
                CallerTurn("thank you"),
            ),
            ("It shipped yesterday and arrives on Friday.", "You are welcome. Goodbye."),
        ),
        ScenarioSpec(
            "barge-in",
            "Caller interrupts",
            "The agent starts reading a long policy; the caller cuts in.",
            (
                CallerTurn("read me the return policy", outcome="interrupted"),
                CallerTurn("stop I only need the deadline", barge_in_after_ms=300),
            ),
            (_LONG, "You have thirty days."),
            reply_ms_per_char=60,
        ),
        ScenarioSpec(
            "quiet-caller",
            "Quiet caller",
            "A caller 20 dB quieter than usual: below the fixed detector's threshold.",
            (CallerTurn("can you hear me", gain_db=-20.0),),
            ("Yes, I can hear you fine.",),
        ),
    )
}


class RequestError(Exception):
    """The request is not acceptable; ``status`` and the message go back to the client."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class SimulationRequest:
    scenario: str
    noise_db: float | None = None
    detector: str = "fixed"


def parse_request(raw: bytes) -> SimulationRequest:
    """Validate a ``POST /api/simulate`` body. Unknown fields are rejected."""
    if len(raw) > MAX_BODY_BYTES:
        raise RequestError(413, "request body too large")
    try:
        body = json.loads(raw.decode("utf-8") or "{}", parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise RequestError(400, "body must be a JSON object") from None
    if not isinstance(body, dict):
        raise RequestError(400, "body must be a JSON object")
    unknown = set(body) - {"scenario", "noise_db", "detector"}
    if unknown:
        raise RequestError(400, "unknown field")
    scenario = body.get("scenario")
    if not isinstance(scenario, str) or scenario not in SCENARIOS:
        raise RequestError(400, "scenario must be one of: " + ", ".join(SCENARIOS))
    detector = body.get("detector", "fixed")
    if not isinstance(detector, str) or detector not in DETECTORS:
        raise RequestError(400, "detector must be one of: " + ", ".join(DETECTORS))
    noise = body.get("noise_db")
    if noise is not None:
        low, high = NOISE_DB_RANGE
        if (
            isinstance(noise, bool)
            or not isinstance(noise, (int, float))
            or not math.isfinite(noise)
            or not low <= noise <= high
        ):
            raise RequestError(400, f"noise_db must be null or a number from {low:g} to {high:g}")
        noise = float(noise)
    return SimulationRequest(scenario, noise, detector)


def _reject_constant(name: str) -> None:
    raise ValueError(name)  # NaN, Infinity, -Infinity are not JSON


def run_simulation(request: SimulationRequest) -> dict[str, Any]:
    """Run one scripted call and describe it. Blocks for about a second."""
    spec = SCENARIOS[request.scenario]
    vad_config: VADConfig = AdaptiveVADConfig() if request.detector == "adaptive" else VADConfig()
    config = PipelineConfig(vad=vad_config)
    scenario = Scenario(
        spec.title,
        spec.turns,
        noise_db=request.noise_db,
        lead_in_ms=LEAD_IN_MS,
    )
    meter = UsageMeter()
    agent = Agent(
        MeteredSTT(FakeSTT(spec.heard()), meter),
        MeteredLLM(FakeLLM(list(spec.replies)), meter),
        MeteredTTS(FakeTTS(ms_per_char=spec.reply_ms_per_char), meter),
    )
    frame_ms = vad_config.frame_ms
    # a second detector of the same kind sees the same frames as the pipeline's
    # own, so its segments are the ones the pipeline acted on
    drawing_vad = make_vad(vad_config)
    levels: list[float] = []
    thresholds: list[float] = []
    segments: list[dict[str, int]] = []
    opened: list[int] = []
    timeline: list[dict[str, Any]] = []

    def on_frame(frame: list[int]) -> None:
        levels.append(rms_dbfs(frame))
        event = drawing_vad.process(frame)
        thresholds.append(getattr(drawing_vad, "threshold_db", vad_config.threshold_db))
        if event is None:
            return
        if event.kind == "speech_start":
            opened.append(event.time_ms)
        elif opened:
            segments.append({"start_ms": opened.pop(), "end_ms": event.time_ms})

    def on_event(event: PipelineEvent) -> None:
        timeline.append(
            {
                "t_ms": len(levels) * frame_ms,
                "kind": event.kind,
                "turn_id": event.turn_id,
            }
        )

    tracer = LatencyTracer()
    started = time.perf_counter()
    record = asyncio.run(
        simulate_call(
            scenario,
            agent,
            config,
            speed=SPEED,
            timeout_s=CALL_TIMEOUT_S,
            tracer=tracer,
            on_frame=on_frame,
            on_event=on_event,
        )
    )
    wall_s = time.perf_counter() - started
    last = drawing_vad.flush()
    if last is not None and last.kind == "speech_end" and opened:
        segments.append({"start_ms": opened.pop(), "end_ms": last.time_ms})
    duration_ms = len(levels) * frame_ms
    meter.add_call_seconds(duration_ms / 1000)
    cost = meter.cost(RATES)

    turns = []
    for index, (turn, result) in enumerate(zip(spec.turns, record.turns)):
        turns.append(
            {
                "index": index,
                "caller_said": turn.says,
                "agent_heard": result.agent_heard,
                "agent_said": result.caller_heard,
                "outcome": result.outcome,
                "expected_outcome": turn.outcome,
                "as_expected": result.outcome == turn.outcome,
            }
        )
    for index in range(len(record.turns), len(spec.turns)):
        turns.append(
            {
                "index": index,
                "caller_said": spec.turns[index].says,
                "agent_heard": "",
                "agent_said": "",
                "outcome": "not started",
                "expected_outcome": spec.turns[index].outcome,
                "as_expected": False,
            }
        )

    return {
        "notice": NOTICE,
        "fake_providers": True,
        "scenario": {"id": spec.id, "title": spec.title, "summary": spec.summary},
        "settings": {
            "noise_db": request.noise_db,
            "detector": request.detector,
            "speed": SPEED,
        },
        "ok": record.error is None and all(t["as_expected"] for t in turns),
        "error": record.error,
        "duration_ms": duration_ms,
        "wall_ms": round(wall_s * 1000),
        "turns": turns,
        "timeline": timeline,
        "vad": {
            "frame_ms": frame_ms,
            "step_ms": frame_ms * _bucket_size(len(thresholds)),
            "segments": segments,
            "threshold_db": _downsample(thresholds, "last"),
        },
        "waveform": {
            "frame_ms": frame_ms,
            "step_ms": frame_ms * _bucket_size(len(levels)),
            "points": len(levels),
            "level_db": _downsample(levels, "max"),
        },
        "latency": {
            stage: {"turns": s.count, "p50_ms": round(s.p50, 1), "p95_ms": round(s.p95, 1)}
            for stage, s in tracer.summary().items()
        },
        "latency_note": (
            "Wall-clock time on the server with fake providers and the call sped up "
            f"{SPEED:g}x. Indicative only."
        ),
        "cost": {
            "illustrative_rates": True,
            "per_minute": None if cost.per_minute is None else round(cost.per_minute, 4),
            "total": round(cost.total, 5),
            "seconds": round(cost.seconds, 2),
            "by_stage": {
                "stt": round(cost.stt, 5),
                "llm": round(cost.llm, 5),
                "tts": round(cost.tts, 5),
                "telephony": round(cost.telephony, 5),
            },
        },
    }


def _bucket_size(count: int) -> int:
    """Frames merged into one returned point so that at most ``MAX_WAVEFORM_POINTS`` remain."""
    return max(1, math.ceil(count / MAX_WAVEFORM_POINTS))


def _downsample(values: list[float], how: str) -> list[float]:
    """At most ``MAX_WAVEFORM_POINTS`` values, one per bucket, rounded to 0.1."""
    if not values:
        return []
    size = _bucket_size(len(values))
    picks = []
    for start in range(0, len(values), size):
        bucket = values[start : start + size]
        picks.append(max(bucket) if how == "max" else bucket[-1])
    return [round(v, 1) for v in picks]


# --------------------------------------------------------------------- WSGI

STATIC_DIR = Path(__file__).resolve().parents[2] / "public"
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".json": "application/json",
    ".txt": "text/plain; charset=utf-8",
}
SECURITY_HEADERS = [
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("X-Frame-Options", "DENY"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
    (
        "Content-Security-Policy",
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'",
    ),
]


class RateLimiter:
    """A token bucket per key plus one for everybody. Bounded memory."""

    def __init__(
        self,
        per_key: float = 6.0,
        per_minute_each: float = 12.0,
        everyone_per_minute: float = 120.0,
        max_keys: int = 2000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._burst = per_key
        self._rate = per_minute_each / 60
        self._all_burst = everyone_per_minute / 6
        self._all_rate = everyone_per_minute / 60
        self._max_keys = max_keys
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}
        self._all = (self._all_burst, clock())

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            tokens, stamp = self._all
            tokens = min(self._all_burst, tokens + (now - stamp) * self._all_rate)
            if tokens < 1:
                self._all = (tokens, now)
                return False
            tokens_k, stamp_k = self._buckets.get(key, (self._burst, now))
            tokens_k = min(self._burst, tokens_k + (now - stamp_k) * self._rate)
            if tokens_k < 1:
                self._buckets[key] = (tokens_k, now)
                self._all = (tokens, now)
                return False
            if key not in self._buckets and len(self._buckets) >= self._max_keys:
                self._buckets.pop(next(iter(self._buckets)))  # oldest key
            self._buckets[key] = (tokens_k - 1, now)
            self._all = (tokens - 1, now)
            return True


class App:
    """The WSGI application. One instance serves many requests."""

    def __init__(
        self,
        limiter: RateLimiter | None = None,
        max_concurrent: int = 2,
        runner: Callable[[SimulationRequest], dict[str, Any]] = run_simulation,
        static_dir: Path = STATIC_DIR,
        trust_proxy: bool | None = None,
        live: LiveChat | None = None,
    ) -> None:
        self._live = live
        self.limiter = limiter or RateLimiter()
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._runner = runner
        self._static = static_dir
        self._trust_proxy = (
            os.environ.get("TRUST_PROXY", "") == "1" if trust_proxy is None else trust_proxy
        )

    def __call__(self, environ: dict, start_response: Callable) -> Iterable[bytes]:
        try:
            status, headers, body = self._route(environ)
        except RequestError as error:
            status, headers, body = _json(error.status, {"error": error.message})
        except Exception:  # never leak internals
            status, headers, body = _json(500, {"error": "internal error"})
        headers = headers + SECURITY_HEADERS
        if environ.get("REQUEST_METHOD") == "HEAD":
            body = b""
        start_response(f"{status} {_REASONS.get(status, 'Error')}", headers)
        return [body]

    # routing -------------------------------------------------------------
    def _route(self, environ: dict) -> tuple[int, list[tuple[str, str]], bytes]:
        method = environ.get("REQUEST_METHOD", "GET")
        path = environ.get("PATH_INFO", "/")
        if path.startswith("/api/"):
            return self._api(method, path, environ)
        if method not in ("GET", "HEAD"):
            raise RequestError(405, "method not allowed")
        return self._static_file(path)

    def _api(self, method: str, path: str, environ: dict):
        routes = {
            "/api/health": ("GET", self._health),
            "/api/scenarios": ("GET", self._scenarios),
            "/api/simulate": ("POST", self._simulate),
        }
        if self._live is not None:
            routes["/api/live-chat"] = ("POST", self._live_chat)
        if path not in routes:
            raise RequestError(404, "not found")
        allowed, handler = routes[path]
        if method == "HEAD" and allowed == "GET":
            method = "GET"
        if method != allowed:
            status, headers, body = _json(405, {"error": "method not allowed"})
            return status, headers + [("Allow", allowed)], body
        status, headers, body = handler(environ)
        return status, headers + [("Cache-Control", "no-store")], body

    def _health(self, environ: dict):
        return _json(200, {"status": "ok", "fake_providers": True, "live_chat": self._live is not None})

    def _scenarios(self, environ: dict):
        return _json(
            200,
            {
                "scenarios": [
                    {"id": s.id, "title": s.title, "summary": s.summary, "turns": len(s.turns)}
                    for s in SCENARIOS.values()
                ],
                "detectors": list(DETECTORS),
                "noise_db": {"min": NOISE_DB_RANGE[0], "max": NOISE_DB_RANGE[1]},
                "notice": NOTICE,
            },
        )

    def _simulate(self, environ: dict):
        self._check_origin(environ)
        content_type = environ.get("CONTENT_TYPE", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            raise RequestError(415, "content type must be application/json")
        raw = self._read_body(environ)
        request = parse_request(raw)
        if not self.limiter.allow(self._client(environ)):
            status, headers, body = _json(429, {"error": "too many requests"})
            return status, headers + [("Retry-After", "10")], body
        if not self._slots.acquire(blocking=False):
            status, headers, body = _json(503, {"error": "busy, try again shortly"})
            return status, headers + [("Retry-After", "2")], body
        try:
            return _json(200, self._runner(request))
        finally:
            self._slots.release()

    def _live_chat(self, environ: dict):
        """Optional real-model reply. Only routed when live mode is fully configured."""
        live = self._live
        assert live is not None
        self._check_origin(environ)
        client = self._client(environ)
        if not live.authorized(environ.get("HTTP_AUTHORIZATION", "")):
            # Wrong tokens are throttled like any request, so guessing is slow.
            if not self.limiter.allow(client):
                status, headers, body = _json(429, {"error": "too many requests"})
                return status, headers + [("Retry-After", "10")], body
            status, headers, body = _json(401, {"error": "unauthorized"})
            return status, headers + [("WWW-Authenticate", "Bearer")], body
        content_type = environ.get("CONTENT_TYPE", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            raise RequestError(415, "content type must be application/json")
        raw = self._read_body(environ)
        if not self.limiter.allow(client):
            status, headers, body = _json(429, {"error": "too many requests"})
            return status, headers + [("Retry-After", "10")], body
        try:
            text = live.parse(raw)
            return _json(200, live.reply(text))
        except LiveError as error:
            return _json(error.status, {"error": error.message})

    # helpers -------------------------------------------------------------
    def _check_origin(self, environ: dict) -> None:
        origin = environ.get("HTTP_ORIGIN")
        if origin is None:
            return
        host = environ.get("HTTP_X_FORWARDED_HOST") if self._trust_proxy else None
        host = host or environ.get("HTTP_HOST", "")
        if origin.split("://", 1)[-1] != host:
            raise RequestError(403, "cross-origin requests are not allowed")

    def _read_body(self, environ: dict) -> bytes:
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            raise RequestError(400, "bad content length") from None
        if length < 0:
            raise RequestError(400, "bad content length")
        if length > MAX_BODY_BYTES:
            raise RequestError(413, "request body too large")
        return environ["wsgi.input"].read(length)

    def _client(self, environ: dict) -> str:
        if self._trust_proxy:
            forwarded = environ.get("HTTP_X_FORWARDED_FOR", "")
            if forwarded:
                return forwarded.split(",")[-1].strip()[:64]
        return (environ.get("REMOTE_ADDR") or "unknown")[:64]

    def _static_file(self, path: str):
        if path in ("", "/"):
            path = "/index.html"
        if "\x00" in path or "\\" in path or (path.endswith("/") and path != "/"):
            raise RequestError(404, "not found")
        if len(path) > MAX_PATH_CHARS:  # no real file has a path this long
            raise RequestError(404, "not found")
        root = self._static.resolve()
        try:
            target = (root / path.lstrip("/")).resolve()
            if root not in target.parents or target.suffix not in STATIC_TYPES:
                raise RequestError(404, "not found")
            if not target.is_file():
                raise RequestError(404, "not found")
            data = target.read_bytes()
        except (OSError, ValueError, RuntimeError):  # e.g. a name too long for the filesystem
            raise RequestError(404, "not found") from None
        kind = STATIC_TYPES.get(target.suffix) or mimetypes.guess_type(target.name)[0]
        return (
            200,
            [
                ("Content-Type", kind or "application/octet-stream"),
                ("Content-Length", str(len(data))),
                ("Cache-Control", "public, max-age=300"),
            ],
            data,
        )


_REASONS = {
    200: "OK",
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    413: "Payload Too Large",
    415: "Unsupported Media Type",
    429: "Too Many Requests",
    500: "Internal Server Error",
    502: "Bad Gateway",
    503: "Service Unavailable",
}


def _json(status: int, payload: Any):
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return (
        status,
        [("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(body)))],
        body,
    )


application = App(live=LiveChat.from_env(os.environ))
