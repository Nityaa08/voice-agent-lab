# Security notes

This file records how the web demo (`app.py`, `public/`) is hardened, what has been attacked in tests, and what has **not** been verified. It is a statement of tested behaviour, not a guarantee. Testing is still in progress; see "Not verified".

## Reporting

Open a GitHub issue for anything that is not exploitable. For something that is, contact the repository owner privately through their GitHub profile.

## Design

- **Fake providers only on the public deployment.** `POST /api/simulate` runs the real pipeline against scripted fakes. No speech or language service is called, and the deployment holds no provider keys.
- **Optional live model reply is off by default.** `POST /api/live-chat` is only routed when `LIVE_MODE`, a `LIVE_ACCESS_TOKEN` of at least 32 printable ASCII characters, `LLM_API_KEY` and `LLM_MODEL` are all set. Without them the route does not exist (404). When on, every request must carry `Authorization: Bearer <token>` (compared in constant time); text, reply length, tokens, time and a per-day budget are capped. Keys come from environment variables only and are never logged, echoed or committed.
- **Input limits.** Request bodies are capped at 2048 bytes; JSON is parsed strictly (`NaN`/`Infinity` refused; very deep nesting fails safely and the 2048-byte cap bounds it; with duplicate keys the last value wins and is then validated); every field is type- and range-checked; unknown fields are refused. A simulated call is stopped after 20 s; at most two run at once.
- **Rate limiting.** A per-client token bucket plus a global bucket on `/api/simulate` and `/api/live-chat` (wrong tokens count). These buckets live in one process: on a serverless platform each instance has its own, so they reduce abuse but do not bound it.
- **Browser side.** Strict Content-Security-Policy (no inline or eval'd script, no third-party loads, no framing), `nosniff`, `no-referrer`, a restrictive Permissions-Policy. Server and user text is only ever written with `textContent`.
- **Static files** are served only from `public/`, only for a fixed list of extensions and only for paths up to 200 characters; tested traversal attempts (encoded and double-encoded, backslashes, null bytes, dotfiles, source files) all return 404.

## What was attacked, and what it found

Every item below is a regression test in `tests/test_redteam.py`, `tests/test_headers.py`, `tests/test_browser_xss.py` or `tests/test_live.py`.

| Area | Attacks | Result |
| --- | --- | --- |
| JSON bodies | 40 hostile bodies: duplicate keys, `NaN`, `1e999`, 50-digit integers, booleans/strings as numbers, deep nesting, BOM, trailing data, null bytes, 1500-character strings | Rejected with 4xx, or (for example duplicate keys, last value wins) accepted and validated; never a 5xx |
| Framing | Lying `Content-Length`, oversized bodies | Rejected |
| Methods | `PUT`, `DELETE`, `PATCH`, `TRACE`, `CONNECT`, `PROPFIND`, lowercase and padded methods on four paths | 404/405, never executed |
| CORS and origin | Cross-origin spellings, `Origin: null`, look-alike hosts | Refused; no wildcard CORS from the app |
| Header injection | CRLF in five request headers | Never reflected |
| Path traversal | 26 tricks on static paths | 404 |
| Error text | Inputs that might be echoed back | Never echoed |
| Floods and concurrency | 40-thread burst, request flood | Throttled; no 5xx; concurrency cap holds |
| Worst-case time | All scenarios, both detectors, noise extremes | Slowest run about 1.2 s wall time and 0.08 s CPU locally; test bound is 5 s |
| Long paths and queries | Static paths of 300 to 100,000 characters, 3,000 nested segments, 400 non-ASCII characters, 50,000 query parameters, 10,000 encoded null bytes in a query | **Finding:** a long file name ending in a served extension (for example 300 characters plus `.js`) returned 500 (the filesystem refused the name). Fixed: paths over 200 characters, and any filesystem error while resolving, return 404. Now a regression test |
| Slot exhaustion | One slot held by a slow simulation, then a second request; a simulation that raises | Second request gets 503 at once (not queued) and the slot is free again afterwards; the crash gives a generic 500 with no internals and does not leak the slot |
| Methods on the simulate route | `HEAD`, `OPTIONS`, `TRACE`, `CONNECT`, `PATCH`, `DELETE` | 405, simulation never started |
| Response headers and preflight | One response of every kind the app produces (200, 400, 403, 404, 405, 413, 415, 429, 500, `HEAD`, `OPTIONS` preflight, static files) | Each carries the full security header set, none grants cross-origin access, none discloses a server banner, API responses are JSON and `no-store`, static files declare their type. The preflight gets 405 and no `Access-Control-*` header |
| Secrets | Pattern scan of tracked files and of the full git history (33 commits) | Only obvious test fakes (`sk-fake-key-for-tests`, `a-test-token...`) |
| Live-mode token | 21 wrong-token presentations (case, whitespace, truncation, lookalike Unicode, null byte, 200 kB value, token in query, body or other headers), guessing flood, secrets in responses | All 401/429; the fake model transport is never called; token and key never appear in output |
| XSS in the browser | Real Chromium, desktop and phone width: every string in the scenario and simulation responses, and the error message, replaced by script, `img onerror`, `svg onload`, `iframe`, `javascript:` and bidi/control-character payloads; malformed response shapes | Rendered as text only; nothing executed, no element created from text, no page errors. Replacing `textContent` with `innerHTML` in the page makes this test fail, so it can detect the bug |

One robustness finding so far (the long-path 500 above): it leaked nothing, but unauthenticated input should not cause a server error, so it is fixed. On Vercel the platform's CDN serves `public/`, so that code path is probably not reachable there; this was not checked on the live site. No exploitable vulnerability has been recorded. Other mistakes found were in the tests themselves.

## Reviewed by reading, not by test

- **Container image** (`Dockerfile`): runs as a non-root user, copies only `pyproject.toml`, `README.md` and `src/` (no tests, `.env` or keys), has a health check, and bakes in no secrets. The base image is a moving tag (`python:3.13-slim`), not pinned by digest. The image has not been scanned.
- **Dependencies**: the web demo needs none beyond the Python standard library (`dependencies = []`). The optional extras (`websockets`, `uvicorn`, `psycopg`) have lower bounds only and there is no lock file; the public deployment does not install them.

## Not verified

- The live deployment has not been attacked. Everything above ran against the code locally.
- Only Chromium was used for browser tests; no Firefox, Safari or screen-reader checks.
- No third-party penetration test or dependency audit. The service uses the Python standard library; no network package audit was run.
- The real-provider mode has only been tested with fakes. No live provider call has ever been made from this code in this repository's tests.
- Rate limits are per process (see above); behaviour under real distributed load is untested.
