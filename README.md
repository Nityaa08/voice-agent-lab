# voice-agent-lab

Building blocks for a real-time voice agent in Python, built in the open and kept dependency-free where it can be.

A voice agent is a pipeline: caller audio → voice activity detection → speech-to-text → LLM → text-to-speech → audio back. Every stage adds latency, and the caller is waiting in silence the whole time. This repo builds that pipeline one tested piece at a time, with latency measured per stage.

**Status: early.** Voice activity detection, endpointing, telephony audio conversion, turn-taking, the speech-to-text layer, streaming model replies with sentence chunking, text normalisation, the text-to-speech layer, the async pipeline that joins them, per-stage latency tracing, a simulated-caller eval harness, a WebSocket audio server, a signed telephony webhook with a Twilio-style media-stream bridge, tool calling with time limits and filler phrases, a PostgreSQL call log, a load test with simulated concurrent calls, a compliance gate for AI disclosure, recording consent and opt-out, cost-per-minute metering, fallback between speech providers behind circuit breakers and a container image with health checks and graceful shutdown are done. The HTTP demo (fake providers only) is deployed on Vercel; the WebSocket server and the live providers are not deployed. The pipeline has been run with the fake providers only, so there are no real-world latency or accuracy figures yet. The server app is tested with an in-memory client and, through a built-in standard-library WebSocket layer, over real localhost TCP sockets; it has not yet run under uvicorn with a third-party WebSocket package, or across a real network. The Deepgram (speech-to-text and text-to-speech) and Chat Completions adapters are tested against fakes (and, for text-to-speech and Chat Completions, a local HTTP server) and have not been run against live services. Tool calling, including streamed tool calls in the Chat Completions adapter, is tested with a scripted model and a local test server; no live model has called a tool yet. The call log's database tests run on SQLite and, in CI, on PostgreSQL 16; it has not been run against a managed or production database. Fallback between providers is tested with fakes only, and only one real vendor has an adapter, so no switch between two live services has been made. The rest is on the roadmap below.

## Web demo API

`app.py` exposes `app`, a standard-library WSGI callable (no third-party dependencies), for Vercel's Python runtime or any WSGI server. It runs scripted calls through the real pipeline with fake providers only; the simulation never calls a speech or language service. An optional live model reply exists but is off unless configured (see below); the public demo runs without it.

| Endpoint | What it does |
|---|---|
| `GET /api/health` | liveness, and that providers are fakes |
| `GET /api/scenarios` | the scripted calls, detectors and noise range |
| `POST /api/simulate` | `{"scenario": "order-status", "noise_db": -35, "detector": "adaptive"}` returns the turn timeline, transcript, VAD segments, a downsampled level trace (each point covers `step_ms` of the call), per-stage latency (p50/p95) and cost per minute |

- Validation is strict: JSON object only, known fields only, `noise_db` null or a finite number from -80 to -12, bodies up to 2 KB, `application/json` only. Cross-origin browser posts are refused and no CORS headers are sent. There is a per-client and a global rate limit, and at most two simulations run at once.
- What the numbers mean: transcripts and replies are scripted, the "voice" is a tone, and latency is wall-clock time on the server with fake providers that take no time, with the call sped up 6x. The endpoint stage (300 ms) is the detector's silence window. Prices are illustrative placeholders, not any vendor's.
- Limits: the rate limiter and concurrency cap are per process, so on a platform that runs several instances each has its own. The second turn's start time varies by a few frames between runs because it waits for the reply to finish.
- Live demo: <https://voice-agent-lab-sigma.vercel.app> (fake providers only; the public deployment sets no provider keys, and `GET /api/health` reports `"live_chat": false`). Deployed from `main` on Vercel's Python runtime; the pages and `/api/health` have been fetched on the deployment, and the security headers confirmed there. `POST /api/simulate` has been exercised locally (in-process and over a real `wsgiref` socket) but not yet on the deployment. If the project has Vercel Authentication enabled, visitors are asked to sign in until its owner disables it.
- Attack tests: `tests/test_redteam.py` sends malformed and hostile requests (bad JSON and numbers, header injection, path tricks, floods, concurrency) to the real app. They found one real bug (a very long static path made the app answer 500; fixed, now 404), and no leak or bypass. `tests/test_headers.py` checks that every kind of response (success, validation errors, 403, 404, 405, 413, 415, 429, 500) carries the security headers and grants no cross-origin access. The limits that are not covered are listed above and in [SECURITY.md](SECURITY.md).

### Checking a deployment yourself

Two commands that exercise the deployed demo end to end (replace the host with your own deployment):

```
curl -s https://voice-agent-lab-sigma.vercel.app/api/health
curl -s -X POST https://voice-agent-lab-sigma.vercel.app/api/simulate \
  -H 'content-type: application/json' \
  -d '{"scenario": "order-status", "noise_db": -35, "detector": "adaptive"}'
```

The first returns `{"status":"ok","fake_providers":true,"live_chat":false}`. The second returns the call as JSON (turns, transcript, VAD segments, latency, cost). Both need Vercel Authentication to be off for the deployment, otherwise the platform answers with a sign-in page.

### Optional live model reply (off by default)

`POST /api/live-chat` sends one short text to a real chat model and returns its reply. It is **not part of the public demo**. The route exists only when all of these environment variables are set and valid; otherwise the request gets a plain 404 and no provider code runs:

| Variable | Meaning |
|---|---|
| `LIVE_MODE` | must be exactly `1` |
| `LIVE_ACCESS_TOKEN` | at least 32 printable ASCII characters; every request must send `Authorization: Bearer <token>` |
| `LLM_API_KEY` | the model provider's key |
| `LLM_MODEL` | the model name |
| `LLM_BASE_URL` | optional; HTTPS only (plain HTTP only for localhost); defaults to the OpenAI endpoint |
| `LIVE_MAX_REQUESTS_PER_DAY` | optional hard cap per process and UTC day, 1 to 1000 (default 50) |

Per request: text up to 280 characters, reply capped at 120 tokens and 600 characters, an 8 second timeout. Wrong tokens are compared in constant time and rate limited; failed model calls still count against the daily cap, and error responses never include provider details, the key or the token. `GET /api/health` reports `live_chat: true/false`.

To switch it on in your own Vercel project, add the variables under Project Settings, Environment Variables, then redeploy. Generate the token yourself (for example `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`) and keep it, and the provider key, out of chat, commits and screenshots. Remember that anyone who has the token can spend your provider credit up to the daily cap. The page does not use this endpoint and has no field for a token.

Status: tested with a fake model transport only. No live call to any provider has been made. The daily cap is per process, so a platform running several instances multiplies it. Live speech (Deepgram) is not part of this web mode; that adapter works over a WebSocket server, which Vercel cannot host.

### Call console (web page)

`public/` holds a static page with no build step and no dependencies: `index.html`, `console.css`, `console.js`, `theme.js`. It is a strip-chart recorder: a scenario picker, a line-noise fader, a fixed or adaptive detector switch, an animated level trace with the detector threshold and the stretches where speech was detected, a turn timeline, the transcript, p50/p95 latency per stage and the cost per minute. Dark ("phosphor scope") and light ("chart paper") themes, usable at phone width and from the keyboard, with reduced motion respected. A banner says the voices are fakes.

- The page sets no inline scripts or styles and loads nothing from other sites; it never builds markup from text (a source test and a headless-Chromium test that feeds hostile strings into every rendered field both check this; the browser test is skipped where Playwright is not installed), and the Content-Security-Policy forbids inline and eval'd script.
- Checked by rendering in headless Chromium at 1280 px and 390 px, dark and light, with no horizontal scroll and no console errors. Not yet checked with a screen reader or in Safari or Firefox.
- Hardening, attacks tried and what is not verified: [SECURITY.md](SECURITY.md).
- To run it locally: `python -c "from wsgiref.simple_server import make_server; import app; make_server('127.0.0.1', 8000, app.app).serve_forever()"` and open http://127.0.0.1:8000/.

## Why this exists

Frameworks such as LiveKit Agents and Pipecat already provide production voice pipelines, and are the sensible choice for shipping a product. This project builds the parts itself so that each trade-off in a phone agent is visible, testable and measured: when the caller is considered finished, what counts as an interruption, what a slow or wrong transcript costs. The target is an agent that holds a phone call, with latency and accuracy reported for it.

## What works today

`voice_agent_lab.vad` is a streaming, energy-based voice activity detector.

- Takes 20 ms frames of 16-bit PCM and emits `speech_start` / `speech_end` events as they happen. No whole-file buffering, so the same code serves a WAV file or a live call.
- Two debounce rules: `min_speech_ms` ignores clicks and taps, `min_silence_ms` ignores pauses between words.
- `min_silence_ms` is the endpointing delay. Each `speech_end` event carries `delay_ms`, so the cost of that setting is measurable rather than guessed.
- Zero runtime dependencies. Python 3.10+.

```python
from voice_agent_lab import StreamingVAD, VADConfig

vad = StreamingVAD(VADConfig(min_silence_ms=300))
for frame in frames_from_audio_source():      # 320 samples per frame at 16 kHz
    event = vad.process(frame)
    if event:
        print(event.kind, event.time_ms, event.delay_ms)
```

Command line, on any mono 16-bit WAV file:

```
$ python -m voice_agent_lab.vad call.wav --min-silence-ms 400
    0.30s ->     1.00s  (700 ms)
1 segment(s) in 1.60s of audio
```

`voice_agent_lab.adaptive_vad.AdaptiveVAD` is a drop-in replacement for noisy lines.

- Same events and interface as `StreamingVAD` (`process`, `flush`, `speaking`, `speech_ms`), so it can be swapped in anywhere a VAD is used.
- The threshold is the tracked background noise plus `margin_db` (default 12 dB), clamped between -60 and -20 dBFS. The floor is measured over the first `calibration_ms` (default 300 ms), falls quickly when the line gets quieter, rises slowly when it gets louder, and is frozen while speech is open.
- On a synthetic call with noise at about -35 dBFS, the fixed -40 dBFS detector reports one segment covering the whole call (0 to 2500 ms); the adaptive detector reports the real utterance (500 to 1500 ms).
- Limits: the first `calibration_ms` of a stream is treated as background, so speech in that window is not detected; a steady noise that jumps by more than `margin_db` in one step is mistaken for speech until a quiet frame lets the floor re-learn. Pass the adaptive config to the pipeline to use it there (see below).

```python
from voice_agent_lab import AdaptiveVAD, AdaptiveVADConfig

vad = AdaptiveVAD(AdaptiveVADConfig(margin_db=12.0, calibration_ms=300))
```

`PipelineConfig(vad=...)` accepts either config and builds the matching detector (`make_vad`), so the adaptive VAD runs inside the whole pipeline:

```python
from voice_agent_lab import AdaptiveVADConfig, PipelineConfig

config = PipelineConfig(vad=AdaptiveVADConfig())
```

Simulated calls can now have a noisy line: `Scenario(..., noise_db=-35.0, lead_in_ms=400)` mixes steady white noise at that RMS level (dBFS) into everything the caller sends, after a noise-only lead-in that the adaptive detector uses to measure the background. With the simulated caller's voice at about -21 dBFS (the fake text-to-speech tone) and the same two-turn scenario, a sweep of the noise level gave:

| Noise (dBFS) | Fixed -40 dBFS | Adaptive, 12 dB margin | Adaptive, 6 dB margin |
|---|---|---|---|
| none, -60, -50, -45 | pass | pass | pass |
| -40, -38, -35 | fail | pass | pass |
| -32, -30, -28 | fail | fail | pass |
| -25, -22 | fail | pass | pass |

"Fail" means the agent never saw the caller finish, so the call was never answered. The 12 dB column passes at -25 and -22 only because the threshold is clamped at -20 dBFS and the speech plus noise just exceeds it (-19.4 dBFS at -25); it is not a sign the detector copes with loud noise. The tests (`tests/test_noisy_calls.py`) pin the -35 case, the fixed detector's failure, and the -30 case where the margin has to be lowered. A line this loud with speech this close to the noise needs a model-based VAD or noise suppression, not a threshold.

`voice_agent_lab.telephony` converts between phone-network audio and what speech models expect.

- G.711 μ-law encoder and decoder (8-bit companded ↔ 16-bit PCM), checked against reference byte values and a round-trip error bound.
- `resample` converts between sample rates. Downsampling applies a windowed-sinc low-pass filter first, so content above the new Nyquist frequency is removed instead of aliasing into the speech band; upsampling interpolates linearly.
- `StreamingResampler` does the same conversion on live audio. Resampling each packet on its own distorts every packet boundary (2 to 5% RMS error on test tones with 20 ms packets); keeping the neighbouring samples makes the output identical to converting the whole signal, for at most 2 ms of delay.
- `FrameChunker` re-slices packets of arbitrary size into fixed frames (for example 160 bytes = 20 ms of 8 kHz μ-law), keeping the remainder between pushes.
- `phone_to_pcm16k` / `pcm16k_to_phone` compose codec and resampling for complete clips.

```python
from voice_agent_lab import FrameChunker, StreamingResampler, StreamingVAD, mulaw_decode
from voice_agent_lab.telephony import bytes_to_pcm16, pcm16_to_bytes

up, vad = StreamingResampler(8_000, 16_000), StreamingVAD()
chunker = FrameChunker(640)                    # 20 ms of 16 kHz 16-bit PCM
for packet in packets_from_the_network():      # 8 kHz mu-law, any size
    pcm = up.push(mulaw_decode(packet))
    for frame in chunker.push(pcm16_to_bytes(pcm)):
        event = vad.process(bytes_to_pcm16(frame))
```

`voice_agent_lab.turn` decides who has the floor: `LISTENING`, `THINKING` or `SPEAKING`.

- A finished caller utterance yields `start_response`. If the caller starts talking again before any reply has played, it yields `cancel_response`.
- While the agent is speaking, `stop_playback` is issued only once the caller has been talking for `barge_in_ms` (default 500), so an "mm-hm" or a cough does not cut the agent off. When such a short sound ends, `discard_speech` tells the pipeline to drop any words transcribed from it.
- Each response has a `turn_id`. Replies and playback notices that arrive for an older turn are rejected.
- No I/O or timers: it takes VAD output and returns actions, so every rule is testable with plain values.

```python
from voice_agent_lab import StreamingVAD, TurnManager

vad, turns = StreamingVAD(), TurnManager()
for frame in frames_from_audio_source():
    event = vad.process(frame)
    for action in turns.on_frame(event, vad.speech_ms):
        pipeline.handle(action)      # start / cancel response, stop playback, discard speech

# from the speaking side:
if turns.agent_started_speaking(turn_id):    # False: stale reply, discard it
    player.play(reply_audio)
# ...and when playback ends:
turns.agent_finished_speaking(turn_id)
```

`voice_agent_lab.stt` is the speech-to-text interface, independent of any vendor.

- A provider opens a stream; audio is pushed in and `Transcript` results come back, either partial (the current guess, replaced by the next one) or final.
- `UtteranceBuffer` joins the finals and the latest partial into the caller's words so far.
- `FakeSTT` returns scripted text as audio arrives, so a pipeline can be tested offline with no key and no network.

```python
from voice_agent_lab import FakeSTT, StreamingVAD, TurnManager, UtteranceBuffer

stt = FakeSTT(["check my order"]).open_stream(16_000)
vad, turns, words = StreamingVAD(), TurnManager(), UtteranceBuffer()
for frame in frames_from_audio_source():
    for result in stt.send_audio(frame):
        words.add(result)
    event = vad.process(frame)
    if event and event.kind == "speech_end":
        for result in stt.finalize():       # flush the last words
            words.add(result)
    for action in turns.on_frame(event, vad.speech_ms):
        if action.kind == "discard_speech":  # "mm-hm" over the agent: drop its words
            words.clear()
        else:
            pipeline.handle(action, words.text)

# later, from the speaking side:
if turns.agent_started_speaking(turn_id):
    words.clear()                           # this utterance is now answered
```

`voice_agent_lab.deepgram` implements that interface over Deepgram's live WebSocket API. The key is read from `DEEPGRAM_API_KEY`, and the connection needs the optional `websockets` package:

```
pip install -e ".[deepgram]"
export DEEPGRAM_API_KEY=...
```

```python
from voice_agent_lab.deepgram import DeepgramSTT

stt = DeepgramSTT().open_stream(16_000)    # same methods as the fake
```

`voice_agent_lab.wer` measures transcription accuracy as word error rate, after removing differences in case and punctuation.

```python
from voice_agent_lab import word_error_rate

result = word_error_rate("I want to cancel my order", "I want cancel my order please")
result.deletions, result.insertions, result.rate    # (1, 1, 0.333...)
```

`voice_agent_lab.llm` is the chat-model interface, and `voice_agent_lab.chunker` turns its stream into speakable sentences so synthesis can start before the reply is finished.

- A provider takes the messages so far and yields text deltas. Closing the iterator abandons the reply.
- `speakable_chunks` yields each sentence once the next character shows it has ended, so "3.50", "example.com" and "Dr. Rao" stay whole. It also splits on the Hindi danda and Chinese full stops.
- A sentence longer than `max_chars` (default 200) is cut at a clause break or a space.
- A reply that fails or is cut off raises `LLMError`; the unfinished sentence is never yielded.
- `FakeLLM` streams scripted replies word by word for offline tests.

```python
from voice_agent_lab import FakeLLM, Message, speakable_chunks

llm = FakeLLM(["Your order shipped today. It should arrive on Monday."])
for sentence in speakable_chunks(llm.stream([Message("user", "where is my order?")])):
    print(sentence)      # "Your order shipped today."  then  "It should arrive on Monday."
```

`voice_agent_lab.chat_completions` is a standard-library adapter for servers that speak the Chat Completions protocol. The key is read from `LLM_API_KEY` and sent only to the configured `base_url`, which must use HTTPS unless it is on this machine. Redirects are refused.

```python
from voice_agent_lab.chat_completions import ChatCompletionsConfig, ChatCompletionsLLM

# hosted: export LLM_API_KEY=...
llm = ChatCompletionsLLM(ChatCompletionsConfig(model="<model name>", max_tokens=150))

# a local server such as Ollama, no key needed
llm = ChatCompletionsLLM(ChatCompletionsConfig(
    model="<model name>", base_url="http://localhost:11434/v1",
    max_tokens=150, max_tokens_field="max_tokens",
))
```

The same adapter is also a tool-capable model (`stream_events`), so it can be wrapped in `ToolUsingLLM` (below):

```python
llm = ToolUsingLLM(ChatCompletionsLLM(ChatCompletionsConfig(model="<model name>")), registry)
```

- Registered tools are sent in the request, and calls and results are sent back in the history in the protocol's message shapes.
- A tool call arrives in pieces. They are joined by `index`, and no call is released until the server reports the reply complete, so a cut-off or dropped stream never runs a tool.
- Argument text that is not a JSON object does not end the call: the model is told so and can try again.
- Written from OpenAI's API reference and tested with a fake transport and a local test server, not yet against a real model.
- Not handled: a server that omits `index` or the call `id` (raises `LLMError`), and the `refusal` field (a refused reply is silent).

`voice_agent_lab.normalize` rewrites text the way it should be said, before it is synthesised.

- Money in dollars and rupees (rupees use lakh and crore), numeric dates, clock times, percentages, ordinals, plain numbers, `+` phone numbers and long digit strings, and the markdown chat models tend to add.
- `12/03` is read day first by default; `NormalizerConfig(date_order="MDY")` reads it month first.
- What is not recognised is left as written rather than half rewritten: `$5-10`, `version 3.11.4`, `24/7`.

```python
from voice_agent_lab import normalize_for_speech

normalize_for_speech("$1,234.50 is due on 12/03.")
# "one thousand two hundred thirty-four dollars and fifty cents is due on March twelfth."
```

`voice_agent_lab.tts` is the text-to-speech interface.

- A provider takes a piece of text and yields 16-bit PCM chunks, so playback can start before synthesis finishes. Closing the iterator abandons the audio.
- `speak` takes sentences, normalises each, and yields audio labelled with the sentence it belongs to. Closing it also closes the sentence source, which stops the model.
- `FakeTTS` returns a tone whose length follows the text, for offline tests.

```python
from voice_agent_lab import FakeLLM, FakeTTS, Message, speak, speakable_chunks

llm = FakeLLM(["Your refund of Rs. 1,250 is approved. Expect it by 12/03."])
sentences = speakable_chunks(llm.stream([Message("user", "where is my refund?")]))
for piece in speak(sentences, FakeTTS(), sample_rate=8_000):
    print(piece.index, len(piece.samples), piece.text)    # piece.samples is the audio to play
```

`voice_agent_lab.deepgram_tts` implements that interface over Deepgram's speech HTTP API using the standard library. The key is read from `DEEPGRAM_API_KEY`.

```python
from voice_agent_lab.deepgram_tts import DeepgramTTS

tts = DeepgramTTS()    # export DEEPGRAM_API_KEY=... first
for samples in tts.synthesize("Your order has shipped.", sample_rate=8_000):
    play(samples)
```

`voice_agent_lab.pipeline` joins the stages into one call.

- `VoicePipeline` reads caller frames while a separate task plays the reply, so the caller can interrupt at any point.
- The model and synthesiser run in a worker thread (`voice_agent_lab.bridge.ThreadedStream`) and stay at most `queue_chunks` ahead of playback.
- Interruption cancels the reply, clears audio not yet heard and closes the model and synthesis streams.
- `history` keeps only the sentences the caller heard in full.
- Audio goes to any object with `async play(samples)`, `async drain()` and `clear()`; `FakeOutput` records it.
- A sentence enters the history only after `drain` reports that it has been heard.

```python
import asyncio

from voice_agent_lab import (
    FakeLLM, FakeOutput, FakeSTT, FakeTTS, PipelineConfig, VoicePipeline,
)

async def caller():                        # 600 ms of sound, then silence
    for frame in [[10_000] * 320] * 30 + [[0] * 320] * 20:
        await asyncio.sleep(0.02)          # frames arrive as on a live call
        yield frame

async def main():
    pipeline = VoicePipeline(
        FakeSTT(["where is my order"]),
        FakeLLM(["It shipped today. Expect it Monday."]),
        FakeTTS(),
        FakeOutput(speed=1.0),             # playback takes as long as the audio
        PipelineConfig(system_prompt="Answer briefly."),
        on_event=lambda event: print(event.kind, event.turn_id),
    )
    await pipeline.run(caller())
    print([message.content for message in pipeline.history])

asyncio.run(main())
```

`voice_agent_lab.latency` times every turn, from the caller stopping to the first audio of the reply.

| Stage | Ends when |
|---|---|
| `endpoint` | the VAD decides the caller has finished |
| `stt` | the final transcript is back |
| `llm_first_token` | the model sends its first text |
| `llm_first_sentence` | the first sentence is complete |
| `tts_first_audio` | the first audio is synthesised |
| `playout` | that audio is handed to the output |

- The stages of a turn add up to its total.
- `report()` gives p50, p95 and maximum per stage, over turns that played audio, and counts how every turn ended, so failed turns are not hidden by good timings.
- Percentiles are nearest-rank, so each figure is a latency that was actually measured. Below 20 turns the p95 is the maximum.

```python
from voice_agent_lab import LatencyTracer

tracer = LatencyTracer()                       # share it to report across calls
pipeline = VoicePipeline(stt, llm, tts, output, tracer=tracer)
await pipeline.run(frames)
print(tracer.report())
```

Example report from three turns with fake providers given artificial delays (300 ms before the model's first word, 150 ms per synthesis request). It shows the format, not the speed of any service:

```
stage                 turns   p50_ms   p95_ms   max_ms
endpoint                  3      300      300      300
stt                       3        0        1        1
llm_first_token           3      321      321      321
llm_first_sentence        3       41       41       41
tts_first_audio           3      151      151      151
playout                   3        0        0        0
total                     3      813      813      813
turns: 3 (response_finished 3)
```

`voice_agent_lab.simulate` is a scripted caller that holds a call with the real pipeline, and `voice_agent_lab.evals` scores those calls.

- A scenario lists what the caller says, when they cut in, how each line should end (answered, interrupted, ignored) and which phrases the reply must or must not contain.
- A report gives task completion, word error rate between what was said and what was transcribed, and each failure by turn.
- `find_regressions` compares a run with a saved baseline: newly failing scenarios, higher word error rate, scenarios that disappeared.
- A provider crash or a hang fails that scenario and the run carries on.
- `speed` runs calls faster than real time. Latency is reported only at `speed=1`.
- The caller's audio is a tone by default, which exercises timing and turn-taking. Measuring a real speech-to-text needs a `voice` that produces real speech.

```python
import asyncio

from voice_agent_lab import (
    Agent, CallerTurn, FakeLLM, FakeSTT, FakeTTS, Scenario, find_regressions, run_eval,
)

SCENARIOS = [
    Scenario("order status", (CallerTurn("where is my order", expect=("shipped",)),)),
]

def make_agent(scenario):                  # fresh providers for every call
    return Agent(FakeSTT(["where is my ordeal"]), FakeLLM(["It shipped today."]), FakeTTS())

report = asyncio.run(run_eval(SCENARIOS, make_agent, speed=10))
print(report.table())
baseline = report.to_dict()                # save as JSON, compare after a change
print(find_regressions(baseline, report.to_dict()))
```

```
scenario      result      wer
order status  pass      25.0%
task completion: 1/1 (100%)
word error rate: 25.0% (1 errors in 4 words)
[]
```

`voice_agent_lab.server` takes calls over a WebSocket. `create_app` returns a plain ASGI application, one pipeline per connection.

- Audio is 16-bit little-endian mono PCM in binary messages of any size; control messages are JSON text.
- Each chunk of agent audio is followed by a numbered mark that the client returns once it has played that far. `voice_agent_lab.playback` uses this to stay at most `lead_ms` (default 200) ahead of the caller, and to know when a sentence was really heard.
- On interruption the client is told to `clear` whatever it has not played.
- `authorize` is a required argument. Oversized, malformed and silent connections are closed, and error details are never sent to the client.

```python
# serve.py
import os

from voice_agent_lab import Agent, FakeLLM, FakeSTT, FakeTTS, create_app, require_token

def make_agent():                       # fresh providers for every call
    return Agent(FakeSTT(["where is my order"]), FakeLLM(["It shipped today."]), FakeTTS())

app = create_app(make_agent, authorize=require_token(os.environ["VOICE_AGENT_TOKEN"]))
```

```
pip install -e ".[server]"
VOICE_AGENT_TOKEN=... uvicorn serve:app
```

`voice_agent_lab.wsio` is a small RFC 6455 server and client on asyncio, standard library only. `serve(app)` runs the WebSocket scope of any ASGI app, and `connect(url, headers=...)` is a client. It lets the server be run and tested over a real socket without installing a WebSocket package.

```python
import asyncio

from voice_agent_lab import Agent, FakeLLM, FakeSTT, FakeTTS, create_app
from voice_agent_lab.wsio import connect, serve

app = create_app(
    lambda: Agent(FakeSTT(["where is my order"]), FakeLLM(["It shipped today."]), FakeTTS()),
    authorize=lambda scope: True,
)

async def main():
    server = await serve(app, "127.0.0.1", 8765)
    client = await connect("ws://127.0.0.1:8765/")
    print(await client.recv())          # the "ready" message
    await client.close()
    server.close()

asyncio.run(main())
```

It supports the handshake, text and binary messages, fragmentation, ping/pong and close, and enforces a message size limit and a handshake timeout. It does not support compression, subprotocol negotiation or TLS. For production use an established server (uvicorn with `websockets`).

| From | Message | Meaning |
|---|---|---|
| server | `{"type": "ready", "encoding": "pcm_s16le", "input_sample_rate": 16000, "output_sample_rate": 16000}` | sent first |
| client | binary | caller audio |
| server | binary | agent audio |
| server | `{"type": "mark", "id": 1}` | follows each chunk |
| client | `{"type": "mark", "id": 1}` | playback reached it |
| server | `{"type": "clear"}` | drop unplayed audio |
| server | `{"type": "event", "kind": "speaking", "turn_id": 1}` | pipeline progress |
| client | `{"type": "stop"}` | no more audio; finish the reply and close |

### Telephony webhook and media stream

`voice_agent_lab.webhook` answers the HTTP request a carrier makes when a call arrives, and `voice_agent_lab.mediastream` serves the audio stream the carrier then opens. Both are plain ASGI apps and follow Twilio's documented formats; they have only been tested in memory, not against Twilio.

- The webhook verifies `X-Twilio-Signature` (HMAC-SHA1 over the public URL plus the sorted form fields, base64, compared in constant time) before doing anything else. The signed URL is the configured `public_url`, not the `Host` header, so proxies and tunnels do not break it. Bodies over 16 KiB are refused.
- It replies with TwiML that connects the call to `stream_url` (must be `wss://`) and passes a short-lived token tied to the call id.
- The stream app does nothing until the first `start` message carries a valid, unexpired token for that call; then it translates base64 8 kHz mu-law events to and from the PCM protocol above, including playback marks and `clear` on interruption.

```python
import os

from voice_agent_lab import create_stream_app, create_webhook_app

stream = create_stream_app(make_agent, token_secret=os.environ["STREAM_TOKEN_SECRET"])
app = create_webhook_app(
    auth_token=os.environ["TWILIO_AUTH_TOKEN"],
    public_url="https://agent.example.com/voice",
    stream_url="wss://agent.example.com/stream",
    token_secret=os.environ["STREAM_TOKEN_SECRET"],
    stream_app=stream,
)
```

Not covered: replay of a captured webhook, DTMF digits, and running behind uvicorn.

### Tool calling

`voice_agent_lab.tools` lets the model call Python functions during a call without leaving the caller in silence.

- A `ToolSpec` gives a tool its name, description, JSON-schema parameters, a time limit (`timeout_s`, default 5 s) and a `filler` phrase.
- `ToolRegistry` checks the arguments (`type`, `enum`, `required`, unknown names) and runs the function in a worker thread. An unknown tool, bad arguments, an exception or a timeout never raises into the call; each comes back as a short result the model can read. Exception details are not passed on.
- `ToolUsingLLM` wraps a tool-capable model and is itself an `LLMProvider`, so `VoicePipeline` needs no changes. It runs the requested tools together, gives the model their results and asks again, up to `max_rounds` times.
- If a tool is still running after `filler_after_s` (default 0.7 s), the filler phrase is yielded and spoken while the tool finishes. No filler is added when the model has already spoken that round; instead those words are released to speech at once, so they are heard while the tool runs.
- Tool names follow the protocol's rule: 1 to 64 ASCII letters, digits, underscores or hyphens.
- `Message` gained a `tool` role, `tool_call_id` and `tool_calls`. `FakeToolLLM` scripts a model for tests.

```python
from voice_agent_lab import FakeToolLLM, Message, ToolCall, ToolRegistry, ToolSpec, ToolUsingLLM

registry = ToolRegistry()
registry.register(
    ToolSpec(
        "order_status", "Look up an order.",
        {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
        timeout_s=3.0, filler="One moment.",
    ),
    lambda order_id: f"{order_id} shipped today",
)
model = FakeToolLLM([[ToolCall("c1", "order_status", {"order_id": "A1"})], ["Your order shipped today."]])
llm = ToolUsingLLM(model, registry, filler_after_s=0.7)
print("".join(llm.stream([Message("user", "where is A1?")])))   # Your order shipped today.
```

Passing `llm` to `VoicePipeline` in place of `FakeLLM` is all that is needed. With a tool that takes 400 ms, the first audio of the reply started about 50 ms after the call's last caller frame with the filler, and about 400 ms later without it (fake providers, one machine; the figures show the effect, not any service's speed).

### Call log

`voice_agent_lab.calllog` records each call: what the caller said, what the agent said (only the sentences heard in full), how each turn ended and how long each stage took.

```python
from voice_agent_lab.calllog import CallLog, LogWriter

log = CallLog.postgres()      # reads DATABASE_URL; SQLite: CallLog.sqlite("calls.db")
log.migrate()
writer = LogWriter(log)
app = create_app(factory, authorize=require_token(token), log=writer)
# ... serve calls ...
writer.close()                # write what is still queued
```

`create_stream_app` takes the same `log`, and stores the provider's call id. A hand-built `VoicePipeline` reports each turn through `on_turn`.

```
$ pip install -e ".[postgres]"
$ export DATABASE_URL=postgresql://user:password@host/dbname
$ python -m voice_agent_lab.calllog migrate
$ python -m voice_agent_lab.calllog recent
$ python -m voice_agent_lab.calllog show <call_id>
$ python -m voice_agent_lab.calllog latency --hours 24
$ python -m voice_agent_lab.calllog purge --older-than-days 30
```

Add `--sqlite calls.db` before the command to use a file instead.

| Table | One row per | Holds |
|---|---|---|
| `calls` | connection | own id, provider id, start, end, how it ended |
| `turns` | caller turn | transcript, reply heard, outcome, six stage timings and the total |

- **The database is never on the audio path.** A background thread writes from a bounded queue. A slow or dead database costs records, counted in `dropped` and `failed`, never a pause on the call.
- **One schema for two databases.** SQLite needs no server, so the tests run anywhere; a CI job runs the same tests on PostgreSQL. The cost is staying inside the SQL both accept.
- **Numbered SQL migrations**, each in one transaction, with a PostgreSQL advisory lock so that instances starting together take turns.
- **Count turns per call, not with a join.** Listing the latest 20 of 100,000 calls (600,000 turns) on PostgreSQL 16 took about 210 ms as a `LEFT JOIN ... GROUP BY`, which reads every turn, and under 1 ms with a per-call subquery.
- **Personal data.** Runs of four or more digits are masked before storage; calls can be deleted singly or by age. Numbers spoken as words, names and addresses are **not** masked, so treat the database as holding personal data.
- **Known limit:** records still queued when the process dies are lost, and failed writes are not retried.
- **Known limit:** tool calls are not recorded, and migrations only go forward.

### Load test

`voice_agent_lab.loadtest` holds many simulated calls at once against the real pipeline and reports reply delay, event loop lag, failed calls, CPU and threads, raising the number of calls until a limit is crossed. The services are fakes that block a thread for a set time.

```
$ python -m voice_agent_lab.loadtest --calls 1 10 25 50 75 100
      calls     failed    stt_p95  total_p50  total_p95    lag_p95        cpu    threads
          1          0        151        903        904          1         2%          3
         10          0        151        902        902          1         5%          8
         25          0        151        902        902          1         9%         18
         50          0        368        944       1119          1        14%         26
         75          0        940        951       1692          2        17%         26
broke at 75 calls: reply delay p95 1692 ms is over 1200 ms
```

Times are in milliseconds. This run used 150 ms to finalize a transcript, 300 ms to the model's first text, 150 ms to first audio, and call starts spread over 1 second, on a 2-CPU Linux container with Python 3.13.

**What gave way first was asyncio's default thread pool,** not the CPU. Blocking speech-to-text calls queue for it, and it has only CPU count + 4 threads (6 here, at most 32). The `stt` stage grows while everything else holds. `VoicePipeline`, `create_app` and `create_stream_app` take an `executor` to replace it:

```python
speech = ThreadPoolExecutor(max_workers=64, thread_name_prefix="speech")
app = create_app(factory, authorize=require_token(token), executor=speech)
```

| Calls | p95 reply delay, default pool (6) | p95 reply delay, 64 threads |
|---|---|---|
| 100 | 2194 ms | 904 ms |
| 200 | 4455 ms | 908 ms |
| 400 | not run | 1227 ms |

With 800 calls and 64 threads, p95 was 2590 ms, event loop lag 37 ms and CPU 84% of one core, so a single process is also running short of CPU by then.

- **The limit is turns ending per second, not open calls.** The same 100 calls on the default pool gave a p95 of 2194 ms with starts spread over 1 s and 920 ms spread over 5 s (`--ramp-s 5`). A 1 s ramp makes callers stop talking almost together, which is close to a worst case.
- **Sizing the pool.** Threads needed is about finalizes per second × seconds each, plus room for bursts.
- **Known limit:** calls go straight into the pipeline, without sockets or phone audio conversion, so a real server will hold fewer. Simulated callers share its process. Real services also slow down and rate-limit, which fixed delays do not.

### Fallback when a speech service fails

`voice_agent_lab.fallback` takes providers in order of preference. `FallbackSTT` and `FallbackTTS` are providers themselves, so the pipeline is unchanged. Each `Backend` has a circuit breaker (`voice_agent_lab.breaker`): after 3 failures in a row the service is skipped for 30 s, then one trial request decides whether it is used again.

```python
from voice_agent_lab import Backend, FakeTTS, FallbackTTS, TTSError

class DownTTS:
    def synthesize(self, text, sample_rate):
        raise TTSError("service unavailable")
        yield

primary = Backend("primary", DownTTS())
tts = FallbackTTS([primary, Backend("spare", FakeTTS())])
for _ in range(4):
    list(tts.synthesize("Your order shipped.", 8_000))   # audio every time
print(primary.breaker.state)                             # open: not asked the 4th time
```

Speech-to-text is wrapped the same way, for example `FallbackSTT([Backend("primary", DeepgramSTT()), Backend("spare", other_stt)])`. Make the wrapper once and share it between calls, so that one call's failures spare the next.

- **Text-to-speech switches only before a sentence's first audio.** After that the caller has heard part of it, and the error is raised.
- **Speech-to-text keeps the current utterance's audio** (up to `max_replay_s`, default 30 s). When a stream fails, `finalize` connects the next provider and replays it. `send_audio` never connects, because it runs on the event loop.
- **Final words are not doubled.** The replacement's transcript withdraws the finals the failed provider had given (`Transcript.retract`), unless it returns fewer words, in which case the old ones stay.
- **Both breakers and wrappers are thread-safe to share.** A result reported after a breaker has since opened is ignored.
- **Known limit:** the replay is not paced. Deepgram [documents a maximum of 1.25 times real time](https://developers.deepgram.com/docs/recovering-from-connection-errors-and-timeouts-when-live-streaming-audio) for streamed audio, so replaying a long utterance to it may be refused or delayed. This has not been tried against the service.
- **Known limit:** only reported errors count. A provider that stays connected and returns nothing is not detected, and a hanging one costs its full timeout until its breaker opens.
- **Known limit:** when every provider fails the caller hears no apology: a speech-to-text failure ends the call, and a text-to-speech failure leaves the reply silent.
- **Known limit:** the model has no fallback, and the bundled service configures one provider of each kind.

### Run and deploy

`voice_agent_lab.service` runs the WebSocket server as a process, configured by environment variables, with no server package needed.

```bash
export VOICE_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker build --build-arg REVISION="$(git rev-parse --short HEAD)" -t voice-agent-lab .
docker run --rm -p 8080:8080 -e VOICE_AUTH_TOKEN -e VOICE_PROVIDERS=fake voice-agent-lab
# in another terminal, with the same VOICE_AUTH_TOKEN
PYTHONPATH=src python3 -m voice_agent_lab.smoke ws://127.0.0.1:8080/
```

Without Docker: `VOICE_PROVIDERS=fake PYTHONPATH=src python3 -m voice_agent_lab.service`.

| Variable | Default | Meaning |
|---|---|---|
| `VOICE_AUTH_TOKEN` | required | Callers send `Authorization: Bearer <token>`; 16 characters or more |
| `VOICE_PROVIDERS` | `live` | `live` needs the keys below and `--build-arg EXTRAS=deepgram`; `fake` needs neither |
| `DEEPGRAM_API_KEY`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL` | | Live providers; the server refuses to start if one is missing |
| `PORT` | `8080` | Port to listen on |
| `VOICE_MAX_CALLS` | `20` | Calls beyond this are refused |
| `VOICE_DRAIN_TIMEOUT_S` | `25` | How long shutdown waits for calls to finish |

`GET /healthz` reports that the process is alive and which revision is running. `GET /readyz` answers 503 while the server is full or shutting down.

What a container platform has to provide:

- **TLS in front**, with WebSocket upgrades passed through, so that callers use `wss://`.
- **Secrets as environment variables** from its secret store. They are never built into the image; `.dockerignore` sends only the source.
- **Health checks** on `/healthz` to restart, and `/readyz` to route traffic.
- **A stop grace period longer than the drain timeout**, for example `docker stop -t 30`. Docker's default is 10 s, which would cut calls before the drain ends.

Tag each image with its commit and keep the old tags. Rolling back is deploying the previous tag, then confirming it with the smoke test:

```bash
VOICE_AUTH_TOKEN=... python3 -m voice_agent_lab.smoke wss://<host>/ --no-audio --expect-revision <commit>
```

`--no-audio` opens and ends a call without speaking, so it costs nothing at the providers.

- **Known limit:** the built-in WebSocket layer is small and has had no hostile traffic. A service open to the public should run the app under an established server, with the same draining behaviour.
- **Known limit:** the service does not serve the Twilio webhook or media stream, and does not write the call log.
- **Known limit:** a new version replaces the old one; there is no gradual rollout or automatic rollback.

### Compliance: AI disclosure, recording consent and opt-out

`voice_agent_lab.compliance` provides the mechanism for three obligations that phone agents commonly face. The rules differ by country, state and kind of call, so the module encodes none of them: a `CompliancePolicy` records what a deployment has decided, and the deployment is responsible for checking that against the law that applies to it.

- `ComplianceGate` is one small state machine per call. `opening_lines()` gives what to say first (an AI disclosure, and a recording notice or a consent question). `hear(text)` screens each thing the caller says before the model sees it and returns a `Reply`: fixed text to speak, and whether to hang up.
- Recording has three modes. `off` records nothing. `notice` tells the caller and records until they say to stop. `explicit` asks first and records nothing until the answer is yes. An unclear answer is asked again, and after `max_consent_attempts` counts as no.
- A caller who asks whether they are talking to a machine always gets a truthful answer, even when the opening disclosure is switched off.
- A caller who asks not to be called again ends the call, stops recording and sets `gate.opted_out`, so the application can add the number to its do-not-call list.
- `ConsentGatedSink` wraps a call recorder and passes on finished turns only while `gate.may_record` is true.
- The gate's audit trail (`gate.events`) holds the kind and time of each decision and never the caller's words.
- `VoicePipeline(screen=...)` takes a function that sees the caller's words first. If it returns text, that text is spoken and the model is not asked.

```python
from voice_agent_lab import ComplianceGate, CompliancePolicy, ConsentGatedSink

gate = ComplianceGate(CompliancePolicy(agent_name="Asha", business_name="Acme", recording="explicit"))
for line in gate.opening_lines():
    ...                                   # speak each line
pipeline = VoicePipeline(
    stt, llm, tts, output,
    on_turn=ConsentGatedSink(gate, call_recorder).on_turn,
    screen=lambda text: gate.hear(text).say or None,
)
```

Phrase matching is simple on purpose: anything it cannot classify is "unclear", and unclear never counts as consent. It matches English only.

### Cost per minute

`voice_agent_lab.cost` counts what a call uses and prices it. Each paid stage is billed in a different unit, so the meter counts each one: seconds of caller audio (speech-to-text), tokens in and out (model), characters (text-to-speech) and seconds of call (telephony).

- `MeteredSTT`, `MeteredLLM`, `MeteredToolLLM` and `MeteredTTS` wrap any provider and feed a shared `UsageMeter`, so the pipeline is unchanged. The meter is thread-safe.
- The whole conversation history is counted as input on every model request, because that is what the model reads and what is billed. Input tokens therefore grow faster than the call is long.
- A sentence cut off by an interruption still counts as synthesised, because the request was made.
- There are no built-in prices. `Rates` has no defaults: prices differ by vendor and plan and change, so they are always passed in.
- Tokens are estimated at four characters each (English) unless real counts are recorded with `add_llm_usage`. Other scripts need more tokens per character.
- Call length defaults to the caller audio sent; record the real length with `add_call_seconds` if silence is not streamed.

```python
from voice_agent_lab import MeteredLLM, MeteredSTT, MeteredTTS, Rates, UsageMeter

meter = UsageMeter()
pipeline = VoicePipeline(
    MeteredSTT(stt, meter), MeteredLLM(llm, meter), MeteredTTS(tts, meter), output,
)
await pipeline.run(frames)

rates = Rates(                      # example numbers, not any vendor's prices
    stt_per_minute=0.01, llm_input_per_million_tokens=1.0,
    llm_output_per_million_tokens=4.0, tts_per_million_characters=20.0,
    telephony_per_minute=0.02,
)
print(meter.cost(rates).table("USD"))
```

Output for a simulated two-minute call with six turns (example rates above; token counts estimated):

```
stage               cost   share
stt               0.0200     23%
llm_input         0.0018      2%
llm_output        0.0012      1%
tts               0.0240     28%
telephony         0.0400     46%
total             0.0870
over 120.0 s of call: 0.0435 USD per minute
```

## Design notes

- **A plain ASGI app.** The protocol needs no routing or request models, so the package keeps zero runtime dependencies and the tests drive the app directly. FastAPI or Starlette can mount it.
- **Playback is confirmed by the client.** Sending audio says nothing about what was heard. Marks cost one message per chunk and a client that returns them honestly.
- **The lead is a trade.** More audio waiting at the client hides more network jitter. The pipeline also waits for each sentence to be heard before sending the next, so there is a pause of at least one network round trip between sentences.
- **The reader never waits for the pipeline.** Marks must keep arriving while it is busy, so caller audio goes into a bounded queue that drops the oldest frames, and counts them, if it overflows.
- **Known limit:** the message size limit is checked after the ASGI server has received the message; set the server's own limit too.
- **Known limit:** no cap on call length (the service caps concurrent calls with `CallGate`), and no jitter buffer, because a WebSocket delivers in order. An unreliable transport such as WebRTC or RTP needs one.
- **Known limit:** `require_token` reads a header that the browser WebSocket API cannot set; a browser client needs its own `authorize`.

- **Evaluate through the real pipeline.** The harness replaces only the caller and the providers, so a change to endpointing or barge-in settings shows up as a pass or a failure.
- **Task completion and word error rate stay separate.** One says whether the call did its job, the other where it may have gone wrong.
- **Phrase checks, not a model as judge.** They are deterministic and free, but match words rather than meaning.
- **Known limit:** the caller always waits for a reply to start before the next line, so pausing mid-sentence and carrying on is not simulated. The only noise is steady white noise (`Scenario.noise_db`); there is no echo, packet loss or non-steady noise such as a passing car.
- **Known limit:** each scenario runs once. A real model varies between runs, so one pass is weak evidence.

- **Marks inside the pipeline, not wrappers around providers.** A timestamp belongs to a turn, and only the pipeline knows which turn a piece of text or audio is for. A cancelled reply's thread can only write to its own turn's trace.
- **Known limit:** timing stops when audio is handed to the output. Phone network and playback delays are not included.
- **Known limit:** the endpoint stage assumes caller audio is processed as it arrives; a backlog of frames makes it read low.
- **Threads around the providers.** The provider interfaces stay plain iterators, so adapters stay simple and testable. The cost is a thread per reply, and a blocked read cannot be interrupted.
- **Playback paces generation.** A bounded queue stops the model and synthesiser running far ahead, which limits what is wasted when the caller interrupts.
- **History records what was heard.** A sentence counts once all its audio has played; one cut off part way is left out.
- **Known limit:** caller audio waits while speech-to-text finalises (up to 1 s with the Deepgram adapter).
- **Known limit:** a failed reply is reported as an event and the caller hears nothing.
- **Known limit:** whether audio was heard is whatever the output's `drain` reports. The WebSocket output relies on the client's marks.

- **Normalise in the pipeline, not in the provider.** The words are the same whichever synthesiser is used, and the rules can be tested. Some services normalise text themselves, which makes this a second pass over text that no longer needs it.
- **One request per sentence.** It matches what the chunker produces and makes interruption cheap, at the cost of a request per sentence and no intonation carried across sentences.
- **Short audio is an error.** A dropped connection, a half sample or an empty reply raises `TTSError` instead of playing as a clipped sentence.
- **Known limit:** the normaliser speaks English only, needs `+` to recognise a phone number, and reads a bare `2026` as a quantity.
- **Known limit:** synthesis is a blocking iterator, like the model stream: nothing can interrupt it while it waits for the next bytes.

- **Sentences, not tokens or whole replies.** Waiting for the full reply adds its whole generation time to the silence; sending single tokens to synthesis loses intonation.
- **A cut-off reply is an error.** A reply stopped by the token limit or a dropped stream raises, so a half sentence is not spoken as if it were complete. Sentences already yielded have been released, and the pipeline has to decide what to say next.
- **Known limit:** sentence splitting uses rules and a short English abbreviation list, so "approx. five" is split and a sentence ending "plan B." joins the next.
- **Known limit:** the model stream is a blocking iterator. It cannot be cancelled while waiting for the next delta, and `timeout_s` limits each wait, not the whole reply.

- **Push audio, poll results.** `send_audio` never waits for the network; only `finalize` and `close` block, each with a time limit. This keeps the interface synchronous and easy to test. The pipeline runs `finalize` in a thread.
- **Words outlive a cancelled response.** The buffer is cleared when a reply starts playing, not when it is requested, so a caller who pauses mid-sentence is answered once, for the whole sentence.
- **Short sounds are dropped by action, not by word list.** `discard_speech` works in any language and needs no transcript. A short "stop" is dropped along with "mm-hm", and a result that arrives after `finalize` has timed out can still slip into the next utterance.
- **Known limit:** `finalize` stops waiting on Deepgram's `from_finalize` marker, which is not guaranteed. Without it the call takes the full `finalize_timeout_s` (1 s).
- **Known limit:** word error rate treats "four" and "4" as different words and weighs every word equally.

- **Switch at a boundary the caller cannot hear.** Between sentences for speech output, and at the end of an utterance for speech input. The cost is that a failed utterance waits for a new connection and the replay, with no partial transcripts meanwhile.
- **Consecutive failures open a breaker, not a failure rate.** It needs no time window and is easy to reason about, but a service failing every other request never trips it.
- **Known limit:** if a transcript result trails the audio by more than `result_lag_s` (default 1 s) and the replay buffer overflows, words can be lost; within that bound, a word can instead be repeated.

- **Streaming state machine, not a batch function.** Real calls never hand you the whole recording. `detect_segments` is a thin wrapper over the streaming class, so both paths share one implementation and one set of tests.
- **Boundaries are back-dated, detection is not.** A `speech_start` is only confirmed after `min_speech_ms`, but its `time_ms` points at where the speech actually began. `detected_at_ms` records when the detector knew.
- **Interruption is judged on how long the sound lasted, not on elapsed time.** The VAD only confirms a sound has ended after `min_silence_ms`, so a wall-clock timer would count that wait and treat a 300 ms "mm-hm" as an interruption. `StreamingVAD.speech_ms` stops at the last voiced frame.
- **Known limit:** barge-in is decided by duration alone. A quick "stop" is ignored, and a speakerphone echo of the agent's voice would trigger it without echo cancellation upstream.
- **Pure standard library.** The codec and resampler favour clarity over speed (plain Python loops). They are fast enough for one call's real-time audio and are meant to be swapped for NumPy or a C resampler where throughput matters.
- **Known limit:** an energy threshold cannot tell speech from loud noise, music or breathing. It is the right baseline to measure against. A model-based detector is a planned drop-in behind the same event interface.
- **Tools behind the model interface.** `ToolUsingLLM` turns "text and tool calls" into plain text, so the pipeline, chunker and interruption rules are unchanged. The cost is that the pipeline cannot see tool activity: it appears in `ToolUsingLLM.results`, not in pipeline events.
- **A tool call waits for the whole reply.** Running a tool as soon as its arguments parse would save a little time, but a reply can still be cut off after that, and some tools change things.
- **Failures become results, not exceptions.** A failed tool is something the agent can say aloud ("I couldn't look that up"), so it goes back to the model. Raising would end the call.
- **Filler only after a delay, and only if the model was silent.** A fast tool needs none, and a second "one moment" after "let me check" sounds broken.
- **Known limit:** a tool that times out or is interrupted keeps running. Anything with side effects must be safe to repeat.
- **Known limit:** the filler is one fixed phrase per tool. Nothing varies it, translates it or checks it against the caller's language.
- **Known limit:** a model that keeps asking for tools is stopped after `max_rounds` rounds with an `LLMError`, and the caller hears nothing more.


## Decisions and alternatives

| Decision | Why | Alternative, and why not yet | Revisit when |
|---|---|---|---|
| Energy-based VAD first | No dependencies, every rule is inspectable, gives a baseline | A neural VAD handles noise better but adds a model and a runtime | There is an eval set of noisy calls to compare them on |
| Noise floor tracked per stream, threshold = floor + margin | One fixed level fails on a noisy line, and tracking needs no model or dependency | A neural VAD is more robust to non-stationary noise but adds a model and a runtime | The eval set shows the energy detector failing on noises it cannot track |
| Fixed silence window for end of turn | Predictable, and the delay is a number that can be logged | Judging from the words or a turn-detection model needs transcripts and labelled examples | Transcripts and evals are in place |
| Turn logic as a state machine without I/O | Every rule is a plain unit test | Callbacks or tasks inside the class would tie the rules to timing and a transport | Not planned; the async pipeline wraps it |
| Interruption judged by sound duration | Works before any transcript exists, in any language | Word-based rules can let "stop" through but depend on STT speed and a word list | The pipeline delivers partials during playback |
| Own mu-law codec | Short and testable; `audioop` was removed in Python 3.13 | A third-party package would be the first runtime dependency | A-law or higher throughput is needed |
| Own resampler | No dependencies, readable | SciPy or a C resampler is faster and filters better | Load tests show it matters |
| Synchronous push/poll STT interface | Deterministic tests, no event loop needed | An async interface fits a live server better but means rewriting the adapters | Latency traces show the wait on `finalize`, or load tests show the threads matter |
| Blocking provider iterators bridged to asyncio by a thread | One interface for every adapter, standard library only | Async clients can be cancelled mid-read, but need async libraries and a second interface | Blocked reads or thread count matter under load |
| Latency percentiles computed in process | A few lines, no dependency, testable with a hand-set clock | Metrics libraries and tracing backends (Prometheus, OpenTelemetry) add storage and dashboards | The server runs under real traffic |
| Plain ASGI WebSocket app | No framework dependency, and testable without a socket | FastAPI adds routing, validation and docs that this protocol does not use yet | HTTP endpoints are added, such as a telephony webhook |
| Own signature check for the webhook | About twenty lines, and every input to the signature is visible and tested | The vendor SDK validator tracks changes to the scheme, and the vendor recommends it | The scheme changes, or JSON webhooks are needed (they add a body hash) |
| Stream token in the TwiML instead of trusting the WebSocket URL | A stream URL cannot hold a secret, and the token ties a stream to one signed call within 60 s | Verifying a signature on the WebSocket handshake needs documentation I could not confirm | Twilio's handshake signature is confirmed and tested |
| Own small WebSocket layer for socket tests | Runs the real app over real TCP with no installable package, and the protocol is short | `websockets` or uvicorn's own handling is better tested and complete (compression, TLS, many edge cases) | The packages can be installed in CI and development; keep this only as a test aid |
| WebSocket for the audio transport | Simple, works through ordinary web infrastructure, what phone media streams commonly use | WebRTC handles loss and jitter better for browsers and mobile, but needs signalling and a media server or library | Callers connect from browsers over poor networks |
| `asyncio` queue and tasks written here | The cancellation rules are visible and tested | Frameworks such as Pipecat and LiveKit Agents provide this | Shipping a product rather than studying one |
| Deepgram over its WebSocket protocol | Small surface, connection can be faked, SDK not required | The vendor SDK tracks protocol changes for you | The protocol handling grows or breaks |
| Local VAD ends the turn, not the provider's `speech_final` | Same behaviour with any provider and with the fake | Provider endpointing saves a detector but differs between vendors | Evals show the provider's is better |
| Chat Completions protocol for the first model adapter | Accepted by hosted and local model servers, so the model can be swapped by configuration | Vendor-specific APIs and SDKs expose newer features; OpenAI recommends its Responses API for new projects | A needed feature is missing from the protocol |
| `urllib` for HTTP streaming | No dependencies, and tested against a real local server | `httpx` offers async and connection reuse, which cuts connection setup time on each turn | Latency traces call for it |
| Rule-based sentence chunker | Predictable, adds no model, testable character by character | An NLP sentence tokenizer handles more abbreviations but adds a dependency and still needs buffering for streams | Wrong splits are heard in evals |
| Rule-based text normalisation here | Same words for every provider, testable, no dependency | The provider's own normaliser needs no code but differs between vendors; a grammar-based normaliser covers more languages and cases but is a heavy dependency | Evals show mispronunciations the rules miss |
| Deepgram's HTTP API for synthesis | One request per sentence, works with the standard library | Its WebSocket API reuses one connection across sentences but needs a WebSocket client and flush handling | Latency traces show connection setup matters |
| TTS yields PCM samples | Same audio type as the rest of the code | Asking the provider for 8 kHz mu-law skips a conversion on phone calls | The telephony endpoint is built |
| Scripted caller with fixed lines | Repeatable, offline, and every failure can be traced to a turn | A model playing the caller finds paths nobody scripted, but costs money and differs on every run | The scripted set passes against live providers |
| Phrase checks for task completion | Deterministic and no dependency | A model as judge reads meaning but needs its own evaluation; checking the actions taken is stronger | Tool calling exists, so actions can be checked |
| Tools run in threads with a time limit | Plain functions stay easy to write and test, and a hung tool cannot hang the call | Async tools can be cancelled properly but force every tool to be async; a process pool can kill a stuck tool but costs start-up time | Tools with side effects need real cancellation |
| Filler spoken from the text stream | Reuses the sentence chunker, TTS and interruption handling unchanged | A pre-recorded audio clip starts faster and costs no synthesis, but needs a second playback path | Evals show the filler is late |
| A separate, sized thread pool for speech-to-text, passed in by the caller | A small change to the pipeline, and the owner of the server decides size and shutdown | Async speech-to-text adapters need no threads, but every adapter would be rewritten | Thread count or memory limits a server |
| Load test inside one process | Standard library only, repeatable, and it isolates the pipeline | Separate load generators over real sockets (`locust`, `k6`) measure the server as deployed, but need packages and a running deployment | The service is deployed |
| Deploy the standard-library server | No packages in the image, and health checks and draining are tested over real sockets | uvicorn is hardened, but closes WebSockets as it shuts down unless draining is added around it, and could not be installed where this was written | The service takes public traffic |
| Drain on SIGTERM, with a deadline | A deploy does not cut people off mid-sentence, and cannot hang forever | Stopping at once is simpler but drops every call on every release | Calls routinely outlast the deadline |
| Cap calls and refuse the rest | Calls already in progress keep their reply times | Queueing leaves a caller in silence; no cap slows everyone | Capacity is scaled automatically |
| Fallback wrapped around providers, with a breaker per service | The pipeline and adapters stay unchanged | A routing service or framework adds health probes and configuration, at the cost of another moving part | There are several vendors in production |
| Replay the utterance's audio to the backup | The caller does not have to repeat themselves | Running two transcribers at once switches instantly but pays for both on every call | Replay delay shows up in latency traces |
| Word error rate written here | Small, and the normalisation rules are explicit | A library such as `jiwer` offers more measures and transforms | More than WER is needed |
| Per-request cost counted from wrapped providers | Pipeline and providers stay unchanged, and each unit is counted where it is billed | Reading vendor invoices or usage endpoints is exact but arrives late and differs per vendor | A vendor's reported usage is available per call (`add_llm_usage` takes it) |

## Roadmap

- [x] Streaming VAD with endpointing
- [x] Adaptive noise-floor threshold for the VAD
- [x] Use the adaptive VAD in the pipeline configuration, with noisy simulated calls
- [x] Telephony audio: μ-law codec and 8 kHz ↔ 16 kHz resampling
- [x] Turn manager: listening / thinking / speaking states with barge-in
- [x] Provider-agnostic STT interface, fake provider, Deepgram adapter and word error rate
- [ ] Deepgram adapter verified against the live service
- [x] Streaming LLM interface, fake provider and Chat Completions adapter
- [x] Sentence chunker so speech starts before the LLM finishes
- [ ] Chat Completions adapter verified against a live model server
- [x] TTS interface with a fake for testing, and text normalisation
- [x] Deepgram text-to-speech adapter
- [ ] Deepgram text-to-speech adapter verified against the live service
- [x] Async pipeline with cancellation on interruption
- [x] Per-stage latency tracing (p50 / p95)
- [ ] Latency figures measured against live services
- [x] Simulated-caller eval harness (word error rate, task completion, regression check)
- [ ] Eval scenarios with real speech, noise and mid-sentence pauses
- [x] WebSocket audio server (ASGI) with client-acknowledged playback
- [x] Server verified over real localhost sockets (standard-library WebSocket layer)
- [ ] Server verified under uvicorn with a third-party WebSocket package
- [x] Telephony webhook with signature verification, and a media-stream bridge (tested with in-memory clients only)
- [ ] Webhook and media stream verified against Twilio with a real phone call
- [x] Tool calling with argument checks, time limits and filler phrases
- [x] Tool calls in the Chat Completions adapter (streamed arguments)
- [ ] Tool calling verified against a live model server
- [x] PostgreSQL call log: transcripts, stage timings, migrations
- [ ] Call log run against a managed database under real traffic
- [x] Load test with simulated concurrent calls (in process, fake services)
- [ ] Load test through the server over sockets, with phone audio
- [x] A cap on concurrent calls, so that a full server refuses instead of slowing everyone
- [x] Container image, health checks, graceful shutdown and a smoke test, built and exercised in CI
- [x] Deployed demo with a live URL (HTTP demo, fake providers; the WebSocket server is not deployed)
- [x] Fallback between speech providers with circuit breakers (tested with fakes)
- [ ] Failover verified between two live services
- [ ] A spoken apology when no provider is left
- [x] Compliance gate: AI disclosure, recording consent and opt-out handling (English phrases only)
- [ ] Opening lines spoken automatically at the start of a call, and a hang-up wired to the gate
- [ ] Consent and opt-out phrases for languages other than English
- [x] Cost per minute: metering of speech, model, synthesis and call time, with caller-supplied rates
- [ ] Cost reported per call in the call log, with vendor-reported token counts

## Development

```
pip install -e ".[dev]"
pytest
```
