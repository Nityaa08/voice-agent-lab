# voice-agent-lab

Building blocks for a real-time voice agent in Python, built in the open and kept dependency-free where it can be.

A voice agent is a pipeline: caller audio → voice activity detection → speech-to-text → LLM → text-to-speech → audio back. Every stage adds latency, and the caller is waiting in silence the whole time. This repo builds that pipeline one tested piece at a time, with latency measured per stage.

**Status: early.** Voice activity detection and endpointing are done. The rest is on the roadmap below.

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

## Design notes

- **Streaming state machine, not a batch function.** Real calls never hand you the whole recording. `detect_segments` is a thin wrapper over the streaming class, so both paths share one implementation and one set of tests.
- **Boundaries are back-dated, detection is not.** A `speech_start` is only confirmed after `min_speech_ms`, but its `time_ms` points at where the speech actually began. `detected_at_ms` records when the detector knew.
- **Known limit:** an energy threshold cannot tell speech from loud noise, music or breathing. It is the right baseline to measure against. A model-based detector is a planned drop-in behind the same event interface.

## Roadmap

- [x] Streaming VAD with endpointing
- [ ] Telephony audio: μ-law codec and 8 kHz ↔ 16 kHz resampling
- [ ] Turn manager: listening / thinking / speaking states with barge-in
- [ ] Provider-agnostic STT, LLM and TTS interfaces with fakes for testing
- [ ] Sentence chunker so speech starts before the LLM finishes
- [ ] Async pipeline with cancellation on interruption
- [ ] Per-stage latency tracing (p50 / p95)
- [ ] Simulated-caller eval harness (word error rate, task completion)
- [ ] FastAPI WebSocket server and telephony webhook
- [ ] Docker, CI and a deployed demo

## Development

```
pip install -e ".[dev]"
pytest
```
