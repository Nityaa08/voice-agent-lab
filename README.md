# voice-agent-lab

Building blocks for a real-time voice agent in Python, built in the open and kept dependency-free where it can be.

A voice agent is a pipeline: caller audio → voice activity detection → speech-to-text → LLM → text-to-speech → audio back. Every stage adds latency, and the caller is waiting in silence the whole time. This repo builds that pipeline one tested piece at a time, with latency measured per stage.

**Status: early.** Voice activity detection, endpointing and telephony audio conversion are done. The rest is on the roadmap below.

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

`voice_agent_lab.telephony` converts between phone-network audio and what speech models expect.

- G.711 μ-law encoder and decoder (8-bit companded ↔ 16-bit PCM), checked against reference byte values and a round-trip error bound.
- `resample` converts between sample rates. Downsampling applies a windowed-sinc low-pass filter first, so content above the new Nyquist frequency is removed instead of aliasing into the speech band; upsampling interpolates linearly.
- `FrameChunker` re-slices packets of arbitrary size into fixed frames (for example 160 bytes = 20 ms of 8 kHz μ-law), keeping the remainder between pushes.
- `phone_to_pcm16k` / `pcm16k_to_phone` compose these for the two directions of a call.

```python
from voice_agent_lab import FrameChunker, StreamingVAD, phone_to_pcm16k

chunker, vad = FrameChunker(160), StreamingVAD()
for packet in packets_from_the_network():      # any size
    for frame in chunker.push(packet):         # 20 ms of 8 kHz mu-law
        event = vad.process(phone_to_pcm16k(frame))
```

## Design notes

- **Streaming state machine, not a batch function.** Real calls never hand you the whole recording. `detect_segments` is a thin wrapper over the streaming class, so both paths share one implementation and one set of tests.
- **Boundaries are back-dated, detection is not.** A `speech_start` is only confirmed after `min_speech_ms`, but its `time_ms` points at where the speech actually began. `detected_at_ms` records when the detector knew.
- **Pure standard library.** The codec and resampler favour clarity over speed (plain Python loops). They are fast enough for one call's real-time audio and are meant to be swapped for NumPy or a C resampler where throughput matters.
- **Known limit:** an energy threshold cannot tell speech from loud noise, music or breathing. It is the right baseline to measure against. A model-based detector is a planned drop-in behind the same event interface.

## Roadmap

- [x] Streaming VAD with endpointing
- [x] Telephony audio: μ-law codec and 8 kHz ↔ 16 kHz resampling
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
