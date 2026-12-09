---
name: voice-tutor-regression-testing
description: Add or run focused regression tests for the AI tutor after changes to WebSocket turns, provider adapters, TTS text processing, audio handling, VAD, cancellation, playback, or configuration. Use for test design and critical-path verification.
---

# Voice Tutor Regression Testing

## Test Layers

1. Unit-test pure prompt, history, audio, and TTS text logic.
2. Contract-test each port adapter against a deterministic fake or mock transport.
3. Integration-test `/ws/turn` with fake STT, LLM, TTS, and audio providers.
4. Browser-test VAD/WAV/playback/cancellation behavior with synthetic frames.
5. Run real OpenVINO and Piper smoke tests only on the target Ubuntu ARM64
   hardware.

## Critical Cases

- Empty audio and empty transcript return `empty_transcript`.
- Transcript precedes streamed assistant text.
- Text deltas preserve order and form the final reply.
- TTS starts per sentence, emits the real sample rate, and sends valid PCM16.
- WebSocket disconnect, stop-audio, and barge-in stop upstream and downstream work.
- A 16 kHz mono PCM16 WAV bypasses decode/resample processing.
- History is bounded and rejects invalid roles or non-message payloads.
- Provider failures produce protocol errors without hanging queues.
- Chromium kiosk audio unlock and existing-context reuse remain covered by browser tests.

## Rules

- Keep tests independent of downloaded models and external Ollama availability.
- Use fixed audio fixtures or generated samples with known properties.
- Assert protocol behavior rather than internal task scheduling where possible.
- Measure critical latency before and after performance-sensitive changes.
- Run the narrowest affected test file first, then the relevant contract suite.
