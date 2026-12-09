---
name: realtime-voice-ai-pipeline
description: Change or debug browser audio capture, VAD, WAV conversion, OpenVINO Whisper STT, Ollama/OpenAI-compatible streaming, Piper TTS, sentence chunking, browser playback, cancellation, or barge-in in the AI tutor. Use for real-time voice pipeline and provider integration work.
---

# Real-Time Voice AI Pipeline

## Preserve The Pipeline

Browser microphone -> continuous VAD -> 16 kHz mono PCM16 WAV -> `/ws/turn`
-> optional PyAV/libav preprocessing -> faster-whisper/OpenVINO STT -> streamed LLM deltas ->
sentence splitter -> serialized Piper TTS -> PCM16 chunks -> scheduled
browser playback.

## Contract

- Send one JSON config frame, then one binary audio frame.
- Emit transcript before LLM work when STT succeeds.
- Send `text_delta` immediately as tokens arrive.
- Start TTS on the first complete speakable sentence.
- Send `tts_start` with the actual sample rate before the first binary chunk.
- Send little-endian PCM16 without a WAV header after `tts_start`.
- Finish with `text_done` and `tts_done`; return an explicit error event on failure.

## Provider Rules

- Keep OpenVINO Whisper, Piper, Ollama/OpenAI-compatible, and PyAV/FFmpeg specifics
  in adapters.
- Lazy-load expensive models and cache them at runtime scope.
- Serialize one-shot Piper synthesis and release queues on cancellation.
- Never load real models in unit tests; use ports with deterministic fakes.
- Keep browser VAD and playback provider-agnostic.

## Verification

- Check the 16 kHz WAV fast path and in-process PyAV fallback.
- Check sentence splitting, TTS text filtering, and sample-rate propagation.
- Check disconnect, stop-audio, and barge-in cancellation paths.
- Run a short Ubuntu ARM64/Cortex-A53 smoke test after adapter or threading
  changes.
- Report first-token and first-audio latency observations when available.
