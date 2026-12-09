# Sherpa-ONNX STT Evaluation

Status: accepted for the default English edge profile, 2026-12-09

## Decision

Use Sherpa-ONNX with Moonshine Tiny INT8 as the default English `SpeechToText`
adapter. Keep faster-whisper and OpenVINO Whisper selectable behind the same
port.

This is an adapter-level change. The browser VAD, 16 kHz WAV contract,
`/ws/turn` events, barge-in, turn orchestration, memory, vision, and Piper
streaming are unchanged.

## Sources

- [Sherpa-ONNX repository](https://github.com/k2-fsa/sherpa-onnx)
- [Moonshine model documentation](https://k2-fsa.github.io/sherpa/onnx/moonshine/models.html)
- [Sherpa-ONNX pre-trained models](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html)

Sherpa-ONNX documents Python and local CPU support for Linux `arm64`, which
matches the Ubuntu ARM64 target. Moonshine Tiny is an English-only INT8
offline recognizer. The model package used here is licensed MIT.

## Benchmark Method

Each engine ran in a fresh Python process with three CPU threads. Peak RSS came
from the process high-water mark, so it includes Python, NumPy, the runtime,
and the model. Decode time excludes model load and warmup.

Fixtures:

- the same 1.19-second `Hi, how are you?` WAV used for the prior STT regression;
- 20, 10, and 5 dB SNR versions of that WAV;
- the official 6.625-second Moonshine sample;
- the official 16.715-second Moonshine sample.

Development host: macOS ARM64. These numbers establish direction, not final
Cortex-A53 performance.

## Results

| Engine/model | Short phrase | Peak RSS | Short decode | 16.7 s decode |
|---|---:|---:|---:|---:|
| faster-whisper Base INT8 | exact | 450-468 MB | 0.28-0.32 s | 0.60 s, truncated |
| Sherpa Zipformer EN 20M INT8 | dropped “Hi” | 165 MB | 0.03 s | not selected |
| Sherpa Zipformer EN 2023-06 INT8 | inserted “Why” | 307 MB | 0.07 s | not selected |
| Sherpa Moonshine Tiny INT8 | exact | 245-291 MB | 0.02-0.03 s | 0.28 s, complete |

Moonshine remained exact at 20, 10, and 5 dB SNR. On the 16.7-second fixture
it produced the complete sentence, while the tested faster-whisper path
stopped before the final clause.

The smallest streaming Zipformer saved more RAM but failed the short-phrase
regression. The larger streaming Zipformer inserted a word and consumed about
the same memory as faster-whisper, so neither is suitable as the default.

## Why This Fits The Architecture

`SherpaOnnxMoonshineSTT` implements the existing `SpeechToText` protocol:

- model loading is lazy and isolated inside the adapter;
- one lock serializes shared recognizer inference;
- the shared WAV helper validates 16 kHz mono PCM16;
- no provider object or exception crosses the port;
- the runtime composition root alone selects the concrete engine.

This is a focused replacement, not a new framework or service boundary.

## Remaining Gate

Run `scripts/check_stt.py` on the actual Cortex-A53 with the same regression
phrase and a longer utterance. Record load time, decode time, peak RSS, and
transcript. If ARM64 results regress, set:

```dotenv
STT_ENGINE=faster_whisper
STT_MODEL=models/faster-whisper/base
```

No application, API, browser, or test changes are required for that rollback.
