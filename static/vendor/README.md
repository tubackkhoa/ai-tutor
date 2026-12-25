# Third-party files served by the app

| Folder | What | Version | License | Source |
|--------|------|---------|---------|--------|
| `onnxruntime/` | ONNX Runtime Web, WebAssembly build | 1.31.1 | MIT | npm `onnxruntime-web` |
| `silero/` | Silero VAD model | 6.2 | MIT | `snakers4/silero-vad`, sha256 `1a153a22f450…` |

Loaded only while the microphone session is open, by `static/js/audio/speech_worker.js`.
