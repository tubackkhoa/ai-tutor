# Agent Instructions

## Read First

- Read `docs/architecture.md` before changing module boundaries or provider interfaces.
- Read `docs/refactoring-roadmap.md` before implementing a refactor.
- Read `docs/testing-strategy.md` before adding or changing critical-path tests.

## Architecture Boundaries

- Keep routes and WebSocket framing in `tutor/api/`; keep turn orchestration in `tutor/application/`.
- Keep audio conversion, STT, LLM, and TTS provider details in `tutor/adapters/`.
- Define provider-neutral interfaces in `tutor/ports/` and wire implementations in one composition root.
- Put shared environment settings in `tutor/config.py`; put WebSocket and HTTP schemas in `tutor/contracts/`.
- Keep prompt policy and TTS text normalization independent of provider SDKs.
- Import MLX, Chatterbox, and other heavy runtime dependencies only inside adapters or model factories.
- Keep browser transport, VAD/capture, TTS playback, and DOM rendering in separate ES modules.
- Do not pass provider SDK objects or provider-specific exceptions across module boundaries.

## Compatibility Contract

- Preserve `app:app`, `/`, `/api/health`, and `/ws/turn` unless a versioned API migration is explicitly approved.
- Preserve streamed JSON event names and ordering: `transcript`, `text_delta`, `tts_start`, `text_done`, `tts_done`.
- Preserve binary little-endian PCM16 audio and the `sample_rate` supplied by `tts_start`.
- Preserve 16 kHz mono PCM16 WAV handling, continuous VAD, sentence-level TTS startup, cancellation, and barge-in.
- Preserve Apple Silicon/MLX behavior, model caching, serialized TTS access, and iOS Safari audio-unlock behavior.
- Validate payloads at boundaries, enforce history limits, and propagate cancellation through queued work.

## Change Rules

- Refactor in small behavior-preserving slices; do not combine a move, behavior change, and UI redesign.
- Add or update tests before moving critical logic.
- Capture a latency or behavior baseline before changing streaming, VAD, cancellation, or playback paths.
- Prefer standard-library and existing dependencies over new frameworks or infrastructure.
- Use explicit public type hints and small interfaces; avoid `Any` except at validated external boundaries.

## Package Manager

Use Python 3.11 or 3.12 with `venv` and pip:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## File-Scoped Commands

| Task | Command |
|------|---------|
| Python syntax | `python3 -m py_compile path/to/file.py` |
| Full Python suite | `python -m pytest -q` |
| Python unit test | `python -m pytest tests/unit/test_file.py` |
| WebSocket contract test | `python -m pytest tests/contract/test_ws_turn.py` |
| Lint | `ruff check path/to/file.py` |
| Format | `black path/to/file.py` |
| Browser module syntax | `node --check static/js/path/to/file.js` |
| Browser module test | `node --test tests/browser/*.test.js` |
| Run app | `uvicorn app:app --host 127.0.0.1 --port 8000 --reload` |

## Commit Attribution

AI commits MUST include:

```text
Co-Authored-By: Codex <noreply@openai.com>
```
