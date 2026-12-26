# Agent Instructions

## Read First

- Read `docs/architecture.md` before changing module boundaries or provider interfaces.
- Read `docs/ubuntu-cortex-a53-edge.md` before changing STT, TTS, deployment, or resource assumptions.
- Read `docs/dora-general-behavior-orchestration.md` before changing behavior priority, safety arbitration, memory gating, or capability composition.
- Read `docs/refactoring-roadmap.md` before implementing a refactor.
- Read `docs/testing-strategy.md` before adding or changing critical-path tests.

## Architecture Boundaries

- `robot/` is the robot, `mobile/` the phone page. They share only HTTP and WebSocket messages, never code.
- `robot/body/` (face, sound, paired phones) may import `robot/tutor/` (the mind); never the other way round.
- Only the main thread touches the window and the face; use `Robot.call()` and the face orders to cross threads.
- Import pygame only in `body/face/`, and sounddevice only inside the `body/audio/` devices.
- Keep routes and WebSocket framing in `robot/tutor/api/` and `robot/body/api.py`; keep turn orchestration in `robot/tutor/application/`.
- Keep voice-agent workflows and the tool loop in `robot/tutor/orchestration/`; MCP SDK code stays in `robot/tutor/adapters/mcp/`.
- Keep audio conversion, STT, LLM, vision, TTS, and memory storage details in `robot/tutor/adapters/`.
- Define provider-neutral interfaces in `robot/tutor/ports/` and wire implementations in one composition root.
- Put shared environment settings in `robot/tutor/config.py`; put WebSocket and HTTP schemas in `robot/tutor/contracts/`.
- Keep prompt policy and TTS text normalization independent of provider SDKs.
- Keep General Behavior Orchestration in `application/behavior_orchestrator.py`; it may compose domain plans but must not call provider SDKs or devices.
- Import Pipecat, Faster Whisper, Piper, and other heavy runtime dependencies only inside adapters or model factories.
- Preserve the DORA Living Constitution visual system in `docs/dora-design-system.md` when changing UI.
- `mobile/` is plain HTML, CSS and JavaScript without a build step or browser dialogs, so any WebView can show it.
- Keep memory extraction/retrieval in application code; persistence belongs behind memory ports.
- Treat memory `name` as an optional user-controlled group label; never derive it from hidden personal data automatically.
- Do not pass provider SDK objects or provider-specific exceptions across module boundaries.
- Select text/vision providers only in runtime composition; never hardcode DeepSeek or another remote provider in application, body, or phone code.
- OpenAI-compatible adapters use Chat Completions SSE and must not expose reasoning-only fields to users or TTS.

## Compatibility Contract

- Preserve `python robot/app.py`, `/`, `/api/health`, `/ws/turn`, and `/ws/control` unless a versioned API migration is explicitly approved.
- Everything but `/`, `/mobile/*`, and `POST /api/pair` needs a paired phone (`PhoneGate`). Never widen that list for convenience.
- Preserve streamed JSON event names and ordering: `transcript`, `text_delta`, `tts_start`, `text_done`, `tts_done`.
- Preserve binary little-endian PCM16 audio and the `sample_rate` supplied by `tts_start`.
- Preserve 16 kHz mono PCM16 WAV handling, continuous VAD, sentence-level TTS startup, and cancellation.
- Runs on a Mac today; keep it able to run on Ubuntu ARM64 without a desktop or a browser.
- Validate payloads at boundaries, enforce history limits, and propagate cancellation through queued work.
- Preserve `vision_request` / `vision_response` frame resolution within `/ws/turn`.
- Never open camera or microphone without an explicit user action; show active indicators and immediate off controls.
- Do not upload, analyze, or persist camera frames unless required by a turn or Live Vision.
- Do not persist images in memory storage. Default image retention is session-only and expires.
- Reject sensitive data from long-term memory and expose inspect/edit/delete controls.
- Never log or return provider API keys.

## Change Rules

- Refactor in small behavior-preserving slices; do not combine a move, behavior change, and UI redesign.
- Add or update tests before moving critical logic.
- Test text-only, audio, image, visual-intent, permission-denied, memory-deduplication, and memory-CRUD paths.
- Capture a latency or behavior baseline before changing streaming, VAD, cancellation, or playback paths.
- Prefer standard-library and existing dependencies over new frameworks or infrastructure.
- Use explicit public type hints and small interfaces; avoid `Any` except at validated external boundaries.

## Package Manager

Use Python 3.10-3.12 with `venv` and pip:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r robot/requirements-dev.txt
```

## File-Scoped Commands

Python tools run from `robot/`, where `pyproject.toml` is.

| Task | Command |
|------|---------|
| Python syntax | `python3 -m py_compile path/to/file.py` |
| Full Python suite | `python -m pytest -q` |
| Python unit test | `python -m pytest tests/unit/test_file.py` |
| WebSocket contract test | `python -m pytest tests/integration/test_ws_turn.py` |
| Lint | `ruff check path/to/file.py` |
| Format | `black path/to/file.py` |
| Body tests | `python -m pytest tests/body` |
| Phone page syntax | `node --check mobile/app.js` (from the root) |
| Run the robot | `python robot/app.py` (from the root) |

## Commit Attribution

AI commits MUST include:

```text
Co-Authored-By: Codex <noreply@openai.com>
```
