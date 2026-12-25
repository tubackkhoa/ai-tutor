---
name: voice-tutor-architecture
description: Plan, review, or implement module-boundary and refactoring changes for the local AI English tutor. Use for FastAPI architecture, provider interfaces, dependency direction, shared contracts, or incremental modernization; do not use for narrow style-only edits.
---

# Voice Tutor Architecture

## Workflow

1. Read `AGENTS.md`, `docs/architecture.md`, and the relevant roadmap step.
2. Map changed behavior to API, application, ports, adapters, contracts, runtime, and browser modules.
3. Identify the smallest behavior-preserving slice.
4. State the compatibility checks before editing.
5. Implement only the approved slice and update the architecture record when a boundary changes.

## Dependency Direction

- `api` may depend on `application` and `contracts`.
- `application` may depend on `ports`, `domain`, and `contracts`.
- `adapters` implement `ports`; they must not import API or browser code.
- `runtime` composes concrete adapters and lifecycle resources.
- Static browser modules exchange only the documented WebSocket contract.

## Required Review Questions

- Does this remove a real coupling or only move code?
- Can the component be tested without loading OpenVINO or Piper models?
- Does the change preserve `/ws/turn` event order and binary PCM framing?
- Are cancellation, queue shutdown, and model locks still deterministic?
- Does first text or audio latency regress?
- Is a compatibility import or entrypoint needed for one migration step?

## Guardrails

- Prefer a modular monolith and explicit constructor wiring.
- Avoid global provider singletons outside the composition root or model cache.
- Select Ollama or OpenAI-compatible text/vision providers only through runtime settings.
- Keep Chat Completions SSE parsing inside adapters and ignore provider reasoning fields.
- Avoid abstractions with one hypothetical implementation unless it protects a real boundary.
- Do not combine route moves, protocol changes, and frontend restructuring.
- Update `docs/architecture.md` and the roadmap when a decision becomes accepted.
