---
name: multimodal-memory-companion
description: Implement, review, or debug camera consent, Camera Ready and Live Vision modes, visual-intent routing, multimodal model requests, visual context reuse, persistent companion memory, retrieval, deduplication, and memory privacy controls. Do not use for small changes unrelated to vision or memory behavior.
---

# Multimodal Memory Companion

## Non-Negotiable Privacy

- Request camera permission only after an explicit user action.
- Keep Camera Ready local and idle until a turn needs an image.
- Analyze frames only for an active visual turn or explicitly enabled Live Vision.
- Show camera/microphone state and provide immediate off controls.
- Never persist camera images by default.
- Do not store credentials, contact details, identifiers, or other sensitive data in long-term memory.

## Turn Flow

1. Obtain text directly or transcribe audio.
2. Classify visual intent using text plus conversation context.
3. Reuse a fresh relevant image when possible.
4. Otherwise emit `vision_request`, let the browser select or capture a frame, and send `vision_response`.
5. Validate the image response before calling the multimodal model.
6. If no image is available, return an explicit error. Never invent visual facts.
7. Stream the response through the existing text/TTS/WebSocket pipeline.

## Memory Flow

- Keep short-term messages separate from long-term semantic memories.
- Retrieve only relevant active memories and include them as bounded context.
- Deduplicate normalized/similar memories and update instead of multiplying rows.
- Respect expiry and importance; expose list/edit/delete/clear controls.
- Use provider interfaces so SQLite and hashing embeddings can be replaced.

## Verification

- Test ordinary text with no vision request.
- Test current-scene, object, read-text, follow-up reuse, and compare intents.
- Test camera off, permission denied, upload fallback, and image expiry.
- Test live-frame throttling and immediate Live Vision stop.
- Test memory deduplication, expiry, sensitivity rejection, retrieval, and CRUD.
- Confirm no camera frame appears in SQLite or text logs.
