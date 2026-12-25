# DORA Companion Design System

Status: implemented, 2026-12-08

## Design Direction

**Name:** DORA Living Constitution

**DFII:** 13/15 — strong contextual fit, high visual distinction, low
implementation risk in the existing vanilla HTML/CSS/JS frontend.

The interface borrows the organizational logic of the supplied DORA Product
Genesis document rather than copying its pages:

- numbered layers and articles;
- a thin navy document frame;
- oversized condensed black display typography;
- magenta section headings;
- cobalt-blue interactive language;
- red safety and privacy annotations;
- amber dashed boundaries for perception systems;
- technical codes, rules, metadata, and document-style footers.

The product experience should feel like operating a living product constitution
and companion system, not like opening a generic AI chat dashboard.

## Design Tokens

| Token | Value | Role |
|-------|-------|------|
| `--font-display` | DIN Condensed / Avenir Next Condensed | Masthead and section hierarchy |
| `--font-body` | Avenir Next / Helvetica Neue | Dense editorial copy |
| `--font-mono` | SF Mono / Andale Mono | System labels, codes, status |
| `--paper` | `#ffffff` | Primary page surface |
| `--canvas` | `#eeece6` | Workspace behind the document |
| `--ink` | `#080808` | Display and body text |
| `--navy` | `#071632` | Frame, borders, structure |
| `--blue` | `#1767c5` | Interaction and links |
| `--magenta` | `#ae0092` | Layer and section headings |
| `--red` | `#ed283e` | Safety, privacy, stop actions |
| `--amber` | `#dd9200` | Camera/perception boundary |

## Layout

Desktop pairs the face (1.6) with the conversation (1); the control panels sit
in a row below:

1. **Face panel** — DORA's face, the largest surface of the page, with the
   status line, microphone, pause, and stop controls under it.
2. **Conversation panel** — reading and writing, beside the face.
3. **Perception panel** — explicit Camera Ready, Live Vision, and Off states.
4. **Voice presence panel** — input signal and voice settings.
5. **Memory panel** — collapsible long-term memory management.

Mobile collapses to a single document column, face first, while retaining the
numbering and technical hierarchy.

## Face

- `static/js/ui/dora_face.js` draws; `face_director.js` decides what to show;
  `face_frame.js` owns the DOM around it. `static/data/expressions.json` is the
  only list of expressions, for the browser and the server.
- The face reads `--navy`, `--paper`, and `--magenta`; the bars below it use
  `--blue`, or `--amber` and `--red` when noise makes it hard to hear.
- Signs on the face (camera open, connection lost, hard to hear) carry text and
  never change the expression. The camera sign has no off switch.
- The bars follow the microphone only and rest while DORA speaks.
- DORA is never shown sad, angry, or pleading.
- Presentation mode fills the screen with the face, one subtitle line, and the
  signs.

## Test Page

- `/admin` (`static/admin.html`, `static/js/admin/`, `static/css/admin.css`)
  exists only with `TEST_CONTROLS=true`. It opens in its own window beside the
  conversation, one narrow column of folding clusters, usable at 480 px.
- The two windows talk over a `BroadcastChannel` (`static/js/state/`
  `test_protocol.js`). Sound and microphone stay in the conversation page; the
  test page only sends orders and never opens a microphone or a camera.
- Simulated sound (`static/js/audio/sim_mixer.js`) enters the microphone's input
  bus, not the speakers. While it is on, the face shows a small "giả lập" sign.
- `scripts/make_sim_sounds.py` makes the placeholder sounds.

## Differentiation Anchor

The interface is recognizable without its product name because every screen
sits inside a constitutional page frame and uses numbered system layers,
technical codes, magenta decrees, blue links, and red/amber boundary notes.

## UX Mapping

| Product concept | Interface expression |
|-----------------|----------------------|
| Companion identity | DORA masthead and Personality Layer |
| Embodiment | `00 / DORA`, the living face |
| Conversation | `01 / Hội thoại sống` |
| Vision and environment | `02 / Perception` with consent states |
| Voice presence | `03 / Voice presence` and live input signal |
| Memory and continuity | `04 / Long-term memory` |
| Privacy rules | Red constitutional annotation |
| Camera transmission boundary | Amber dashed perception panel |

## Interaction Rules

- Primary actions use cobalt fill; destructive or privacy actions use red text.
- Camera Ready and Live Vision are selectable mode cards, not generic toggles.
- Camera Off remains visually available at all times.
- Conversation messages read as document entries with blue/magenta side rules.
- System status uses mono-spaced metadata, not decorative pills.
- Motion is limited to the face, state pulses, hover shifts, and the recorder
  signal.
- Prompt and memory panels preserve the same document hierarchy when expanded.

## Accessibility

- Maintain WCAG-readable dark text on white/soft wash backgrounds.
- Preserve keyboard focus outlines on all controls.
- Keep large touch targets for mobile camera and voice actions.
- Respect `prefers-reduced-motion`.
- Do not encode mode only by color; text labels remain explicit.

## Differentiation Callout

This avoids generic UI by turning every operational area into a numbered layer
of a living DORA constitution, instead of presenting camera, voice, memory, and
chat as unrelated rounded cards.
