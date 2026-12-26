# DORA Companion Design System

Status: implemented, 2026-12-08

## Design Direction

**Name:** DORA Living Constitution

**DFII:** 13/15 — strong contextual fit, high visual distinction, low
implementation risk in plain HTML, CSS and OpenCV drawing.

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

The robot's screen holds only DORA: the face in the upper part, then one or two
subtitle lines and the voice bars. The pairing code replaces the face while it shows.
Everything to press or read at length is on the phone (`mobile/`), a single column of
numbered sections usable at 390 px.

## Face

- `robot/body/face/drawing.py` draws; `director.py` decides what to show; `screen.py`
  places the words, bars and signs. `robot/assets/expressions.json` is the only list
  of expressions.
- The face uses `--navy`, `--paper`, and `--magenta`; the bars below it use
  `--blue`, or `--amber` and `--red` when noise makes it hard to hear.
- Signs on the face (microphone open, connection lost, hard to hear) carry text and
  never change the expression.
- The bars follow the microphone only and rest while DORA speaks.
- DORA is never shown sad, angry, or pleading.

## Differentiation Anchor

The interface is recognizable without its product name because every screen
sits inside a constitutional page frame and uses numbered system layers,
technical codes, magenta decrees, blue links, and red/amber boundary notes.

## Interaction Rules

- Primary actions use cobalt fill; destructive or privacy actions use red text.
- Whether the microphone is open is always visible, on the robot and on the phone.
- Deleting takes two taps; there are no browser dialogs, which a WebView may not show.
- Conversation messages read as document entries with blue/magenta side rules.
- System status uses mono-spaced metadata, not decorative pills.
- Motion is limited to the face, state pulses, hover shifts, and the recorder
  signal.
- Panels preserve the same document hierarchy when expanded.

## Accessibility

- Maintain WCAG-readable dark text on white/soft wash backgrounds.
- Preserve keyboard focus outlines on all controls.
- Keep large touch targets for voice actions.
- Respect `prefers-reduced-motion`.
- Do not encode mode only by color; text labels remain explicit.

## Differentiation Callout

This avoids generic UI by turning every operational area into a numbered layer
of a living DORA constitution, instead of presenting voice, memory, and
chat as unrelated rounded cards.
