// Turns what happens in a conversation into what the face shows: the phase,
// short expressions in time with the voice, the mouth, and lasting signs.
// No DOM and no network: clocks, playback and camera are injected.

export const FACE_TIMING = Object.freeze({
  // The picture should arrive a little before the sound.
  cueLeadS: 0.04,
  // A cue this late (hidden page) is dropped: no late reactions.
  cueTooLateS: 1,
  thinkingClearerMs: 1000,
  thinkingLongMs: 10000,
  engrossedAfterMs: 4000,
  sleepAfterMs: 5 * 60 * 1000,
  glanceMs: 4000,
  unsureMs: 2000,
  cameraSignMinMs: 1000,
  offlineSignMinMs: 1000,
  noiseHoldMs: 2000,
  // Without a new microphone frame for this long nobody is being heard.
  micStaleMs: 300,
  // No frames for this long: the microphone is off, and so is its display.
  micOffMs: 1000,
  // The room still carries DORA's own voice for a moment.
  echoTailMs: 250,
  subtitleLingerMs: 2500
});

const REFLEXES = new Set(['attentive', 'obedient']);
// Someone may be hurt or in danger: never covered by a cheerful reflex.
const CARE = new Set(['concerned', 'serious', 'empathetic', 'comforting', 'sorry']);
const NOISY = 5;
const TOO_NOISY = 7.5;
// RMS of an ordinary voice at the microphone, to relate the noise floor to.
const VOICE_RMS = 0.06;
const BAR_COUNT = 32;
const BAR_STEP_MS = 40;
// Reading pace until the whole reply has been synthesized.
const CHARS_PER_SECOND = 14;

export const STATE_LABELS = Object.freeze({
  idle: 'DORA đang chờ bạn',
  listening: 'DORA đang nghe',
  thinking: 'DORA đang suy nghĩ',
  speaking: 'DORA đang nói',
  unsure: 'DORA chưa rõ',
  sleeping: 'DORA đang ngủ'
});

export class FaceDirector {
  constructor({
    playback = {},
    cameraIsLive = () => false,
    checkConnection = () => {},
    now = () => performance.now(),
    random = Math.random,
    onState = () => {},
    onSigns = () => {}
  } = {}) {
    Object.assign(this, {
      playback, cameraIsLive, checkConnection, now, random, onState, onSigns
    });
    this.face = null;
    this.state = 'sleeping';
    this.awake = false;
    this.hearing = false;
    this.hearingSince = 0;
    this.waiting = false;
    this.waitingSince = 0;
    this.speaking = false;
    this.quietAt = -Infinity;
    this.lastActivity = now();
    this.calledUntil = -Infinity;
    this.reflexUntil = -Infinity;
    this.unsureUntil = -Infinity;
    this.farewellUntil = -Infinity;
    this.glanceSince = null;
    this.obedientDue = false;
    this.nextEngrossed = 0;
    this.cues = [];
    this.lastCue = null;
    this.firstCueClock = null;
    this.sync = [];

    this.mouth = 0;
    this.lastTick = now();
    this.micAt = -Infinity;
    this.micLevel = 0;
    this.micHistory = new Array(BAR_COUNT / 2).fill(0);
    this.barsAt = now();
    this.noiseLevel = 0;
    this.noiseSince = -Infinity;

    this.camera = { on: false, since: -Infinity };
    this.offline = { on: false, since: -Infinity };
    this.networkDown = false;
    this.serverDown = false;
    this.signs = '';

    this.subtitleMax = 60;
    this.userWords = '';
    this.reply = '';
    this.subtitleIndex = 0;
  }

  /** The renderer arrives once expressions.json is loaded. */
  attach(face) {
    this.face = face;
    face.setBase(this.state);
    return this;
  }

  // ---- What happened -----------------------------------------------------

  sessionOpened() {
    this.awake = true;
    this.farewellUntil = -Infinity;
    this._active();
    this._settle();
    this.face?.express('greeting', 2);
  }

  /** goodbye: one more happy look before DORA sleeps. */
  sessionClosed({ goodbye = false } = {}) {
    this.awake = false;
    this.hearing = false;
    this.waiting = false;
    this.speaking = false;
    this.micLevel = 0;
    this.unsureUntil = -Infinity;
    this.calledUntil = -Infinity;
    this._endOfWords();
    if (goodbye) {
      this.farewellUntil = this.now() + (this.face?.holdMs('goodbye') ?? 0);
    }
    this._settle();
    if (goodbye) this.face?.express('goodbye', 3);
  }

  /** Every microphone frame: level 0..100, the noise floor, speech or not. */
  micFrame({ level = 0, noiseFloor = 0, speaking = false } = {}) {
    const t = this.now();
    this.micAt = t;
    this.micLevel = this._hearsItself(t) && !speaking ? 0 : level / 100;
    if (!this._hearsItself(t)) {
      this._setNoise(Math.min(10, (noiseFloor / VOICE_RMS) * 10), t);
    }
    if (speaking) this.listening();
    else if (this.hearing) this.speechEnded();
  }

  listening() {
    this._active();
    if (this.hearing) return;
    const t = this.now();
    this.hearing = true;
    this.hearingSince = t;
    this.nextEngrossed = t + FACE_TIMING.engrossedAfterMs;
    this.glanceSince = null;
    this.unsureUntil = -Infinity;
    this.face?.clearExpression();
    this._settle();
  }

  speechEnded() {
    this.hearing = false;
    this._active();
    this._settle();
  }

  /** A turn is on its way and replaces the one before it. */
  turnSent() {
    this.awake = true;
    this.hearing = false;
    this.speaking = false;
    this.waiting = true;
    this.waitingSince = this.now();
    this.unsureUntil = -Infinity;
    this.calledUntil = -Infinity;
    this.glanceSince = null;
    this.obedientDue = false;
    this.userWords = '';
    this.reply = '';
    this.subtitleIndex = 0;
    this._clearCues();
    this._active();
    this._settle();
  }

  turnEnded() {
    this.waiting = false;
    this._settle();
  }

  heard(text) {
    this.userWords = String(text || '');
  }

  replyText(text) {
    this.reply = String(text || '');
  }

  nameCalled() {
    const hold = this.face?.holdMs('attentive') ?? 0;
    this._active();
    this.calledUntil = this.now() + hold;
    this.obedientDue = true;
    this._reflex('attentive');
    this._settle();
  }

  /** The server's label for one sentence, just before its audio. */
  expression({ id, intensity = 2, sentence = 0 } = {}) {
    if (this.obedientDue) {
      // The reply to a call opens with "Dạ"; a warning still looks like one.
      if (!CARE.has(id)) {
        id = 'obedient';
        intensity = 2;
      }
      this.obedientDue = false;
    }
    const clock = this._clock();
    const later =
      clock !== null && sentence > 0 && this.speaking && this.playback.isPlaying;
    const cue = { id, intensity, sentence, at: later ? this.playback.nextStartTime : null };
    if (later) this.cues.push(cue);
    else this._show(cue, clock);
    this._runCues();
  }

  ttsStarted() {
    this.waiting = false;
    this.speaking = true;
    if (this.obedientDue) this.expression({ id: 'obedient' });
    if (this.firstCueClock !== null) {
      this._logSync(0, this.playback.nextStartTime - this.firstCueClock);
      this.firstCueClock = null;
    }
    this._active();
    this._settle();
  }

  /** No more sound from DORA: finished, stopped, or replaced. */
  quiet() {
    if (this.speaking) this.quietAt = this.now();
    this.speaking = false;
    this.waiting = false;
    // After the last word a smile fades by itself; a cut-off one stops at once.
    if (this.playback.finished) this.cues = [];
    else this._clearCues();
    this._active();
    this._settle();
  }

  /** The server heard nothing to answer; reason as in empty_transcript. */
  emptied(reason) {
    this.waiting = false;
    this.calledUntil = -Infinity;
    this.obedientDue = false;
    this.userWords = '';
    if (reason === 'not_owner' || reason === 'not_addressed') {
      this.glanceSince = this.now();
    } else if (!reason && this.noiseLevel > 0 && !this.speaking) {
      this.unsureUntil = this.now() + FACE_TIMING.unsureMs;
      this.face?.express('confused', 2);
    }
    this._settle();
  }

  /** The turn socket failed: show it now, then ask whether it is lasting. */
  connectionLost() {
    this.setServerDown(true);
    this.checkConnection();
  }

  setNetworkDown(down) {
    this.networkDown = down;
    this._updateSigns(this.now());
  }

  setServerDown(down) {
    this.serverDown = down;
    this._updateSigns(this.now());
  }

  // ---- Every animation frame ----------------------------------------------

  tick() {
    const t = this.now();
    const dt = Math.min(0.1, Math.max(0, (t - this.lastTick) / 1000));
    this.lastTick = t;
    if (t - this.micAt > FACE_TIMING.micStaleMs) {
      this.micLevel = 0;
      if (this.hearing) this.speechEnded();
    }
    if (this.hearing || this.waiting || this.speaking) this.lastActivity = t;
    this._runCues();
    this._settle();
    this._keepInState(t);
    this._moveMouth(dt);
    this._moveBars(t);
    this._updateSigns(t);
  }

  subtitle() {
    const t = this.now();
    if (this.reply && (this.speaking || t - this.quietAt < FACE_TIMING.subtitleLingerMs)) {
      const lines = subtitleLines(this.reply, this.subtitleMax);
      if (this.speaking) {
        const spoken = this._spokenCharacters();
        const index = lines.findIndex((line) => spoken < line.end);
        const current = index < 0 ? lines.length - 1 : index;
        this.subtitleIndex = Math.max(this.subtitleIndex, current);
      }
      return lines[Math.min(this.subtitleIndex, lines.length - 1)]?.text ?? '';
    }
    if (this.waiting && this.userWords) {
      return `Bạn: ${subtitleLines(this.userWords, this.subtitleMax - 5).at(-1)?.text ?? ''}`;
    }
    return '';
  }

  // ---- Inside --------------------------------------------------------------

  _phase(t) {
    if (this.hearing) return 'listening';
    if (t < this.calledUntil && !this.speaking) return 'listening';
    if (this.waiting) {
      return t - this.waitingSince >= FACE_TIMING.thinkingLongMs ? 'unsure' : 'thinking';
    }
    // Paused mid-sentence because someone made a sound: still paying attention.
    if (this.speaking) return this.playback.paused ? 'listening' : 'speaking';
    if (t < this.unsureUntil) return 'unsure';
    if (this.awake && t - this.lastActivity < FACE_TIMING.sleepAfterMs) return 'idle';
    if (t < this.farewellUntil) return 'idle';
    return 'sleeping';
  }

  _settle() {
    const next = this._phase(this.now());
    if (next === this.state) return;
    const previous = this.state;
    this.state = next;
    // These two belong to the phase that was showing them.
    const showing = this.face?.expr?.id;
    if (
      (previous === 'thinking' && showing === 'thinking') ||
      (previous === 'listening' && showing === 'engrossed') ||
      next === 'sleeping'
    ) {
      this.face?.clearExpression();
    }
    this.face?.setBase(next);
    this.onState(next, STATE_LABELS[next]);
  }

  _keepInState(t) {
    const face = this.face;
    if (!face) return;
    if (
      this.state === 'thinking' &&
      t - this.waitingSince >= FACE_TIMING.thinkingClearerMs &&
      (!face.expr || t - face.expr.start > face.expr.def.hold_ms)
    ) {
      face.express('thinking', 3);
    }
    if (this.hearing && t >= this.nextEngrossed) {
      face.express('engrossed', 2);
      this.nextEngrossed = t + 3000 + this.random() * 2000;
    }
    this._glance(t);
  }

  // Someone spoke, but not to DORA: a slow look to both sides, then rest.
  _glance(t) {
    const elapsed = this.glanceSince === null ? Infinity : t - this.glanceSince;
    if (elapsed >= FACE_TIMING.glanceMs || this.state !== 'idle' || this.face.reducedMotion) {
      this.glanceSince = null;
      this.face.setGaze(null);
      return;
    }
    const x = Math.sin((elapsed / FACE_TIMING.glanceMs) * 2 * Math.PI) * 0.7;
    this.face.setGaze({ x, y: 0 });
  }

  _reflex(id) {
    this.reflexUntil = this.now() + (this.face?.holdMs(id) ?? 0);
    this.face?.express(id, 3);
  }

  _runCues() {
    const clock = this._clock();
    if (clock === null) return;
    while (this.cues.length && clock >= this.cues[0].at - FACE_TIMING.cueLeadS) {
      const cue = this.cues.shift();
      if (clock - cue.at <= FACE_TIMING.cueTooLateS) this._show(cue, clock);
    }
  }

  _show(cue, clock) {
    const { id, sentence } = cue;
    const repeated =
      id !== 'neutral' &&
      this.lastCue?.id === id &&
      this.lastCue.sentence === sentence - 1;
    const covered = this.now() < this.reflexUntil && !REFLEXES.has(id) && !CARE.has(id);
    if (repeated || covered) return;
    this.lastCue = { id, sentence };
    if (REFLEXES.has(id)) this._reflex(id);
    else this.face?.express(id, cue.intensity);
    if (cue.at !== null) this._logSync(sentence, cue.at - clock);
    else if (clock !== null) this.firstCueClock = clock;
  }

  // How long after the picture the sound starts, for the test page.
  _logSync(sentence, seconds) {
    this.sync.push({ sentence, offsetMs: Math.round(seconds * 1000) });
    if (this.sync.length > 100) this.sync.shift();
  }

  _clearCues() {
    this.cues = [];
    this.lastCue = null;
    this.firstCueClock = null;
    this.reflexUntil = -Infinity;
    this.face?.clearExpression();
  }

  _endOfWords() {
    this._clearCues();
    this.obedientDue = false;
    this.userWords = '';
    this.reply = '';
    this.glanceSince = null;
  }

  _active() {
    this.lastActivity = this.now();
  }

  _clock() {
    const time = this.playback.context?.currentTime;
    return Number.isFinite(time) ? time : null;
  }

  // The mouth opens fast and closes softly, but shuts at once when sound stops.
  _moveMouth(dt) {
    const level = this.speaking ? this.playback.level?.() ?? 0 : 0;
    const seconds = level > this.mouth ? 0.018 : level === 0 ? 0.022 : 0.039;
    this.mouth += (level - this.mouth) * (1 - Math.exp(-dt / seconds));
    if (this.mouth < 0.01) this.mouth = 0;
    this.face?.setMouthLevel(this.mouth);
  }

  _hearsItself(t) {
    return (
      (this.speaking && !this.playback.paused) ||
      t - this.quietAt < FACE_TIMING.echoTailMs
    );
  }

  // The newest level is in the middle and travels outwards.
  _moveBars(t) {
    while (t - this.barsAt >= BAR_STEP_MS) {
      this.barsAt = Math.max(this.barsAt + BAR_STEP_MS, t - BAR_STEP_MS * BAR_COUNT);
      this.micHistory.pop();
      this.micHistory.unshift(Math.min(1, this.micLevel));
    }
    if (t - this.micAt > FACE_TIMING.micOffMs) {
      this.noiseLevel = 0;
      this.face?.setBars([]);
      return;
    }
    this.face?.setBars([...this.micHistory].reverse().concat(this.micHistory), this.noiseLevel);
  }

  _setNoise(index, t) {
    const level = index > TOO_NOISY ? 2 : index >= NOISY ? 1 : 0;
    if (level === this.noiseLevel || t - this.noiseSince < FACE_TIMING.noiseHoldMs) return;
    this.noiseLevel = level;
    this.noiseSince = t;
  }

  _updateSigns(t) {
    this._hold(this.camera, this.cameraIsLive(), t, FACE_TIMING.cameraSignMinMs);
    this._hold(
      this.offline,
      this.networkDown || this.serverDown,
      t,
      FACE_TIMING.offlineSignMinMs
    );
    const signs = {
      camera: this.camera.on,
      offline: this.offline.on,
      hardToHear: this.noiseLevel
    };
    const key = JSON.stringify(signs);
    if (key === this.signs) return;
    this.signs = key;
    this.onSigns(signs);
  }

  _hold(sign, wanted, t, minimumMs) {
    if (wanted && !sign.on) Object.assign(sign, { on: true, since: t });
    else if (!wanted && sign.on && t - sign.since >= minimumMs) sign.on = false;
  }

  _spokenCharacters() {
    const { totalDuration = 0, nextStartTime = 0, finished } = this.playback;
    const clock = this._clock();
    if (clock === null) return 0;
    const seconds = Math.max(0, totalDuration - Math.max(0, nextStartTime - clock));
    if (finished && totalDuration > 0) {
      return (seconds / totalDuration) * this.reply.length;
    }
    return seconds * CHARS_PER_SECOND;
  }
}

/** Break a reply into single lines, by sentence first and then by words. */
export function subtitleLines(text, max = 60) {
  const lines = [];
  let offset = 0;
  for (const sentence of text.match(/[^.!?…\n]*[.!?…\n]+|[^.!?…\n]+$/g) ?? []) {
    let line = '';
    for (const word of sentence.split(/\s+/).filter(Boolean)) {
      if (line && line.length + 1 + word.length > max) {
        lines.push(line);
        line = '';
      }
      line = line ? `${line} ${word}` : word;
    }
    if (line) lines.push(line);
  }
  const length = lines.reduce((sum, line) => sum + line.length + 1, 0) || 1;
  return lines.map((line) => {
    offset += line.length + 1;
    return { text: line, end: (offset / length) * text.length };
  });
}
