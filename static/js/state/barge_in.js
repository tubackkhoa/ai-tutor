// Pause first, decide later: a sound pauses the reply, and only what the
// server heard decides between dropping it and going on. No DOM, no network.

// The server has this long to say whether an interruption held words.
export const DECISION_MS = 6000;
// Longer than the longest utterance the VAD allows: a microphone that dies in
// the middle of an interruption must not leave the reply paused forever.
export const HOLD_LIMIT_MS = 50000;

export class BargeIn {
  constructor({
    pause,
    resume,
    drop,
    setTimer = (callback, ms) => setTimeout(callback, ms),
    clearTimer = (timer) => clearTimeout(timer),
    decisionMs = DECISION_MS,
    holdLimitMs = HOLD_LIMIT_MS
  }) {
    this.pause = pause;
    this.resume = resume;
    this.drop = drop;
    this.setTimer = setTimer;
    this.clearTimer = clearTimer;
    this.decisionMs = decisionMs;
    this.holdLimitMs = holdLimitMs;
    this.holding = false;
    this.timer = null;
  }

  // Someone started to speak. busy: DORA is speaking or thinking. Speaking
  // again while a decision is due keeps the hold and stops the clock.
  speechStarted(busy) {
    if (!this.holding && !busy) return false;
    const started = !this.holding;
    this._arm(this.holdLimitMs);
    if (started) {
      this.holding = true;
      this.pause();
    }
    return started;
  }

  // The utterance left for the server, which now has decisionMs to answer.
  utteranceSent() {
    if (this.holding) this._arm(this.decisionMs);
  }

  // Too short, no words, a failed request, or no answer in time.
  nothingHeard() {
    if (this._release()) this.resume();
  }

  // Real words, even when they arrive after the wait ran out and the reply
  // already went on: drop() must cope with a reply that has ended.
  someoneSpoke() {
    this._release();
    this.drop();
  }

  // The reply ends for another reason (stop button, typed message).
  cancel() {
    this._release();
  }

  _arm(ms) {
    this.clearTimer(this.timer);
    this.timer = this.setTimer(() => this.nothingHeard(), ms);
  }

  _release() {
    const was = this.holding;
    this.holding = false;
    this.clearTimer(this.timer);
    this.timer = null;
    return was;
  }
}

// Faster than DORA speaks. Text streams ahead of its audio, so the share of
// the received audio that played overstates how much text was heard.
export const MAX_SPOKEN_CHARS_PER_SECOND = 20;

// The part of a reply that reached the loudspeaker, cut between words.
export function heardPart({
  text,
  playedSeconds,
  totalSeconds,
  audioComplete = false
}) {
  if (!text || !(playedSeconds > 0) || !(totalSeconds > 0)) return '';
  let length = Math.min(1, playedSeconds / totalSeconds) * text.length;
  if (!audioComplete) {
    length = Math.min(length, playedSeconds * MAX_SPOKEN_CHARS_PER_SECOND);
  }
  length = Math.floor(length);
  if (length >= text.length) return text.trim();
  // A word cut in the middle was not heard as a word.
  const endsWord = /\s/.test(text[length]);
  const heard = text.slice(0, length);
  return (endsWord ? heard : heard.replace(/\S+$/, '')).trim();
}
