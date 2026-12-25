// How loud the room is without anybody speaking, and whether DORA should speak
// up in it. No DOM, no audio nodes.

// RMS of an ordinary voice at the microphone; as loud as that is 10.
const VOICE_RMS = 0.06;

export const NOISE_DEFAULTS = Object.freeze({
  // Barks and bird calls have gaps, so loudness is averaged over this long.
  averageMs: 3000,
  loudIndex: 5,
  // Loud, or calm again, for this long before DORA changes how loud she is.
  changeAfterMs: 20000,
  boostDb: 3
});

export class NoiseLevel {
  constructor(options = {}) {
    this.options = { ...NOISE_DEFAULTS, ...options };
    this.reset();
  }

  reset() {
    this.power = 0;
    this.boosted = false;
    this.differentSince = null;
  }

  // One microphone frame in which neither a person nor DORA was speaking.
  hear(rms, ms) {
    const share = Math.min(1, ms / this.options.averageMs);
    this.power += (rms * rms - this.power) * share;
  }

  // 0..10, like the noise index the server reports for a turn.
  get index() {
    return Math.min(10, (Math.sqrt(this.power) / VOICE_RMS) * 10);
  }

  // Decibels to add to DORA's voice at this moment.
  boost(now) {
    if (this.index > this.options.loudIndex === this.boosted) {
      this.differentSince = null;
    } else {
      this.differentSince ??= now;
      if (now - this.differentSince >= this.options.changeAfterMs) {
        this.boosted = !this.boosted;
        this.differentSince = null;
      }
    }
    return this.boosted ? this.options.boostDb : 0;
  }
}
