// When a session ends by itself. No DOM, no network; the page asks once a second.

export const SESSION_LIMITS = Object.freeze({
  // Without anything said to DORA or touched. Her own turns do not count.
  idleMs: 5 * 60 * 1000,
  // Nobody in front of the camera, all this time without a break.
  emptyRoomMs: 60 * 1000,
  // Face checks come every 3 s; after a longer gap nobody knows who was there.
  lookGapMs: 15 * 1000,
  // Somebody mid-sentence is let finish, but a television talks forever.
  graceMs: 60 * 1000
});

export class SessionClock {
  constructor({ now = () => Date.now(), limits = SESSION_LIMITS } = {}) {
    this.now = now;
    this.limits = limits;
    this.checkedAt = null;
    this.activity();
  }

  open() {
    this.checkedAt = this.now();
    this.activity();
  }

  close() {
    this.checkedAt = null;
  }

  // Somebody talked with DORA or used the page.
  activity() {
    this.idle = 0;
    this._somebody();
  }

  // One face check. null: nobody could look, which says nothing.
  saw(people) {
    if (people !== 0) {
      this._somebody();
      return;
    }
    const now = this.now();
    if (this.lookedAt === null || now - this.lookedAt > this.limits.lookGapMs) {
      this.empty = 0;
    } else {
      this.empty += now - this.lookedAt;
    }
    this.lookedAt = now;
  }

  // Why the session should close now: 'idle', 'nobody', or null.
  // busy: DORA is thinking or speaking. speaking: somebody else is.
  check({ busy = false, speaking = false } = {}) {
    if (this.checkedAt === null) return null;
    const now = this.now();
    const passed = now - this.checkedAt;
    this.checkedAt = now;
    if (busy) {
      this._somebody();
      return null;
    }
    this.idle += passed;
    const { idleMs, emptyRoomMs, graceMs } = this.limits;
    if (speaking && this.idle < idleMs + graceMs) return null;
    if (this.idle >= idleMs) return 'idle';
    return this.empty >= emptyRoomMs ? 'nobody' : null;
  }

  _somebody() {
    this.empty = 0;
    this.lookedAt = null;
  }
}
