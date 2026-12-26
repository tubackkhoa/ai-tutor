// What the page may change right now. No DOM: the dialog is injected. The server
// refuses on its own; this only keeps the page honest about it.
export class GrownUpGate {
  constructor({
    client,
    ask,
    onChange = () => {},
    onError = () => {},
    setTimer = (callback, ms) => setTimeout(callback, ms),
    clearTimer = (timer) => clearTimeout(timer)
  }) {
    Object.assign(this, { client, ask, onChange, onError, setTimer, clearTimer });
    // null: not known yet, which counts as locked.
    this.status = null;
    this.timer = null;
    this.asking = null;
  }

  get pinSet() {
    return Boolean(this.status?.pin_set);
  }

  get locked() {
    return !this.status?.unlocked;
  }

  async refresh() {
    try {
      this.status = await this.client.status();
    } catch (error) {
      this.status = null;
      this.onError(error);
    }
    this.clearTimer(this.timer);
    this.timer = null;
    if (this.pinSet && !this.locked) {
      this.timer = this.setTimer(() => this.refresh(), (this.status.seconds_left + 1) * 1000);
    }
    this.onChange(this);
    return !this.locked;
  }

  // True once a grown-up may go on. Asks for the PIN only if there is one.
  async open() {
    if (await this.refresh()) return true;
    if (!this.status) return false;
    this.asking ||= Promise.resolve(this.ask('unlock', this.status)).finally(() => {
      this.asking = null;
    });
    if (!(await this.asking)) return false;
    return this.refresh();
  }

  // The first press on something locked asks; once open, the press goes through.
  guard(element) {
    element.addEventListener(
      'click',
      async (event) => {
        if (!this.locked) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        if (await this.open()) element.click();
      },
      { capture: true }
    );
  }

  // Set or change the PIN.
  async choose() {
    if (!(await this.open())) return false;
    const done = await this.ask('set', this.status);
    await this.refresh();
    return done;
  }

  async lock() {
    await this.client.lock();
    await this.refresh();
  }

  async remove() {
    await this.client.removePin();
    await this.refresh();
  }
}
