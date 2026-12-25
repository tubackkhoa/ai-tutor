// Tells a voice from a bark, a fan or a knock, so that only a voice pauses
// the reply. Without an answer from the model it says "unknown" and the
// caller falls back to loudness alone.

import { downsampleTo16k } from './wav.js';

export const SPEECH_GATE_DEFAULTS = Object.freeze({
  windowSamples: 512,
  threshold: 0.5,
  // Windows in a row that must sound like a voice (32 ms each).
  minRun: 3,
  // A voice stays a voice through the short gaps between syllables.
  holdWindows: 12,
  // This many unanswered windows (about half a second): the device is too slow.
  maxPending: 15
});

function createSpeechWorker() {
  return new Worker(new URL('./speech_worker.js', import.meta.url), {
    type: 'module'
  });
}

export class SpeechGate {
  constructor({ createWorker = createSpeechWorker, ...options } = {}) {
    this.options = { ...SPEECH_GATE_DEFAULTS, ...options };
    this.createWorker = createWorker;
    this.worker = null;
    this.ready = false;
    this.run = 0;
    this._clear();
  }

  // Called when the session opens. Never throws: the gate is an extra.
  start() {
    if (this.worker) return;
    try {
      this.worker = this.createWorker();
    } catch (error) {
      this._fail(error);
      return;
    }
    this.worker.onmessage = ({ data }) => this._onMessage(data);
    this.worker.onerror = (event) => this._fail(event.message);
  }

  stop() {
    this.worker?.terminate();
    this.worker = null;
    this.ready = false;
    this._clear();
  }

  // Forget the sound so far; costs nothing when there is none.
  reset() {
    if (!this.fed) return;
    this._clear();
    this.worker?.postMessage({ type: 'reset' });
  }

  feed(rawFrame, sampleRate) {
    if (!this.ready) return;
    this.fed = true;
    const samples = downsampleTo16k(rawFrame, sampleRate);
    for (let i = 0; i < samples.length; i++) {
      this.window[this.filled++] = samples[i];
      if (this.filled === this.window.length) this._send();
    }
  }

  // true: a voice. false: no voice so far. null: the model cannot tell.
  get speech() {
    if (!this.ready || this.stalled) return null;
    return this.sinceVoice <= this.options.holdWindows;
  }

  _send() {
    const samples = this.window;
    this.window = new Float32Array(this.options.windowSamples);
    this.filled = 0;
    if (this.pending >= this.options.maxPending) this.stalled = true;
    // Let a slow device catch up instead of falling further behind.
    if (this.stalled) return;
    this.pending += 1;
    this.worker.postMessage({ type: 'window', run: this.run, samples }, [
      samples.buffer
    ]);
  }

  _onMessage(data) {
    if (data.type === 'ready') this.ready = true;
    else if (data.type === 'failed') this._fail(data.message);
    else if (data.type === 'probability' && data.run === this.run) {
      this.pending -= 1;
      if (this.pending === 0) this.stalled = false;
      this.inARow = data.p >= this.options.threshold ? this.inARow + 1 : 0;
      this.sinceVoice =
        this.inARow >= this.options.minRun ? 0 : this.sinceVoice + 1;
    }
  }

  _fail(reason) {
    console.warn('Voice detection falls back to loudness:', reason);
    this.worker?.terminate();
    this.worker = null;
    this.ready = false;
  }

  _clear() {
    // Answers to windows sent before this moment no longer count.
    this.run += 1;
    this.fed = false;
    this.window = new Float32Array(this.options.windowSamples);
    this.filled = 0;
    this.pending = 0;
    this.stalled = false;
    this.inARow = 0;
    this.sinceVoice = Infinity;
  }
}
