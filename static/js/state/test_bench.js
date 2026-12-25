// Loaded by test_link.js only when the server has test controls on: takes the
// test page's orders, runs the simulated sounds and reports each turn.
import { SimMixer } from '../audio/sim_mixer.js';
import {
  PING_EVERY_MS,
  SILENT_AFTER_MS,
  TO_CHAT,
  channelName,
  message,
  readMessage
} from './test_protocol.js';

const ADMIN_WINDOW = 'width=560,height=900';
// The VAD sends an early turn after this much silence (vad.js).
const PREFETCH_SILENCE_MS = 350;

export class TestBench {
  constructor({
    profile,
    capture,
    playback,
    face,
    view,
    prompts = null,
    promptKey = '',
    state,
    activeTurn,
    channel = new BroadcastChannel(channelName(profile)),
    mixer = null,
    now = () => performance.now(),
    page = document,
    target = window
  }) {
    Object.assign(this, {
      capture, playback, face, view, prompts, promptKey, state, activeTurn,
      channel, now, page
    });
    this.options = { respond_to: 'everyone', remember_simulated: false };
    // null until the page reports one, so "0" always means "counted, none".
    this.counts = { pauses: null, resumes: null };
    this.turns = new WeakMap();
    this.words = { heard: '', reply: '' };
    this.silent = null;
    this.mixer = mixer || new SimMixer({
      capture,
      now,
      canListen: () => this._canListen(),
      onChange: () => this._simChanged()
    });

    capture.onStarted = () => {
      this.mixer.attached().catch((error) => this._simChanged(error.message));
      // The page marks its session as open right after this.
      setTimeout(() => this.hello());
    };
    capture.onStopping = () => {
      this.mixer.detached();
      setTimeout(() => this.hello());
    };
    channel.onmessage = ({ data }) => this._receive(data);
    page.addEventListener('visibilitychange', () => this.hello());
    // Another window saved the system prompt; use it from the next turn.
    target.addEventListener('storage', (event) => this._promptSaved(event));

    this._showLink(target);
    this.sign = this._addSign();
    this.timer = setInterval(() => this.hello(), PING_EVERY_MS);
    this.hello();
    this._simChanged();
  }

  // ---- To the test page ------------------------------------------------------

  hello() {
    const { active, paused, enrolling } = this.state();
    this._send('hello', {
      visible: !this.page.hidden,
      session: active,
      paused,
      enrolling,
      counts: this.counts,
      options: {
        ...this.options,
        barge_in: this.view.bargeInToggle.checked,
        silence_ms: Number(this.view.silenceSlider.value),
        sensitivity: Number(this.view.sensitivitySlider.value)
      }
    });
  }

  _simChanged(problem = '') {
    const state = this.mixer?.state() ?? null;
    if (!state) return;
    if (this.sign) this.sign.hidden = !this.mixer.active;
    this._send('sim.state', { ...state, problem });
  }

  _send(type, fields) {
    this.channel.postMessage(message(type, fields));
  }

  count(what) {
    this.counts[what] = (this.counts[what] ?? 0) + 1;
    const other = what === 'pauses' ? 'resumes' : 'pauses';
    this.counts[other] ??= 0;
    this.hello();
  }

  // ---- From the test page ------------------------------------------------------

  _receive(data) {
    const order = readMessage(data, TO_CHAT);
    if (!order) return;
    clearTimeout(this.silent);
    this.silent = setTimeout(() => this.mixer.stopAll(), SILENT_AFTER_MS);
    if (order.type === 'ping') return;
    this._obey(order).catch((error) => this._simChanged(error.message));
  }

  async _obey(order) {
    switch (order.type) {
      case 'sim.voice':
        if (order.value === 'off' && !this.mixer.active) return this._simChanged();
        return this.mixer.setVoice(order.value);
      case 'sim.sound':
        if (order.on === false) {
          this.mixer.stopSound(order.id);
          return this._simChanged();
        }
        return this.mixer.play(order);
      case 'sim.stop':
        return this.mixer.stopSounds();
      case 'sim.record':
        return this.mixer.record(order.on);
      case 'sim.interject':
        return this.mixer.interject(order.voice);
      case 'face.preview':
        return this.face.face?.express(order.id, order.intensity ?? 2);
      case 'turn.options':
        this._setOptions(order);
        return this.hello();
    }
  }

  _setOptions({ respond_to, barge_in, silence_ms, sensitivity, remember_simulated }) {
    if (respond_to !== undefined) this.options.respond_to = respond_to;
    if (remember_simulated !== undefined) {
      this.options.remember_simulated = remember_simulated;
    }
    const { bargeInToggle, silenceSlider, sensitivitySlider } = this.view;
    if (barge_in !== undefined && bargeInToggle.checked !== barge_in) {
      bargeInToggle.checked = barge_in;
      bargeInToggle.dispatchEvent(new Event('change', { bubbles: true }));
    }
    for (const [slider, value] of [
      [silenceSlider, silence_ms],
      [sensitivitySlider, sensitivity]
    ]) {
      if (value === undefined) continue;
      slider.value = value;
      slider.dispatchEvent(new Event('input', { bubbles: true }));
    }
  }

  _canListen() {
    const { active, paused, enrolling } = this.state();
    return active && !paused && !enrolling;
  }

  stopSimulation() {
    this.mixer.stopAll();
  }

  _promptSaved({ key, newValue }) {
    if (!this.prompts || key !== this.promptKey) return;
    this.prompts.activePrompt = newValue || this.prompts.defaultPrompt;
    if (!this.view.systemPromptInput) return;
    this.view.systemPromptInput.value = this.prompts.activePrompt;
    this.view.updatePromptBadge(this.prompts.isCustom);
  }

  // ---- Turns ---------------------------------------------------------------------

  prepare(request) {
    const { audio, awaitCommit } = request;
    const simulated = audio ? this.mixer.tags(audio) : [];
    const silence = audio
      ? awaitCommit
        ? PREFETCH_SILENCE_MS
        : Number(this.view.silenceSlider.value)
      : 0;
    const prepared = {
      ...request,
      testFields: {
        debug: true,
        simulated,
        remember_simulated: this.options.remember_simulated,
        ...(this.options.respond_to && { respond_to: this.options.respond_to })
      }
    };
    this.turns.set(prepared, { endedAt: this.now() - silence, soundAt: null });
    return prepared;
  }

  onTranscript(text) {
    const turn = this.activeTurn();
    this.words = { heard: text, reply: '' };
    if (!turn) return;
    if (turn.testFields?.simulated.length) this._markSimulated();
    else if (turn.audio) this.mixer.heardVoice(turn.audio);
  }

  interruptionShown(request) {
    if (request?.testFields?.simulated.length) this._markSimulated();
  }

  onTextDone({ reply = '' } = {}) {
    this.words.reply = reply;
  }

  // The first sound of the reply, as scheduled on the speakers' clock.
  onAudio(chunk) {
    const turn = this.turns.get(this.activeTurn());
    if (!turn || turn.soundAt !== null) return;
    const { context, nextStartTime, sampleRate, paused } = this.playback;
    if (paused) {
      // Held back by an interruption: when it will sound is unknown.
      turn.soundAt = NaN;
      return;
    }
    const startsIn =
      nextStartTime - chunk.byteLength / 2 / sampleRate - context?.currentTime;
    if (!Number.isFinite(startsIn)) return;
    const seconds = Math.max(0, startsIn) + (context.outputLatency || 0);
    turn.soundAt = this.now() + seconds * 1000;
  }

  onTurnInfo({ type: _type, ...info }) {
    const request = this.activeTurn();
    const turn = this.turns.get(request);
    const words = this.words;
    this.words = { heard: '', reply: '' };
    this._send('turn', {
      info,
      client: {
        first_sound_ms:
          turn?.soundAt && Number.isFinite(turn.soundAt)
            ? Math.round(turn.soundAt - turn.endedAt)
            : null,
        // Speaking first, DORA answers nobody.
        heard: request?.initiative ? '' : words.heard,
        reply: words.reply
      }
    });
  }

  // ---- The page --------------------------------------------------------------------

  _markSimulated() {
    const bubbles = this.view.conversationEl.querySelectorAll('.user-message');
    const heading = [...bubbles].at(-1)?.querySelector('.message-heading');
    if (!heading) return;
    const mark = this.page.createElement('span');
    mark.className = 'sim-mark';
    mark.textContent = 'GIẢ LẬP';
    heading.append(mark);
  }

  _addSign() {
    const signs = this.page.querySelector('.face-signs');
    if (!signs) return null;
    const sign = this.page.createElement('span');
    sign.className = 'face-sign simulated';
    sign.textContent = '● giả lập';
    sign.hidden = true;
    signs.append(sign);
    return sign;
  }

  _showLink(target) {
    const link = this.page.querySelector('#adminLink');
    if (!link) return;
    link.hidden = false;
    // Memories and the system prompt are edited there (css/app.css).
    this.page.body?.classList.add('has-test-page');
    // Its own window: in a tab, the conversation would be hidden and go deaf.
    link.addEventListener('click', (event) => {
      event.preventDefault();
      const opened = target.open('/admin', 'dora-admin', ADMIN_WINDOW);
      if (opened) opened.focus();
      else target.open('/admin', '_blank');
    });
  }
}
