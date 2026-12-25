// Simulated voices and household sounds for the test page. Everything goes into
// the microphone's input bus, never to the speakers, where the browser's echo
// and noise filters would remove exactly what is being tested.
import { mergeFloat32Chunks } from './wav.js';

// Semitones: far enough that the speaker model no longer hears the owner.
export const VOICE_SEMITONES = Object.freeze({ off: 0, high: 5, low: -5 });
const VOICE_TAGS = Object.freeze({ high: 'voice_high', low: 'voice_low' });
export const RECORD_MAX_MS = 8000;
// Background level relative to the voice: noise index below 5, 5-7.5, above 7.5.
export const LEVEL_RATIOS = Object.freeze({ 1: 0.35, 2: 0.62, 3: 0.9 });
const DEFAULT_VOICE_RMS = 0.06;
const FADE_S = 0.04;
const PITCH_TAIL_MS = 120;
// Audio blocks and worklet messages arrive slightly after the sound itself.
// Marking a little too much is safe: a marked turn is only kept out of memory.
const SLACK_MS = 100;
const LOG_KEEP_MS = 120000;
const WAV_HEADER_BYTES = 44;
const BYTES_PER_MS = 32;
const SAME_AUDIO_BYTES = 2000;
const MANIFEST_URL = '/static/audio/sim/manifest.json';
const PITCH_MODULE_URL = '/static/js/audio/pitch_worklet.js';

/** Which simulated sources could be heard, and when. */
export class SourceLog {
  constructor() {
    this.entries = [];
  }

  start(id, at) {
    const entry = { id, from: at, to: null };
    this.entries.push(entry);
    this.entries = this.entries.filter(
      ({ to }) => to === null || at - to < LOG_KEEP_MS
    );
    return entry;
  }

  end(entry, at) {
    if (entry && entry.to === null) entry.to = at;
  }

  during(from, to) {
    const heard = this.entries.filter(
      (entry) =>
        entry.from <= to + SLACK_MS && (entry.to ?? Infinity) >= from - SLACK_MS
    );
    return [...new Set(heard.map(({ id }) => id))].sort();
  }
}

/** Simulated sources in each utterance sent, judged from its length. */
export class UtteranceTags {
  constructor(log) {
    this.log = log;
    this.recent = [];
  }

  /** wav: 16 kHz mono PCM16 that ends now. */
  of(wav, now) {
    const lengthMs = (wav.byteLength - WAV_HEADER_BYTES) / BYTES_PER_MS;
    const tags = new Set(this.log.during(now - lengthMs, now));
    // Two sentences may be joined and sent again as one; the pause between them
    // is missing from the clip, so its length alone would miss the first one.
    for (const earlier of this.recent) {
      if (startsWith(wav, earlier.wav)) earlier.tags.forEach((id) => tags.add(id));
    }
    const result = [...tags].sort();
    this.recent = [...this.recent, { wav, tags: result }].slice(-4);
    return result;
  }
}

function startsWith(wav, earlier) {
  if (earlier.byteLength > wav.byteLength) return false;
  const size = Math.min(SAME_AUDIO_BYTES, earlier.byteLength - WAV_HEADER_BYTES);
  if (size <= 0) return false;
  return [WAV_HEADER_BYTES, earlier.byteLength - size].every((offset) => {
    const left = new Uint8Array(wav, offset, size);
    const right = new Uint8Array(earlier, offset, size);
    return left.every((value, index) => value === right[index]);
  });
}

/** Voice level of an utterance, as the server's measure_sound sees it. */
export function voiceRms(wav) {
  const samples = new Int16Array(wav.slice(WAV_HEADER_BYTES));
  const edge = 4320;
  const middle = samples.length > edge * 3 ? samples.subarray(edge, -edge) : samples;
  let sum = 0;
  for (const value of middle) sum += (value / 32768) ** 2;
  return middle.length ? Math.sqrt(sum / middle.length) : 0;
}

/** RMS of the parts of a sound that are not silent. */
export function activeRms(samples, frame = 480) {
  const powers = [];
  for (let start = 0; start < samples.length; start += frame) {
    const part = samples.subarray(start, start + frame);
    powers.push(part.reduce((sum, value) => sum + value * value, 0) / part.length);
  }
  const loudest = Math.max(0, ...powers);
  const active = powers.filter((power) => power >= loudest / 16);
  return Math.sqrt(active.reduce((sum, power) => sum + power, 0) / (active.length || 1));
}

/** The spoken part of a recording, so interjecting starts with the words. */
export function trimSilence(samples, rate) {
  const frame = Math.round(rate / 50);
  const levels = [];
  for (let start = 0; start < samples.length; start += frame) {
    levels.push(Math.max(...samples.subarray(start, start + frame).map(Math.abs)));
  }
  const loud = Math.max(0.01, 0.1 * Math.max(0, ...levels));
  const first = levels.findIndex((level) => level >= loud);
  if (first < 0) return new Float32Array(0);
  const last = levels.findLastIndex((level) => level >= loud);
  const margin = 5;
  return samples.slice(Math.max(0, first - margin) * frame, (last + 1 + margin) * frame);
}

export class SimMixer {
  constructor({
    capture,
    canListen = () => true,
    onChange = () => {},
    now = () => performance.now(),
    fetchImpl = (...request) => fetch(...request),
    createWorkletNode = (context, name) => new AudioWorkletNode(context, name),
    random = Math.random
  }) {
    Object.assign(this, {
      capture, canListen, onChange, now, fetchImpl, createWorkletNode, random
    });
    this.log = new SourceLog();
    this.utterances = new UtteranceTags(this.log);
    this.voice = 'off';
    this.wantedVoice = 'off';
    this.voiceEntry = null;
    this.pitch = null;
    this.loaded = new WeakMap();
    this.manifest = null;
    this.buffers = new Map();
    // One entry per sound id: { entry, stop(), level, loop }.
    this.playing = new Map();
    this.requests = new Map();
    this.interjections = new Set();
    this.recording = null;
    this.clip = null;
    this.voiceLevels = [];
  }

  // ---- State ---------------------------------------------------------------

  get active() {
    return Boolean(
      this.voice !== 'off' ||
        this.wantedVoice !== 'off' ||
        this.playing.size ||
        this.requests.size ||
        this.interjections.size ||
        this.recording
    );
  }

  state() {
    return {
      voice: this.voice,
      sounds: [...this.playing].map(([id, { level, loop }]) => ({ id, level, loop })),
      interjecting: this.interjections.size > 0,
      recording: Boolean(this.recording),
      clip_seconds: this.clip
        ? Math.round((this.clip.samples.length / this.clip.rate) * 10) / 10
        : 0,
      voice_rms: Math.round(this.voiceLevel() * 1000) / 1000
    };
  }

  tags(wav) {
    return this.utterances.of(wav, this.now());
  }

  /** A real utterance: the background levels follow the tester's own voice. */
  heardVoice(wav) {
    const level = voiceRms(wav);
    if (level > 0.003) this.voiceLevels = [...this.voiceLevels, level].slice(-3);
  }

  voiceLevel() {
    const levels = this.voiceLevels;
    return levels.length
      ? levels.reduce((sum, level) => sum + level, 0) / levels.length
      : DEFAULT_VOICE_RMS;
  }

  // ---- The microphone's graph comes and goes ----------------------------------

  async attached() {
    await this._applyVoice();
  }

  detached() {
    this._endVoice();
    this.pitch = null;
    this.wantedVoice = 'off';
    this._endRecording(false);
    this.stopSounds();
    this.onChange();
  }

  // ---- Voice -----------------------------------------------------------------

  async setVoice(value) {
    this._requireMicrophone();
    this.wantedVoice = value;
    await this._applyVoice();
    this.onChange();
  }

  async _applyVoice() {
    const { context } = this.capture;
    if (!context || (!this.pitch && this.wantedVoice === 'off')) return;
    if (!this.pitch) {
      try {
        await this._loadPitch(context);
      } catch (error) {
        this.wantedVoice = 'off';
        throw error;
      }
      if (this.capture.context !== context || this.wantedVoice === 'off') return;
      if (!this.pitch) {
        this.pitch = this.createWorkletNode(context, 'dora-pitch');
        this.capture.insertVoiceEffect(this.pitch);
      }
    }
    if (this.voice === this.wantedVoice) return;
    this._endVoice();
    this.voice = this.wantedVoice;
    this.pitch.port.postMessage({ semitones: VOICE_SEMITONES[this.voice] });
    if (this.voice !== 'off') {
      this.voiceEntry = this.log.start(VOICE_TAGS[this.voice], this.now());
    }
  }

  _endVoice() {
    this.log.end(this.voiceEntry, this.now());
    this.voiceEntry = null;
    this.voice = 'off';
  }

  _loadPitch(context) {
    if (!context.audioWorklet) {
      return Promise.reject(new Error('Trình duyệt này không đổi giọng được.'));
    }
    if (!this.loaded.has(context)) {
      this.loaded.set(context, context.audioWorklet.addModule(PITCH_MODULE_URL));
    }
    return this.loaded.get(context);
  }

  // ---- Recording and interjecting ----------------------------------------------

  /** Keeps the raw microphone in memory; DORA hears silence meanwhile. */
  record(on) {
    if (!on) {
      this._endRecording(true);
      return;
    }
    if (this.recording) return;
    this._requireMicrophone();
    const { context, source, gainNode, voiceGate, workletNode } = this.capture;
    if (!workletNode) throw new Error('Trình duyệt này không thu được câu nói.');
    const tap = this.createWorkletNode(context, 'vad-processor');
    const recording = { tap, chunks: [], samples: 0, rate: context.sampleRate };
    this.recording = recording;
    const limit = (RECORD_MAX_MS / 1000) * context.sampleRate;
    tap.port.onmessage = ({ data }) => {
      if (this.recording !== recording) return;
      // Paused microphone: nothing may be kept, not even the part before.
      if (!this.canListen()) {
        this._endRecording(false);
        return;
      }
      recording.chunks.push(data);
      recording.samples += data.length;
      if (recording.samples >= limit) this._endRecording(true);
    };
    voiceGate.gain.value = 0;
    source.connect(tap);
    tap.connect(gainNode);
    this.onChange();
  }

  _endRecording(keep) {
    const { recording } = this;
    if (!recording) return;
    this.recording = null;
    recording.tap.port.onmessage = null;
    recording.tap.disconnect();
    if (this.capture.voiceGate) {
      try {
        this.capture.source.disconnect(recording.tap);
      } catch {
        // The microphone's graph is already gone.
      }
      this.capture.voiceGate.gain.value = 1;
    }
    const samples = keep
      ? trimSilence(mergeFloat32Chunks(recording.chunks), recording.rate)
      : [];
    if (samples.length) this.clip = { samples, rate: recording.rate };
    this.onChange(keep && !samples.length ? 'Không nghe thấy tiếng nào khi thu.' : '');
  }

  async interject(voice) {
    this._requireMicrophone();
    if (!this.clip) throw new Error('Chưa thu câu nào để phát chen.');
    if (this.recording) throw new Error('Đang thu, chưa phát chen được.');
    const { context } = this.capture;
    const request = {};
    this.interjections.add(request);
    try {
      await this._loadPitch(context);
    } catch (error) {
      this.interjections.delete(request);
      throw error;
    }
    if (this.capture.context !== context || !this.interjections.has(request)) return;

    const pitch = this.createWorkletNode(context, 'dora-pitch');
    pitch.port.postMessage({ semitones: VOICE_SEMITONES[voice] });
    const buffer = context.createBuffer(1, this.clip.samples.length, this.clip.rate);
    buffer.copyToChannel(this.clip.samples, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    const gain = context.createGain();
    source.connect(pitch);
    pitch.connect(gain);
    this.capture.attachSim(gain);
    const entry = this.log.start(VOICE_TAGS[voice], this.now());
    const finish = () => {
      if (!this.interjections.delete(request)) return;
      this.log.end(entry, this.now());
      pitch.port.postMessage({ end: true });
      gain.disconnect();
      this.onChange();
    };
    source.onended = () => setTimeout(finish, PITCH_TAIL_MS);
    request.stop = () => {
      fadeOut(context, gain, source);
      source.onended = null;
      setTimeout(finish, FADE_S * 1000);
    };
    source.start();
    this.onChange();
  }

  // ---- Household sounds ----------------------------------------------------------

  async catalogue() {
    if (!this.manifest) {
      const response = await this.fetchImpl(MANIFEST_URL);
      if (!response.ok) throw new Error('Không tải được danh sách âm giả lập.');
      this.manifest = (await response.json()).sounds;
    }
    return this.manifest;
  }

  async play({ id, level = 2, loop = false }) {
    this._requireMicrophone();
    const { context } = this.capture;
    this.stopSound(id);
    const request = {};
    this.requests.set(id, request);
    // Stopped or asked for again while the files were loading.
    const outdated = () => this.requests.get(id) !== request;
    let samples;
    try {
      samples = await this._samples(id, context);
    } catch (error) {
      if (outdated()) return;
      this.requests.delete(id);
      throw error;
    }
    if (outdated()) return;
    this.requests.delete(id);
    if (this.capture.context !== context) return;
    const sound = { level, loop, stop: () => {} };
    this.playing.set(id, sound);
    this._startSample(id, sound, samples, context);
    this.onChange();
  }

  _startSample(id, sound, samples, context) {
    const sample = samples[Math.floor(this.random() * samples.length)];
    const source = context.createBufferSource();
    source.buffer = sample.buffer;
    const gain = context.createGain();
    gain.gain.value =
      (this.voiceLevel() * LEVEL_RATIOS[sound.level]) / (sample.rms || 1);
    source.connect(gain);
    this.capture.attachSim(gain);
    if (sample.loopSeconds) {
      source.loop = true;
      source.loopStart = 0.2;
      source.loopEnd = 0.2 + sample.loopSeconds;
    }
    const entry = this.log.start(id, this.now());
    let again = null;
    source.onended = () => {
      this.log.end(entry, this.now());
      gain.disconnect();
      if (this.playing.get(id) !== sound) return;
      if (sound.loop) {
        const pause = 300 + this.random() * 900;
        again = setTimeout(
          () => this._startSample(id, sound, samples, context),
          pause
        );
        return;
      }
      this.playing.delete(id);
      this.onChange();
    };
    sound.stop = () => {
      clearTimeout(again);
      fadeOut(context, gain, source);
      this.log.end(entry, this.now() + FADE_S * 1000);
    };
    source.start();
  }

  async _samples(id, context) {
    const key = `${id}@${context.sampleRate}`;
    if (!this.buffers.has(key)) {
      const files = (await this.catalogue()).filter((sound) => sound.id === id);
      if (!files.length) throw new Error('Chưa có file cho âm này.');
      const samples = await Promise.all(
        files.map(async ({ file, loop_seconds: loopSeconds }) => {
          const response = await this.fetchImpl(`/static/audio/sim/${file}`);
          if (!response.ok) throw new Error('Không tải được âm giả lập.');
          const buffer = await context.decodeAudioData(await response.arrayBuffer());
          return { buffer, loopSeconds, rms: activeRms(buffer.getChannelData(0)) };
        })
      );
      this.buffers.set(key, samples);
    }
    return this.buffers.get(key);
  }

  stopSound(id) {
    this.requests.delete(id);
    const sound = this.playing.get(id);
    this.playing.delete(id);
    sound?.stop();
  }

  /** Every sound that plays, silent within 0.1 s. The chosen voice stays. */
  stopSounds() {
    this.requests.clear();
    for (const id of [...this.playing.keys()]) this.stopSound(id);
    for (const request of [...this.interjections]) {
      if (request.stop) request.stop();
      else this.interjections.delete(request);
    }
    this._endRecording(false);
    this.onChange();
  }

  /** Back to the real microphone and nothing else. */
  stopAll() {
    this.wantedVoice = 'off';
    // Going back to the plain voice needs no loading, so it cannot fail.
    this._applyVoice();
    this.stopSounds();
  }

  _requireMicrophone() {
    if (!this.capture.context || !this.canListen()) {
      throw new Error('Hãy bật micro ở trang trò chuyện trước.');
    }
  }
}

function fadeOut(context, gain, source) {
  try {
    const end = context.currentTime + FADE_S;
    gain.gain.setValueAtTime(gain.gain.value, context.currentTime);
    gain.gain.linearRampToValueAtTime(0, end);
    source.stop(end);
  } catch {
    // The context closed with the microphone; the sound is gone already.
  }
}
