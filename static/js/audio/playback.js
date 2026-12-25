// RMS of clear speech; louder counts as a fully open mouth.
const FULL_LEVEL_RMS = 0.18;
// A louder or calmer voice comes gradually.
const BOOST_SECONDS = 2;

// Straight up to 0.7, then bent, so that a raised peak never crackles.
const SOFT_LIMIT = Float32Array.from({ length: 1025 }, (_, index) => {
  const value = index / 512 - 1;
  const size = Math.abs(value);
  return size <= 0.7
    ? value
    : Math.sign(value) * (0.7 + 0.3 * Math.tanh((size - 0.7) / 0.3));
});

export class PcmPlayback {
  constructor({ onProgress = () => {}, onEnded = () => {} } = {}) {
    this.onProgress = onProgress;
    this.onEnded = onEnded;
    this.context = null;
    this.analyser = null;
    this.levelSamples = null;
    this.boostNode = null;
    this.boostDb = 0;
    this.unlockPromise = null;
    this.nextStartTime = 0;
    // source -> { startAt, duration } of each chunk not yet played out.
    this.activeSources = new Map();
    this.sampleRate = 24000;
    this.totalDuration = 0;
    this.playedDuration = 0;
    this.finished = false;
    this.completionNotified = false;
    this.started = false;
    this.paused = false;
    // Changes on every start and stop, so work that waited for the audio
    // device can tell that its reply is gone.
    this.generation = 0;
    this.completionTimer = null;
  }

  unlockFromGesture() {
    try {
      const context = this._ensureContext();
      if (!this.paused && context.state !== 'running') {
        this.unlockPromise = context.resume().catch((error) => {
          console.warn('Could not unlock TTS audio yet:', error);
        });
      }
    } catch (error) {
      console.warn('TTS audio is unavailable:', error);
    }
  }

  // False when the reply was stopped while the audio device was starting.
  async start(sampleRate) {
    this._clear();
    const generation = this.generation;
    const context = this._ensureContext();
    if (!this.paused) {
      // Always asked for: just after suspend() the state still says "running".
      await context.resume();
      if (generation !== this.generation) return false;
      if (!this.paused && context.state !== 'running') {
        throw new Error(
          'Chromium đang chặn phát âm thanh. Hãy chạm nút micro rồi thử lại.'
        );
      }
    }

    this.sampleRate = sampleRate || 24000;
    this.nextStartTime = context.currentTime + 0.08;
    this.completionNotified = false;
    this.started = true;
    return true;
  }

  async playChunk(arrayBuffer) {
    if (!this.context || this.context.state === 'closed') return;
    if (!this.paused && this.context.state !== 'running') {
      const generation = this.generation;
      try {
        await this.context.resume();
      } catch (error) {
        console.warn('Could not resume TTS playback:', error);
        return;
      }
      if (generation !== this.generation) return;
    }
    if (!this.paused && this.context.state !== 'running') return;

    const pcm16 = new Int16Array(arrayBuffer);
    if (!pcm16.length) return;

    const audioBuffer = this.context.createBuffer(
      1,
      pcm16.length,
      this.sampleRate
    );
    const channel = audioBuffer.getChannelData(0);
    for (let i = 0; i < pcm16.length; i++) {
      channel[i] = pcm16[i] / 32768;
    }

    const source = this.context.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(this._output());

    const now = this.context.currentTime;
    const startAt = Math.max(this.nextStartTime, now + 0.02);
    source.start(startAt);
    this.nextStartTime = startAt + audioBuffer.duration;
    this.totalDuration += audioBuffer.duration;
    this.activeSources.set(source, {
      startAt,
      duration: audioBuffer.duration
    });

    source.onended = () => {
      this.activeSources.delete(source);
      this.playedDuration += audioBuffer.duration;
      this.onProgress(this._progress());
      this._checkComplete();
    };

    this.onProgress(this._progress());
  }

  markStreamFinished() {
    this.finished = true;
    this._checkComplete();
    this._armCompletionFallback();
  }

  // Silence at once, and reversible: the context clock stands still, so chunks
  // that arrive meanwhile keep their place. Also valid before the first chunk:
  // a reply that starts while someone is speaking waits for them.
  pause() {
    if (this.paused) return;
    this.paused = true;
    clearTimeout(this.completionTimer);
    if (this.context && this.context.state !== 'closed') {
      this.context.suspend().catch(() => {});
    }
  }

  async resumeFromPause() {
    if (!this.paused) return;
    this.paused = false;
    if (!this.started || !this.context) return;
    const generation = this.generation;
    await this.context.resume();
    if (generation !== this.generation || this.paused) return;
    if (this.finished) this._armCompletionFallback();
  }

  stop(closeContext = false, notify = false) {
    this._clear();
    this.paused = false;

    if (closeContext && this.context) {
      this.context.close().catch(() => {});
      this.context = null;
      this.analyser = null;
      this.boostNode = null;
    }
    if (notify) this.onEnded();
  }

  async resumeIfSuspended() {
    if (!this.paused && this.context?.state === 'suspended') {
      await this.context.resume();
    }
  }

  get isPlaying() {
    return this.activeSources.size > 0;
  }

  // Seconds of the reply that reached the loudspeaker, to the current sample.
  get playedSeconds() {
    let seconds = this.playedDuration;
    const now = this.context?.currentTime ?? 0;
    this.activeSources.forEach(({ startAt, duration }) => {
      seconds += Math.min(duration, Math.max(0, now - startAt));
    });
    return seconds;
  }

  // Loudness 0..1 of what is being heard now, for the mouth of the face.
  level() {
    if (!this.analyser || this.paused || !this.isPlaying) return 0;
    this.levelSamples ||= new Float32Array(this.analyser.fftSize);
    this.analyser.getFloatTimeDomainData(this.levelSamples);
    let sum = 0;
    for (const value of this.levelSamples) sum += value * value;
    const rms = Math.sqrt(sum / this.levelSamples.length);
    return Math.min(1, rms / FULL_LEVEL_RMS);
  }

  // Forgets the reply but not a pause, which belongs to whoever is speaking.
  _clear() {
    this.generation++;
    this.activeSources.forEach((_, source) => {
      // A late "ended" would be counted as progress of the next reply.
      source.onended = null;
      try {
        source.stop();
      } catch (_) {}
      source.disconnect?.();
    });
    this.activeSources.clear();
    this.finished = false;
    this.started = false;
    clearTimeout(this.completionTimer);
    this.completionTimer = null;
    this.totalDuration = 0;
    this.playedDuration = 0;
    this.onProgress(0);
  }

  _ensureContext() {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) {
      throw new Error('Trình duyệt không hỗ trợ Web Audio API.');
    }
    if (!this.context || this.context.state === 'closed') {
      this.context = new AudioContext();
      this.analyser = null;
      this.boostNode = null;
      if (this.paused) this.context.suspend().catch(() => {});
    }
    return this.context;
  }

  _output() {
    if (!this.analyser && this.context.createAnalyser) {
      this.analyser = this.context.createAnalyser();
      this.analyser.fftSize = 512;
      this.analyser.connect(this._loudness());
    }
    return this.analyser || this.context.destination;
  }

  // Louder than the volume the user chose, in a noisy room.
  setBoost(db) {
    if (db === this.boostDb) return;
    this.boostDb = db;
    if (!this.boostNode) return;
    const { gain } = this.boostNode.gain;
    const now = this.context.currentTime;
    gain.cancelScheduledValues(now);
    gain.setValueAtTime(gain.value, now);
    gain.linearRampToValueAtTime(10 ** (db / 20), now + BOOST_SECONDS);
    this.boostNode.limiter.curve = SOFT_LIMIT;
  }

  // After the analyser, so that the mouth moves the same at any loudness.
  _loudness() {
    const gain = this.context.createGain();
    const limiter = this.context.createWaveShaper();
    gain.gain.value = 10 ** (this.boostDb / 20);
    limiter.curve = this.boostDb ? SOFT_LIMIT : null;
    gain.connect(limiter);
    limiter.connect(this.context.destination);
    this.boostNode = { gain, limiter };
    return gain;
  }

  _progress() {
    if (!this.totalDuration) return 0;
    return Math.min(100, (this.playedDuration / this.totalDuration) * 100);
  }

  _checkComplete() {
    if (
      !this.finished ||
      this.activeSources.size > 0 ||
      this.completionNotified
    ) {
      return;
    }
    this.completionNotified = true;
    this.onProgress(100);
    this.onEnded();
  }

  _armCompletionFallback() {
    clearTimeout(this.completionTimer);
    // The clock stands still in a pause; resumeFromPause arms this again.
    if (!this.context || this.completionNotified || this.paused) return;
    const remainingMs = Math.max(
      500,
      (this.nextStartTime - this.context.currentTime) * 1000 + 250
    );
    this.completionTimer = setTimeout(() => {
      this.completionTimer = null;
      if (this.finished && !this.completionNotified) {
        this.activeSources.clear();
        this.playedDuration = this.totalDuration;
        this._checkComplete();
      }
    }, remainingMs);
  }
}
