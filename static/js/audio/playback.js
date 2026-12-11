export class PcmPlayback {
  constructor({ onProgress = () => {}, onEnded = () => {} } = {}) {
    this.onProgress = onProgress;
    this.onEnded = onEnded;
    this.context = null;
    this.unlockPromise = null;
    this.nextStartTime = 0;
    this.activeSources = new Set();
    this.sampleRate = 24000;
    this.totalDuration = 0;
    this.playedDuration = 0;
    this.finished = false;
    this.completionNotified = false;
    this.started = false;
    this.completionTimer = null;
  }

  unlockFromGesture() {
    try {
      const context = this._ensureContext();
      if (context.state !== 'running') {
        this.unlockPromise = context.resume().catch((error) => {
          console.warn('Could not unlock TTS audio yet:', error);
        });
      }
    } catch (error) {
      console.warn('TTS audio is unavailable:', error);
    }
  }

  async start(sampleRate) {
    this.stop(false);
    const context = this._ensureContext();
    if (context.state !== 'running') {
      await context.resume();
    }
    if (context.state !== 'running') {
      throw new Error(
        'Chromium đang chặn phát âm thanh. Hãy chạm nút micro rồi thử lại.'
      );
    }

    this.sampleRate = sampleRate || 24000;
    this.nextStartTime = context.currentTime + 0.08;
    this.totalDuration = 0;
    this.playedDuration = 0;
    this.finished = false;
    this.completionNotified = false;
    this.started = true;
    this.onProgress(0);
  }

  async playChunk(arrayBuffer) {
    if (!this.context || this.context.state === 'closed') return;
    if (this.context.state !== 'running') {
      try {
        await this.context.resume();
      } catch (error) {
        console.warn('Could not resume TTS playback:', error);
        return;
      }
    }
    if (this.context.state !== 'running') return;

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
    source.connect(this.context.destination);

    const now = this.context.currentTime;
    const startAt = Math.max(this.nextStartTime, now + 0.02);
    source.start(startAt);
    this.nextStartTime = startAt + audioBuffer.duration;
    this.totalDuration += audioBuffer.duration;
    this.activeSources.add(source);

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

  stop(closeContext = false, notify = false) {
    this.activeSources.forEach((source) => {
      try {
        source.stop();
      } catch (_) {}
    });
    this.activeSources.clear();
    this.finished = false;
    this.started = false;
    clearTimeout(this.completionTimer);
    this.completionTimer = null;
    this.totalDuration = 0;
    this.playedDuration = 0;
    this.onProgress(0);

    if (closeContext && this.context) {
      this.context.close().catch(() => {});
      this.context = null;
    }
    if (notify) this.onEnded();
  }

  async resumeIfSuspended() {
    if (this.context?.state === 'suspended') {
      await this.context.resume();
    }
  }

  get isPlaying() {
    return this.activeSources.size > 0;
  }

  _ensureContext() {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) {
      throw new Error('Trình duyệt không hỗ trợ Web Audio API.');
    }
    if (!this.context || this.context.state === 'closed') {
      this.context = new AudioContext();
    }
    return this.context;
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
    if (!this.context || this.completionNotified) return;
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

