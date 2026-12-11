import {
  downsampleTo16k,
  encodeWav16k,
  mergeFloat32Chunks
} from './wav.js';

export const VAD_DEFAULTS = Object.freeze({
  preRollMs: 350,
  minSpeechStartMs: 160,
  // A cough or speaker echo must not cut the companion off mid-reply.
  bargeInMinSpeechMs: 320,
  minUtteranceMs: 350,
  maxUtteranceMs: 45000
});

export class VadDetector {
  constructor(options = {}) {
    this.options = { ...VAD_DEFAULTS, ...options };
    this.noiseFloor = 0.006;
    this.smoothedRms = 0;
    this.reset();
  }

  reset() {
    this.state = 'listening';
    this.preRollChunks = [];
    this.preRollMs = 0;
    this.candidateChunks = [];
    this.speechCandidateMs = 0;
    this.utteranceChunks = [];
    this.speechDurationMs = 0;
    this.totalUtteranceMs = 0;
    this.silenceDurationMs = 0;
  }

  processFrame(rawFrame, sampleRate, options) {
    if (!rawFrame?.length) {
      return { ignored: true, level: 0, speaking: false };
    }

    const chunk = downsampleTo16k(rawFrame, sampleRate);
    if (!chunk.length) {
      return { ignored: true, level: 0, speaking: false };
    }

    const chunkMs = (chunk.length / 16000) * 1000;
    const rms = this._rms(chunk);
    this.smoothedRms = this.smoothedRms * 0.65 + rms * 0.35;
    const level = Math.min(
      100,
      Math.round((this.smoothedRms / 0.14) * 100)
    );

    if (options.blocked) {
      return { ignored: true, level, speaking: false };
    }

    const { startThreshold, continueThreshold } = this._thresholds(
      options.sensitivity
    );

    if (this.state === 'listening') {
      return this._processListening(
        chunk,
        chunkMs,
        startThreshold,
        options
      );
    }

    return this._processSpeaking(
      chunk,
      chunkMs,
      continueThreshold,
      options.silenceMs
    );
  }

  commit(force = false) {
    if (this.state !== 'speaking' && !force) return null;

    const chunks = this.utteranceChunks;
    const hasEnoughSpeech =
      this.speechDurationMs >= this.options.minUtteranceMs || force;
    this.reset();

    if (!chunks.length || !hasEnoughSpeech) return null;
    return encodeWav16k(mergeFloat32Chunks(chunks));
  }

  _processListening(chunk, chunkMs, startThreshold, options) {
    this.preRollChunks.push(chunk);
    this.preRollMs += chunkMs;
    while (
      this.preRollMs > this.options.preRollMs &&
      this.preRollChunks.length > 1
    ) {
      const removed = this.preRollChunks.shift();
      this.preRollMs -= (removed.length / 16000) * 1000;
    }

    if (this.smoothedRms > startThreshold) {
      this.speechCandidateMs += chunkMs;
      this.candidateChunks.push(chunk);

      const bargingIn = Boolean(options.isAISpeaking && options.allowBargeIn);
      const minStartMs = bargingIn
        ? this.options.bargeInMinSpeechMs
        : this.options.minSpeechStartMs;
      if (this.speechCandidateMs >= minStartMs) {
        this.state = 'speaking';
        this.utteranceChunks = [
          ...this.preRollChunks,
          ...this.candidateChunks
        ];
        this.speechDurationMs = this.speechCandidateMs;
        this.totalUtteranceMs = this.preRollMs + this.speechCandidateMs;
        this.silenceDurationMs = 0;
        this.preRollChunks = [];
        this.preRollMs = 0;
        this.candidateChunks = [];

        return {
          level: this._level(),
          speaking: true,
          speechStarted: true,
          bargeIn: bargingIn
        };
      }
    } else {
      this.noiseFloor = this.noiseFloor * 0.97 + this.smoothedRms * 0.03;
      this.speechCandidateMs = Math.max(
        0,
        this.speechCandidateMs - chunkMs * 1.5
      );
      if (this.speechCandidateMs === 0) this.candidateChunks = [];
    }

    return { level: this._level(), speaking: false };
  }

  _processSpeaking(chunk, chunkMs, continueThreshold, silenceMs) {
    this.utteranceChunks.push(chunk);
    this.totalUtteranceMs += chunkMs;

    if (this.smoothedRms > continueThreshold) {
      this.silenceDurationMs = 0;
      this.speechDurationMs += chunkMs;
    } else {
      this.silenceDurationMs += chunkMs;
    }

    if (
      this.silenceDurationMs >= silenceMs ||
      this.totalUtteranceMs >= this.options.maxUtteranceMs
    ) {
      const utteranceReady = this.commit();
      return {
        level: this._level(),
        speaking: false,
        utteranceReady,
        // Speech ended but was too short to send: callers must leave the
        // "speaking" UI state instead of waiting for a turn that never comes.
        speechDiscarded: !utteranceReady
      };
    }

    return { level: this._level(), speaking: true };
  }

  _thresholds(sensitivityValue) {
    const sensitivity = Number(sensitivityValue);
    const baseMinRms = 0.045 - sensitivity * 0.0038;
    return {
      startThreshold: Math.max(baseMinRms, this.noiseFloor * 2.6),
      continueThreshold: Math.max(baseMinRms * 0.65, this.noiseFloor * 1.8)
    };
  }

  _rms(samples) {
    let sumSquares = 0;
    for (let i = 0; i < samples.length; i++) {
      sumSquares += samples[i] * samples[i];
    }
    return Math.sqrt(sumSquares / samples.length);
  }

  _level() {
    return Math.min(
      100,
      Math.round((this.smoothedRms / 0.14) * 100)
    );
  }
}

