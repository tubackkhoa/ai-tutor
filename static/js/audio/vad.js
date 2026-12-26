import {
  downsampleTo16k,
  encodeWav16k,
  mergeFloat32Chunks
} from './wav.js';

export const VAD_DEFAULTS = Object.freeze({
  preRollMs: 350,
  minSpeechStartMs: 160,
  // Interrupting only pauses the reply, which a cough gets back, so it can
  // start as early as a normal turn.
  bargeInMinSpeechMs: 160,
  minUtteranceMs: 350,
  maxUtteranceMs: 45000,
  // After this much silence the utterance so far is sent for early speech
  // recognition; the turn is committed only when the full end-of-speech
  // silence passes, or dropped if the speaker goes on.
  prefetchSilenceMs: 350,
  // Prefetching only pays off when it starts well before the turn ends.
  prefetchMinGainMs: 200,
  // Speech dips between words; sound that never dips for this long is
  // background noise, whatever its level.
  steadyNoiseMs: 2000,
  // A background louder than this makes loudness a poor judge of speech; the
  // voice model decides there when it can.
  loudRoomRms: 0.015,
  // Quieter than any speech.
  soundRms: 0.008,
  // The voice model still says "voice" for this long after the last one.
  speechHoldMs: 384,
  // Loud for this long without any voice: barking, birds, a machine.
  voicelessMs: 3000,
  // Singing is a voice too. What tells it from the person talking to DORA is
  // that the person is louder: a voice pauses DORA's reply only this much above
  // the background, and one that stays below this share of the utterance's
  // loudest moment is the background again.
  overBackground: 1.4,
  backAtBackground: 0.4,
  softVoiceSilence: 0.7,
  loudnessMs: 120,
  backgroundMs: 2000,
  forgetBackgroundMs: 10000
});

export class VadDetector {
  constructor(options = {}) {
    this.options = { ...VAD_DEFAULTS, ...options };
    this.noiseFloor = 0.006;
    this.smoothedRms = 0;
    this.lastRms = null;
    // Loudness over a syllable, and that of what sings on after the speaker.
    this.loudness = 0;
    this.background = 0;
    this.quietMs = Infinity;
    this.reset();
  }

  reset() {
    this.state = 'listening';
    this.preRollChunks = [];
    this.preRollMs = 0;
    this.speechCandidateMs = 0;
    this.utteranceChunks = [];
    this.speechDurationMs = 0;
    this.totalUtteranceMs = 0;
    this.silenceDurationMs = 0;
    this.prefetchPending = false;
    this.recentLevels = [];
    this.recentLevelsMs = 0;
    this.utteranceFloor = 0;
    this.utterancePeak = 0;
    this.voiceHeard = false;
    this.loudestMoment = 0;
    this.quietestMoment = Infinity;
    this.afterVoice = { ms: 0, sum: 0 };
  }

  // Something to hear now or a moment ago, a voice or not.
  get hearsSound() {
    return this.state === 'speaking' || this.loudRoom || this.quietMs < 1000;
  }

  get loudRoom() {
    return (
      Math.max(this.noiseFloor, this.utteranceFloor) > this.options.loudRoomRms
    );
  }

  // options.speech: true for a voice, false for none, null or absent when the
  // voice model cannot tell.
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
    this.lastRms = rms;
    this.loudness +=
      (rms - this.loudness) * Math.min(1, chunkMs / this.options.loudnessMs);
    this.quietMs = rms > this.options.soundRms ? 0 : this.quietMs + chunkMs;
    const level = Math.min(
      100,
      Math.round((this.smoothedRms / 0.14) * 100)
    );

    if (options.blocked) {
      return { ignored: true, level, speaking: false };
    }

    let { startThreshold, continueThreshold } = this._thresholds(
      options.sensitivity
    );
    if (options.speech === false) {
      if (this.loudRoom) startThreshold = Infinity;
      // Once the model knew this voice, its "none" ends the utterance even
      // while a dog goes on barking.
      if (this.loudRoom || this.voiceHeard) continueThreshold = Infinity;
    } else if (options.speech && this.loudRoom) {
      startThreshold = 0;
      continueThreshold = 0;
    }
    if (options.speech && this._isBackground(options.isAISpeaking)) {
      if (this.state === 'listening') startThreshold = Infinity;
      else continueThreshold = Infinity;
    }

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
      options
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
    // Holds the quiet before the onset and the onset itself, each sample once.
    this.preRollChunks.push(chunk);
    this.preRollMs += chunkMs;
    this._trackBackground(chunkMs, options.speech);
    while (
      this.preRollMs > this.options.preRollMs + this.speechCandidateMs &&
      this.preRollChunks.length > 1
    ) {
      const removed = this.preRollChunks.shift();
      this.preRollMs -= (removed.length / 16000) * 1000;
    }

    if (this.smoothedRms > startThreshold) {
      this.speechCandidateMs += chunkMs;

      const bargingIn = Boolean(options.isAISpeaking && options.allowBargeIn);
      const minStartMs = bargingIn
        ? this.options.bargeInMinSpeechMs
        : this.options.minSpeechStartMs;
      if (bargingIn && options.speech === false) {
        // Loud, but not a voice: wait, and start at once when one joins in.
        this.speechCandidateMs = Math.min(this.speechCandidateMs, minStartMs);
        return { level: this._level(), speaking: false };
      }
      if (this.speechCandidateMs >= minStartMs) {
        this.state = 'speaking';
        this.utteranceChunks = this.preRollChunks;
        this.speechDurationMs = this.speechCandidateMs;
        this.totalUtteranceMs = this.preRollMs;
        this.silenceDurationMs = 0;
        this.preRollChunks = [];
        this.preRollMs = 0;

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
    }

    return { level: this._level(), speaking: false };
  }

  _processSpeaking(chunk, chunkMs, continueThreshold, { silenceMs, speech }) {
    if (speech) this.voiceHeard = true;
    this.utteranceChunks.push(chunk);
    this.totalUtteranceMs += chunkMs;
    this._trackSteadyNoise(chunkMs);
    this._trackLoudness(chunkMs);
    let prefetch = null;
    let prefetchCancelled = false;

    if (this.smoothedRms > continueThreshold) {
      this.silenceDurationMs = 0;
      this.speechDurationMs += chunkMs;
      if (this.prefetchPending) {
        this.prefetchPending = false;
        prefetchCancelled = true;
      }
    } else {
      if (
        this.silenceDurationMs === 0 &&
        speech === false &&
        continueThreshold === Infinity
      ) {
        this.silenceDurationMs = this.options.speechHoldMs;
      }
      // A voice that goes on softly may still be the speaker's: wait longer.
      const softVoice = speech && continueThreshold === Infinity;
      this.silenceDurationMs +=
        chunkMs * (softVoice ? this.options.softVoiceSilence : 1);
      if (this._shouldPrefetch(silenceMs)) {
        this.prefetchPending = true;
        prefetch = encodeWav16k(mergeFloat32Chunks(this.utteranceChunks));
      }
    }

    if (
      speech === false &&
      !this.voiceHeard &&
      this.totalUtteranceMs >= this.options.voicelessMs
    ) {
      this._dropNoise();
      return { level: this._level(), speaking: false, speechDiscarded: true };
    }

    if (
      this.silenceDurationMs >= silenceMs ||
      this.totalUtteranceMs >= this.options.maxUtteranceMs
    ) {
      // Only silence followed the prefetch, so it holds the whole utterance.
      const prefetchValid = this.prefetchPending;
      // Raised noise (a fan, a crowd) stays after the words end.
      if (this.utteranceFloor > this.noiseFloor) {
        this.noiseFloor = this.utteranceFloor;
      }
      // Nothing ever rose above that noise: nobody spoke.
      const onlyNoise =
        !this.voiceHeard &&
        this.utterancePeak < this.utteranceFloor * 1.35;
      if (this.afterVoice.ms) {
        this.background = this.afterVoice.sum / this.afterVoice.ms;
      }
      const utteranceReady = onlyNoise ? null : this.commit();
      if (onlyNoise) this.reset();
      return {
        level: this._level(),
        speaking: false,
        utteranceReady,
        prefetchValid: Boolean(utteranceReady) && prefetchValid,
        // Speech ended but was too short to send: callers must leave the
        // "speaking" UI state instead of waiting for a turn that never comes.
        speechDiscarded: !utteranceReady
      };
    }

    const result = { level: this._level(), speaking: true };
    if (prefetch) result.prefetch = prefetch;
    if (prefetchCancelled) result.prefetchCancelled = true;
    return result;
  }

  // Back to listening, with the last moments kept in case a word just began.
  _dropNoise() {
    const kept = [];
    let keptMs = 0;
    while (this.utteranceChunks.length && keptMs < this.options.preRollMs) {
      const chunk = this.utteranceChunks.pop();
      kept.unshift(chunk);
      keptMs += (chunk.length / 16000) * 1000;
    }
    this.reset();
    this.preRollChunks = kept;
    this.preRollMs = keptMs;
  }

  _shouldPrefetch(silenceMs) {
    const { prefetchSilenceMs, prefetchMinGainMs, minUtteranceMs } =
      this.options;
    return (
      !this.prefetchPending &&
      prefetchSilenceMs > 0 &&
      silenceMs - prefetchSilenceMs >= prefetchMinGainMs &&
      this.silenceDurationMs >= prefetchSilenceMs &&
      this.speechDurationMs >= minUtteranceMs
    );
  }

  // A voice no louder than what was there all along: somebody singing in the
  // background, not the person who talks to DORA.
  _isBackground(interrupting) {
    const { soundRms, overBackground, backAtBackground } = this.options;
    if (this.state === 'listening') {
      return (
        interrupting &&
        this.background > soundRms &&
        this.loudness < this.background * overBackground
      );
    }
    // Pauses of someone speaking in a quiet room are silent.
    return (
      this.quietestMoment > soundRms &&
      this.loudness < this.loudestMoment * backAtBackground
    );
  }

  // Without a voice it is slowly forgotten: a song has breaks, but a bark says
  // nothing about how loud a voice must be.
  _trackBackground(chunkMs, speech) {
    const { backgroundMs, forgetBackgroundMs } = this.options;
    const [target, ms] = speech
      ? [this.loudness, backgroundMs]
      : [0, forgetBackgroundMs];
    this.background += (target - this.background) * Math.min(1, chunkMs / ms);
  }

  _trackLoudness(chunkMs) {
    this.loudestMoment = Math.max(this.loudestMoment, this.loudness);
    this.quietestMoment = Math.min(this.quietestMoment, this.loudness);
    if (this.silenceDurationMs > 0) {
      this.afterVoice.ms += chunkMs;
      this.afterVoice.sum += this.loudness * chunkMs;
    } else if (this.afterVoice.ms) {
      this.afterVoice = { ms: 0, sum: 0 };
    }
  }

  _trackSteadyNoise(chunkMs) {
    this.utterancePeak = Math.max(this.utterancePeak, this.smoothedRms);
    this.recentLevels.push({ level: this.smoothedRms, ms: chunkMs });
    this.recentLevelsMs += chunkMs;
    while (this.recentLevelsMs - this.recentLevels[0].ms >= this.options.steadyNoiseMs) {
      this.recentLevelsMs -= this.recentLevels.shift().ms;
    }
    this.utteranceFloor =
      this.recentLevelsMs >= this.options.steadyNoiseMs
        ? Math.min(...this.recentLevels.map((entry) => entry.level))
        : 0;
  }

  _thresholds(sensitivityValue) {
    const sensitivity = Number(sensitivityValue);
    const baseMinRms = 0.045 - sensitivity * 0.0038;
    // In a loud room a voice is only somewhat louder than the background, so
    // the usual margins would never let it through.
    const floor = Math.max(this.noiseFloor, this.utteranceFloor);
    const loudRoom = floor > this.options.loudRoomRms;
    return {
      startThreshold: Math.max(baseMinRms, this.noiseFloor * (loudRoom ? 1.6 : 2.6)),
      continueThreshold: Math.max(baseMinRms * 0.65, floor * (loudRoom ? 1.35 : 1.8))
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

