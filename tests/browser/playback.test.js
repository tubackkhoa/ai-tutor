import assert from 'node:assert/strict';
import test from 'node:test';

import { PcmPlayback } from '../../static/js/audio/playback.js';

class FakeSource {
  connect() {}
  start() {}
  stop() {}
}

class FakeContext {
  constructor() {
    this.state = 'running';
    this.currentTime = 0;
    this.destination = {};
  }

  createBuffer(channels, length, sampleRate) {
    return {
      duration: length / sampleRate,
      getChannelData: () => new Float32Array(length)
    };
  }

  createBufferSource() {
    return new FakeSource();
  }

  resume() {
    this.state = 'running';
    return Promise.resolve();
  }

  close() {
    this.state = 'closed';
    return Promise.resolve();
  }
}

test('playback completion fallback releases the microphone if onended is missed', async () => {
  const originalWindow = globalThis.window;
  const originalSetTimeout = globalThis.setTimeout;
  let fallback = null;
  let ended = 0;

  globalThis.window = {
    AudioContext: FakeContext
  };
  globalThis.setTimeout = (callback) => {
    fallback = callback;
    return 1;
  };

  try {
    const playback = new PcmPlayback({ onEnded: () => ended++ });
    await playback.start(22050);
    await playback.playChunk(new Int16Array([0, 100, -100, 0]).buffer);
    playback.markStreamFinished();

    assert.equal(ended, 0);
    assert.equal(typeof fallback, 'function');
    fallback();
    assert.equal(ended, 1);
  } finally {
    globalThis.window = originalWindow;
    globalThis.setTimeout = originalSetTimeout;
  }
});
