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

class ClockContext extends FakeContext {
  constructor() {
    super();
    this.sources = [];
  }

  createBufferSource() {
    const source = {
      connect() {},
      disconnect() {},
      stop() {},
      start(at) {
        this.startAt = at;
      }
    };
    this.sources.push(source);
    return source;
  }

  suspend() {
    this.state = 'suspended';
    return Promise.resolve();
  }
}

async function withPlayback(run) {
  const originalWindow = globalThis.window;
  globalThis.window = { AudioContext: ClockContext };
  let ended = 0;
  const playback = new PcmPlayback({ onEnded: () => ended++ });
  try {
    await run(playback, () => ended);
  } finally {
    playback.stop();
    globalThis.window = originalWindow;
  }
}

const second = () => new Int16Array(1000).fill(100).buffer;

test('a pause keeps the schedule and the reply goes on where it stopped', () =>
  withPlayback(async (playback, ended) => {
    await playback.start(1000);
    const { context } = playback;
    await playback.playChunk(second());
    context.currentTime = 0.58;
    playback.pause();
    assert.equal(context.state, 'suspended');
    assert.ok(Math.abs(playback.playedSeconds - 0.5) < 1e-9);

    // A chunk that arrives in the pause follows the first one without a gap.
    await playback.playChunk(second());
    playback.markStreamFinished();
    assert.equal(context.state, 'suspended');
    assert.ok(Math.abs(context.sources[1].startAt - 1.08) < 1e-9);
    assert.equal(playback.completionTimer, null);
    assert.equal(playback.level(), 0);

    await playback.resumeIfSuspended();
    assert.equal(context.state, 'suspended', 'returning to the page keeps it');

    await playback.resumeFromPause();
    assert.equal(context.state, 'running');
    assert.equal(ended(), 0);
    context.sources.forEach((source) => source.onended());
    assert.equal(ended(), 1);
  }));

test('a reply that starts during a pause waits for its end', () =>
  withPlayback(async (playback) => {
    await playback.start(1000);
    playback.stop();
    playback.pause();
    assert.equal(await playback.start(1000), true);
    await playback.playChunk(second());
    assert.equal(playback.context.state, 'suspended');
    assert.equal(playback.isPlaying, true);
    await playback.resumeFromPause();
    assert.equal(playback.context.state, 'running');
  }));

test('stopping a paused reply frees the next one', () =>
  withPlayback(async (playback) => {
    await playback.start(1000);
    await playback.playChunk(second());
    const [old] = playback.context.sources;
    playback.pause();
    playback.stop();
    assert.equal(old.onended, null);
    await playback.start(1000);
    assert.equal(playback.context.state, 'running');
    assert.equal(playback.playedSeconds, 0);
  }));

test('a reply stopped while the device starts never begins', () =>
  withPlayback(async (playback) => {
    const starting = playback.start(1000);
    playback.stop();
    assert.equal(await starting, false);
    assert.equal(playback.started, false);
  }));

test('a noisy room raises the voice by 3 dB over two seconds, and back', async () => {
  const originalWindow = globalThis.window;
  const node = () => ({ connect() {} });
  const ramps = [];
  const limiter = { ...node(), curve: null };
  class Context extends FakeContext {
    createAnalyser() {
      return node();
    }

    createWaveShaper() {
      return limiter;
    }

    createGain() {
      const gain = {
        value: 1,
        cancelScheduledValues() {},
        setValueAtTime() {},
        linearRampToValueAtTime: (value, at) => ramps.push([value.toFixed(2), at])
      };
      return { ...node(), gain };
    }
  }
  globalThis.window = { AudioContext: Context };
  try {
    const playback = new PcmPlayback();
    await playback.start(24000);
    await playback.playChunk(new Int16Array(2400).buffer);
    assert.equal(limiter.curve, null);
    playback.setBoost(3);
    playback.setBoost(3);
    playback.setBoost(0);
    assert.deepEqual(ramps, [['1.41', 2], ['1.00', 2]]);
    playback.stop(true);
  } finally {
    globalThis.window = originalWindow;
  }
});
