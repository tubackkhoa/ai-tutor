import assert from 'node:assert/strict';
import test from 'node:test';

import { MicrophoneCapture } from '../../static/js/audio/capture.js';

test('a frame that arrives after the microphone stopped is dropped', async () => {
  globalThis.AudioWorkletNode = class {
    port = {};
    connect() {}
    disconnect() {}
  };
  const frames = [];
  const capture = new MicrophoneCapture((_frame, rate) => frames.push(rate));
  const node = { connect() {}, disconnect() {} };
  capture.context = {
    sampleRate: 16000,
    audioWorklet: { addModule: async () => {} },
    close: async () => {}
  };
  capture.inputBus = node;
  capture.gainNode = node;
  assert.equal(await capture._attachWorklet(), true);
  const { port } = capture.workletNode;
  port.onmessage({ data: new Float32Array(1) });
  capture.stop();
  port.onmessage({ data: new Float32Array(1) });
  assert.deepEqual(frames, [16000]);
  delete globalThis.AudioWorkletNode;
});
