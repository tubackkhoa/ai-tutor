import assert from 'node:assert/strict';
import test from 'node:test';

import { VadDetector } from '../../static/js/audio/vad.js';

const frame = (amplitude, length = 160) =>
  new Float32Array(length).fill(amplitude);

const options = {
  sensitivity: 6,
  silenceMs: 600,
  isAISpeaking: false,
  allowBargeIn: false,
  blocked: false
};

test('VAD starts on speech and commits after trailing silence', () => {
  const vad = new VadDetector();
  let started = false;

  for (let i = 0; i < 50; i++) {
    const result = vad.processFrame(frame(0.2), 16000, options);
    started = started || Boolean(result.speechStarted);
  }
  assert.equal(started, true);
  assert.equal(vad.state, 'speaking');

  let utterance = null;
  for (let i = 0; i < 100; i++) {
    const result = vad.processFrame(frame(0), 16000, options);
    utterance = result.utteranceReady || utterance;
  }

  assert.ok(utterance instanceof ArrayBuffer);
  assert.equal(vad.state, 'listening');
});

test('VAD reports barge-in when enabled during AI speech', () => {
  const vad = new VadDetector();
  let bargeIn = false;

  for (let i = 0; i < 30; i++) {
    const result = vad.processFrame(frame(0.2), 16000, {
      ...options,
      isAISpeaking: true,
      allowBargeIn: true
    });
    bargeIn = bargeIn || Boolean(result.bargeIn);
  }

  assert.equal(bargeIn, true);
});

