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

  // 400 ms of speech: past the longer barge-in onset (bargeInMinSpeechMs).
  for (let i = 0; i < 40; i++) {
    const result = vad.processFrame(frame(0.2), 16000, {
      ...options,
      isAISpeaking: true,
      allowBargeIn: true
    });
    bargeIn = bargeIn || Boolean(result.bargeIn);
  }

  assert.equal(bargeIn, true);
});


test('VAD reports a discarded utterance when speech is too short', () => {
  const vad = new VadDetector();
  let discarded = false;
  let utterance = null;

  // ~200 ms of sound: long enough to start, shorter than minUtteranceMs.
  for (let i = 0; i < 20; i++) {
    vad.processFrame(frame(0.2), 16000, options);
  }
  for (let i = 0; i < 100; i++) {
    const result = vad.processFrame(frame(0), 16000, options);
    discarded = discarded || Boolean(result.speechDiscarded);
    utterance = result.utteranceReady || utterance;
  }

  assert.equal(utterance, null);
  assert.equal(discarded, true);
  assert.equal(vad.state, 'listening');
});

test('VAD needs a longer onset before barging in on AI speech', () => {
  const bargeOptions = { ...options, isAISpeaking: true, allowBargeIn: true };
  const vad = new VadDetector();
  let started = false;

  // ~200 ms of loud sound would start a normal turn, but not a barge-in.
  for (let i = 0; i < 20; i++) {
    const result = vad.processFrame(frame(0.2), 16000, bargeOptions);
    started = started || Boolean(result.speechStarted);
  }
  assert.equal(started, false);

  const normal = new VadDetector();
  for (let i = 0; i < 20; i++) {
    const result = normal.processFrame(frame(0.2), 16000, options);
    started = started || Boolean(result.speechStarted);
  }
  assert.equal(started, true);
});
