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

function speakThenPause(vad, { speechFrames = 50, silenceFrames = 0, opts = options }) {
  const results = [];
  for (let i = 0; i < speechFrames; i++) {
    results.push(vad.processFrame(frame(0.2), 16000, opts));
  }
  for (let i = 0; i < silenceFrames; i++) {
    results.push(vad.processFrame(frame(0), 16000, opts));
  }
  return results;
}

const longSilence = { ...options, silenceMs: 1000 };

test('VAD prefetches the utterance once the speaker pauses', () => {
  const vad = new VadDetector({ prefetchSilenceMs: 350 });
  // 10 ms frames: 500 ms of speech, then 450 ms of silence (the level
  // meter takes ~70 ms to fall below the speech threshold).
  const results = speakThenPause(vad, { silenceFrames: 45, opts: longSilence });
  const prefetches = results.filter((result) => result.prefetch);

  assert.equal(prefetches.length, 1);
  assert.ok(prefetches[0].prefetch instanceof ArrayBuffer);
  assert.equal(vad.state, 'speaking');
});

test('VAD cancels the prefetch when speech resumes', () => {
  const vad = new VadDetector({ prefetchSilenceMs: 350 });
  speakThenPause(vad, { silenceFrames: 45, opts: longSilence });
  const resumed = speakThenPause(vad, { speechFrames: 5, opts: longSilence });

  assert.equal(resumed.some((result) => result.prefetchCancelled), true);
});

test('VAD marks the final utterance as matching the last prefetch', () => {
  const vad = new VadDetector({ prefetchSilenceMs: 350 });
  const results = speakThenPause(vad, { silenceFrames: 110, opts: longSilence });
  const ready = results.find((result) => result.utteranceReady);

  assert.ok(ready);
  assert.equal(ready.prefetchValid, true);
});

test('VAD final utterance after resumed speech has no valid prefetch', () => {
  const vad = new VadDetector({ prefetchSilenceMs: 350 });
  speakThenPause(vad, { silenceFrames: 45, opts: longSilence });
  speakThenPause(vad, { speechFrames: 20, opts: longSilence });
  // End by the length limit while still speaking: nothing was prefetched.
  const capped = new VadDetector({ prefetchSilenceMs: 350, maxUtteranceMs: 600 });
  const results = speakThenPause(capped, { speechFrames: 80, opts: longSilence });
  const ready = results.find((result) => result.utteranceReady);

  assert.ok(ready);
  assert.equal(ready.prefetchValid, false);
});

test('VAD skips prefetching when the end-of-speech silence is too short to gain', () => {
  const vad = new VadDetector({ prefetchSilenceMs: 350 });
  const results = speakThenPause(vad, {
    silenceFrames: 100,
    opts: { ...options, silenceMs: 500 }
  });

  assert.equal(results.some((result) => result.prefetch), false);
});

test('steady loud noise is dropped instead of being recorded for 45 s or sent', () => {
  const vad = new VadDetector();
  let endedAtMs = null;

  for (let i = 0; i < 1000 && endedAtMs === null; i++) {
    const result = vad.processFrame(frame(0.08), 16000, options);
    assert.ok(!result.utteranceReady);
    if (result.speechDiscarded) endedAtMs = i * 10;
  }

  assert.ok(endedAtMs !== null && endedAtMs < 4000);
});

test('a voice over loud steady noise still starts and ends a turn', () => {
  const vad = new VadDetector();
  for (let i = 0; i < 400; i++) vad.processFrame(frame(0.05), 16000, options);
  assert.equal(vad.state, 'listening');

  let started = false;
  let ready = false;
  for (let i = 0; i < 150; i++) {
    const result = vad.processFrame(frame(0.12), 16000, options);
    started ||= Boolean(result.speechStarted);
  }
  for (let i = 0; i < 100; i++) {
    const result = vad.processFrame(frame(0.05), 16000, options);
    ready ||= Boolean(result.utteranceReady);
  }

  assert.ok(started && ready);
});
