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

test('VAD reports an interruption within 200 ms of speech, not after a click', () => {
  const bargeOptions = { ...options, isAISpeaking: true, allowBargeIn: true };
  const startsWithin = (frames) => {
    const vad = new VadDetector();
    for (let i = 0; i < frames; i++) {
      if (vad.processFrame(frame(0.2), 16000, bargeOptions).bargeIn) return true;
    }
    return false;
  };
  assert.equal(startsWithin(10), false);
  assert.equal(startsWithin(20), true);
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

test('the onset of an utterance is sent once, after the quiet before it', () => {
  const vad = new VadDetector();
  const quiet = (index) => frame(0).map(() => 0.001 + index * 1e-5);
  const loud = (index) => frame(0).map(() => 0.2 + index * 1e-3);
  for (let i = 0; i < 100; i++) vad.processFrame(quiet(i), 16000, options);
  for (let i = 0; i < 50; i++) vad.processFrame(loud(i), 16000, options);
  const samples = new Int16Array(vad.commit(true), 44);

  let last = 0;
  for (const sample of samples) {
    assert.ok(sample >= last, `${sample} after ${last}`);
    last = sample;
  }
  const spoken = samples.filter((sample) => sample > 1000).length / 16;
  assert.equal(spoken, 500);
  const before = samples.length / 16 - spoken;
  assert.ok(before >= 300 && before <= 350, `${before} ms of quiet`);
});

test('a loud noise does not interrupt, and a voice over it does at once', () => {
  const vad = new VadDetector();
  const during = (speech, frames) => {
    for (let i = 0; i < frames; i++) {
      const result = vad.processFrame(frame(0.2), 16000, {
        ...options,
        isAISpeaking: true,
        allowBargeIn: true,
        speech
      });
      if (result.bargeIn) return i + 1;
    }
    return 0;
  };
  assert.equal(during(false, 500), 0);
  // The quiet part kept from before must not grow with the noise.
  assert.ok(vad.preRollMs <= 350 + 160 + 10);
  assert.equal(during(true, 5), 1);
});

test('without a voice model loudness alone interrupts', () => {
  const vad = new VadDetector();
  let bargeIn = false;
  for (let i = 0; i < 20; i++) {
    const result = vad.processFrame(frame(0.2), 16000, {
      ...options,
      isAISpeaking: true,
      allowBargeIn: true,
      speech: null
    });
    bargeIn = bargeIn || Boolean(result.bargeIn);
  }
  assert.equal(bargeIn, true);
});

// Runs [ms, level, speech] steps in 10 ms frames; returns what was sent.
function hear(vad, steps) {
  const sent = [];
  let elapsed = 0;
  for (const [ms, level, speech] of steps) {
    for (let t = 0; t < ms; t += 10) {
      const result = vad.processFrame(frame(level), 16000, { ...options, speech });
      elapsed += 10;
      if (result.utteranceReady) sent.push(elapsed);
    }
  }
  return sent;
}

test('a dog that goes on barking no longer holds the utterance open', () => {
  const sent = hear(new VadDetector(), [
    [500, 0.001, false],
    [2000, 0.1, true],
    [5000, 0.08, false]
  ]);
  assert.equal(sent.length, 1);
  assert.ok(sent[0] <= 2500 + options.silenceMs);
  // Without the voice model it stays as it was.
  assert.deepEqual(
    hear(new VadDetector(), [[500, 0.001], [2000, 0.1], [1500, 0.08], [1500, 0.1]]),
    []
  );
});

test('a voice hardly louder than a fan still makes a turn, the fan alone none', () => {
  const vad = new VadDetector();
  assert.deepEqual(hear(vad, [[500, 0.001, false], [8000, 0.05, false]]), []);
  assert.equal(vad.loudRoom, true);
  assert.equal(hear(vad, [[1500, 0.055, true], [3000, 0.05, false]]).length, 1);
});

test('in a quiet room the model cannot make DORA miss a soft voice', () => {
  const sent = hear(new VadDetector(), [
    [500, 0.001, false],
    [1500, 0.05, false],
    [1500, 0.001, false]
  ]);
  assert.equal(sent.length, 1);
});

test('a song behind the speaker does not hold the utterance open', () => {
  const sent = hear(new VadDetector(), [
    [3000, 0.02, true],
    [2000, 0.1, true],
    [6000, 0.02, true]
  ]);
  assert.ok(sent.length >= 1);
  assert.ok(sent[0] > 5000 && sent[0] <= 5400 + options.silenceMs / 0.7, `${sent[0]}`);
});

test('a song going on does not pause the reply, a louder voice does', () => {
  const vad = new VadDetector();
  const starts = (ms, level) => {
    let started = false;
    for (let t = 0; t < ms; t += 10) {
      const result = vad.processFrame(frame(level), 16000, {
        ...options,
        isAISpeaking: true,
        allowBargeIn: true,
        speech: true
      });
      started ||= Boolean(result.speechStarted);
    }
    return started;
  };
  vad.background = 0.03;
  vad.loudness = 0.03;
  assert.equal(starts(5000, 0.035), false);
  assert.equal(starts(600, 0.1), true);
});

test('someone who speaks softly at the end is heard to the end', () => {
  const steps = [[500, 0.001, false]];
  for (let i = 0; i < 6; i++) steps.push([300, 0.1, true], [80, 0.002, true]);
  for (let i = 0; i < 6; i++) steps.push([300, 0.035, true], [200, 0.002, true]);
  steps.push([1500, 0.001, false]);
  const sent = hear(new VadDetector(), steps);
  assert.equal(sent.length, 1);
  assert.ok(sent[0] > 5000);
});
