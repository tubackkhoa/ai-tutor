import assert from 'node:assert/strict';
import test from 'node:test';

import {
  BargeIn,
  DECISION_MS,
  heardPart
} from '../../static/js/state/barge_in.js';

function setup() {
  const calls = [];
  let timer = null;
  const bargeIn = new BargeIn({
    pause: () => calls.push('pause'),
    resume: () => calls.push('resume'),
    drop: () => calls.push('drop'),
    setTimer: (callback, ms) => {
      timer = { callback, ms };
      return timer;
    },
    clearTimer: (value) => {
      if (value && value === timer) timer = null;
    }
  });
  return { bargeIn, calls, timer: () => timer };
}

test('a cough pauses the reply and gives it back', () => {
  const { bargeIn, calls, timer } = setup();
  assert.equal(bargeIn.speechStarted(true), true);
  bargeIn.nothingHeard();
  assert.deepEqual(calls, ['pause', 'resume']);
  assert.equal(timer(), null);
});

test('real words drop the reply', () => {
  const { bargeIn, calls, timer } = setup();
  bargeIn.speechStarted(true);
  bargeIn.utteranceSent();
  bargeIn.someoneSpoke();
  bargeIn.nothingHeard();
  assert.deepEqual(calls, ['pause', 'drop']);
  assert.equal(timer(), null);
});

test('no answer in time resumes, and late words still drop the reply', () => {
  const { bargeIn, calls, timer } = setup();
  bargeIn.speechStarted(true);
  bargeIn.utteranceSent();
  assert.equal(timer().ms, DECISION_MS);
  timer().callback();
  assert.deepEqual(calls, ['pause', 'resume']);
  bargeIn.someoneSpoke();
  assert.deepEqual(calls, ['pause', 'resume', 'drop']);
});

test('speaking again while a decision is due keeps the hold', () => {
  const { bargeIn, calls, timer } = setup();
  bargeIn.speechStarted(true);
  bargeIn.utteranceSent();
  assert.equal(bargeIn.speechStarted(true), false);
  assert.ok(timer().ms > DECISION_MS);
  assert.deepEqual(calls, ['pause']);
  assert.equal(bargeIn.holding, true);
});

test('an idle DORA is never paused or resumed', () => {
  const { bargeIn, calls, timer } = setup();
  assert.equal(bargeIn.speechStarted(false), false);
  bargeIn.utteranceSent();
  bargeIn.nothingHeard();
  assert.deepEqual(calls, []);
  assert.equal(timer(), null);
});

test('cancel releases the hold without touching the reply', () => {
  const { bargeIn, calls } = setup();
  bargeIn.speechStarted(true);
  bargeIn.cancel();
  assert.deepEqual(calls, ['pause']);
  assert.equal(bargeIn.holding, false);
});

test('the heard part follows the audio and never cuts a word', () => {
  const text = 'Ngày xưa có một con mèo nhỏ.';
  const heard = (playedSeconds, options = {}) =>
    heardPart({
      text,
      playedSeconds,
      totalSeconds: 4,
      audioComplete: true,
      ...options
    });
  assert.equal(heard(0), '');
  assert.equal(heard(4), text);
  // 14 of 28 characters end inside "một".
  assert.equal(heard(2), 'Ngày xưa có');
  assert.equal(heardPart({ text: 'Xin chào', playedSeconds: 1, totalSeconds: 0 }), '');
});

test('text far ahead of its audio does not count as heard', () => {
  const text = 'một hai ba bốn '.repeat(40);
  const heard = heardPart({
    text,
    playedSeconds: 1,
    totalSeconds: 1.2,
    audioComplete: false
  });
  assert.ok(heard.length > 10 && heard.length <= 20, heard);
});
