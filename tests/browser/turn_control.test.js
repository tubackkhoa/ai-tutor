import assert from 'node:assert/strict';
import test from 'node:test';

import {
  microphoneGate,
  shouldAbortForSpeechStart
} from '../../static/js/state/turn_control.js';

const defaults = {
  isProcessingTurn: false,
  hasPendingVision: false,
  isAISpeaking: false,
  bargeInEnabled: false,
  echoBlocked: false
};

test('pending visual request is interruptible by new microphone speech', () => {
  const gate = microphoneGate({
    ...defaults,
    isProcessingTurn: true,
    hasPendingVision: true
  });

  assert.equal(gate.blocked, false);
  assert.equal(gate.visualWaitCanBeInterrupted, true);
  assert.equal(
    shouldAbortForSpeechStart({
      visualWaitCanBeInterrupted: gate.visualWaitCanBeInterrupted,
      speechStarted: true
    }),
    true
  );
});

test('without barge-in a turn in progress blocks the microphone', () => {
  for (const busy of [{ isProcessingTurn: true }, { isAISpeaking: true }]) {
    const gate = microphoneGate({ ...defaults, ...busy });
    assert.equal(gate.blocked, true);
    assert.equal(gate.visualWaitCanBeInterrupted, false);
  }
});

test('the echo guard only applies when barge-in is off', () => {
  assert.equal(
    microphoneGate({ ...defaults, echoBlocked: true }).blocked,
    true
  );
  assert.equal(
    microphoneGate({ ...defaults, echoBlocked: true, bargeInEnabled: true })
      .blocked,
    false
  );
});

test('with barge-in the microphone is open while DORA thinks and speaks', () => {
  const gate = microphoneGate({
    ...defaults,
    isProcessingTurn: true,
    isAISpeaking: true,
    bargeInEnabled: true
  });
  assert.equal(gate.blocked, false);
});
