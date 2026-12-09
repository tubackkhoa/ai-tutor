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

test('ordinary processing still blocks microphone input', () => {
  const gate = microphoneGate({
    ...defaults,
    isProcessingTurn: true
  });

  assert.equal(gate.blocked, true);
  assert.equal(gate.visualWaitCanBeInterrupted, false);
});

test('echo guard and disabled AI barge-in still block input', () => {
  assert.equal(
    microphoneGate({ ...defaults, echoBlocked: true }).blocked,
    true
  );
  assert.equal(
    microphoneGate({
      ...defaults,
      isAISpeaking: true,
      bargeInEnabled: false
    }).blocked,
    true
  );
});
