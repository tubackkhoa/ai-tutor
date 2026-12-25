import test from 'node:test';
import assert from 'node:assert/strict';

import { SpeechGate } from '../../static/js/audio/speech_gate.js';

const WINDOW = new Float32Array(512).fill(0.1);

function gateWith(options = {}) {
  const worker = { sent: [], postMessage: (m) => worker.sent.push(m), terminate() {} };
  const gate = new SpeechGate({ createWorker: () => worker, ...options });
  gate.start();
  const answer = (p, run = gate.run) =>
    worker.onmessage({ data: { type: 'probability', run, p } });
  const hear = (...ps) => {
    for (const p of ps) {
      gate.feed(WINDOW, 16000);
      answer(p);
    }
  };
  return { gate, worker, answer, hear, ready: () => worker.onmessage({ data: { type: 'ready' } }) };
}

test('unknown until the model is loaded, then no voice', () => {
  const { gate, worker, ready } = gateWith();
  gate.feed(WINDOW, 16000);
  assert.equal(gate.speech, null);
  assert.equal(worker.sent.length, 0);
  ready();
  assert.equal(gate.speech, false);
});

test('three windows in a row make a voice, two do not', () => {
  const { gate, hear, ready } = gateWith();
  ready();
  hear(0.9, 0.9, 0.1, 0.9, 0.9);
  assert.equal(gate.speech, false);
  hear(0.5);
  assert.equal(gate.speech, true);
});

test('a voice survives a short gap and ends after a long one', () => {
  const { gate, hear, ready } = gateWith();
  ready();
  hear(0.9, 0.9, 0.9, ...Array(12).fill(0));
  assert.equal(gate.speech, true);
  hear(0);
  assert.equal(gate.speech, false);
});

test('answers from before a reset are ignored', () => {
  const { gate, worker, answer, hear, ready } = gateWith();
  ready();
  hear(0.9, 0.9);
  const old = gate.run;
  gate.reset();
  assert.equal(worker.sent.at(-1).type, 'reset');
  answer(0.9, old);
  hear(0.9, 0.9);
  assert.equal(gate.speech, false);
  const sent = worker.sent.length;
  gate.reset();
  gate.reset();
  assert.equal(worker.sent.length, sent + 1);
});

test('a device that falls behind gives up until it has caught up', () => {
  const { gate, worker, answer, ready } = gateWith({ maxPending: 3 });
  ready();
  for (let i = 0; i < 6; i++) gate.feed(WINDOW, 16000);
  assert.equal(gate.speech, null);
  assert.equal(worker.sent.length, 3);
  answer(0);
  assert.equal(gate.speech, null);
  answer(0);
  answer(0);
  assert.equal(gate.speech, false);
});

test('a missing worker or a failed model leaves loudness alone in charge', () => {
  const none = new SpeechGate({
    createWorker: () => {
      throw new Error('no workers');
    }
  });
  none.start();
  assert.equal(none.speech, null);

  const { gate, worker, ready } = gateWith();
  ready();
  worker.onmessage({ data: { type: 'failed', message: 'x' } });
  assert.equal(gate.speech, null);
  gate.feed(WINDOW, 16000);
  gate.stop();
});
