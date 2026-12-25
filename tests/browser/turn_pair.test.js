import assert from 'node:assert/strict';
import test from 'node:test';

import { TurnSocketPair } from '../../static/js/transport/turn_pair.js';

function setup({ onSpoke = () => true } = {}) {
  const calls = [];
  const log = (name) => (...args) => calls.push([name, ...args]);
  const clients = [];
  const pair = new TurnSocketPair(
    {
      shouldRetry: () => false,
      onTranscript: log('transcript'),
      onTextDelta: log('delta'),
      onAudio: log('audio'),
      onEmptyTranscript: log('empty'),
      onError: log('error'),
      onClose: log('close'),
      onSomethingNew: log('new')
    },
    {
      onSpoke: (text) => {
        calls.push(['spoke', text]);
        return onSpoke(text);
      },
      onPromoted: log('promoted'),
      onUndecided: log('undecided')
    },
    (handlers) => {
      const client = {
        handlers,
        aborted: 0,
        started: [],
        start(turn) {
          this.started.push(turn);
        },
        abort() {
          this.aborted++;
        },
        commit: () => true,
        respondToVision: log(`vision${clients.length}`)
      };
      clients.push(client);
      return client;
    }
  );
  return { pair, calls, first: clients[0], second: clients[1] };
}

test('the first transcript promotes the candidate and ends the old turn', () => {
  const { pair, calls, first, second } = setup();
  pair.start('a');
  pair.startCandidate('b');
  assert.deepEqual([first.started, second.started], [['a'], ['b']]);

  second.handlers.onTranscript('xin chào');
  second.handlers.onTextDelta('Dạ');
  second.handlers.onSomethingNew(1);
  first.handlers.onTextDelta('old');
  first.handlers.onAudio('old');

  assert.deepEqual(calls, [
    ['spoke', 'xin chào'],
    ['promoted'],
    ['transcript', 'xin chào'],
    ['delta', 'Dạ'],
    ['new', 1]
  ]);
  assert.equal(first.aborted, 1);
  assert.equal(second.aborted, 0);

  // The old socket is free for the next interruption.
  pair.startCandidate('c');
  assert.deepEqual(first.started, ['a', 'c']);
  pair.respondToVision('id', {});
  assert.equal(calls.at(-1)[0], 'vision1');
  first.handlers.onTranscript('lần nữa');
  assert.equal(second.aborted, 1);
});

test('the active turn goes on while the candidate is undecided', () => {
  const { pair, calls, first, second } = setup();
  pair.startCandidate('b');
  first.handlers.onTextDelta('x');
  second.handlers.onEmptyTranscript({});
  second.handlers.onEmptyTranscript({ reason: 'not_owner' });
  second.handlers.onError('error', 'hỏng');
  second.handlers.onClose({});
  assert.deepEqual(calls, [
    ['delta', 'x'],
    ['undecided', { type: 'empty', reason: null }],
    ['undecided', { type: 'empty', reason: 'not_owner' }],
    ['undecided', { type: 'error', message: 'hỏng' }],
    ['undecided', { type: 'close' }]
  ]);
  assert.equal(first.aborted, 0);
  assert.equal(second.aborted, 4);
  first.handlers.onEmptyTranscript({});
  assert.deepEqual(calls.at(-1), ['empty', {}]);
});

test('a refused candidate is closed without a turn', () => {
  const { calls, first, second } = setup({ onSpoke: () => false });
  second.handlers.onTranscript('dừng');
  assert.deepEqual(calls, [['spoke', 'dừng']]);
  assert.equal(second.aborted, 1);
  first.handlers.onTextDelta('still active');
  assert.equal(calls.length, 2);
});

test('only the candidate retries a failed connection on its own', () => {
  const { first, second } = setup();
  assert.equal(first.handlers.shouldRetry(), false);
  assert.equal(second.handlers.shouldRetry(), true);
});
