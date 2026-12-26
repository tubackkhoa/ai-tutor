import assert from 'node:assert/strict';
import test from 'node:test';

import { GrownUpClient } from '../../static/js/grown_up/client.js';
import { GrownUpGate } from '../../static/js/grown_up/gate.js';
import { HOLD_MS, onCornerHold } from '../../static/js/ui/hold.js';

const OPEN = { pin_set: false, unlocked: true, seconds_left: 0, has_password: true };
const LOCKED = { pin_set: true, unlocked: false, seconds_left: 0, has_password: true };
const UNLOCKED = { ...LOCKED, unlocked: true, seconds_left: 900 };

function setup(status, { answer = true } = {}) {
  const server = { status };
  const asked = [];
  const timers = [];
  const errors = [];
  const gate = new GrownUpGate({
    client: {
      status: async () => {
        if (!server.status) throw new Error('offline');
        return server.status;
      },
      lock: async () => (server.status = LOCKED),
      removePin: async () => (server.status = OPEN)
    },
    ask: async (mode) => {
      asked.push(mode);
      if (answer) server.status = UNLOCKED;
      return answer;
    },
    onError: (error) => errors.push(error.message),
    setTimer: (callback, ms) => timers.push({ callback, ms }) && timers.at(-1),
    clearTimer: (timer) => timer && (timer.cleared = true)
  });
  return { gate, server, asked, timers, errors };
}

function button() {
  const element = new EventTarget();
  element.clicks = 0;
  element.click = () =>
    element.dispatchEvent(new Event('click', { cancelable: true }));
  return element;
}
const settle = () => new Promise((resolve) => setTimeout(resolve, 5));

test('without a PIN nobody is asked', async () => {
  const { gate, asked } = setup(OPEN);
  assert.equal(gate.locked, true); // not known yet
  assert.equal(await gate.open(), true);
  assert.deepEqual(asked, []);
});

test('a guarded button asks first and then does what was pressed, once', async () => {
  const { gate, asked } = setup(LOCKED);
  const element = button();
  gate.guard(element);
  element.addEventListener('click', () => element.clicks++);
  element.click();
  assert.equal(element.clicks, 0);
  await settle();
  assert.equal(element.clicks, 1);
  element.click();
  assert.equal(element.clicks, 2);
  assert.deepEqual(asked, ['unlock']);
});

test('without the PIN, or without a server, the button does nothing', async () => {
  for (const status of [LOCKED, null]) {
    const { gate, errors } = setup(status, { answer: false });
    const element = button();
    gate.guard(element);
    element.addEventListener('click', () => element.clicks++);
    element.click();
    await settle();
    assert.equal(element.clicks, 0);
    assert.equal(errors.length, status ? 0 : 1);
  }
});

test('the page locks when the time on the server is over', async () => {
  const { gate, server, timers } = setup(UNLOCKED);
  await gate.refresh();
  assert.equal(gate.locked, false);
  assert.equal(timers.at(-1).ms, 901_000);
  server.status = LOCKED;
  await timers.at(-1).callback();
  assert.equal(gate.locked, true);
  await gate.refresh();
  assert.equal(timers.length, 1);
});

test('changing the PIN needs the old one; locking and removing show at once', async () => {
  const { gate, asked } = setup(LOCKED);
  await gate.choose();
  assert.deepEqual(asked, ['unlock', 'set']);
  await gate.lock();
  assert.equal(gate.locked, true);
  await gate.remove();
  assert.equal(gate.pinSet, false);
});

test('the client reports refusals in words', async () => {
  const client = (response) => new GrownUpClient({ fetchImpl: async () => response });
  const refused = { ok: false, json: async () => ({ detail: 'Mã PIN chưa đúng.' }) };
  await assert.rejects(client(refused).unlock('1'), /chưa đúng/);
  await assert.rejects(client(null).unlock('1'), /không trả lời/);
});

test('only five seconds in the corner, without moving, count', () => {
  const run = (events) => {
    const element = new EventTarget();
    element.getBoundingClientRect = () => ({ left: 100, top: 50 });
    let timer = null;
    let done = 0;
    onCornerHold(element, () => done++, {
      setTimer: (callback, ms) => (timer = { callback, ms }),
      clearTimer: () => (timer = null)
    });
    for (const [type, x, y] of events) {
      element.dispatchEvent(Object.assign(new Event(type), { clientX: x, clientY: y }));
    }
    assert.ok(!timer || timer.ms === HOLD_MS);
    timer?.callback();
    return done;
  };
  assert.equal(run([['pointerdown', 120, 70]]), 1);
  assert.equal(run([['pointerdown', 120, 70], ['pointermove', 125, 74]]), 1);
  assert.equal(run([['pointerdown', 120, 70], ['pointermove', 180, 70]]), 0);
  assert.equal(run([['pointerdown', 120, 70], ['pointerup', 120, 70]]), 0);
  assert.equal(run([['pointerdown', 400, 300]]), 0);
});
