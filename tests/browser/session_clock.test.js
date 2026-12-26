import assert from 'node:assert/strict';
import test from 'node:test';

import { SESSION_LIMITS, SessionClock } from '../../static/js/state/session_clock.js';

const MINUTE = 60_000;

function setup() {
  const time = { ms: 1000 };
  const clock = new SessionClock({ now: () => time.ms });
  clock.open();
  // Checks once a second, as the page does; returns the first reason and when.
  const run = (ms, state = {}, each = () => {}) => {
    for (let passed = 1000; passed <= ms; passed += 1000) {
      time.ms += 1000;
      each(passed);
      const reason = clock.check(typeof state === 'function' ? state(passed) : state);
      if (reason) return { reason, after: passed };
    }
    return null;
  };
  return { clock, run, time };
}

test('five minutes without anybody close the session, not earlier', () => {
  const { run } = setup();
  assert.deepEqual(run(10 * MINUTE), { reason: 'idle', after: 5 * MINUTE });
});

test('talking or touching starts the five minutes again', () => {
  const { clock, run } = setup();
  assert.equal(run(4 * MINUTE), null);
  clock.activity();
  assert.deepEqual(run(10 * MINUTE), { reason: 'idle', after: 5 * MINUTE });
});

test('the time DORA speaks is not counted', () => {
  const { run } = setup();
  assert.equal(run(4 * MINUTE), null);
  assert.equal(run(7 * MINUTE, { busy: true }), null);
  assert.deepEqual(run(10 * MINUTE), { reason: 'idle', after: MINUTE });
});

test('somebody mid-sentence is let finish, a television is not', () => {
  const { run } = setup();
  const once = (passed) => ({ speaking: passed > 4.9 * MINUTE && passed < 5.2 * MINUTE });
  assert.deepEqual(run(10 * MINUTE, once), { reason: 'idle', after: 5.2 * MINUTE });
  const forever = setup();
  assert.deepEqual(forever.run(20 * MINUTE, { speaking: true }), {
    reason: 'idle',
    after: 5 * MINUTE + SESSION_LIMITS.graceMs
  });
});

test('a page that slept closes at its first check', () => {
  const { clock, time } = setup();
  time.ms += 60 * MINUTE;
  assert.equal(clock.check(), 'idle');
});

test('nobody in front of the camera for a minute closes the session', () => {
  const { clock, run } = setup();
  const look = (people) => (passed) => passed % 3000 === 0 && clock.saw(people);
  assert.equal(run(2 * MINUTE, {}, look(1)), null);
  const closed = run(3 * MINUTE, {}, look(0));
  assert.equal(closed.reason, 'nobody');
  assert.ok(closed.after >= MINUTE && closed.after <= MINUTE + 6000, closed.after);
});

test('one glimpse of a face, a voice or an unknown look starts the minute again', () => {
  for (const sign of [
    (clock) => clock.saw(1),
    (clock) => clock.saw(null),
    (clock) => clock.activity(),
    (clock) => clock.check({ busy: true })
  ]) {
    const { clock, run } = setup();
    const empty = (passed) => passed % 3000 === 0 && clock.saw(0);
    assert.equal(run(50_000, {}, empty), null);
    sign(clock);
    assert.equal(run(50_000, {}, empty), null);
  }
});

test('looks that stopped coming say nothing about the room', () => {
  const { clock, run } = setup();
  assert.equal(run(30_000, {}, (passed) => passed % 3000 === 0 && clock.saw(0)), null);
  // The camera went off, and on again much later.
  assert.equal(run(2 * MINUTE), null);
  clock.saw(0);
  assert.equal(clock.check(), null);
});

test('a closed session is never closed again, and a new one starts afresh', () => {
  const { clock, run } = setup();
  run(4 * MINUTE);
  clock.close();
  assert.equal(run(20 * MINUTE), null);
  clock.open();
  assert.deepEqual(run(10 * MINUTE), { reason: 'idle', after: 5 * MINUTE });
});
