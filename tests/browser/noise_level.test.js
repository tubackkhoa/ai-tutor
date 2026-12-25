import test from 'node:test';
import assert from 'node:assert/strict';

import { NoiseLevel } from '../../static/js/state/noise_level.js';

function room() {
  const noise = new NoiseLevel();
  let now = 0;
  const pass = (seconds, rmsAt) => {
    let boost = 0;
    for (let i = 0; i < seconds * 100; i++) {
      noise.hear(rmsAt(now), 10);
      now += 10;
      boost = noise.boost(now);
    }
    return boost;
  };
  return { noise, pass };
}

test('DORA speaks up only after 20 s of noise, and calms down after 20 s of quiet', () => {
  const { pass } = room();
  assert.equal(pass(15, () => 0.05), 0);
  assert.equal(pass(10, () => 0.05), 3);
  assert.equal(pass(15, () => 0.001), 3);
  assert.equal(pass(15, () => 0.001), 0);
});

test('a short noise changes nothing', () => {
  const { pass } = room();
  for (let i = 0; i < 5; i++) {
    assert.equal(pass(10, () => 0.05), 0);
    assert.equal(pass(15, () => 0.001), 0);
  }
});

test('bird calls with gaps between them count as lasting noise', () => {
  const { noise, pass } = room();
  assert.equal(pass(30, (now) => (now % 1000 < 600 ? 0.055 : 0.001)), 3);
  assert.ok(noise.index > 5 && noise.index < 10);
});
