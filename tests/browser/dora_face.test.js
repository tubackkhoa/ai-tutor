import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import {
  BASE_STATES,
  DoraFace,
  MOTIONS,
  PARAM_RANGES
} from '../../static/js/ui/dora_face.js';

const library = JSON.parse(
  readFileSync(new URL('../../static/data/expressions.json', import.meta.url), 'utf8')
);
const ids = Object.keys(library.expressions);

globalThis.getComputedStyle ??= () => ({ getPropertyValue: () => '' });

function makeFace(options = {}) {
  const clock = { ms: 1000 };
  const drawn = [];
  const context = new Proxy(
    {},
    {
      get: (target, name) =>
        target[name] ??
        ((...values) => {
          for (const value of values) {
            if (typeof value === 'number') assert.ok(Number.isFinite(value), `${String(name)}`);
          }
          drawn.push(name);
        })
    }
  );
  const canvas = { width: 400, height: 400, getContext: () => context };
  const face = new DoraFace(canvas, library, {
    now: () => clock.ms,
    random: () => 0.5,
    ...options
  });
  const run = (ms, step = 16) => {
    for (let passed = 0; passed < ms; passed += step) {
      clock.ms += step;
      face.frame();
    }
  };
  return { face, clock, run, canvas, drawn };
}

const inRange = (params, where) => {
  for (const [name, value] of Object.entries(params)) {
    const range = PARAM_RANGES[name];
    assert.ok(range, `${where}: unknown parameter ${name}`);
    assert.ok(value >= range[0] && value <= range[1], `${where}: ${name}=${value}`);
  }
};

test('the library holds 31 valid expressions and nothing sad, angry or pleading', () => {
  assert.equal(ids.length, 31);
  assert.deepEqual(Object.keys(library.defaults).sort(), Object.keys(PARAM_RANGES).sort());
  inRange(library.defaults, 'defaults');
  for (const id of ids) {
    const def = library.expressions[id];
    assert.match(id, /^[a-z_]{2,24}$/);
    assert.ok(def.label);
    assert.ok(Object.hasOwn(MOTIONS, def.motion), `${id}: ${def.motion}`);
    if (id !== 'neutral') assert.ok(def.hold_ms >= 700 && def.hold_ms <= 3000, id);
    inRange(def.params, id);
    // Brows pulled down and together over a turned-down mouth read as anger.
    const { browTilt = 0, mouthCurve = 0.25 } = def.params;
    assert.ok(!(browTilt > 0.3 && mouthCurve < 0), id);
  }
  for (const banned of ['sad', 'cry', 'angry', 'jealous', 'sulky', 'bored', 'pleading', 'hurt']) {
    assert.ok(!ids.includes(banned));
  }
});

test('the six base states are valid', () => {
  assert.deepEqual(Object.keys(BASE_STATES).sort(), [
    'idle', 'listening', 'sleeping', 'speaking', 'thinking', 'unsure'
  ]);
  for (const [name, params] of Object.entries(BASE_STATES)) inRange(params, name);
});

test('every expression draws finite numbers at every strength', () => {
  const { face, run } = makeFace();
  for (const id of ids) {
    for (const intensity of [1, 2, 3]) {
      face.express(id, intensity);
      face.setMouthLevel(0.7);
      run(120);
    }
  }
});

test('an unknown label is neutral, even one that names an object method', () => {
  const { face } = makeFace();
  for (const id of ['furious', 'toString', 'constructor', undefined, null]) {
    face.express('happy');
    face.express(id);
    assert.equal(face.expr, null);
  }
  face.setBase('toString');
  assert.equal(face.base, 'idle');
});

test('strength one shows less than strength three, and a bad strength is normal', () => {
  const { face } = makeFace();
  const smile = (intensity) => {
    face.express('happy', intensity);
    return face.target().eyeSmile;
  };
  assert.ok(smile(1) < smile(2) && smile(2) < smile(3));
  assert.equal(smile(Number.NaN), smile(2));
  assert.equal(smile(99), smile(3));
});

test('a wink closes the eye at every strength', () => {
  const { face } = makeFace();
  for (const intensity of [1, 2, 3]) {
    face.express('wink', intensity);
    assert.ok(face.target().eyeL < 0.1);
    assert.ok(face.target().eyeR > 0.9);
  }
});

test('an expression ends on time and gives the phase back', () => {
  const { face, clock } = makeFace();
  face.setBase('listening');
  const phase = face.target();
  face.express('happy', 3);
  clock.ms += library.expressions.happy.hold_ms;
  assert.notDeepEqual(face.target(), phase);
  clock.ms += 1;
  assert.deepEqual(face.target(), phase);
  assert.equal(face.expr, null);
});

test('a change starts at once and is nearly complete after 180 ms', () => {
  const { face, clock } = makeFace();
  face.express('happy', 3);
  const from = library.defaults.mouthCurve;
  const to = library.expressions.happy.params.mouthCurve;
  clock.ms += 16;
  face.update();
  assert.ok(face.current.mouthCurve > from);
  for (let i = 0; i < 11; i++) {
    clock.ms += 16;
    face.update();
  }
  assert.ok((face.current.mouthCurve - from) / (to - from) >= 0.94);
});

test('no motion beats more than three times per second', () => {
  for (const [name, motion] of Object.entries(MOTIONS)) {
    for (const channel of ['dy', 'rot', 'scale']) {
      const at = (t) => motion(t)[channel] ?? 0;
      let peaks = 0;
      for (let t = 0.002; t < 3; t += 0.001) {
        if (at(t) > at(t - 0.001) && at(t) >= at(t + 0.001)) peaks++;
      }
      assert.ok(peaks <= 9, `${name}.${channel}: ${peaks} peaks in 3 s`);
    }
  }
});

test('reduced motion stops movement but still changes the expression', () => {
  const { face, run } = makeFace({ reducedMotion: true });
  for (const id of ['happy', 'greeting', 'surprised', 'sorry', 'giggle']) {
    face.express(id, 3);
    run(200);
    assert.deepEqual(face.offset, { dy: 0, rot: 0, scale: 0 });
  }
  assert.ok(face.current.eyeSmile > 0.5);
});

test('a motion cut short does not jump', () => {
  const { face, clock, run } = makeFace();
  face.express('sorry', 3);
  run(400);
  const before = face.offset.dy;
  assert.ok(before > 8);
  face.express('serious', 3);
  clock.ms += 16;
  face.update();
  assert.ok(before - face.offset.dy < before * 0.5);
});

test('blinks average about 17 a minute at rest and 26 while listening', () => {
  const count = (state) => {
    const { face, clock } = makeFace();
    face.setBase(state);
    let blinks = 0;
    let closed = false;
    for (let i = 0; i < 60 * 60; i++) {
      clock.ms += 1000 / 60;
      face.update();
      if (face.blinkStart >= 0 && !closed) blinks++;
      closed = face.blinkStart >= 0;
    }
    return blinks;
  };
  assert.ok(Math.abs(count('idle') - 17) <= 2);
  assert.ok(Math.abs(count('listening') - 26) <= 2);
});

test('the canvas follows the pixel ratio up to two', () => {
  const { face, canvas } = makeFace();
  face.resize(300, 200, 3);
  assert.deepEqual([canvas.width, canvas.height], [600, 400]);
  face.resize(300, 200, 1);
  assert.deepEqual([canvas.width, canvas.height], [300, 200]);
});
