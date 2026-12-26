import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { DoraFace } from '../../static/js/ui/dora_face.js';
import {
  FACE_TIMING,
  FaceDirector,
  subtitleLines
} from '../../static/js/ui/face_director.js';

const library = JSON.parse(
  readFileSync(new URL('../../static/data/expressions.json', import.meta.url), 'utf8')
);
globalThis.getComputedStyle ??= () => ({ getPropertyValue: () => '' });

function setup() {
  const clock = { ms: 1000 };
  const now = () => clock.ms;
  const canvas = { width: 100, height: 100, getContext: () => ({}) };
  const face = new DoraFace(canvas, library, { now });
  const shown = [];
  const express = face.express.bind(face);
  face.express = (id, intensity) => {
    shown.push(id);
    express(id, intensity);
  };
  const playback = {
    context: { currentTime: 0 },
    nextStartTime: 0,
    totalDuration: 0,
    isPlaying: false,
    finished: false,
    paused: false,
    sound: 0,
    level() {
      return this.isPlaying && !this.paused ? this.sound : 0;
    }
  };
  const states = [];
  const camera = { live: false };
  let signs = {};
  let checks = 0;
  const director = new FaceDirector({
    playback,
    now,
    random: () => 0.5,
    cameraIsLive: () => camera.live,
    checkConnection: () => checks++,
    onState: (state) => states.push(state),
    onSigns: (next) => (signs = next)
  }).attach(face);
  const run = (ms, each = () => {}) => {
    for (let passed = 0; passed < ms; passed += 20) {
      clock.ms += 20;
      if (!playback.paused) playback.context.currentTime += 0.02;
      each();
      director.tick();
      face.update();
    }
  };
  const speak = () => {
    playback.isPlaying = true;
    playback.finished = false;
    playback.nextStartTime = playback.context.currentTime + 0.08;
    director.ttsStarted();
  };
  const mic = (speaking, level = 40, noiseFloor = 0.006) => () =>
    director.micFrame({ level, noiseFloor, speaking });
  return {
    director, face, playback, camera, states, shown, run, speak, mic, clock,
    signs: () => signs,
    checks: () => checks
  };
}

test('the phases of a spoken turn: sleep, greet, listen, think, speak, rest', () => {
  const { director, states, shown, run, speak, mic, playback } = setup();
  assert.equal(director.state, 'sleeping');
  director.sessionOpened();
  assert.equal(shown.at(-1), 'greeting');
  run(500, mic(false, 0));
  run(1000, mic(true));
  director.turnSent();
  run(300, mic(false, 0));
  speak();
  run(500, mic(false, 0));
  playback.isPlaying = false;
  playback.finished = true;
  director.quiet();
  run(100);
  director.sessionClosed();
  assert.deepEqual(states, [
    'idle', 'listening', 'thinking', 'speaking', 'idle', 'sleeping'
  ]);
});

test('long thinking becomes clearer after 1 s and unsure after 10 s', () => {
  const { director, face, run } = setup();
  director.turnSent();
  run(900);
  assert.equal(face.expr, null);
  run(200);
  assert.equal(face.expr.id, 'thinking');
  run(7000);
  assert.equal(face.expr.id, 'thinking');
  run(2000);
  assert.equal(director.state, 'unsure');
  assert.equal(face.expr, null);
});

test('listening gets engrossed from 4 s, every 3 to 5 s', () => {
  const { shown, run, mic } = setup();
  run(3900, mic(true));
  assert.equal(shown.length, 0);
  run(200, mic(true));
  assert.deepEqual(shown, ['engrossed']);
  run(4000, mic(true));
  assert.deepEqual(shown, ['engrossed', 'engrossed']);
});

test('a microphone that stops sending frames does not leave the face listening', () => {
  const { director, run, mic } = setup();
  director.sessionOpened();
  run(500, mic(true));
  assert.equal(director.state, 'listening');
  run(FACE_TIMING.micStaleMs + 40);
  assert.equal(director.state, 'idle');
});

test('labels wait for their sentence on the audio clock', () => {
  const { director, face, playback, shown, run, speak } = setup();
  director.turnSent();
  director.expression({ id: 'curious', intensity: 2, sentence: 0 });
  assert.equal(face.expr.id, 'curious');
  speak();
  playback.nextStartTime = playback.context.currentTime + 1;
  director.expression({ id: 'happy', intensity: 3, sentence: 1 });
  run(900);
  assert.equal(shown.at(-1), 'curious');
  // Someone made a sound: the clock stands still, and so does the schedule.
  playback.paused = true;
  run(2000);
  assert.equal(shown.at(-1), 'curious');
  assert.equal(director.state, 'listening');
  playback.paused = false;
  run(100);
  assert.equal(shown.at(-1), 'happy');
  assert.equal(director.state, 'speaking');
  for (const { offsetMs } of director.sync) {
    assert.ok(offsetMs >= -45 && offsetMs <= 125, `${offsetMs} ms`);
  }
  assert.equal(director.sync.length, 2);
});

test('a new turn or a stop drops the old schedule and expression', () => {
  for (const end of ['turnSent', 'quiet']) {
    const { director, face, playback, shown, run, speak } = setup();
    director.turnSent();
    director.expression({ id: 'giggle', sentence: 0 });
    speak();
    playback.nextStartTime += 1;
    director.expression({ id: 'happy', sentence: 1 });
    playback.isPlaying = false;
    director[end]();
    assert.equal(face.expr, null);
    run(3000);
    assert.ok(!shown.includes('happy'));
  }
});

test('a label left behind by a hidden page is dropped, not shown late', () => {
  const { director, playback, shown, run, speak } = setup();
  director.turnSent();
  speak();
  playback.nextStartTime = 1;
  director.expression({ id: 'surprised', sentence: 1 });
  playback.context.currentTime = 5;
  run(40);
  assert.ok(!shown.includes('surprised'));
});

test('the same expression does not repeat in neighbouring sentences', () => {
  const { director, shown, run, speak } = setup();
  director.turnSent();
  director.expression({ id: 'happy', sentence: 0 });
  speak();
  director.expression({ id: 'happy', sentence: 1 });
  run(200);
  assert.deepEqual(shown, ['happy']);
  director.expression({ id: 'happy', sentence: 3 });
  run(200);
  assert.deepEqual(shown, ['happy', 'happy']);
});

test('being called: attentive now, obedient with the first words', () => {
  const { director, shown, run, speak } = setup();
  director.turnSent();
  director.nameCalled();
  assert.equal(director.state, 'listening');
  assert.deepEqual(shown, ['attentive']);
  run(300);
  director.expression({ id: 'smile', sentence: 0 });
  assert.deepEqual(shown, ['attentive', 'obedient']);
  speak();
  assert.deepEqual(shown, ['attentive', 'obedient']);
  assert.equal(director.state, 'speaking');
});

test('being called without any label still answers obediently', () => {
  const { director, shown, speak } = setup();
  director.turnSent();
  director.nameCalled();
  speak();
  assert.deepEqual(shown, ['attentive', 'obedient']);
});

test('a warning is never covered by the reflex of being called', () => {
  const { director, shown, speak } = setup();
  director.turnSent();
  director.nameCalled();
  director.expression({ id: 'serious', intensity: 3, sentence: 0 });
  speak();
  assert.deepEqual(shown, ['attentive', 'serious']);
});

test('people talking to each other: a slow glance to both sides, then rest', () => {
  for (const reason of ['not_owner', 'not_addressed']) {
    const { director, face, run } = setup();
    director.sessionOpened();
    director.turnSent();
    director.emptied(reason);
    assert.equal(director.state, 'idle');
    const seen = [];
    run(3900, () => seen.push(face.gaze?.x ?? 0));
    assert.ok(Math.max(...seen) > 0.6 && Math.min(...seen) < -0.6);
    run(200);
    assert.equal(face.gaze, null);
  }
});

test('only real noise makes DORA say she did not hear', () => {
  const quiet = setup();
  quiet.director.sessionOpened();
  quiet.director.turnSent();
  quiet.director.emptied();
  assert.equal(quiet.director.state, 'idle');

  const loud = setup();
  loud.director.sessionOpened();
  loud.run(100, loud.mic(false, 30, 0.04));
  loud.director.turnSent();
  loud.director.emptied();
  assert.equal(loud.director.state, 'unsure');
  assert.equal(loud.shown.at(-1), 'confused');
  loud.run(2100);
  assert.equal(loud.director.state, 'idle');
});

test('DORA sleeps after five minutes without anyone, not while she speaks', () => {
  const { director, run, speak, playback } = setup();
  director.sessionOpened();
  director.turnSent();
  speak();
  run(FACE_TIMING.sleepAfterMs + 1000);
  assert.equal(director.state, 'speaking');
  playback.isPlaying = false;
  director.quiet();
  run(FACE_TIMING.sleepAfterMs - 1000);
  assert.equal(director.state, 'idle');
  run(1100);
  assert.equal(director.state, 'sleeping');
  director.listening();
  assert.equal(director.state, 'listening');
});

test('the mouth follows the sound and closes within 100 ms of a stop', () => {
  const { director, face, playback, run, speak } = setup();
  director.turnSent();
  speak();
  playback.sound = 0.8;
  run(200);
  assert.ok(face.mouthLevel > 0.7);
  playback.paused = true;
  run(100);
  assert.ok(face.mouthLevel < 0.04);
});

test('the bars show the microphone and never DORA herself', () => {
  const { director, face, playback, run, speak, mic } = setup();
  director.sessionOpened();
  run(200, mic(false, 50));
  assert.ok(Math.max(...face.bars) > 0.4);
  run(400);
  director.turnSent();
  speak();
  run(2000, mic(false, 60));
  assert.equal(Math.max(...face.bars), 0);
  // Someone talks over her: that is the room, not her own voice.
  run(200, mic(true, 60));
  assert.ok(Math.max(...face.bars) > 0.5);
  run(2000, mic(false, 60));
  playback.isPlaying = false;
  director.quiet();
  run(200, mic(false, 60));
  assert.equal(Math.max(...face.bars), 0);
});

test('with the microphone off there are no bars and no noise warning', () => {
  const { face, run, mic, signs } = setup();
  run(100, mic(false, 30, 0.05));
  assert.ok(face.bars.length > 0);
  assert.equal(signs().hardToHear, 2);
  run(FACE_TIMING.micOffMs + 60);
  assert.equal(face.bars.length, 0);
  assert.equal(signs().hardToHear, 0);
});

test('the camera sign is up whenever the camera is, for at least a second', () => {
  const { camera, run, signs } = setup();
  camera.live = true;
  run(20);
  assert.equal(signs().camera, true);
  camera.live = false;
  run(900);
  assert.equal(signs().camera, true);
  run(200);
  assert.equal(signs().camera, false);
  camera.live = true;
  run(60000);
  assert.equal(signs().camera, true);
});

test('losing the connection shows at once and does not change the face', () => {
  const { director, shown, run, signs, checks } = setup();
  director.sessionOpened();
  const before = shown.length;
  director.connectionLost();
  assert.equal(signs().offline, true);
  assert.equal(checks(), 1);
  assert.equal(director.state, 'idle');
  assert.equal(shown.length, before);
  director.setServerDown(false);
  run(1100);
  assert.equal(signs().offline, false);
  director.setNetworkDown(true);
  assert.equal(signs().offline, true);
});

test('hard to hear: amber from 5, red above 7.5, each for two seconds', () => {
  const { run, mic, signs } = setup();
  run(100, mic(false, 30, 0.035));
  assert.equal(signs().hardToHear, 1);
  run(1000, mic(false, 60, 0.05));
  assert.equal(signs().hardToHear, 1);
  run(1100, mic(false, 60, 0.05));
  assert.equal(signs().hardToHear, 2);
  run(1000, mic(false, 0));
  assert.equal(signs().hardToHear, 2);
  run(1200, mic(false, 0));
  assert.equal(signs().hardToHear, 0);
});

test('events before the library is loaded are harmless', () => {
  const director = new FaceDirector();
  director.sessionOpened();
  director.micFrame({ level: 50, speaking: true });
  director.turnSent();
  director.nameCalled();
  director.expression({ id: 'happy' });
  director.ttsStarted();
  director.tick();
  director.emptied('not_owner');
  director.tick();
  director.quiet();
  director.sessionClosed();
  assert.equal(director.state, 'sleeping');
});

test('the subtitle is one line that moves with the voice', () => {
  const { director, playback, run, speak } = setup();
  const text = 'Ồ, con gì đây? Mình đoán là khủng long! Bạn vẽ đẹp lắm.';
  director.turnSent();
  director.heard('Đố DORA con gì');
  assert.equal(director.subtitle(), 'Bạn: Đố DORA con gì');
  director.replyText(text);
  speak();
  playback.finished = true;
  playback.totalDuration = 4;
  playback.nextStartTime = playback.context.currentTime + 4;
  assert.equal(director.subtitle(), 'Ồ, con gì đây?');
  run(2000);
  assert.equal(director.subtitle(), 'Mình đoán là khủng long!');
  run(1500);
  assert.equal(director.subtitle(), 'Bạn vẽ đẹp lắm.');
  director.quiet();
  run(2600);
  assert.equal(director.subtitle(), '');
});

test('subtitle lines keep every word and respect the width', () => {
  const text = 'Một câu rất dài để kiểm tra việc xuống dòng, có dấu phẩy. Hết rồi!';
  const lines = subtitleLines(text, 20);
  assert.ok(lines.every((line) => line.text.length <= 20));
  assert.equal(lines.map((line) => line.text).join(' '), text);
  assert.deepEqual(subtitleLines(''), []);
});

test('after a goodbye DORA looks happy once more and then sleeps', () => {
  const { director, shown, run, states, face } = setup();
  director.sessionOpened();
  run(500);
  director.sessionClosed({ goodbye: true });
  assert.equal(shown.at(-1), 'goodbye');
  assert.notEqual(director.state, 'sleeping');
  run(face.holdMs('goodbye') + 100);
  assert.equal(states.at(-1), 'sleeping');

  // Called back in the middle of it: awake again, and nothing sleeps later.
  director.sessionOpened();
  director.sessionClosed({ goodbye: true });
  director.sessionOpened();
  run(5000);
  assert.equal(director.state, 'idle');
});
