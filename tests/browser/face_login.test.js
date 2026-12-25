import assert from 'node:assert/strict';
import test from 'node:test';

import {
  faceSignIn,
  pause,
  PICTURE_TIMES_MS,
  TURN_CUE_MS,
  turnText
} from '../../static/login/face/flow.js';
import { encodeWav } from '../../static/login/face/recorder.js';

const CHALLENGE = { challenge_id: 'c1', phrase: 'mèo con', action: 'turn_left' };

function setup({ verify = { ok: true }, challenge, open } = {}) {
  const log = [];
  const recorder = {
    open: async (signal) => {
      log.push('open');
      await open?.(signal);
    },
    record: () => log.push('record'),
    picture: async () => {
      log.push('picture');
      return new Blob(['jpeg'], { type: 'image/jpeg' });
    },
    finish: () => {
      log.push('finish');
      return new ArrayBuffer(4);
    },
    close: () => log.push('close')
  };
  const requests = [];
  const fetchImpl = async (path, options) => {
    log.push(path);
    requests.push(options);
    if (path.endsWith('challenge')) {
      return challenge ?? { ok: true, json: async () => CHALLENGE };
    }
    return verify;
  };
  const controller = new AbortController();
  const options = {
    recorder,
    fetchImpl,
    show: ({ step }) => log.push(step),
    signal: controller.signal,
    wait: async (_, signal) => signal.throwIfAborted()
  };
  return { log, requests, controller, options };
}

test('a login opens the devices first and closes them before sending', async () => {
  const { log, requests, options } = setup();
  assert.equal(await faceSignIn(options), null);
  const order = ['open', '/api/auth/challenge', 'record', 'finish', 'close', '/api/auth/verify'];
  assert.deepEqual(log.filter((entry) => order.includes(entry)).slice(0, 6), order);
  const form = requests[1].body;
  assert.equal(form.get('challenge_id'), 'c1');
  assert.equal(form.getAll('frames').length, 6);
  assert.equal(form.get('audio').type, 'audio/wav');
});

test('four pictures look ahead and two follow the request to turn', async () => {
  const { log, options } = setup();
  await faceSignIn(options);
  const cue = log.indexOf(turnText('turn_left'));
  assert.equal(log.slice(0, cue).filter((e) => e === 'picture').length, 4);
  assert.equal(log.slice(cue).filter((e) => e === 'picture').length, 2);
  assert.ok(PICTURE_TIMES_MS[3] < TURN_CUE_MS && TURN_CUE_MS < PICTURE_TIMES_MS[4]);
  assert.notEqual(turnText('turn_left'), turnText('turn_right'));
});

test('the server message is shown, whatever went wrong', async () => {
  const detail = 'DORA chưa nhận ra bạn.';
  const refusal = { ok: false, json: async () => ({ detail }) };
  assert.equal(await faceSignIn(setup({ verify: refusal }).options), detail);
  const early = setup({ challenge: refusal });
  assert.equal(await faceSignIn(early.options), detail);
  assert.ok(!early.log.includes('record'));
  assert.equal(early.log.at(-1), 'close');
  const offline = setup();
  offline.options.fetchImpl = async () => {
    throw new TypeError('offline');
  };
  assert.match(await faceSignIn(offline.options), /Chưa kết nối/);
});

test('refused permission asks the server for nothing', async () => {
  const { log, options } = setup({
    open: async () => {
      throw Object.assign(new Error('x'), { userMessage: 'Chưa cho phép.' });
    }
  });
  assert.equal(await faceSignIn(options), 'Chưa cho phép.');
  assert.deepEqual(log, ['open', 'close']);
});

test('switching off while recording sends nothing', async () => {
  const { log, controller, options } = setup();
  options.recorder.record = () => controller.abort();
  assert.equal(await faceSignIn(options), '');
  assert.equal(log.at(-1), 'close');
  assert.ok(!log.includes('/api/auth/verify'));
});

test('pause ends at once when aborted', async () => {
  const controller = new AbortController();
  const waiting = pause(60_000, controller.signal);
  controller.abort();
  await assert.rejects(waiting, { name: 'AbortError' });
  await assert.rejects(pause(1, controller.signal), { name: 'AbortError' });
});

test('sound becomes 16 kHz mono PCM16', () => {
  const view = new DataView(encodeWav([new Float32Array(4800).fill(0.5)], 48000));
  assert.equal(view.byteLength, 44 + 1600 * 2);
  assert.equal(view.getUint32(24, true), 16000);
  assert.equal(view.getUint32(40, true), 3200);
  assert.equal(view.getInt16(44, true), Math.trunc(0.5 * 0x7fff));
});
