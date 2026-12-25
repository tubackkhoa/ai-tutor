import assert from 'node:assert/strict';
import test from 'node:test';

import { openSession, profileStorageKey } from '../../static/js/state/session.js';
import { isSignedIn, signIn } from '../../static/login/login.js';

const me = (profile) => ({
  status: 200,
  ok: true,
  json: async () => ({ profile, display_name: 'An' })
});
const refused = { status: 401, ok: false, json: async () => ({}) };

function page(answer) {
  const left = [];
  const calls = [];
  const listeners = {};
  return {
    left,
    calls,
    listeners,
    answer,
    async fetch(url, options) {
      calls.push([url, options?.method || 'GET']);
      const result = this.answer(url);
      if (result instanceof Error) throw result;
      return result;
    },
    location: { replace: (url) => left.push(url) },
    addEventListener: (name, listener) => {
      listeners[name] = listener;
    }
  };
}

const wait = async () => {};
const settle = () => new Promise((resolve) => setImmediate(resolve));

test('profile default keeps the original storage keys', async () => {
  assert.equal(profileStorageKey('k', 'default'), 'k');
  const target = page(() => me('default'));
  const button = { hidden: true };
  const session = await openSession({ target, logoutButton: button, wait });
  assert.equal(
    session.storageKey('companion_conversation_id'),
    'companion_conversation_id'
  );
  assert.equal(button.hidden, true);
});

test('two people on one computer use different storage keys', async () => {
  const keys = [];
  for (const profile of ['an', 'binh']) {
    const session = await openSession({ target: page(() => me(profile)), wait });
    keys.push(session.storageKey('tutor_system_prompt_v1'));
  }
  assert.deepEqual(keys, [
    'tutor_system_prompt_v1:an',
    'tutor_system_prompt_v1:binh'
  ]);
});

test('without a session the page never starts and opens the login', async () => {
  const target = page(() => refused);
  let started = false;
  openSession({ target, wait }).then(() => {
    started = true;
  });
  await settle();
  assert.equal(started, false);
  assert.deepEqual(target.left, ['/login']);
});

test('a failed connection asks the server and leaves only on 401', async () => {
  const target = page(() => me('an'));
  const session = await openSession({ target, wait });
  target.answer = () => new Error('offline');
  await session.check();
  target.answer = () => ({ status: 503, ok: false });
  await session.check();
  assert.deepEqual(target.left, []);
  target.answer = () => refused;
  await Promise.all([session.check(), session.check()]);
  await session.check();
  assert.deepEqual(target.left, ['/login']);
});

test('any refused request checks the session', async () => {
  const target = page(() => me('an'));
  await openSession({ target, wait });
  target.answer = () => refused;
  assert.equal((await target.fetch('/api/memories')).status, 401);
  await settle();
  assert.deepEqual(target.calls.slice(-2), [
    ['/api/memories', 'GET'],
    ['/api/auth/me', 'GET']
  ]);
  assert.deepEqual(target.left, ['/login']);
});

test('a server that does not answer never borrows another profile', async () => {
  const target = page(() => new Error('offline'));
  const session = await openSession({ target, wait });
  assert.equal(target.calls.length, 3);
  assert.equal(session.storageKey('k'), 'k:unknown');
});

test('logout leaves only once the server ended the session', async () => {
  const target = page(() => me('an'));
  let click;
  const button = {
    hidden: true,
    addEventListener: (_, listener) => {
      click = listener;
    }
  };
  await openSession({ target, logoutButton: button, wait });
  assert.equal(button.hidden, false);
  assert.equal(button.textContent, 'ĐĂNG XUẤT / An');
  target.answer = () => new Error('offline');
  await click();
  assert.deepEqual(target.left, []);
  assert.equal(button.disabled, false);
  target.answer = () => ({ status: 204, ok: true });
  await click();
  assert.deepEqual(target.calls.at(-1), ['/api/auth/logout', 'POST']);
  assert.deepEqual(target.left, ['/login']);
});

test('login shows the server message, or a network hint', async () => {
  const account = { profile: 'an', password: 'x' };
  const answer = (response) => ({ ...account, fetchImpl: async () => response });
  assert.equal(await signIn(answer({ ok: true })), null);
  const detail = 'Mã hồ sơ hoặc mật khẩu chưa đúng.';
  assert.equal(
    await signIn(answer({ ok: false, json: async () => ({ detail }) })),
    detail
  );
  const offline = async () => {
    throw new TypeError('offline');
  };
  assert.match(await signIn({ ...account, fetchImpl: offline }), /Chưa kết nối/);
  assert.equal(await isSignedIn(offline), false);
  assert.equal(await isSignedIn(async () => ({ ok: true })), true);
});
