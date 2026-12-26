import assert from 'node:assert/strict';
import test from 'node:test';

import { PreferencesClient } from '../../static/js/settings/client.js';

const answer = (status, body) => ({ ok: status < 400, status, json: async () => body });

test('loads and saves the choice', async () => {
  const calls = [];
  const client = new PreferencesClient({
    fetchImpl: async (url, options) => {
      calls.push([url, options?.method || 'GET', options?.body]);
      return answer(200, { age_group: '4-6' });
    }
  });
  assert.equal((await client.load()).age_group, '4-6');
  assert.equal((await client.save({ age_group: '4-6' })).age_group, '4-6');
  assert.deepEqual(calls, [
    ['/api/preferences', 'GET', undefined],
    ['/api/preferences', 'PUT', '{"age_group":"4-6"}']
  ]);
});

test('a refused or broken answer is an error with words for the page', async () => {
  const refusing = (response) => new PreferencesClient({ fetchImpl: async () => response });
  await assert.rejects(refusing(answer(500, { detail: 'Hỏng' })).load(), /Hỏng/);
  await assert.rejects(
    refusing({ ok: true, json: async () => Promise.reject(new Error()) }).load(),
    /chưa đổi/
  );
  const offline = new PreferencesClient({
    fetchImpl: async () => {
      throw new TypeError('Failed to fetch');
    }
  });
  await assert.rejects(offline.save({ age_group: '4-6' }), /chưa đổi/);
});
