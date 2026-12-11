import assert from 'node:assert/strict';
import test from 'node:test';

import { MemoryClient } from '../../static/js/memory/client.js';

test('memory client uses inspect, edit, and delete endpoints', async () => {
  const requests = [];
  const fetchImpl = async (url, options = {}) => {
    requests.push([url, options.method || 'GET']);
    if (url === '/api/memories' && (!options.method || options.method === 'GET')) {
      return {
        ok: true,
        json: async () => ({ items: [{ id: 'm1', text: 'Likes blue' }] })
      };
    }
    if (options.method === 'PATCH') {
      return { ok: true, json: async () => ({ id: 'm1', text: 'Likes green' }) };
    }
    if (options.method === 'POST') {
      return {
        ok: true,
        json: async () => ({
          id: 'm2',
          text: 'Likes math',
          deleted_expired: 1
        })
      };
    }
    return { ok: true, json: async () => ({}) };
  };
  const client = new MemoryClient({ fetchImpl });

  assert.equal((await client.list())[0].id, 'm1');
  await client.create({ name: 'Alice', text: 'Likes math' });
  await client.update('m1', { text: 'Likes green' });
  await client.delete('m1');
  await client.deleteByName('Alice');
  assert.equal((await client.compact()).deleted_expired, 1);
  assert.deepEqual(requests, [
    ['/api/memories', 'GET'],
    ['/api/memories', 'POST'],
    ['/api/memories/m1', 'PATCH'],
    ['/api/memories/m1', 'DELETE'],
    ['/api/memories/by-name/Alice', 'DELETE'],
    ['/api/memories/compact', 'POST']
  ]);
});


test('memory client reflects and surfaces the server reason on failure', async () => {
  const calls = [];
  const client = new MemoryClient({
    fetchImpl: async (url, options = {}) => {
      calls.push([url, options.method]);
      if (calls.length === 1) {
        return { ok: true, json: async () => ({ summary: null, source_count: 0 }) };
      }
      return {
        ok: false,
        json: async () => ({ detail: 'Model-based memory is off.' })
      };
    }
  });

  assert.deepEqual(await client.reflect(), { summary: null, source_count: 0 });
  await assert.rejects(client.reflect(), /Model-based memory is off/);
  assert.deepEqual(calls[0], ['/api/memories/reflect', 'POST']);
});
