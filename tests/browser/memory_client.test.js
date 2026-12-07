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
    return { ok: true, json: async () => ({}) };
  };
  const client = new MemoryClient({ fetchImpl });

  assert.equal((await client.list())[0].id, 'm1');
  await client.update('m1', { text: 'Likes green' });
  await client.delete('m1');
  assert.deepEqual(requests, [
    ['/api/memories', 'GET'],
    ['/api/memories/m1', 'PATCH'],
    ['/api/memories/m1', 'DELETE']
  ]);
});

