import assert from 'node:assert/strict';
import test from 'node:test';

import { IdentityClient } from '../../static/js/identity/client.js';

test('enrolls a voice sample as WAV and reports server advice', async () => {
  const calls = [];
  let ok = true;
  const client = new IdentityClient({
    fetchImpl: async (url, options) => {
      calls.push([url, options]);
      return {
        ok,
        json: async () =>
          ok ? { voice_samples: 1, face_samples: 0 } : { detail: 'Nói dài hơn nhé.' }
      };
    }
  });

  assert.equal((await client.enrollVoice(new ArrayBuffer(4))).voice_samples, 1);
  assert.equal(calls[0][0], '/api/identity/voice');
  assert.equal(calls[0][1].headers['Content-Type'], 'audio/wav');
  ok = false;
  await assert.rejects(client.enrollVoice(new ArrayBuffer(4)), /Nói dài hơn/);
});
