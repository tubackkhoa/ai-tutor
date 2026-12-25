import assert from 'node:assert/strict';
import test from 'node:test';

import {
  joinWav16k,
  downsampleTo16k,
  encodeWav16k,
  mergeFloat32Chunks
} from '../../static/js/audio/wav.js';

test('WAV encoder writes a 16 kHz mono PCM16 header', () => {
  const buffer = encodeWav16k(new Float32Array([0, 0.5, -0.5]));
  const view = new DataView(buffer);
  const text = (offset, length) =>
    String.fromCharCode(
      ...new Uint8Array(buffer, offset, length)
    );

  assert.equal(text(0, 4), 'RIFF');
  assert.equal(text(8, 4), 'WAVE');
  assert.equal(view.getUint16(20, true), 1);
  assert.equal(view.getUint16(22, true), 1);
  assert.equal(view.getUint32(24, true), 16000);
  assert.equal(view.getUint32(40, true), 6);
});

test('downsampling preserves duration approximately', () => {
  const input = new Float32Array(48000);
  assert.equal(downsampleTo16k(input, 48000).length, 16000);
});

test('merging chunks preserves order and length', () => {
  const merged = mergeFloat32Chunks([
    new Float32Array([1, 2]),
    new Float32Array([3])
  ]);

  assert.deepEqual([...merged], [1, 2, 3]);
});


test('two recordings join into one valid WAV', () => {
  const joined = joinWav16k(
    encodeWav16k(new Float32Array([0.5, 0.5])),
    encodeWav16k(new Float32Array([-1]))
  );
  assert.deepEqual(
    new Uint8Array(joined),
    new Uint8Array(encodeWav16k(new Float32Array([0.5, 0.5, -1])))
  );
});
