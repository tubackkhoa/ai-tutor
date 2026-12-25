// Runs the Silero voice model off the main thread. One message in (512
// samples at 16 kHz, or a reset), one probability out for each window.

import * as ort from '../../vendor/onnxruntime/ort.wasm.min.mjs';

const RUNTIME = new URL('../../vendor/onnxruntime/', import.meta.url).href;
const MODEL = new URL('../../vendor/silero/silero_vad.onnx', import.meta.url).href;
const CONTEXT = 64;

ort.env.wasm.wasmPaths = RUNTIME;
// More threads need cross-origin isolation, and one is enough.
ort.env.wasm.numThreads = 1;

const rate = new ort.Tensor('int64', BigInt64Array.from([16000n]), []);
let state;
let context;

function reset() {
  state = new ort.Tensor('float32', new Float32Array(2 * 128), [2, 1, 128]);
  context = new Float32Array(CONTEXT);
}

async function probability(session, samples) {
  const input = new Float32Array(CONTEXT + samples.length);
  input.set(context);
  input.set(samples, CONTEXT);
  context = samples.slice(-CONTEXT);
  const result = await session.run({
    input: new ort.Tensor('float32', input, [1, input.length]),
    state,
    sr: rate
  });
  state = result.stateN;
  return result.output.data[0];
}

reset();
const loading = ort.InferenceSession.create(MODEL, {
  executionProviders: ['wasm']
});
loading.then(
  () => self.postMessage({ type: 'ready' }),
  (error) => self.postMessage({ type: 'failed', message: String(error?.message || error) })
);

// Windows depend on each other, so they are worked through one at a time.
let queue = loading.catch(() => null);
self.onmessage = ({ data }) => {
  queue = queue.then(async (session) => {
    if (!session) return null;
    if (data.type === 'reset') reset();
    else {
      try {
        const p = await probability(session, data.samples);
        self.postMessage({ type: 'probability', run: data.run, p });
      } catch (error) {
        self.postMessage({ type: 'failed', message: String(error?.message || error) });
        return null;
      }
    }
    return session;
  });
};
