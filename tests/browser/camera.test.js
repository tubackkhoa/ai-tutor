import assert from 'node:assert/strict';
import test from 'node:test';

import {
  CameraManager,
  cameraErrorMessage
} from '../../static/js/camera/manager.js';
import { VisualContextCache } from '../../static/js/camera/context.js';

test('camera permission failure is reported and leaves mode off', async () => {
  const originalNavigator = globalThis.navigator;
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: {
      mediaDevices: {
        getUserMedia: async () => {
          throw { name: 'NotAllowedError' };
        }
      }
    }
  });
  const errors = [];
  const modes = [];
  const manager = new CameraManager({
    video: { srcObject: null },
    onError: (error) => errors.push(error),
    onModeChange: (mode) => modes.push(mode)
  });

  await assert.rejects(() => manager.enableReady());
  assert.equal(manager.mode, 'off');
  assert.equal(errors.length, 1);
  assert.deepEqual(modes, ['off']);
  assert.match(cameraErrorMessage(errors[0]), /chặn quyền camera/);

  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: originalNavigator
  });
});

test('visual context reuses recent frames for follow-ups', () => {
  let now = 100_000;
  const cache = new VisualContextCache({
    ttlMs: 90_000,
    now: () => now
  });
  cache.add({
    id: 'a',
    data: 'image',
    captured_at: now - 1_000
  });
  cache.add({
    id: 'b',
    data: 'image',
    captured_at: now - 10_000
  });

  const recent = cache.select({
    preferRecent: true,
    maxAgeMs: 90_000,
    maxImages: 2
  });
  assert.deepEqual(
    recent.map((item) => item.id),
    ['a', 'b']
  );

  now += 100_000;
  assert.deepEqual(
    cache.select({ preferRecent: true, maxAgeMs: 90_000, maxImages: 2 }),
    []
  );
});

test('camera capture produces a bounded JPEG attachment without uploading', () => {
  const originalDocument = globalThis.document;
  const drawCalls = [];
  Object.defineProperty(globalThis, 'document', {
    configurable: true,
    value: {
      createElement: () => ({
        width: 0,
        height: 0,
        getContext: () => ({
          drawImage: (...args) => drawCalls.push(args)
        }),
        toDataURL: () => 'data:image/jpeg;base64,ZmFrZS1pbWFnZQ=='
      })
    }
  });
  const manager = new CameraManager({
    video: {
      readyState: 4,
      videoWidth: 1280,
      videoHeight: 720
    }
  });
  manager.mode = 'ready';
  manager.stream = {
    getVideoTracks: () => [{ readyState: 'live' }]
  };

  const frame = manager.capture({ maxWidth: 640, quality: 0.7 });

  assert.equal(frame.mime_type, 'image/jpeg');
  assert.equal(frame.width, 640);
  assert.equal(frame.height, 360);
  assert.equal(frame.data, 'ZmFrZS1pbWFnZQ==');
  assert.equal(frame.source, 'camera');
  assert.equal(drawCalls.length, 1);

  Object.defineProperty(globalThis, 'document', {
    configurable: true,
    value: originalDocument
  });
});

