import assert from 'node:assert/strict';
import test from 'node:test';

import {
  CameraManager,
  cameraErrorMessage
} from '../../static/js/camera/manager.js';
import { VisualContextCache } from '../../static/js/camera/context.js';
import {
  fitImageDimensions,
  imageFileToAttachment
} from '../../static/js/camera/upload.js';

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

  const frame = manager.capture({ maxDimension: 640, quality: 0.7 });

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

test('image dimensions preserve aspect ratio and cap the longest edge', () => {
  assert.deepEqual(fitImageDimensions(4000, 3000), {
    width: 1280,
    height: 960
  });
  assert.deepEqual(fitImageDimensions(1080, 1920), {
    width: 720,
    height: 1280
  });
  assert.deepEqual(fitImageDimensions(640, 480), {
    width: 640,
    height: 480
  });
});

test('large uploaded images are resized and re-encoded before attachment', async () => {
  const originalDocument = globalThis.document;
  const originalImage = globalThis.Image;
  const originalFileReader = globalThis.FileReader;
  const encodedCalls = [];

  class FakeImage {
    naturalWidth = 4000;
    naturalHeight = 3000;

    set src(_value) {
      queueMicrotask(() => this.onload());
    }
  }

  class FakeFileReader {
    readAsDataURL() {
      this.result = 'data:image/png;base64,large-source';
      queueMicrotask(() => this.onload());
    }
  }

  Object.defineProperty(globalThis, 'Image', {
    configurable: true,
    value: FakeImage
  });
  Object.defineProperty(globalThis, 'FileReader', {
    configurable: true,
    value: FakeFileReader
  });
  Object.defineProperty(globalThis, 'document', {
    configurable: true,
    value: {
      createElement: () => ({
        width: 0,
        height: 0,
        getContext: () => ({ fillRect() {}, drawImage() {} }),
        toDataURL: function (_type, quality) {
          encodedCalls.push({ width: this.width, height: this.height, quality });
          return `data:image/jpeg;base64,${'A'.repeat(100)}`;
        }
      })
    }
  });

  try {
    const attachment = await imageFileToAttachment({
      type: 'image/png',
      size: 8_000_000
    });

    assert.equal(attachment.mime_type, 'image/jpeg');
    assert.equal(attachment.width, 1280);
    assert.equal(attachment.height, 960);
    assert.equal(attachment.source, 'upload');
    assert.equal(encodedCalls.length, 1);
    assert.equal(encodedCalls[0].quality, 0.86);
  } finally {
    Object.defineProperty(globalThis, 'document', {
      configurable: true,
      value: originalDocument
    });
    Object.defineProperty(globalThis, 'Image', {
      configurable: true,
      value: originalImage
    });
    Object.defineProperty(globalThis, 'FileReader', {
      configurable: true,
      value: originalFileReader
    });
  }
});


test('a still scene is sent again before its observation goes stale', () => {
  const originalNow = Date.now;
  let now = 1_000_000;
  Date.now = () => now;
  try {
    let sent = 0;
    const manager = new CameraManager({ video: { readyState: 4 } });
    manager.mode = 'live';
    manager.isReady = () => true;
    manager.capture = () => { sent += 1; return {}; };
    manager._frameSignature = () => Float32Array.from([0.5]);
    const sample = () => {
      manager._sampleLiveFrame();
      manager.liveBusy = false;
    };
    sample();
    now += 8_000;
    sample();
    assert.equal(sent, 1);
    now += 56_000;
    sample();
    assert.equal(sent, 2);
  } finally {
    Date.now = originalNow;
  }
});

test('faces are watched only in Live Vision and one look at a time', async () => {
  let looks = 0;
  let release;
  const manager = new CameraManager({
    video: { readyState: 4 },
    onWatchFrame: () => {
      looks += 1;
      return new Promise((resolve) => { release = resolve; });
    }
  });
  manager.isReady = () => true;
  manager.mode = 'ready';
  await manager._watch();
  assert.equal(looks, 0);

  manager.mode = 'live';
  const first = manager._watch();
  await manager._watch();
  assert.equal(looks, 1);
  release();
  await first;
  manager.onWatchFrame = async () => { throw new Error('offline'); };
  await manager._watch();
  assert.equal(manager.watchBusy, false);
});
