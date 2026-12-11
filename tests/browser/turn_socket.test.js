import assert from 'node:assert/strict';
import test from 'node:test';

import { TurnSocketClient } from '../../static/js/transport/turn_socket.js';

class FakeWebSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSED = 3;
  static instance = null;

  constructor() {
    this.readyState = FakeWebSocket.CONNECTING;
    FakeWebSocket.instance = this;
  }

  send() {}
  close() {
    this.readyState = FakeWebSocket.CLOSED;
  }
}

test('socket close waits for pending message handlers before finalizing turn state', async () => {
  const originalWindowLocation = globalThis.location;
  const originalWebSocket = globalThis.WebSocket;
  let resolveTtsStart;
  let closed = false;

  globalThis.location = {
    protocol: 'http:',
    host: 'test.local'
  };
  globalThis.WebSocket = FakeWebSocket;

  try {
    const client = new TurnSocketClient({
      onTtsStart: () =>
        new Promise((resolve) => {
          resolveTtsStart = resolve;
        }),
      onClose: () => {
        closed = true;
      }
    });
    client.start({ inputMode: 'text' });
    const socket = FakeWebSocket.instance;
    socket.readyState = FakeWebSocket.OPEN;
    socket.onopen();
    socket.onmessage({
      data: JSON.stringify({ type: 'tts_start', sample_rate: 22050 })
    });
    socket.onclose({ wasClean: true });

    await Promise.resolve();
    assert.equal(closed, false);

    resolveTtsStart();
    await client.messageChain;
    await Promise.resolve();
    assert.equal(closed, true);
  } finally {
    globalThis.location = originalWindowLocation;
    globalThis.WebSocket = originalWebSocket;
  }
});
