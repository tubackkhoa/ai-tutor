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

test('turn config reports the age of the newest cached frame', () => {
  const originalWindowLocation = globalThis.location;
  const originalWebSocket = globalThis.WebSocket;
  const sent = [];
  globalThis.location = { protocol: 'http:', host: 'test.local' };
  globalThis.WebSocket = class extends FakeWebSocket {
    send(payload) {
      sent.push(payload);
    }
  };

  try {
    const client = new TurnSocketClient({});
    client.start({ inputMode: 'text', text: 'What color is it?', recentVisualAgeMs: 4200 });
    FakeWebSocket.instance.onopen();
    client.start({ inputMode: 'text', text: 'Hello' });
    FakeWebSocket.instance.onopen();

    assert.equal(JSON.parse(sent[0]).recent_visual_age_ms, 4200);
    assert.equal(JSON.parse(sent[1]).recent_visual_age_ms, null);
  } finally {
    globalThis.location = originalWindowLocation;
    globalThis.WebSocket = originalWebSocket;
  }
});

function withSocketCapture(run) {
  const originalWindowLocation = globalThis.location;
  const originalWebSocket = globalThis.WebSocket;
  const sent = [];
  globalThis.location = { protocol: 'http:', host: 'test.local' };
  globalThis.WebSocket = class extends FakeWebSocket {
    send(payload) {
      sent.push(payload);
    }
  };
  try {
    run(sent);
  } finally {
    globalThis.location = originalWindowLocation;
    globalThis.WebSocket = originalWebSocket;
  }
}

test('provisional audio turn waits for an explicit commit', () => {
  withSocketCapture((sent) => {
    const client = new TurnSocketClient({});
    const audio = new ArrayBuffer(4);
    client.start({ inputMode: 'audio', audio, awaitCommit: true });
    const socket = FakeWebSocket.instance;
    socket.readyState = FakeWebSocket.OPEN;
    socket.onopen();

    assert.equal(JSON.parse(sent[0]).await_commit, true);
    assert.equal(sent[1], audio);
    assert.equal(sent.length, 2);

    assert.equal(client.commit(), true);
    assert.deepEqual(JSON.parse(sent[2]), { type: 'commit' });
  });
});

test('commit before the socket opens is sent right after the audio', () => {
  withSocketCapture((sent) => {
    const client = new TurnSocketClient({});
    const audio = new ArrayBuffer(4);
    client.start({ inputMode: 'audio', audio, awaitCommit: true });

    assert.equal(client.commit(), true);
    assert.equal(sent.length, 0);

    const socket = FakeWebSocket.instance;
    socket.readyState = FakeWebSocket.OPEN;
    socket.onopen();

    assert.equal(sent[1], audio);
    assert.deepEqual(JSON.parse(sent[2]), { type: 'commit' });
  });
});

test('commit fails when the provisional socket is gone', () => {
  withSocketCapture(() => {
    const client = new TurnSocketClient({});
    client.start({ inputMode: 'audio', audio: new ArrayBuffer(4), awaitCommit: true });
    client.abort();

    assert.equal(client.commit(), false);
  });
});

test('ordinary turns do not ask the server to wait for a commit', () => {
  withSocketCapture((sent) => {
    const client = new TurnSocketClient({});
    client.start({ inputMode: 'audio', audio: new ArrayBuffer(4) });
    FakeWebSocket.instance.onopen();

    assert.equal(JSON.parse(sent[0]).await_commit, false);
  });
});

test('the client asks for expressions and passes them on in order', async () => {
  const originalWindowLocation = globalThis.location;
  const originalWebSocket = globalThis.WebSocket;
  globalThis.location = { protocol: 'http:', host: 'test.local' };
  globalThis.WebSocket = FakeWebSocket;

  try {
    const events = [];
    const client = new TurnSocketClient({
      onTranscript: () => events.push('transcript'),
      onNameCalled: (message) => events.push(`called ${message.only_name}`),
      onExpression: (message) =>
        events.push(`${message.id} ${message.intensity} ${message.sentence}`),
      onTtsStart: () => events.push('tts_start')
    });
    client.start({ inputMode: 'text' });
    const socket = FakeWebSocket.instance;
    let config = null;
    socket.send = (data) => (config = JSON.parse(data));
    socket.readyState = FakeWebSocket.OPEN;
    socket.onopen();
    assert.equal(config.expressions, true);
    for (const message of [
      { type: 'transcript', text: 'DORA ơi' },
      { type: 'name_called', only_name: true },
      { type: 'expression', id: 'obedient', intensity: 2, sentence: 0 },
      { type: 'tts_start', sample_rate: 24000 }
    ]) {
      socket.onmessage({ data: JSON.stringify(message) });
    }
    await client.messageChain;
    assert.deepEqual(events, ['transcript', 'called true', 'obedient 2 0', 'tts_start']);
  } finally {
    globalThis.location = originalWindowLocation;
    globalThis.WebSocket = originalWebSocket;
  }
});
