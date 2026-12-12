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

test('turn config names the agent and agent_step events reach the handler', async () => {
  const originalWindowLocation = globalThis.location;
  const originalWebSocket = globalThis.WebSocket;
  const sent = [];
  const steps = [];
  globalThis.location = { protocol: 'http:', host: 'test.local' };
  globalThis.WebSocket = class extends FakeWebSocket {
    send(payload) {
      sent.push(payload);
    }
  };

  try {
    const client = new TurnSocketClient({ onAgentStep: (step) => steps.push(step) });
    client.start({ inputMode: 'greeting', agentId: 'telecom-4g-fault' });
    const socket = FakeWebSocket.instance;
    socket.readyState = FakeWebSocket.OPEN;
    socket.onopen();
    const config = JSON.parse(sent[0]);
    assert.equal(config.agent_id, 'telecom-4g-fault');
    assert.equal(config.input_mode, 'greeting');

    const step = {
      type: 'agent_step',
      tool: 'tiep_nhan.classify',
      status: 'ok',
      summary: 'Đã phân loại',
      stage: 'intake'
    };
    socket.onmessage({ data: JSON.stringify(step) });
    await client.messageChain;
    assert.deepEqual(steps, [step]);

    client.start({ inputMode: 'text', text: 'hi' });
    FakeWebSocket.instance.readyState = FakeWebSocket.OPEN;
    FakeWebSocket.instance.onopen();
    assert.equal(JSON.parse(sent[1]).agent_id, 'dora');
  } finally {
    globalThis.location = originalWindowLocation;
    globalThis.WebSocket = originalWebSocket;
  }
});
