import assert from 'node:assert/strict';
import test from 'node:test';

import { AgentClient } from '../../static/js/agents/client.js';
import {
  AgentSelection,
  DEFAULT_AGENT_ID,
  agentOptionLabel,
  formatScenarioTime,
  isScenarioAgent,
  pickAgent,
  stageLabel
} from '../../static/js/state/agent_state.js';
import { ConversationStore } from '../../static/js/state/store.js';

class MemoryStorage {
  constructor() {
    this.values = new Map();
  }
  getItem(key) {
    return this.values.has(key) ? this.values.get(key) : null;
  }
  setItem(key, value) {
    this.values.set(key, String(value));
  }
  removeItem(key) {
    this.values.delete(key);
  }
}

const AGENTS = [
  { id: 'dora', title: 'DORA', mode: 'companion', scenario: null },
  {
    id: 'telecom-4g-fault',
    title: 'Tổng đài 198: báo hỏng 4G',
    mode: 'hotline',
    scenario: { current_time: '2026-12-05T15:30:00+07:00' }
  },
  { id: 'telecom-topup', title: 'Nạp tiền', mode: 'assistant', scenario: {} }
];

test('agent selection persists scenario agents and forgets the default', () => {
  const storage = new MemoryStorage();
  const selection = new AgentSelection({ storage });
  assert.equal(selection.id, DEFAULT_AGENT_ID);
  selection.select('telecom-topup');
  assert.equal(new AgentSelection({ storage }).id, 'telecom-topup');
  selection.select('dora');
  assert.equal(storage.getItem('dora_agent_id_v1'), null);
});

test('pickAgent falls back to DORA for unknown or removed agents', () => {
  assert.equal(pickAgent(AGENTS, 'telecom-topup').id, 'telecom-topup');
  assert.equal(pickAgent(AGENTS, 'gone').id, 'dora');
  assert.equal(pickAgent([], 'x'), null);
  assert.equal(isScenarioAgent(AGENTS[0]), false);
  assert.equal(isScenarioAgent(AGENTS[1]), true);
});

test('labels for options, stages, and scenario clocks', () => {
  assert.equal(agentOptionLabel(AGENTS[0]), 'DORA · Bạn đồng hành');
  assert.equal(agentOptionLabel(AGENTS[1]), 'Tổng đài · Tổng đài 198: báo hỏng 4G');
  assert.equal(agentOptionLabel(AGENTS[2]), 'Trợ lý · Nạp tiền');
  assert.equal(stageLabel('must_transfer'), 'CHUYỂN ĐTV');
  assert.equal(stageLabel('custom'), 'CUSTOM');
  // The scenario's own clock, independent of the browser time zone.
  assert.equal(formatScenarioTime('2026-12-05T15:30:00+07:00'), '15:30 · 05/12/2026');
  assert.equal(formatScenarioTime('bad'), '');
});

test('greeting-first history and renewing a conversation', () => {
  const storage = new MemoryStorage();
  const store = new ConversationStore({ storage, maxMessages: 4 });
  const firstId = store.id;
  store.appendAssistant('Xin chào.');
  store.appendTurn('Mất 4G', 'Dạ.');
  store.appendTurn('Đúng rồi', 'Dạ, cho em xin 4 số.');
  assert.equal(store.history.length, 4);
  assert.equal(store.history[0].content, 'Mất 4G');
  store.appendAssistant('');
  assert.equal(store.history.length, 4);

  const renewed = store.renew();
  assert.notEqual(renewed, firstId);
  assert.deepEqual(store.history, []);
  assert.equal(storage.getItem('companion_conversation_id'), renewed);
});

test('agent client builds ticket queries and reports failures', async () => {
  const urls = [];
  const client = new AgentClient({
    fetchImpl: async (url) => {
      urls.push(url);
      if (url === '/api/agents') return { ok: false };
      return { ok: true, json: async () => ({ tickets: [{ id: 'TK-1' }] }) };
    }
  });
  assert.deepEqual(await client.tickets('telecom-topup', 5), [{ id: 'TK-1' }]);
  assert.equal(urls[0], '/api/tickets?limit=5&agent_id=telecom-topup');
  await assert.rejects(() => client.list(), /danh sách tác tử/);
});
