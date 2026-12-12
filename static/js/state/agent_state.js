// Which voice agent answers, plus small pure helpers for the agent panel.
// DORA is the default; scenario agents use simulated app data on the server.

export const DEFAULT_AGENT_ID = 'dora';

const STAGE_LABELS = {
  intake: 'TIẾP NHẬN',
  verify: 'XÁC THỰC',
  verified: 'ĐÃ XÁC THỰC',
  must_transfer: 'CHUYỂN ĐTV',
  assist: 'KIỂM TRA & XỬ LÝ',
  closed: 'ĐÃ KẾT THÚC'
};

export function stageLabel(stage) {
  return STAGE_LABELS[stage] || String(stage || '—').toUpperCase();
}

export function pickAgent(agents, wantedId) {
  const list = Array.isArray(agents) ? agents : [];
  return (
    list.find((agent) => agent.id === wantedId) ||
    list.find((agent) => agent.id === DEFAULT_AGENT_ID) ||
    list[0] ||
    null
  );
}

export function isScenarioAgent(agent) {
  return Boolean(agent && agent.id !== DEFAULT_AGENT_ID && agent.scenario);
}

// "2026-12-05T15:30:00+07:00" -> "15:30 · 05/12/2026", in the scenario's own
// clock (no conversion to the browser's time zone).
export function formatScenarioTime(iso) {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(String(iso || ''));
  if (!match) return '';
  const [, year, month, day, hour, minute] = match;
  return `${hour}:${minute} · ${day}/${month}/${year}`;
}

export function agentOptionLabel(agent) {
  if (!agent) return '';
  if (agent.mode === 'companion') return `${agent.title} · Bạn đồng hành`;
  const kind = agent.mode === 'hotline' ? 'Tổng đài' : 'Trợ lý';
  return `${kind} · ${agent.title}`;
}

export class AgentSelection {
  constructor({ storage = null, key = 'dora_agent_id_v1' } = {}) {
    this.storage = storage;
    this.key = key;
    this.id = storage?.getItem(key) || DEFAULT_AGENT_ID;
  }

  select(id) {
    this.id = id || DEFAULT_AGENT_ID;
    if (this.id === DEFAULT_AGENT_ID) {
      this.storage?.removeItem(this.key);
    } else {
      this.storage?.setItem(this.key, this.id);
    }
    return this.id;
  }
}
