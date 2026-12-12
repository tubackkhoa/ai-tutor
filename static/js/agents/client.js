// HTTP access to the voice-agent catalog and the simulated tickets.

export class AgentClient {
  constructor({ fetchImpl = (...args) => globalThis.fetch(...args) } = {}) {
    this.fetch = fetchImpl;
  }

  async list() {
    const response = await this.fetch('/api/agents');
    if (!response.ok) throw new Error('Không tải được danh sách tác tử.');
    return response.json();
  }

  async tickets(agentId = null, limit = 20) {
    const params = new URLSearchParams({ limit: String(limit) });
    if (agentId) params.set('agent_id', agentId);
    const response = await this.fetch(`/api/tickets?${params}`);
    if (!response.ok) throw new Error('Không tải được ticket.');
    const data = await response.json();
    return Array.isArray(data.tickets) ? data.tickets : [];
  }
}
