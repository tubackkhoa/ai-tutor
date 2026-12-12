// DOM rendering for the voice-agent picker, scenario card, tool activity, and
// tickets. Text from the server is always set with textContent.

import {
  agentOptionLabel,
  formatScenarioTime,
  isScenarioAgent,
  stageLabel
} from '../state/agent_state.js';

const MAX_STEPS = 40;

export class AgentPanelView {
  constructor(documentRef = document) {
    const query = (selector) => documentRef.querySelector(selector);
    this.document = documentRef;
    this.select = query('#agentSelect');
    this.restartBtn = query('#restartAgentBtn');
    this.info = query('#agentInfo');
    this.summary = query('#agentSummary');
    this.meta = query('#agentMeta');
    this.apps = query('#agentApps');
    this.suggestions = query('#agentSuggestions');
    this.section = query('#agentSection');
    this.stage = query('#agentStage');
    this.steps = query('#agentSteps');
    this.ticketList = query('#ticketList');
    this.refreshTicketsBtn = query('#refreshTicketsBtn');
  }

  renderOptions(agents, selectedId) {
    const options = agents.map((agent) => {
      const option = this.document.createElement('option');
      option.value = agent.id;
      option.textContent = agentOptionLabel(agent);
      return option;
    });
    this.select.replaceChildren(...options);
    this.select.value = selectedId;
    this.select.disabled = agents.length < 2;
  }

  renderAgent(agent, { onSuggestion }) {
    const scenario = isScenarioAgent(agent);
    this.info.hidden = !scenario;
    this.suggestions.hidden = !scenario || !agent.suggestions?.length;
    this.section.hidden = !scenario;
    this.restartBtn.hidden = !scenario;
    this.restartBtn.textContent = agent?.mode === 'hotline' ? 'GỌI LẠI' : 'PHIÊN MỚI';
    this.clearActivity();
    if (!scenario) return;

    this.summary.textContent = agent.summary || '';
    const user = agent.scenario.user || {};
    const rows = [
      ['NGƯỜI DÙNG', user.name],
      ['THUÊ BAO', agent.scenario.customer_id],
      ['THỜI ĐIỂM', formatScenarioTime(agent.scenario.current_time)],
      ['KHU VỰC', user.city]
    ].filter(([, value]) => value);
    this.meta.replaceChildren(
      ...rows.map(([label, value]) => {
        const row = this.document.createElement('div');
        const dt = this.document.createElement('dt');
        const dd = this.document.createElement('dd');
        dt.textContent = label;
        dd.textContent = value;
        row.append(dt, dd);
        return row;
      })
    );
    this.apps.textContent = (agent.scenario.apps || [])
      .map((app) => app.name)
      .join(' · ');

    const buttons = (agent.suggestions || []).map((text) => {
      const button = this.document.createElement('button');
      button.type = 'button';
      button.className = 'suggestion-chip';
      button.textContent = text;
      button.addEventListener('click', () => onSuggestion(text));
      return button;
    });
    this.suggestions.replaceChildren(...buttons);
  }

  setStage(stage) {
    this.stage.textContent = stage ? `BƯỚC: ${stageLabel(stage)}` : 'BƯỚC: —';
    this.stage.dataset.stage = stage || '';
  }

  clearActivity() {
    this.steps.replaceChildren();
    this.setStage('');
  }

  addStep({ tool, status, summary, stage }) {
    const item = this.document.createElement('li');
    item.className = `agent-step ${status === 'ok' ? 'ok' : 'error'}`;
    const name = this.document.createElement('span');
    name.className = 'agent-step-tool';
    name.textContent = tool;
    const text = this.document.createElement('span');
    text.className = 'agent-step-summary';
    text.textContent = summary;
    item.append(name, text);
    this.steps.append(item);
    while (this.steps.children.length > MAX_STEPS) {
      this.steps.firstElementChild.remove();
    }
    item.scrollIntoView?.({ block: 'nearest' });
    if (stage) this.setStage(stage);
  }

  renderTickets(tickets) {
    if (!tickets.length) {
      const empty = this.document.createElement('div');
      empty.className = 'ticket-empty';
      empty.textContent = 'Chưa có ticket. Yêu cầu có gọi công cụ sẽ được ghi ở đây.';
      this.ticketList.replaceChildren(empty);
      return;
    }
    this.ticketList.replaceChildren(...tickets.map((ticket) => this._ticket(ticket)));
  }

  _ticket(ticket) {
    const card = this.document.createElement('details');
    card.className = `ticket-card ${ticket.status}`;
    const head = this.document.createElement('summary');
    const id = this.document.createElement('span');
    id.className = 'ticket-id';
    id.textContent = ticket.id;
    const status = this.document.createElement('span');
    status.className = 'ticket-status';
    status.textContent = ticket.status_label || ticket.status;
    const template = this.document.createElement('span');
    template.className = 'ticket-template';
    template.textContent = `${ticket.category} · ${ticket.template_id}`;
    head.append(id, status, template);

    const fields = this.document.createElement('dl');
    fields.className = 'ticket-fields';
    for (const [key, value] of Object.entries(ticket.fields || {})) {
      if (value === '' || value === null || value === undefined) continue;
      const row = this.document.createElement('div');
      const dt = this.document.createElement('dt');
      const dd = this.document.createElement('dd');
      dt.textContent = key;
      dd.textContent = Array.isArray(value) ? value.join(', ') : String(value);
      row.append(dt, dd);
      fields.append(row);
    }
    card.append(head, fields);

    const calls = (ticket.attachments?.turns || []).flatMap((turn) => turn.tool_calls || []);
    if (calls.length) {
      const list = this.document.createElement('ol');
      list.className = 'ticket-calls';
      for (const call of calls) {
        const item = this.document.createElement('li');
        item.className = call.status === 'ok' ? 'ok' : 'error';
        item.textContent = `${call.name} — ${call.result_summary}`;
        list.append(item);
      }
      card.append(list);
    }
    for (const error of ticket.validation_errors || []) {
      const note = this.document.createElement('div');
      note.className = 'ticket-warning';
      note.textContent = error;
      card.append(note);
    }
    return card;
  }
}
