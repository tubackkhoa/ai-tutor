// The server accepts at most 20 history messages per turn and only uses the
// most recent HISTORY_LIMIT of them, so an unbounded history broke every turn
// after ten exchanges and wasted upload bandwidth on the kiosk.
export const MAX_HISTORY_MESSAGES = 12;

function newConversationId() {
  return (
    globalThis.crypto?.randomUUID?.() ||
    `conversation-${Date.now()}-${Math.random().toString(16).slice(2)}`
  );
}

export class ConversationStore {
  constructor({
    storage = null,
    key = 'companion_conversation_id',
    maxMessages = MAX_HISTORY_MESSAGES
  } = {}) {
    this.storage = storage;
    this.key = key;
    this.maxMessages = Math.max(2, maxMessages - (maxMessages % 2));
    this.id = storage?.getItem(key) || newConversationId();
    storage?.setItem(key, this.id);
    this.history = [];
  }

  // A scenario agent's opening line has no user turn before it.
  appendAssistant(assistantText) {
    if (!assistantText) return;
    this.history.push({ role: 'assistant', content: assistantText });
    this._trim();
  }

  appendTurn(userText, assistantText) {
    if (!userText || !assistantText) return;
    this.history.push(
      { role: 'user', content: userText },
      { role: 'assistant', content: assistantText }
    );
    this._trim();
  }

  _trim() {
    if (this.history.length > this.maxMessages) {
      this.history.splice(0, this.history.length - this.maxMessages);
    }
  }

  clear() {
    this.history = [];
  }

  // A new id starts a new server-side agent session (new call, new ticket).
  renew() {
    this.history = [];
    this.id = newConversationId();
    this.storage?.setItem(this.key, this.id);
    return this.id;
  }
}

export class PromptStore {
  constructor({
    storage = window.localStorage,
    key = 'tutor_system_prompt_v1'
  } = {}) {
    this.storage = storage;
    this.key = key;
    this.defaultPrompt = '';
    this.activePrompt = storage.getItem(key) || '';
  }

  setDefault(value) {
    this.defaultPrompt = value || '';
    if (!this.activePrompt) this.activePrompt = this.defaultPrompt;
  }

  save(value) {
    const trimmed = value.trim();
    this.activePrompt = trimmed || this.defaultPrompt;
    if (this.activePrompt === this.defaultPrompt) {
      this.storage.removeItem(this.key);
    } else {
      this.storage.setItem(this.key, this.activePrompt);
    }
    return this.activePrompt;
  }

  reset() {
    this.activePrompt = this.defaultPrompt;
    this.storage.removeItem(this.key);
    return this.activePrompt;
  }

  get isCustom() {
    return Boolean(
      this.activePrompt.trim() &&
        this.defaultPrompt &&
        this.activePrompt.trim() !== this.defaultPrompt.trim()
    );
  }

  get requestPrompt() {
    return this.activePrompt || this.defaultPrompt;
  }
}

