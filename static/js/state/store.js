export class ConversationStore {
  constructor({
    storage = null,
    key = 'companion_conversation_id'
  } = {}) {
    this.storage = storage;
    this.key = key;
    this.id =
      storage?.getItem(key) ||
      globalThis.crypto?.randomUUID?.() ||
      `conversation-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    storage?.setItem(key, this.id);
    this.history = [];
  }

  appendTurn(userText, assistantText) {
    if (!userText || !assistantText) return;
    this.history.push(
      { role: 'user', content: userText },
      { role: 'assistant', content: assistantText }
    );
  }

  clear() {
    this.history = [];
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

