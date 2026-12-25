import assert from 'node:assert/strict';
import test from 'node:test';

import {
  ConversationStore,
  PromptStore
} from '../../static/js/state/store.js';

class MemoryStorage {
  constructor() {
    this.values = new Map();
  }

  getItem(key) {
    return this.values.get(key) ?? null;
  }

  setItem(key, value) {
    this.values.set(key, value);
  }

  removeItem(key) {
    this.values.delete(key);
  }
}

test('conversation store appends complete turns and clears', () => {
  const store = new ConversationStore();
  store.appendTurn('Hello', 'Hi');
  store.appendTurn('', 'ignored');

  assert.deepEqual(store.history, [
    { role: 'user', content: 'Hello' },
    { role: 'assistant', content: 'Hi' }
  ]);

  store.clear();
  assert.deepEqual(store.history, []);
});

test('prompt store persists custom prompts and resets to default', () => {
  const storage = new MemoryStorage();
  const store = new PromptStore({ storage });
  store.setDefault('Default prompt');
  store.save('Custom prompt');

  assert.equal(store.isCustom, true);
  assert.equal(storage.getItem(store.key), 'Custom prompt');

  assert.equal(store.reset(), 'Default prompt');
  assert.equal(store.isCustom, false);
  assert.equal(storage.getItem(store.key), null);
});

test('conversation store keeps only the most recent complete turns', () => {
  const store = new ConversationStore({ maxMessages: 4 });
  for (let i = 1; i <= 5; i++) store.appendTurn(`q${i}`, `a${i}`);

  assert.deepEqual(store.history, [
    { role: 'user', content: 'q4' },
    { role: 'assistant', content: 'a4' },
    { role: 'user', content: 'q5' },
    { role: 'assistant', content: 'a5' }
  ]);
});
