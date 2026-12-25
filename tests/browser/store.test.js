import assert from 'node:assert/strict';
import test from 'node:test';

import {
  ConversationStore,
  INTERRUPTED_MARK,
  PromptStore,
  UNANSWERED_MARK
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

test('an interrupted reply is stored as far as it was heard', () => {
  const store = new ConversationStore();
  store.appendInterrupted('Kể chuyện đi', 'Ngày xưa có');
  store.appendInterrupted('Thôi hát đi', '');

  assert.deepEqual(store.history, [
    { role: 'user', content: 'Kể chuyện đi' },
    { role: 'assistant', content: `Ngày xưa có ${INTERRUPTED_MARK}` },
    { role: 'user', content: 'Thôi hát đi' },
    { role: 'assistant', content: UNANSWERED_MARK }
  ]);
});

test('an interrupted reply replaces its whole version', () => {
  const store = new ConversationStore();
  store.appendTurn('a', 'b');
  store.appendTurn('Kể chuyện đi', 'Ngày xưa có một con mèo.');
  const before = store.history;

  const preview = store.interruptedHistory('Kể chuyện đi', 'Ngày xưa', {
    replaceLast: true
  });
  assert.equal(store.history, before);
  assert.equal(before.length, 4);

  store.appendInterrupted('Kể chuyện đi', 'Ngày xưa', { replaceLast: true });
  assert.deepEqual(store.history, preview);
  assert.equal(store.history.length, 4);
  assert.equal(store.history[3].content, `Ngày xưa ${INTERRUPTED_MARK}`);
});

test('interrupted replies respect the history limit and need user words', () => {
  const store = new ConversationStore({ maxMessages: 4 });
  for (let i = 0; i < 4; i++) store.appendInterrupted(`q${i}`, 'x');
  assert.equal(store.history.length, 4);
  assert.equal(store.history[0].content, 'q2');
  store.appendInterrupted('', 'x');
  assert.equal(store.history.length, 4);
});
