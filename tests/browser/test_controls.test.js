import assert from 'node:assert/strict';
import test from 'node:test';

import { ChatLink } from '../../static/js/admin/chat_link.js';
import {
  TurnLog,
  filterTurns,
  latency,
  realVoiceCounts,
  toCsv
} from '../../static/js/admin/turn_log.js';
import { TestBench } from '../../static/js/state/test_bench.js';
import { openTestLink } from '../../static/js/state/test_link.js';
import {
  TO_ADMIN,
  TO_CHAT,
  message,
  readMessage
} from '../../static/js/state/test_protocol.js';
import { settle } from './sim_fakes.js';

test('messages of another version, an unknown type or bad fields are dropped', () => {
  const good = message('sim.voice', { value: 'high' });
  assert.equal(readMessage(good, TO_CHAT), good);
  for (const bad of [
    { ...good, v: 2 },
    { type: 'sim.voice', value: 'high' },
    { ...good, type: 'sim.explode' },
    { ...good, type: 'constructor' },
    { ...good, value: 'child' },
    message('sim.sound', { id: 'lion' }),
    message('sim.sound', { id: 'dog', level: 9 }),
    message('turn.options', { respond_to: 'nobody' }),
    message('turn.options', { silence_ms: NaN }),
    'ping', null, 5, []
  ]) {
    assert.equal(readMessage(bad, TO_CHAT), null, JSON.stringify(bad));
  }
  // Each side accepts only what is meant for it.
  assert.equal(readMessage(message('hello', { visible: true, session: true }), TO_CHAT), null);
  assert.equal(readMessage(good, TO_ADMIN), null);
});

function bench({ mixer = {}, turn = {}, now = () => 0, prompts } = {}) {
  const channel = { sent: [], postMessage: (data) => channel.sent.push(data) };
  const calls = [];
  const sim = {
    active: false,
    state: () => ({ voice: 'off', sounds: [] }),
    stopAll: () => calls.push('stopAll'),
    play: async (order) => calls.push(['play', order.id]),
    setVoice: async (value) => calls.push(['voice', value]),
    heardVoice() {},
    tags: () => [],
    ...mixer
  };
  const listeners = {};
  const control = (value) => ({ value, checked: false, dispatchEvent() {} });
  const test = new TestBench({
    profile: 'an',
    channel,
    now,
    mixer: sim,
    prompts,
    promptKey: 'prompt:an',
    capture: {},
    playback: { context: { currentTime: 1 }, nextStartTime: 1.6, sampleRate: 1000 },
    face: { face: { express: (...args) => calls.push(['face', ...args]) } },
    view: {
      bargeInToggle: control(''),
      silenceSlider: control('1000'),
      sensitivitySlider: control('6')
    },
    state: () => ({ active: true, paused: false, enrolling: false }),
    activeTurn: () => turn.active,
    page: { hidden: false, addEventListener() {}, querySelector: () => null },
    target: { addEventListener: (name, listener) => (listeners[name] = listener) }
  });
  clearInterval(test.timer);
  const receive = (type, fields) => channel.onmessage({ data: message(type, fields) });
  return { test, channel, calls, receive, listeners, turn };
}

test('five seconds without a ping stop every simulated sound', (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { receive, calls } = bench();
  receive('sim.sound', { id: 'fan', level: 2, loop: true });
  t.mock.timers.tick(4000);
  receive('ping');
  t.mock.timers.tick(4999);
  assert.deepEqual(calls, [['play', 'fan']]);
  t.mock.timers.tick(1);
  assert.deepEqual(calls, [['play', 'fan'], 'stopAll']);
});

test('messages that fail the check do not count as a ping', (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { receive, calls, channel } = bench();
  receive('ping');
  t.mock.timers.tick(4000);
  channel.onmessage({ data: { v: 2, type: 'ping' } });
  t.mock.timers.tick(1000);
  assert.deepEqual(calls, ['stopAll']);
});

test('a turn carries the test fields, and its report the time and the words', () => {
  const clock = { ms: 10000 };
  const { test, receive, channel, turn } = bench({
    now: () => clock.ms,
    mixer: { tags: () => ['dog'] }
  });
  const plain = { audio: new ArrayBuffer(44), awaitCommit: true, text: null };
  turn.active = test.prepare(plain);
  assert.deepEqual(turn.active.testFields, {
    debug: true,
    simulated: ['dog'],
    remember_simulated: false
  });
  receive('turn.options', { respond_to: 'everyone', remember_simulated: true });
  assert.equal(test.prepare(plain).testFields.respond_to, 'everyone');
  assert.equal(test.prepare(plain).testFields.remember_simulated, true);

  test._markSimulated = () => {};
  test.onTranscript('xin chào');
  test.onTextDone({ reply: 'Chào bạn.' });
  clock.ms = 11000;
  // 200 samples at 1000 Hz end at 1.6 s, so they start 0.4 s from now.
  test.onAudio(new ArrayBuffer(400));
  clock.ms = 12000;
  test.onAudio(new ArrayBuffer(400));
  test.onTurnInfo({ type: 'turn_info', turn_id: 't1' });
  const report = channel.sent.at(-1);
  assert.equal(report.type, 'turn');
  assert.deepEqual(report.info, { turn_id: 't1' });
  // The words ended 350 ms before the early turn was sent.
  assert.deepEqual(report.client, {
    first_sound_ms: 1750,
    heard: 'xin chào',
    reply: 'Chào bạn.'
  });
  assert.equal(readMessage(report, TO_ADMIN), report);
  clearTimeout(test.silent);
});

test('a system prompt saved in the other window is used at once', () => {
  const prompts = { activePrompt: 'cũ', defaultPrompt: 'mặc định' };
  const { listeners } = bench({ prompts });
  listeners.storage({ key: 'prompt:binh', newValue: 'của người khác' });
  assert.equal(prompts.activePrompt, 'cũ');
  listeners.storage({ key: 'prompt:an', newValue: 'mới' });
  assert.equal(prompts.activePrompt, 'mới');
  listeners.storage({ key: 'prompt:an', newValue: null });
  assert.equal(prompts.activePrompt, 'mặc định');
});

test('without test controls the page behaves as if the link were not there', async () => {
  const seen = [];
  const link = openTestLink({}, { fetchImpl: async () => ({ ok: false, status: 404 }) });
  assert.equal(await link.ready, false);
  const request = { audio: null };
  assert.equal(link.prepare(request), request);
  const handlers = link.watch({
    onTranscript: (text) => seen.push(text),
    onTtsStart: async () => 'started'
  });
  handlers.onTranscript('a');
  assert.equal(await handlers.onTtsStart(), 'started');
  handlers.onTurnInfo({});
  link.stopSimulation();
  link.replyPaused();
  assert.deepEqual(seen, ['a']);
});

test('the test page notices a conversation page that stopped answering', async () => {
  const clock = { ms: 0 };
  const channel = { postMessage() {} };
  const chat = new ChatLink({ profile: 'an', channel, now: () => clock.ms });
  clearInterval(chat.timer);
  assert.equal(chat.connected, false);
  channel.onmessage({ data: message('hello', { visible: true, session: false }) });
  assert.equal(chat.connected, true);
  clock.ms = 5000;
  assert.equal(chat.connected, false);
  await settle();
});

const turn = (fields) => ({
  turn_id: 'a', at: 1766620800, speaker: 'owner', speaker_score: 0.71,
  voiced_seconds: 1.9, noise_index: 2.4, stt_confidence: -0.09,
  decision: 'replied', memory_scope: 'all', simulated: [], interrupted: false,
  ms: { stt: 300 }, ...fields
});

test('the log joins words locally and exports them only when asked', () => {
  const log = new TurnLog();
  log.replace([turn(), turn({ turn_id: 'b', simulated: ['dog', 'voice_low'] })]);
  log.add(turn(), { first_sound_ms: 900, heard: '=1+1, "nhé"', reply: 'Hai.' });
  const rows = log.rows();
  assert.equal(rows.length, 2);

  const plain = toCsv(rows);
  assert.ok(!plain.includes('Hai.') && !plain.includes('heard'));
  const [header, first, second] = plain.split('\r\n').map((line) => line.split(','));
  const cell = (cells, name) => cells[header.indexOf(name)];
  assert.equal(cell(first, 'stt_confidence'), '-0.09');
  assert.equal(cell(first, 'first_sound_ms'), '900');
  assert.equal(cell(first, 'stt_ms'), '300');
  assert.equal(cell(second, 'simulated'), 'dog voice_low');

  const full = toCsv(rows, { withWords: true }).split('\r\n')[1];
  assert.ok(full.endsWith(`,"'=1+1, ""nhé""",Hai.`), full);

  // The next list from the server keeps the words of turns it still holds.
  log.replace([turn()]);
  assert.equal(log.rows()[0].reply, 'Hai.');
});

test('filters, real-voice counts and delays', () => {
  const rows = Array.from({ length: 60 }, (_, i) =>
    turn({
      turn_id: String(i),
      speaker: i % 3 ? 'owner' : 'other',
      simulated: i % 3 ? [] : ['voice_high'],
      ms: { stt: i + 1 }
    })
  );
  assert.equal(filterTurns(rows, { speaker: 'other' }).length, 20);
  assert.equal(filterTurns(rows, { simulated: 'no' }).length, 40);
  assert.equal(filterTurns([turn({ speaker: null })], { speaker: 'none' }).length, 1);
  assert.deepEqual(realVoiceCounts(rows), { judged: 40, owner: 40 });
  assert.deepEqual(latency(rows), [{ step: 'stt', count: 50, median: 26, p95: 48 }]);
});
