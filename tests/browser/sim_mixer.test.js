import assert from 'node:assert/strict';
import test from 'node:test';

import { MicrophoneCapture } from '../../static/js/audio/capture.js';
import {
  LEVEL_RATIOS,
  SimMixer,
  SourceLog,
  UtteranceTags,
  activeRms,
  trimSilence
} from '../../static/js/audio/sim_mixer.js';
import { encodeWav16k, fakeCapture, joinWav16k, settle } from './sim_fakes.js';

const noise = (seconds, seed) =>
  Float32Array.from({ length: seconds * 16000 }, (_, i) =>
    Math.sin(i * seed) * 0.3
  );

function mixer(options = {}) {
  const clock = { ms: 0 };
  const capture = fakeCapture();
  const states = [];
  const sim = new SimMixer({
    capture,
    now: () => clock.ms,
    random: () => 0,
    onChange: () => states.push(sim.state()),
    createWorkletNode: capture.workletNodeFor,
    fetchImpl: async (url) => ({
      ok: true,
      json: async () => ({
        sounds: [
          { id: 'dog', file: 'dog_1.mp3', kind: 'short', license: 'generated' },
          { id: 'fan', file: 'fan_1.mp3', kind: 'background', loop_seconds: 20 }
        ]
      }),
      arrayBuffer: async () => url
    }),
    ...options
  });
  return { sim, capture, clock, states };
}

test('sources overlap, and each is found only while it sounded', () => {
  const log = new SourceLog();
  const fan = log.start('fan', 1000);
  const dog = log.start('dog', 2000);
  log.end(dog, 2500);
  log.end(fan, 9000);
  log.start('tv', 12000);

  assert.deepEqual(log.during(0, 500), []);
  assert.deepEqual(log.during(1200, 1800), ['fan']);
  assert.deepEqual(log.during(1200, 2100), ['dog', 'fan']);
  assert.deepEqual(log.during(3000, 8000), ['fan']);
  assert.deepEqual(log.during(9500, 11000), []);
  assert.deepEqual(log.during(12500, 13000), ['tv']);
});

test('an utterance is marked by its own length, ending now', () => {
  const log = new SourceLog();
  log.end(log.start('dog', 1000), 1400);
  const tags = new UtteranceTags(log);
  assert.deepEqual(tags.of(encodeWav16k(noise(2, 0.1)), 3000), ['dog']);
  assert.deepEqual(tags.of(encodeWav16k(noise(1, 0.2)), 3000), []);
});

test('two sentences sent again as one keep the marks of both', () => {
  const log = new SourceLog();
  log.end(log.start('voice_low', 0), 1000);
  const tags = new UtteranceTags(log);
  const first = encodeWav16k(noise(1, 0.1));
  assert.deepEqual(tags.of(first, 1000), ['voice_low']);
  const second = encodeWav16k(noise(1, 0.2));
  // Said much later: length alone reaches back to 8000 ms only.
  assert.deepEqual(tags.of(joinWav16k(first, second), 10000), ['voice_low']);
});

test('changing the voice in the middle of a sentence marks both voices', async () => {
  const { sim, clock, capture } = mixer();
  clock.ms = 1000;
  await sim.setVoice('high');
  assert.equal(capture.pitch.semitones, 5);
  clock.ms = 2000;
  await sim.setVoice('low');
  assert.equal(capture.pitch.semitones, -5);
  clock.ms = 3000;
  assert.deepEqual(sim.tags(encodeWav16k(noise(2, 0.1))), ['voice_high', 'voice_low']);
  await sim.setVoice('off');
  assert.equal(capture.pitch.semitones, 0);
  clock.ms = 5000;
  assert.deepEqual(sim.tags(encodeWav16k(noise(1, 0.3))), []);
});

test('sounds enter the input bus and never the speakers', async () => {
  const { sim, capture } = mixer();
  await sim.play({ id: 'dog', level: 1 });
  await sim.play({ id: 'fan', level: 3 });
  assert.equal(capture.context.sources.length, 2);
  for (const source of capture.context.sources) {
    assert.deepEqual(capture.endsOf(source), [capture.inputBus]);
  }
  assert.equal(capture.context.sources[0].loop, false);
  assert.equal(capture.context.sources[1].loop, true);
  assert.deepEqual(
    sim.state().sounds.map(({ id }) => id),
    ['dog', 'fan']
  );
});

test('the level follows the tester’s own voice', async () => {
  const { sim, capture } = mixer();
  sim.heardVoice(encodeWav16k(new Float32Array(32000).fill(0.2)));
  await sim.play({ id: 'dog', level: 2 });
  const [source] = capture.context.sources;
  const loudness = activeRms(source.buffer.getChannelData(0));
  const gain = source.targets[0].gain.value;
  assert.ok(Math.abs(gain * loudness - 0.2 * LEVEL_RATIOS[2]) < 0.001);
});

test('stopping ends every sound within 0.1 s but keeps the chosen voice', async () => {
  const { sim, capture, clock } = mixer();
  await sim.setVoice('high');
  await sim.play({ id: 'dog', loop: true });
  await sim.play({ id: 'fan' });
  clock.ms = 500;
  sim.stopSounds();
  assert.ok(capture.context.sources.every(({ stopsAt }) => stopsAt <= 0.1));
  assert.deepEqual(sim.state().sounds, []);
  assert.equal(sim.state().voice, 'high');
  sim.stopAll();
  assert.equal(sim.state().voice, 'off');
  assert.equal(sim.active, false);
});

test('a sound stopped while it is still loading never starts', async () => {
  const { sim, capture } = mixer();
  const playing = sim.play({ id: 'dog' });
  sim.stopSounds();
  await playing;
  assert.equal(capture.context.sources.length, 0);
  assert.equal(sim.active, false);
});

test('a recording mutes the microphone for DORA and can then interject', async () => {
  const { sim, capture, clock } = mixer();
  await assert.rejects(sim.interject('high'), /Chưa thu/);
  sim.record(true);
  assert.equal(capture.voiceGate.gain.value, 0);
  capture.tap.port.onmessage({ data: new Float32Array(16000).fill(0.1) });
  sim.record(false);
  assert.equal(capture.voiceGate.gain.value, 1);
  assert.equal(sim.state().clip_seconds, 1);

  clock.ms = 5000;
  await sim.interject('low');
  assert.equal(capture.pitch.semitones, -5);
  assert.deepEqual(sim.log.during(5000, 5100), ['voice_low']);
  assert.deepEqual(capture.endsOf(capture.context.sources[0]), [capture.inputBus]);
});

test('a recording stops by itself after 8 seconds', () => {
  const { sim, capture } = mixer();
  sim.record(true);
  const { port } = capture.tap;
  for (let i = 0; i < 9; i++) port.onmessage?.({ data: new Float32Array(16000).fill(0.1) });
  assert.equal(sim.state().recording, false);
  assert.equal(sim.state().clip_seconds, 8);
});

test('a recording keeps only the spoken part, and nothing when silent', () => {
  const samples = new Float32Array(48000);
  samples.fill(0.2, 16000, 24000);
  assert.equal(trimSilence(samples, 16000).length, 8000 + 2 * 5 * 320);
  assert.equal(trimSilence(new Float32Array(16000), 16000).length, 0);
});

test('pausing the microphone throws the recording away', () => {
  let listening = true;
  const { sim, capture } = mixer({ canListen: () => listening });
  sim.record(true);
  capture.tap.port.onmessage({ data: new Float32Array(16000) });
  listening = false;
  capture.tap.port.onmessage({ data: new Float32Array(16000) });
  assert.equal(sim.state().recording, false);
  assert.equal(sim.state().clip_seconds, 0);
});

test('nothing is simulated while the microphone is off', async () => {
  const { sim } = mixer({ canListen: () => false });
  await assert.rejects(sim.play({ id: 'dog' }), /bật micro/);
  await assert.rejects(sim.setVoice('high'), /bật micro/);
  assert.throws(() => sim.record(true), /bật micro/);
});

test('closing the microphone ends the simulation', async () => {
  const { sim } = mixer();
  await sim.setVoice('low');
  await sim.play({ id: 'fan' });
  sim.detached();
  await settle();
  assert.equal(sim.active, false);
});

test('capture: the plain microphone path is two gains and no pitch node', () => {
  const capture = new MicrophoneCapture(() => {});
  const links = [];
  const node = (name) => ({
    connect: (to) => links.push(`${name}>${to.name}`),
    disconnect: () => links.push(`${name} cut`),
    name
  });
  capture.voiceGate = node('gate');
  capture.inputBus = node('bus');
  capture.attachSim(node('dog'));
  capture.insertVoiceEffect(node('pitch'));
  assert.deepEqual(links, ['dog>bus', 'gate cut', 'gate>pitch', 'pitch>bus']);
});
