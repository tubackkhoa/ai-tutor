import assert from 'node:assert/strict';
import test from 'node:test';

import { PitchShifter } from '../../static/js/audio/pitch_worklet.js';

const RATE = 16000;

function shifted(semitones, frequency = 200) {
  const shifter = new PitchShifter(RATE);
  shifter.setSemitones(semitones);
  const input = Float32Array.from(
    { length: RATE },
    (_, i) => 0.5 * Math.sin((2 * Math.PI * frequency * i) / RATE)
  );
  const output = new Float32Array(RATE);
  for (let i = 0; i < RATE; i += 128) {
    shifter.process(input.subarray(i, i + 128), output.subarray(i, i + 128));
  }
  return { input, output };
}

function peakFrequency(samples) {
  let best = { frequency: 0, power: 0 };
  for (let frequency = 80; frequency <= 400; frequency++) {
    let real = 0;
    let imaginary = 0;
    for (let i = 2000; i < samples.length; i++) {
      const angle = (2 * Math.PI * frequency * i) / RATE;
      real += samples[i] * Math.cos(angle);
      imaginary += samples[i] * Math.sin(angle);
    }
    const power = real ** 2 + imaginary ** 2;
    if (power > best.power) best = { frequency, power };
  }
  return best.frequency;
}

const rms = (samples) =>
  Math.sqrt(samples.reduce((sum, value) => sum + value * value, 0) / samples.length);

test('five semitones move 200 Hz to about 267 and 150 Hz', () => {
  // The crossfade spreads energy to multiples of its own rate (about 5 Hz).
  assert.ok(Math.abs(peakFrequency(shifted(5).output) - 267) <= 6);
  assert.ok(Math.abs(peakFrequency(shifted(-5).output) - 150) <= 6);
});

test('the voice keeps roughly its loudness', () => {
  for (const semitones of [5, -5]) {
    const { input, output } = shifted(semitones, 210);
    const ratio = rms(output.subarray(2000)) / rms(input);
    assert.ok(ratio > 0.6 && ratio < 1.1, `${semitones}: ${ratio}`);
  }
});

test('without a shift the audio passes unchanged', () => {
  const { input, output } = shifted(0);
  assert.deepEqual(output, input);
});
