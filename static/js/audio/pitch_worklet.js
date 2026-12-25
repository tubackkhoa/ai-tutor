// Pitch change with two crossfaded delay lines. The timbre moves with the
// pitch on purpose: keeping it would leave the voice closer to the owner's.
export class PitchShifter {
  constructor(sampleRate, windowMs = 60) {
    this.size = Math.round((sampleRate * windowMs) / 1000);
    this.buffer = new Float32Array(this.size * 2 + 4);
    this.write = 0;
    this.phase = 0;
    this.ratio = 1;
  }

  setSemitones(semitones) {
    this.ratio = 2 ** (semitones / 12);
  }

  process(input, output) {
    for (let i = 0; i < input.length; i++) {
      this.buffer[this.write] = input[i];
      this.write = (this.write + 1) % this.buffer.length;
      if (this.ratio === 1) {
        output[i] = input[i];
        continue;
      }
      this.phase += (1 - this.ratio) / this.size;
      this.phase -= Math.floor(this.phase);
      const other = (this.phase + 0.5) % 1;
      // The two weights always add up to 1.
      output[i] =
        this._read(this.phase * this.size + 1) * Math.sin(Math.PI * this.phase) ** 2 +
        this._read(other * this.size + 1) * Math.sin(Math.PI * other) ** 2;
    }
  }

  _read(delay) {
    const length = this.buffer.length;
    let position = this.write - 1 - delay;
    while (position < 0) position += length;
    const index = Math.floor(position);
    const part = position - index;
    return (
      this.buffer[index % length] * (1 - part) +
      this.buffer[(index + 1) % length] * part
    );
  }
}

if (typeof registerProcessor === 'function') {
  registerProcessor(
    'dora-pitch',
    class extends AudioWorkletProcessor {
      constructor() {
        super();
        this.shifter = new PitchShifter(sampleRate);
        this.ended = false;
        this.port.onmessage = ({ data }) => {
          if (data.end) this.ended = true;
          else this.shifter.setSemitones(Number(data.semitones) || 0);
        };
      }

      process([input], [output]) {
        // Without input the last window still has to fade out as silence.
        const samples = input[0] ?? new Float32Array(output[0].length);
        this.shifter.process(samples, output[0]);
        return !this.ended;
      }
    }
  );
}
