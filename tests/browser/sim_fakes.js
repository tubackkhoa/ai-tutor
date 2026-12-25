// A Web Audio graph small enough to follow every connection.
export { encodeWav16k } from '../../static/js/audio/wav.js';

export function joinWav16k(first, second) {
  const joined = new Uint8Array(first.byteLength + second.byteLength - 44);
  joined.set(new Uint8Array(first));
  joined.set(new Uint8Array(second, 44), first.byteLength);
  return joined.buffer;
}

export const settle = () => new Promise((resolve) => setImmediate(resolve));

class Node {
  constructor() {
    this.targets = [];
  }

  connect(target) {
    this.targets.push(target);
  }

  disconnect() {}
}

class Gain extends Node {
  gain = { value: 1, setValueAtTime() {}, linearRampToValueAtTime() {} };
}

class Source extends Node {
  loop = false;
  start() {}
  stop(at) {
    this.stopsAt = at;
  }
}

const buffer = (samples) => ({ getChannelData: () => samples, copyToChannel() {} });

export function fakeCapture() {
  const context = {
    sampleRate: 16000,
    currentTime: 0,
    sources: [],
    audioWorklet: { addModule: async () => {} },
    createGain: () => new Gain(),
    createBuffer: (_channels, length) => buffer(new Float32Array(length)),
    createBufferSource() {
      const source = new Source();
      this.sources.push(source);
      return source;
    },
    decodeAudioData: async () => buffer(new Float32Array(16000).fill(0.1))
  };
  const capture = {
    context,
    source: new Node(),
    voiceGate: new Gain(),
    inputBus: new Gain(),
    gainNode: new Gain(),
    workletNode: new Node(),
    pitch: null,
    tap: null,
    attachSim(node) {
      node.connect(this.inputBus);
    },
    insertVoiceEffect(node) {
      node.connect(this.inputBus);
    },
    workletNodeFor(_context, name) {
      const node = new Node();
      node.port = {
        postMessage: ({ semitones }) => {
          if (semitones !== undefined) node.semitones = semitones;
        }
      };
      if (name === 'dora-pitch') capture.pitch = node;
      else capture.tap = node;
      return node;
    },
    /** Where a node's sound finally arrives. */
    endsOf(node) {
      if (!node.targets.length) return [node];
      return node.targets.flatMap((target) => capture.endsOf(target));
    }
  };
  return capture;
}
