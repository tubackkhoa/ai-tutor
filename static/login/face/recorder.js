// Camera and microphone for one login attempt. The rest of the site's modules
// are closed until someone signs in, so the little that is needed is repeated.

const SAMPLE_RATE = 16000;
const PICTURE_SIDE = 640;
// The server accepts baseline JPEG files, which is what canvases write.
const JPEG_QUALITY = 0.85;

const WORKLET = `
  registerProcessor('login-tap', class extends AudioWorkletProcessor {
    process([input]) {
      if (input?.[0]?.length) this.port.postMessage(input[0].slice());
      return true;
    }
  });
`;

export class LoginRecorder {
  constructor(video) {
    this.video = video;
    this.stream = null;
    this.context = null;
    this.recording = false;
    this.chunks = [];
  }

  async open(signal) {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw problem('Cách này cần địa chỉ HTTPS. Bạn dùng mật khẩu nhé.');
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }
      });
    } catch (error) {
      throw problem(
        error?.name === 'NotAllowedError'
          ? 'Bạn chưa cho phép camera và micro. Bạn dùng mật khẩu cũng được nhé.'
          : 'Không mở được camera và micro. Bạn dùng mật khẩu nhé.'
      );
    }
    // Pressed "off" while the browser was still asking for permission.
    if (signal.aborted) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    this.stream = stream;
    this.video.srcObject = stream;
    await this.video.play();
    this.context = new AudioContext();
    await this.context.resume();
    const url = URL.createObjectURL(
      new Blob([WORKLET], { type: 'application/javascript' })
    );
    try {
      await this.context.audioWorklet.addModule(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    // Closed meanwhile.
    if (!this.context || signal.aborted) return;
    const tap = new AudioWorkletNode(this.context, 'login-tap');
    tap.port.onmessage = ({ data }) => {
      if (this.recording) this.chunks.push(data);
    };
    this.context.createMediaStreamSource(stream).connect(tap);
    // Without a destination some browsers never run the node; it stays silent.
    tap.connect(this.context.destination);
  }

  record() {
    this.chunks = [];
    this.recording = true;
  }

  finish() {
    this.recording = false;
    const wav = encodeWav(this.chunks, this.context.sampleRate);
    this.chunks = [];
    return wav;
  }

  picture() {
    const { videoWidth: width, videoHeight: height } = this.video;
    const scale = Math.min(1, PICTURE_SIDE / Math.max(width, height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    canvas.getContext('2d').drawImage(this.video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve, reject) =>
      canvas.toBlob(
        (blob) => (blob ? resolve(blob) : reject(new Error('no picture'))),
        'image/jpeg',
        JPEG_QUALITY
      )
    );
  }

  close() {
    this.recording = false;
    this.chunks = [];
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
    this.video.srcObject = null;
    this.context?.close().catch(() => {});
    this.context = null;
  }
}

function problem(message) {
  return Object.assign(new Error(message), { userMessage: message });
}

// Float32 chunks at any rate to a 16 kHz mono PCM16 WAV file.
export function encodeWav(chunks, rate) {
  const input = new Float32Array(chunks.reduce((sum, c) => sum + c.length, 0));
  let offset = 0;
  for (const chunk of chunks) {
    input.set(chunk, offset);
    offset += chunk.length;
  }
  const ratio = rate / SAMPLE_RATE;
  const count = Math.floor(input.length / ratio);
  const view = new DataView(new ArrayBuffer(44 + count * 2));
  const text = (at, value) =>
    [...value].forEach((char, i) => view.setUint8(at + i, char.charCodeAt(0)));
  text(0, 'RIFF');
  view.setUint32(4, 36 + count * 2, true);
  text(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, SAMPLE_RATE, true);
  view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, 'data');
  view.setUint32(40, count * 2, true);
  for (let i = 0; i < count; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.max(start + 1, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += input[j];
    const sample = Math.max(-1, Math.min(1, sum / (end - start)));
    view.setInt16(44 + i * 2, sample * 0x7fff, true);
  }
  return view.buffer;
}
