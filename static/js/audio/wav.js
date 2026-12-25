export function downsampleTo16k(input, inputRate) {
  if (inputRate === 16000) return input;

  const ratio = inputRate / 16000;
  const outputLength = Math.floor(input.length / ratio);
  const output = new Float32Array(outputLength);

  for (let i = 0; i < outputLength; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(Math.floor((i + 1) * ratio), input.length);
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j++) {
      sum += input[j];
      count++;
    }
    output[i] = count > 0 ? sum / count : input[start] || 0;
  }
  return output;
}

export function mergeFloat32Chunks(chunks) {
  let totalLength = 0;
  for (const chunk of chunks) totalLength += chunk.length;

  const result = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.length;
  }
  return result;
}

export function encodeWav16k(samples) {
  const sampleCount = samples.length;
  const buffer = new ArrayBuffer(44 + sampleCount * 2);
  const view = new DataView(buffer);

  function writeString(offset, value) {
    for (let i = 0; i < value.length; i++) {
      view.setUint8(offset + i, value.charCodeAt(i));
    }
  }

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + sampleCount * 2, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, sampleCount * 2, true);

  let offset = 44;
  for (let i = 0; i < sampleCount; i++) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(
      offset,
      sample < 0 ? sample * 0x8000 : sample * 0x7fff,
      true
    );
    offset += 2;
  }

  return buffer;
}


const WAV_HEADER_BYTES = 44;

// Joins two recordings made by encodeWav16k into one utterance.
export function joinWav16k(first, second) {
  const samples = [first, second].map(
    (wav) => new Uint8Array(wav, WAV_HEADER_BYTES)
  );
  const dataBytes = samples[0].length + samples[1].length;
  const joined = new Uint8Array(WAV_HEADER_BYTES + dataBytes);
  joined.set(new Uint8Array(first, 0, WAV_HEADER_BYTES));
  joined.set(samples[0], WAV_HEADER_BYTES);
  joined.set(samples[1], WAV_HEADER_BYTES + samples[0].length);
  const header = new DataView(joined.buffer);
  header.setUint32(4, 36 + dataBytes, true);
  header.setUint32(40, dataBytes, true);
  return joined.buffer;
}
