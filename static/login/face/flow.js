// One voice and face login, without the DOM: open the devices, ask for a phrase,
// record while the person reads it and turns the head, close the devices, send.

// The first four pictures show the face looking ahead, the last two turned.
export const READ_FIRST_MS = 2500;
export const PICTURE_TIMES_MS = [400, 1300, 2200, 3100, 5200, 6000];
export const TURN_CUE_MS = 3600;
export const RECORDING_MS = 6500;

export const NO_ANSWER =
  'Chưa kết nối được với DORA. Bạn thử lại hoặc dùng mật khẩu nhé.';
const NOT_READY = 'Camera hoặc micro chưa hoạt động. Bạn dùng mật khẩu nhé.';

export function turnText(action) {
  // The preview is a mirror, so the person's left is on the left there too.
  return action === 'turn_left'
    ? '← Giờ quay hẳn đầu sang TRÁI và giữ yên.'
    : 'Giờ quay hẳn đầu sang PHẢI và giữ yên. →';
}

export async function readProblem(response) {
  const { detail } = await response.json().catch(() => ({}));
  return typeof detail === 'string' ? detail : NO_ANSWER;
}

// Resolves to null when signed in, otherwise to a message. An aborted signal
// closes camera and microphone at once and resolves to ''.
export async function faceSignIn({
  recorder,
  show,
  signal,
  fetchImpl = fetch,
  wait = pause
}) {
  try {
    // Opened before the challenge: the permission question may take a while and
    // the phrase expires.
    await recorder.open(signal);
    signal.throwIfAborted();
    const asked = await fetchImpl('/api/auth/challenge', {
      method: 'POST',
      signal
    });
    if (!asked.ok) return await readProblem(asked);
    const { challenge_id: id, phrase, action } = await asked.json();
    show({ phrase, step: 'Nhìn thẳng vào camera và đọc thầm câu này trước.' });
    await wait(READ_FIRST_MS, signal);

    recorder.record();
    show({ phrase, step: 'Nhìn thẳng và đọc to câu trên.' });
    const pictures = await takePictures({ recorder, action, phrase, show, signal, wait });
    const audio = recorder.finish();
    recorder.close();

    show({ phrase: '', step: 'DORA đang kiểm tra...' });
    const form = new FormData();
    form.append('challenge_id', id);
    form.append('audio', new Blob([audio], { type: 'audio/wav' }), 'audio.wav');
    pictures.forEach((picture, index) =>
      form.append('frames', picture, `${index}.jpg`)
    );
    const answer = await fetchImpl('/api/auth/verify', {
      method: 'POST',
      body: form,
      signal
    });
    return answer.ok ? null : await readProblem(answer);
  } catch (error) {
    if (signal.aborted) return '';
    if (error instanceof TypeError) return NO_ANSWER;
    return error?.userMessage || NOT_READY;
  } finally {
    recorder.close();
  }
}

async function takePictures({ recorder, action, phrase, show, signal, wait }) {
  const pictures = [];
  const events = [
    ...PICTURE_TIMES_MS.map((at) => ({ at, picture: true })),
    { at: TURN_CUE_MS },
    { at: RECORDING_MS, end: true }
  ].sort((a, b) => a.at - b.at);
  let now = 0;
  for (const event of events) {
    await wait(event.at - now, signal);
    now = event.at;
    if (event.picture) pictures.push(await recorder.picture());
    else if (!event.end) show({ phrase, step: turnText(action) });
  }
  return pictures;
}

export function pause(ms, signal) {
  return new Promise((resolve, reject) => {
    const stop = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', stop);
      resolve();
    }, ms);
    if (signal.aborted) stop();
    else signal.addEventListener('abort', stop, { once: true });
  });
}
