import { faceSignIn } from './flow.js';
import { LoginRecorder } from './recorder.js';

const GREETING_MS = 1200;

const byId = (id) => document.getElementById(id);
const panel = byId('facePanel');
const trusted = panel.dataset.trusted === 'true';
const start = byId('faceStart');
const live = byId('faceLive');
const message = byId('faceMessage');
const recorder = new LoginRecorder(byId('facePreview'));
let attempt = null;

// Beside the password, where it belongs; unticking it forgets this device.
const trustRow = byId('trustRow');
byId('loginMessage').before(trustRow);
trustRow.querySelector('input').checked = trusted;
panel.hidden = !trusted;

function show({ phrase, step }) {
  byId('facePhrase').textContent = phrase;
  byId('faceStep').textContent = step;
  const on = Boolean(recorder.stream);
  byId('faceDevices').textContent = on
    ? 'Camera và micro ĐANG BẬT'
    : 'Camera và micro đã tắt';
  live.classList.toggle('on', on);
}

start.addEventListener('click', async () => {
  attempt = new AbortController();
  start.hidden = true;
  live.hidden = false;
  panel.scrollIntoView({ block: 'start' });
  message.textContent = '';
  show({ phrase: '', step: 'Bạn cho phép mở camera và micro nhé.' });
  const problem = await faceSignIn({ recorder, show, signal: attempt.signal });
  attempt = null;
  live.hidden = true;
  if (problem === null) {
    message.textContent = `Chào ${await displayName()}! DORA nhận ra bạn rồi.`;
    setTimeout(() => location.replace('/'), GREETING_MS);
    return;
  }
  start.hidden = false;
  message.textContent = problem;
});

function stop() {
  recorder.close();
  attempt?.abort();
}

byId('faceStop').addEventListener('click', stop);
window.addEventListener('pagehide', stop);
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stop();
});
// Logging in with the password meanwhile must not leave the camera on.
byId('loginForm').addEventListener('submit', stop);

async function displayName() {
  try {
    const response = await fetch('/api/auth/me', { cache: 'no-store' });
    return (await response.json()).display_name || 'bạn';
  } catch (_) {
    return 'bạn';
  }
}
