import { openSession } from '../state/session.js';
import { ChatLink } from './chat_link.js';
import { $, make, reporter } from './dom.js';
import { faceCluster } from './faces.js';
import { memoryCluster } from './memories.js';
import { profileCluster, speakerCluster } from './owner.js';
import { promptCluster } from './prompt.js';
import { simulationCluster } from './simulation.js';
import { TurnLog } from './turn_log.js';
import { healthCluster, logCluster, turnTakingCluster } from './turns.js';

const REFRESH_MS = 5000;
// The grown-ups' PIN is needed again; the conversation page asks for it.
const LOCKED = 423;

const session = await openSession({ logoutButton: $('logoutBtn') });
const status = await readStatus();
const chat = new ChatLink({ profile: session.profile });
const log = new TurnLog();

rememberFolding(session.storageKey('dora_admin_open_v1'));
$('openChat').addEventListener('click', () => openChat());
profileCluster({ session, status, openChat });
const showSpeaker = speakerCluster({ chat, status });
simulationCluster({ chat });
faceCluster({ chat, storageKey: session.storageKey('dora_face_quiz_v1') });
turnTakingCluster({ chat });
memoryCluster();
const showLog = logCluster({ log, onCleared: render });
const showHealth = healthCluster();
promptCluster({ storageKey: session.storageKey('tutor_system_prompt_v1') });

chat.on('hello', showConnection);
chat.on('turn', ({ info, client }) => {
  log.add(info, client);
  render();
});
setInterval(showConnection, 1000);
showConnection();
setInterval(() => !document.hidden && refreshLog(), REFRESH_MS);
refreshLog();

function leaveLocked() {
  // Usually a window of its own, next to a conversation page that is still open.
  window.close();
  window.location.replace('/');
  // The rest of the page must not start or go on.
  return new Promise(() => {});
}

async function readStatus() {
  try {
    const response = await fetch('/api/admin/status');
    if (response.ok) return await response.json();
    if (response.status === LOCKED) return leaveLocked();
  } catch {
    // The log below reports a server that does not answer.
  }
  return { profile: '', owner_only: true };
}

// Interrupted turns reach the server's log but not the conversation page.
async function refreshLog() {
  const say = reporter($('serverStatus'));
  try {
    const response = await fetch('/api/admin/turns');
    if (response.status === LOCKED) return leaveLocked();
    if (!response.ok) throw new Error();
    log.replace((await response.json()).items);
    say('');
    render();
  } catch {
    say('Máy chủ không trả lời. Số liệu bên dưới có thể đã cũ.', { error: true });
  }
}

function render() {
  const rows = log.rows();
  showSpeaker(rows);
  showLog();
  showHealth(rows);
}

function showConnection() {
  const { connected, hello } = chat;
  const hidden = connected && !hello.visible;
  $('openChat').hidden = connected;
  $('chatNote').textContent = !connected
    ? 'Chưa thấy trang trò chuyện. Các cụm mờ cần trang đó.'
    : hidden
      ? 'Trang trò chuyện đang bị che nên DORA không nghe. Đặt hai cửa sổ cạnh nhau.'
      : hello.session
        ? hello.paused
          ? 'Đã nối. Micro đang tạm dừng.'
          : 'Đã nối. Micro đang bật.'
        : 'Đã nối. Micro đang tắt.';
  $('chatBar').classList.toggle('warning', !connected || hidden);
  for (const part of document.querySelectorAll('[data-needs-chat]')) {
    part.inert = !connected;
  }
  $('chatConnection').textContent = connected ? 'đang nối' : 'chưa nối';
}

/** Back to the window this one was opened from, or a new conversation page. */
function openChat(section = '') {
  const { opener } = window;
  try {
    if (opener && !opener.closed && opener.location.pathname === '/') {
      if (section) opener.location.hash = section;
      opener.focus();
      return;
    }
  } catch {
    // The opener went to another site.
  }
  window.open(`/${section}`, '_blank');
}

function rememberFolding(key) {
  const clusters = [...document.querySelectorAll('details.cluster')];
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem(key));
  } catch {
    // Unreadable: start from the page's own defaults.
  }
  for (const cluster of clusters) {
    if (Array.isArray(saved)) cluster.open = saved.includes(cluster.id);
    const state = make('span', 'fold-state');
    cluster.querySelector('summary').append(state);
    const label = () => (state.textContent = cluster.open ? 'GẬP' : 'MỞ');
    label();
    cluster.addEventListener('toggle', () => {
      label();
      const open = clusters.filter((one) => one.open).map(({ id }) => id);
      localStorage.setItem(key, JSON.stringify(open));
    });
  }
}
