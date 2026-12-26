// The robot's remote control. Talks to the robot that served this page and to
// nothing else. No alert/confirm: a WebView in an app may not show them.
const $ = (id) => document.getElementById(id);
const RETRY_MS = [500, 1000, 2000, 4000];

const PHASES = {
  idle: 'Đang chờ bạn',
  listening: 'Đang nghe',
  thinking: 'Đang suy nghĩ',
  speaking: 'Đang nói',
  unsure: 'Chưa rõ',
  sleeping: 'Đang ngủ'
};
const SHARES = {
  open: 'Ai hỏi cũng kể',
  ask: 'Hỏi chủ nhân trước',
  private: 'Chỉ chủ nhân'
};

let socket = null;
let retries = 0;
let ready = false;

function make(tag, props = {}, ...children) {
  const element = Object.assign(document.createElement(tag), props);
  element.append(...children);
  return element;
}

/** A button that deletes asks for a second tap. */
function twice(button, action) {
  const words = button.textContent;
  let timer = null;
  const calm = () => {
    clearTimeout(timer);
    timer = null;
    button.textContent = words;
    button.classList.remove('sure');
  };
  button.addEventListener('click', () => {
    if (timer) {
      calm();
      action();
      return;
    }
    button.textContent = 'Bấm lần nữa để chắc chắn';
    button.classList.add('sure');
    timer = setTimeout(calm, 3500);
  });
  return button;
}

async function ask(path, { method = 'GET', body } = {}) {
  const response = await fetch(path, {
    method,
    cache: 'no-store',
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined
  });
  if (response.status === 401) {
    showPairing();
    throw new Error('Điện thoại này chưa ghép với robot.');
  }
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}));
    throw new Error(typeof detail === 'string' ? detail : 'Robot không nhận yêu cầu này.');
  }
  return response.status === 204 ? null : response.json();
}

// ---- Pairing ---------------------------------------------------------------

function showPairing() {
  ready = false;
  $('control').hidden = true;
  $('pairing').hidden = false;
  $('phase').textContent = 'Chưa ghép';
}

async function pair(code) {
  $('pairProblem').textContent = '';
  try {
    await ask('/api/pair', { method: 'POST', body: { code } });
    $('code').value = '';
    await start();
  } catch (error) {
    $('pairProblem').textContent = error.message;
  }
}

$('pairForm').addEventListener('submit', (event) => {
  event.preventDefault();
  const code = $('code').value.replace(/\D/g, '');
  if (code.length !== 6) {
    $('pairProblem').textContent = 'Mã có 6 chữ số.';
    return;
  }
  pair(code);
});

// ---- The robot's state and orders ------------------------------------------

function order(what, values = {}) {
  if (socket?.readyState !== WebSocket.OPEN) return;
  socket.send(JSON.stringify({ do: what, ...values }));
}

function connect() {
  socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/control`);
  socket.addEventListener('message', ({ data }) => {
    const message = JSON.parse(data);
    if (message.type !== 'state') return;
    retries = 0;
    show(message);
  });
  socket.addEventListener('close', async () => {
    if (!ready) return;
    $('phase').textContent = 'Mất kết nối với robot, đang thử lại…';
    lock(true);
    await new Promise((resolve) => setTimeout(resolve, RETRY_MS[Math.min(retries++, 3)]));
    // A refused socket does not say why; this answers 401 once unpaired.
    ask('/api/expressions').catch(() => {}).then(() => ready && connect());
  });
}

function lock(on) {
  document.querySelectorAll('#control button, #control input').forEach((element) => {
    element.disabled = on;
  });
}

let shown = '';
function show(state) {
  lock(false);
  $('phase').textContent = PHASES[state.phase] ?? '';
  $('notice').hidden = !state.notice;
  $('notice').textContent = state.notice;
  $('listen').setAttribute('aria-pressed', state.microphone);
  $('listen').textContent = state.microphone ? 'Đang nghe. Chạm để tắt micro' : 'Bật micro của robot';
  $('hush').disabled = !state.speaking;
  if (document.activeElement !== $('volume')) $('volume').value = Math.round(state.volume * 100);
  $('takeSample').disabled = state.enrolling;
  $('forgetVoice').disabled = !state.voice_samples;
  $('voiceStatus').textContent = state.voice_outdated
    ? 'Mẫu cũ không dùng được nữa. Hãy lấy mẫu mới.'
    : state.voice_samples
      ? `Đã có ${state.voice_samples}/5 mẫu. DORA nhận ra chủ nhân và chỉ trả lời chủ nhân.`
      : 'Chưa có mẫu nào, nên DORA trả lời mọi người. Nên lấy 5 mẫu.';
  $('invite').textContent = state.pairing ? 'Ẩn mã trên robot' : 'Ghép thêm điện thoại';
  $('invite').onclick = () => order(state.pairing ? 'stop_inviting' : 'invite_phone');
  const said = JSON.stringify(state.messages);
  if (said !== shown) {
    shown = said;
    showMessages(state.messages);
    // DORA may just have learned something.
    if (state.messages.at(-1)?.role === 'dora') setTimeout(loadMemories, 4000);
  }
}

function showMessages(messages) {
  $('messages').replaceChildren(
    ...(messages.length
      ? messages.map(({ role, text }) =>
          make('p', { className: role }, make('b', { textContent: role === 'dora' ? 'DORA' : 'Bạn' }), text)
        )
      : [make('p', { className: 'empty', textContent: 'Chưa có câu nào.' })])
  );
  $('messages').scrollTop = $('messages').scrollHeight;
}

$('listen').addEventListener('click', () =>
  order('listen', { on: $('listen').getAttribute('aria-pressed') !== 'true' })
);
$('hush').addEventListener('click', () => order('hush'));
$('takeSample').addEventListener('click', () => order('take_voice_sample'));
$('volume').addEventListener('input', () => order('volume', { value: $('volume').value / 100 }));
twice($('newConversation'), () => order('new_conversation'));
twice($('forgetVoice'), () => order('forget_voice'));
twice($('forgetPhones'), () => order('forget_phones'));
$('sayForm').addEventListener('submit', (event) => {
  event.preventDefault();
  const text = $('sayText').value.trim();
  if (!text) return;
  order('say', { text });
  $('sayText').value = '';
});

// ---- Memories --------------------------------------------------------------

async function memoryAction(action) {
  $('memoryProblem').textContent = '';
  try {
    await action();
    await loadMemories(true);
  } catch (error) {
    $('memoryProblem').textContent = error.message;
  }
}

async function loadMemories(always = false) {
  // Not under the fingers of somebody editing.
  if (!always && $('memories').querySelector('textarea')) return;
  try {
    const { items } = await ask('/api/memories');
    $('memories').replaceChildren(
      ...(items.length
        ? items.map(memoryRow)
        : [make('p', { className: 'empty', textContent: 'DORA chưa nhớ gì.' })])
    );
  } catch (error) {
    $('memoryProblem').textContent = error.message;
  }
}

function memoryRow(item) {
  const path = `/api/memories/${encodeURIComponent(item.id)}`;
  const share = make(
    'select',
    { ariaLabel: 'Ai được nghe' },
    ...Object.entries(SHARES).map(([value, textContent]) => make('option', { value, textContent }))
  );
  share.value = item.share;
  share.addEventListener('change', () =>
    memoryAction(() => ask(path, { method: 'PATCH', body: { share: share.value } }))
  );
  const row = make(
    'div',
    { className: 'memory' },
    make('p', { textContent: item.text }),
    make(
      'div',
      { className: 'row' },
      share,
      make('button', { textContent: 'Sửa', onclick: () => edit(row, item, path) }),
      twice(make('button', { textContent: 'Xóa', className: 'danger' }), () =>
        memoryAction(() => ask(path, { method: 'DELETE' }))
      )
    )
  );
  return row;
}

function edit(row, item, path) {
  const text = make('textarea', { value: item.text, maxLength: 1000, ariaLabel: 'Nội dung' });
  const save = () => {
    if (text.value.trim()) {
      memoryAction(() => ask(path, { method: 'PATCH', body: { text: text.value.trim() } }));
    }
  };
  row.replaceChildren(
    text,
    make(
      'div',
      { className: 'row' },
      make('button', { textContent: 'Lưu', className: 'main', onclick: save }),
      make('button', { textContent: 'Bỏ', onclick: () => loadMemories(true) })
    )
  );
  text.focus();
}

$('memoryForm').addEventListener('submit', (event) => {
  event.preventDefault();
  const text = $('memoryText').value.trim();
  if (!text) return;
  memoryAction(async () => {
    await ask('/api/memories', { method: 'POST', body: { text } });
    $('memoryText').value = '';
  });
});

// ---- Start -----------------------------------------------------------------

async function start() {
  let expressions;
  try {
    expressions = await ask('/api/expressions');
  } catch (error) {
    if ($('pairing').hidden) {
      $('phase').textContent = 'Robot chưa trả lời, đang thử lại…';
      setTimeout(start, 2000);
    }
    return;
  }
  $('expressions').replaceChildren(
    ...expressions
      .filter(({ id }) => id !== 'neutral')
      .map(({ id, label }) =>
        make('button', {
          textContent: label[0].toUpperCase() + label.slice(1),
          onclick: () => order('express', { id })
        })
      )
  );
  $('pairing').hidden = true;
  $('control').hidden = false;
  ready = true;
  retries = 0;
  connect();
  loadMemories();
}

// The code in the link of the robot's QR picture; gone from the address at once.
const invited = /^#(\d{6})$/.exec(location.hash)?.[1];
if (invited) {
  history.replaceState(null, '', '/');
  pair(invited).then(() => {
    // Already paired and an old link: just open.
    if ($('control').hidden) start();
  });
} else {
  start();
}
