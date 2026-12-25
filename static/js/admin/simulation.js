// Cluster 3: simulated voices and household sounds. The sound itself is made
// in the conversation page; these buttons only send orders.
import { $, button, make, reporter, setPressed } from './dom.js';
import { SOURCES } from './turn_log.js';

const LASTING = new Set(['tv', 'fan']);
const LEVEL_NAMES = { 1: 'nhẹ', 2: 'vừa', 3: 'to' };
const SHORTCUTS = { q: 'dog', w: 'cat', e: 'bird' };

export function simulationCluster({ chat }) {
  const say = reporter($('simStatus'));
  const voices = { off: $('voiceReal'), high: $('voiceHigh'), low: $('voiceLow') };
  let state = { voice: 'off', sounds: [], recording: false, clip_seconds: 0 };
  let interjectVoice = 'high';
  let level = 2;

  for (const [value, choice] of Object.entries(voices)) {
    choice.addEventListener('click', () => chat.send('sim.voice', { value }));
  }

  const interject = (voice) => {
    interjectVoice = voice;
    chat.send('sim.interject', { voice });
  };
  $('recordBtn').addEventListener('click', () =>
    chat.send('sim.record', { on: !state.recording })
  );
  $('interjectHigh').addEventListener('click', () => interject('high'));
  $('interjectLow').addEventListener('click', () => interject('low'));

  const levels = Object.entries(LEVEL_NAMES).map(([value, name]) => {
    const choice = button(name, 'secondary', () => {
      level = Number(value);
      levels.forEach((other) => setPressed(other, other === choice));
      // A sound that lasts follows the new level at once.
      for (const sound of state.sounds) {
        chat.send('sim.sound', { id: sound.id, level, loop: sound.loop });
      }
    });
    setPressed(choice, Number(value) === level);
    return choice;
  });
  $('levelChoices').append(...levels);

  const play = (id) => {
    const playing = state.sounds.some((sound) => sound.id === id && sound.loop);
    if (playing) chat.send('sim.sound', { id, on: false });
    else {
      chat.send('sim.sound', {
        id,
        level,
        loop: LASTING.has(id) || $('loopSounds').checked
      });
    }
  };
  const sounds = {};
  for (const id of ['dog', 'cat', 'bird', 'tv', 'fan']) {
    const label = make('span', 'sound-state');
    sounds[id] = { label, choice: button('', 'secondary sound', () => play(id)) };
    sounds[id].choice.append(make('strong', '', SOURCES[id]), label);
    $('soundButtons').append(sounds[id].choice);
  }
  fetch('/static/audio/sim/manifest.json')
    .then((response) => (response.ok ? response.json() : Promise.reject()))
    .then(({ sounds: files }) => {
      for (const [id, { choice }] of Object.entries(sounds)) {
        const own = files.filter((file) => file.id === id);
        choice.disabled = !own.length;
        if (own.some(({ license }) => license === 'generated')) {
          choice.append(make('em', 'temporary', 'tạm'));
        }
      }
    })
    .catch(() => say('Không tải được danh sách âm giả lập.', { error: true }));

  $('stopSounds').addEventListener('click', () => chat.send('sim.stop'));
  $('rememberSimulated').addEventListener('change', ({ target }) =>
    chat.send('turn.options', { remember_simulated: target.checked })
  );

  chat.on('hello', ({ session, paused, enrolling, options }) => {
    $('rememberSimulated').checked = Boolean(options?.remember_simulated);
    $('micNote').hidden = session && !paused && !enrolling;
    $('micNote').textContent = enrolling
      ? 'Trang trò chuyện đang đăng ký giọng chủ nhân, nên không giả lập được.'
      : 'Hãy bật micro ở trang trò chuyện trước. Trang này không tự bật micro.';
  });
  chat.on('sim.state', (next) => {
    state = { ...state, ...next };
    for (const [value, choice] of Object.entries(voices)) {
      setPressed(choice, state.voice === value);
    }
    $('recordBtn').textContent = state.recording ? 'DỪNG THU' : 'THU MỘT CÂU';
    setPressed($('recordBtn'), state.recording);
    $('interjectHigh').disabled = $('interjectLow').disabled = !state.clip_seconds;
    for (const [id, { choice, label }] of Object.entries(sounds)) {
      const playing = state.sounds.find((sound) => sound.id === id);
      setPressed(choice, Boolean(playing));
      label.textContent = playing ? `đang phát, ${LEVEL_NAMES[playing.level]}` : 'tắt';
    }
    if (state.problem) say(state.problem, { error: true });
    else if (state.recording) say('Đang thu. Lúc này DORA không nghe.');
    else if (state.interjecting) say('Đang phát chen vào tai DORA.');
    else if (state.clip_seconds) say(`Đã có một câu dài ${state.clip_seconds} giây.`);
    else say('Chưa thu câu nào.');
  });

  document.addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
    if (event.target.matches?.('input, textarea, select') || !chat.connected) return;
    const key = event.key.toLowerCase();
    const voice = { 1: 'off', 2: 'high', 3: 'low' }[key];
    if (voice) chat.send('sim.voice', { value: voice });
    else if (SHORTCUTS[key]) play(SHORTCUTS[key]);
    else if (key === 'escape') chat.send('sim.stop');
    else if (key === ' ' && !event.target.closest?.('button, summary, a')) {
      event.preventDefault();
      interject(interjectVoice);
    }
  });
  // After a mouse click the button must not keep the focus, or Space would
  // press it again. Keyboard users keep theirs.
  document.addEventListener('click', (event) => {
    if (event.detail) event.target.closest?.('button')?.blur();
  });
}
