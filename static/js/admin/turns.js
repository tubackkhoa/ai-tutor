// Clusters 5, 7 and 8: turn-taking switches, the turn log, delays and health.
import { $, make, reporter } from './dom.js';
import {
  BEHAVIORS,
  DECISIONS,
  SCOPES,
  SOURCES,
  SPEAKERS,
  STEPS,
  filterTurns,
  latency,
  toCsv
} from './turn_log.js';

export function turnTakingCluster({ chat }) {
  const bargeIn = $('bargeIn');
  const silence = $('silence');
  const sensitivity = $('sensitivity');
  const labels = () => {
    $('bargeInState').textContent = bargeIn.checked ? 'đang bật' : 'đang tắt';
    $('silenceValue').textContent = `${(silence.value / 1000).toFixed(1)} giây`;
    $('sensitivityValue').textContent = sensitivity.value;
  };
  bargeIn.addEventListener('change', () => {
    labels();
    chat.send('turn.options', { barge_in: bargeIn.checked });
  });
  for (const slider of [silence, sensitivity]) slider.addEventListener('input', labels);
  silence.addEventListener('change', () =>
    chat.send('turn.options', { silence_ms: Number(silence.value) })
  );
  sensitivity.addEventListener('change', () =>
    chat.send('turn.options', { sensitivity: Number(sensitivity.value) })
  );

  chat.on('hello', ({ options, counts }) => {
    if (options) {
      bargeIn.checked = options.barge_in;
      // Not while it is being dragged.
      if (document.activeElement !== silence) silence.value = options.silence_ms;
      if (document.activeElement !== sensitivity) {
        sensitivity.value = options.sensitivity;
      }
      labels();
    }
    $('pauseCount').textContent = counts?.pauses ?? 'chưa ghi nhận';
    $('resumeCount').textContent = counts?.resumes ?? 'chưa ghi nhận';
  });
}

export function logCluster({ log, onCleared }) {
  const say = reporter($('logStatus'));
  const filters = {
    speaker: $('filterSpeaker'),
    decision: $('filterDecision'),
    simulated: $('filterSimulated')
  };
  const option = ([value, text]) => new Option(text, value);
  filters.speaker.append(...Object.entries(SPEAKERS).map(option), new Option('không chấm', 'none'));
  filters.decision.append(...Object.entries(DECISIONS).map(option));

  const chosen = () =>
    filterTurns(
      log.rows(),
      Object.fromEntries(Object.entries(filters).map(([name, { value }]) => [name, value]))
    );
  const opened = new Set();
  let shown = '';

  const render = () => {
    const rows = chosen();
    const total = log.items.length;
    $('logCount').textContent =
      rows.length === total ? `${total} lượt` : `${rows.length} trong ${total} lượt`;
    $('exportCsv').disabled = !rows.length;
    $('clearLog').disabled = !total;
    // Redrawing would close a row that is being read or selected.
    const next = JSON.stringify(rows);
    if (next === shown) return;
    shown = next;
    $('turnRows').replaceChildren(
      ...(rows.length
        ? rows.map((row) => turnRow(row, opened))
        : [make('p', 'memory-empty', 'Chưa có lượt nào.')])
    );
  };
  Object.values(filters).forEach((filter) => filter.addEventListener('change', render));

  $('exportCsv').addEventListener('click', () => {
    const csv = toCsv(chosen(), { withWords: $('csvWords').checked });
    // The mark at the start makes Excel read Vietnamese as UTF-8.
    const url = URL.createObjectURL(
      new Blob(['\ufeff', csv], { type: 'text/csv;charset=utf-8' })
    );
    const link = make('a');
    link.href = url;
    link.download = `dora-luot-${new Date().toISOString().slice(0, 16).replace(':', '')}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  $('clearLog').addEventListener('click', () =>
    say.run(async () => {
      const count = log.items.length;
      const sure = window.confirm(
        `Xóa nhật ký ${count} lượt của hồ sơ này trên máy chủ?\n\n` +
          'Hội thoại và ký ức không bị ảnh hưởng.'
      );
      if (!sure) return;
      const response = await fetch('/api/admin/turns', { method: 'DELETE' });
      if (!response.ok) throw new Error('Không xóa được nhật ký.');
      log.clear();
      onCleared();
      return `Đã xóa ${count} lượt.`;
    })
  );
  return render;
}

function turnRow(row, opened) {
  const element = make('details', 'turn-row');
  element.open = opened.has(row.turn_id);
  element.addEventListener('toggle', () => {
    if (element.open) opened.add(row.turn_id);
    else opened.delete(row.turn_id);
  });
  const summary = make(
    'summary',
    '',
    make('time', '', new Date(row.at * 1000).toLocaleTimeString('vi-VN')),
    make('strong', '', SPEAKERS[row.speaker] || 'không chấm'),
    make('span', row.decision.startsWith('ignored') ? 'ignored' : '', DECISIONS[row.decision])
  );
  if (row.simulated.length) summary.append(make('span', 'sim-label', 'GIẢ LẬP'));

  const facts = make('dl', 'facts');
  const fact = (name, value) => {
    if (value === null || value === undefined || value === '') return;
    facts.append(make('div', '', make('dt', '', name), make('dd', '', String(value))));
  };
  fact('Nghe được', row.heard);
  fact('DORA đáp', row.reply);
  fact('Điểm giống chủ nhân', row.speaker_score);
  fact('Mức ồn', row.noise_index);
  fact('Có tiếng nói', row.voiced_seconds === null ? null : `${row.voiced_seconds} giây`);
  fact('Độ chắc của chữ (STT)', row.stt_confidence);
  fact('Ký ức đã dùng', SCOPES[row.memory_scope]);
  fact('Hành vi đã chọn', BEHAVIORS[row.behavior]);
  fact('Lý do (mã)', row.reason);
  fact('Bước xử lý', row.steps?.join(', '));
  fact('Đã loại', row.rejected?.join(', '));
  fact('Giả lập', row.simulated.map((id) => SOURCES[id] || id).join(', '));
  fact('Bị ngắt', row.interrupted ? 'có' : 'không');
  for (const [step, name] of Object.entries(STEPS)) {
    if (step in row.ms) fact(name, `${row.ms[step]} ms`);
  }
  element.append(summary, facts);
  return element;
}

export function healthCluster() {
  const say = reporter($('healthStatus'));
  const parts = $('healthParts');

  const check = async () => {
    say('Đang kiểm tra...');
    const response = await fetch('/api/health');
    if (!response.ok) throw new Error('Máy chủ không trả lời.');
    const health = await response.json();
    const part = (name, ready, detail) =>
      make(
        'div',
        ready ? 'ready' : 'missing',
        make('dt', '', name),
        make('dd', '', make('strong', '', ready ? 'sẵn sàng' : 'chưa sẵn sàng'), ` ${detail}`)
      );
    parts.replaceChildren(
      part('Mô hình lời (LLM)', health.llm, health.llm_model),
      part('Nghe (STT)', health.stt_available, health.stt_error || health.stt_model),
      part('Nói (TTS)', health.voice_files_present, health.tts_error || health.tts_model),
      part('Nhìn (thị giác)', health.vision_available, health.vision_model)
    );
    return `Kiểm tra lúc ${new Date().toLocaleTimeString('vi-VN')}.`;
  };
  // Each check asks the language model's provider, so only when wanted.
  const cluster = $('clusterHealth');
  let checked = false;
  const first = () => {
    if (checked || !cluster.open) return;
    checked = true;
    say.run(check);
  };
  cluster.addEventListener('toggle', first);
  first();
  $('checkHealth').addEventListener('click', () => say.run(check));

  return (rows) => {
    const steps = latency(rows);
    $('latencyRows').replaceChildren(
      ...steps.map(({ step, median, p95, count }) =>
        make(
          'tr',
          '',
          make('th', '', STEPS[step]),
          make('td', '', String(median)),
          make('td', '', String(p95)),
          make('td', '', String(count))
        )
      )
    );
    $('latencyEmpty').hidden = steps.length > 0;
  };
}
