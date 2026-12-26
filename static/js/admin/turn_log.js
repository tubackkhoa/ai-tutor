// Turns as the server reported them, joined in this browser with what the
// conversation page added: the time to the first sound, and the words.

export const SPEAKERS = Object.freeze({
  owner: 'chủ nhân',
  other: 'người khác',
  unsure: 'chưa chắc'
});
export const DECISIONS = Object.freeze({
  replied: 'đã trả lời',
  name_only: 'đáp lời gọi tên',
  safety: 'câu an toàn',
  ignored_not_owner: 'bỏ qua: không phải chủ nhân',
  ignored_not_addressed: 'bỏ qua: không nói với DORA',
  ignored_noise: 'bỏ qua: không nghe ra lời',
  stopped: 'im vì được bảo dừng'
});
export const SCOPES = Object.freeze({
  all: 'tất cả',
  open: 'chỉ mức mở',
  none: 'không dùng'
});
export const BEHAVIORS = Object.freeze({
  answer: 'trả lời',
  ask_again: 'hỏi lại',
  open_up: 'gợi mở',
  observe: 'quan sát tiếp',
  silent: 'im lặng'
});
export const SOURCES = Object.freeze({
  voice_high: 'giọng Mẹ',
  voice_low: 'giọng Ba',
  dog: 'chó',
  cat: 'mèo',
  bird: 'chim',
  tv: 'tivi',
  fan: 'quạt'
});
export const STEPS = Object.freeze({
  stt: 'nghe ra chữ (STT)',
  safety: 'kiểm an toàn',
  llm_first: 'chữ đầu (LLM)',
  tts_first: 'tiếng đầu (TTS)',
  total_first_audio: 'nhận âm đến tiếng đầu',
  llm_done: 'xong chữ (LLM)',
  tts_done: 'xong tiếng (TTS)',
  first_sound: 'dứt lời đến loa'
});

export class TurnLog {
  constructor() {
    this.items = [];
    this.clients = new Map();
  }

  /** The server's list, newest first, is complete; only the extras are kept. */
  replace(items) {
    this.items = items;
    const known = new Set(items.map(({ turn_id: id }) => id));
    for (const id of this.clients.keys()) {
      if (!known.has(id)) this.clients.delete(id);
    }
  }

  add(info, client) {
    this.clients.set(info.turn_id, client);
    if (!this.items.some(({ turn_id: id }) => id === info.turn_id)) {
      this.items = [info, ...this.items].slice(0, 200);
    }
  }

  clear() {
    this.items = [];
    this.clients.clear();
  }

  rows() {
    return this.items.map((info) => {
      const client = this.clients.get(info.turn_id) || {};
      const ms = { ...info.ms };
      if (Number.isFinite(client.first_sound_ms)) ms.first_sound = client.first_sound_ms;
      return {
        ...info,
        ms,
        heard: String(client.heard || ''),
        reply: String(client.reply || '')
      };
    });
  }
}

/** filters: speaker ('none' = not judged), decision, simulated 'yes' | 'no'. */
export function filterTurns(rows, { speaker = '', decision = '', simulated = '' } = {}) {
  return rows.filter(
    (row) =>
      (!speaker || (row.speaker ?? 'none') === speaker) &&
      (!decision || row.decision === decision) &&
      (!simulated || (row.simulated.length > 0) === (simulated === 'yes'))
  );
}

/** Median and 95th percentile of each step over the newest turns. */
export function latency(rows, limit = 50) {
  const newest = rows.slice(0, limit);
  return Object.keys(STEPS).flatMap((step) => {
    const values = newest
      .map((row) => row.ms[step])
      .filter(Number.isFinite)
      .sort((a, b) => a - b);
    if (!values.length) return [];
    const middle = values.length / 2;
    const median =
      values.length % 2
        ? values[Math.floor(middle)]
        : (values[middle - 1] + values[middle]) / 2;
    const p95 = values[Math.ceil(values.length * 0.95) - 1];
    return [{ step, count: values.length, median: Math.round(median), p95 }];
  });
}

/** How often the owner was recognized, without any simulated turn. */
export function realVoiceCounts(rows) {
  const judged = rows.filter((row) => row.speaker && !row.simulated.length);
  return {
    judged: judged.length,
    owner: judged.filter((row) => row.speaker === 'owner').length
  };
}

/** Words are left out unless asked for. */
export function toCsv(rows, { withWords = false } = {}) {
  const steps = Object.keys(STEPS);
  const header = [
    'time', 'turn_id', 'speaker', 'speaker_score', 'voiced_seconds',
    'noise_index', 'stt_confidence', 'decision', 'memory_scope', 'simulated',
    'interrupted',
    ...steps.map((step) => `${step}_ms`),
    ...(withWords ? ['heard', 'reply'] : [])
  ];
  const lines = rows.map((row) => [
    new Date(row.at * 1000).toISOString(),
    row.turn_id, row.speaker, row.speaker_score, row.voiced_seconds,
    row.noise_index, row.stt_confidence, row.decision, row.memory_scope,
    row.simulated.join(' '),
    row.interrupted,
    ...steps.map((step) => row.ms[step]),
    ...(withWords ? [row.heard, row.reply] : [])
  ]);
  return [header, ...lines]
    .map((cells) => cells.map(csvCell).join(','))
    .join('\r\n');
}

function csvCell(value) {
  if (value === null || value === undefined) return '';
  let text = String(value);
  // A spreadsheet would run a sentence that starts like a formula.
  if (typeof value === 'string' && /^[=+\-@\t\r]/.test(text)) text = `'${text}`;
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}
