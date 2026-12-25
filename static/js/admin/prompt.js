// Cluster 9: the system prompt. It is kept in this browser; the conversation
// page hears about a change and uses it from the next turn.
import { PromptStore } from '../state/store.js';
import { $, reporter } from './dom.js';

export function promptCluster({ storageKey }) {
  const say = reporter($('promptStatus'));
  const cluster = $('clusterPrompt');
  const input = $('systemPrompt');
  const prompts = new PromptStore({ key: storageKey });
  let loaded = false;

  const show = () => {
    input.value = prompts.activePrompt;
    $('promptKind').textContent = prompts.isCustom ? 'đang dùng lời riêng' : 'mặc định';
  };
  const load = () => {
    if (loaded || !cluster.open) return;
    loaded = true;
    say.run(async () => {
      const response = await fetch('/api/health');
      if (!response.ok) {
        loaded = false;
        throw new Error('Không tải được lời dặn mặc định.');
      }
      prompts.setDefault((await response.json()).default_system_prompt);
      show();
      for (const id of ['systemPrompt', 'savePrompt', 'resetPrompt']) $(id).disabled = false;
    });
  };
  cluster.addEventListener('toggle', load);
  load();

  input.addEventListener('input', () => say('Có thay đổi chưa lưu.'));
  $('savePrompt').addEventListener('click', () => {
    prompts.save(input.value);
    show();
    say('Đã lưu. Dùng từ lượt nói tiếp theo.');
  });
  $('resetPrompt').addEventListener('click', () => {
    if (prompts.isCustom && !window.confirm('Xóa lời dặn riêng và dùng lại bản mặc định?')) {
      return;
    }
    prompts.reset();
    show();
    say('Đã dùng lại bản mặc định.');
  });
}
