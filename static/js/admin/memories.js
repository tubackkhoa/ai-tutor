// Cluster 6: long-term memories, and who may hear each one from DORA.
import { MemoryClient } from '../memory/client.js';
import { memoryMetaLabel } from '../ui/view.js';
import { $, button, make, reporter } from './dom.js';

const SHARES = { open: 'mở: ai hỏi cũng kể', ask: 'hỏi: phải hỏi chủ nhân', private: 'riêng: chỉ chủ nhân' };

export function memoryCluster() {
  const client = new MemoryClient();
  const say = reporter($('memoryStatus'));
  const cluster = $('clusterMemory');
  let items = [];

  const shareSelect = (value) => {
    const select = make('select');
    select.setAttribute('aria-label', 'Mức chia sẻ');
    select.append(...Object.entries(SHARES).map(([id, text]) => new Option(text, id)));
    select.value = value;
    return select;
  };

  const load = async () => {
    items = await client.list();
    const pinned = (item) => (item.kind === 'summary' ? 0 : 1);
    $('memoryRows').replaceChildren(
      ...(items.length
        ? [...items].sort((a, b) => pinned(a) - pinned(b)).map(row)
        : [make('p', 'memory-empty', 'Chưa có ký ức dài hạn.')])
    );
    $('memoryCount').textContent = `${items.length} ký ức`;
    $('clearMemories').disabled = !items.length;
  };
  const change = (action, done) =>
    say.run(async () => {
      await action();
      await load();
      return done;
    });

  const row = (item) => {
    const element = make('div', `memory-row memory-${item.kind}`);
    const share = shareSelect(item.share);
    share.addEventListener('change', () =>
      change(() => client.update(item.id, { share: share.value }), 'Đã đổi mức chia sẻ.')
    );
    const actions = make(
      'div',
      'inline-actions',
      share,
      button('SỬA', 'text-control', () => element.replaceChildren(editor(item))),
      button('XÓA', 'text-control danger-text', () => {
        if (!window.confirm(`Xóa ký ức này?\n\n${item.text}`)) return;
        change(() => client.delete(item.id), 'Đã xóa một ký ức.');
      })
    );
    if (item.name) {
      actions.append(
        button('XÓA CẢ NHÓM', 'text-control danger-text', () => {
          const count = items.filter(({ name }) => name === item.name).length;
          if (!window.confirm(`Xóa ${count} ký ức thuộc nhóm "${item.name}"?`)) return;
          change(() => client.deleteByName(item.name), `Đã xóa nhóm "${item.name}".`);
        })
      );
    }
    element.append(
      make('div', 'memory-text', item.text),
      make('div', 'memory-meta', memoryMetaLabel(item)),
      actions
    );
    return element;
  };

  const editor = (item) => {
    const form = make('form', 'stack');
    const name = make('input');
    name.value = item.name || '';
    name.maxLength = 80;
    const text = make('textarea');
    text.value = item.text;
    text.maxLength = 1000;
    text.required = true;
    const save = make('button', 'primary-sm', 'LƯU');
    form.append(
      make('label', 'field', make('span', '', 'Tên hoặc nhóm'), name),
      make('label', 'field', make('span', '', 'Nội dung'), text),
      make('div', 'inline-actions', save, button('BỎ', 'secondary', () => say.run(load)))
    );
    form.addEventListener('submit', (event) => {
      event.preventDefault();
      if (!text.value.trim()) return;
      change(
        () => client.update(item.id, { name: name.value.trim(), text: text.value.trim() }),
        'Đã sửa ký ức.'
      );
    });
    return form;
  };

  const newShare = shareSelect('private');
  $('newMemoryShare').append(newShare);
  $('memoryForm').addEventListener('submit', (event) => {
    event.preventDefault();
    const text = $('newMemoryText').value.trim();
    if (!text) return;
    change(async () => {
      await client.create({
        name: $('newMemoryName').value.trim() || null,
        text,
        kind: $('newMemoryKind').value,
        share: newShare.value
      });
      $('memoryForm').reset();
      newShare.value = 'private';
    }, 'Đã thêm ký ức.');
  });

  $('compactMemories').addEventListener('click', () => {
    const sure = window.confirm(
      'Gộp ký ức sẽ xóa các ký ức hết hạn, trùng nhau hoặc vượt giới hạn. Tiếp tục?'
    );
    if (!sure) return;
    say.run(async () => {
      const result = await client.compact();
      await load();
      return (
        `Đã xóa ${result.deleted_expired} hết hạn, ${result.deleted_duplicates} trùng, ` +
        `${result.deleted_over_limit} vượt giới hạn. Còn ${result.remaining}.`
      );
    });
  });
  $('reflectMemories').addEventListener('click', () =>
    say.run(async () => {
      say('Đang tóm tắt...');
      const result = await client.reflect();
      await load();
      return result.summary
        ? `Đã tóm tắt từ ${result.source_count} ký ức.`
        : 'Chưa có ký ức nào để tóm tắt.';
    })
  );
  $('refreshMemories').addEventListener('click', () => say.run(load));
  $('clearMemories').addEventListener('click', () => {
    const sure = window.confirm(
      `Xóa toàn bộ ${items.length} ký ức dài hạn của hồ sơ này? Không lấy lại được.`
    );
    if (sure) change(() => client.clear(), 'Đã xóa toàn bộ ký ức.');
  });

  const whenOpen = () => cluster.open && say.run(load);
  cluster.addEventListener('toggle', whenOpen);
  whenOpen();
}
