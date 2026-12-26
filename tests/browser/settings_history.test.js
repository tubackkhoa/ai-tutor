import assert from 'node:assert/strict';
import test from 'node:test';

import { PreferencesClient } from '../../static/js/settings/client.js';
import { describeChange, describeTime } from '../../static/js/settings/history.js';

test('each change reads as one plain line', () => {
  const line = (what, before = null, after = null) => describeChange({ what, before, after });
  assert.equal(
    line('age_group', 'everyone', '4-6'),
    'Nhóm tuổi: từ mọi lứa tuổi sang trẻ 4 đến 6 tuổi'
  );
  assert.equal(line('voice_samples', '0', '3'), 'Thu mẫu giọng: từ 0 thành 3 mẫu');
  assert.equal(line('face_samples', '5', '5'), 'Thu lại mẫu khuôn mặt (5 mẫu)');
  assert.equal(line('pin_reset'), 'Đặt lại mã PIN bằng mật khẩu');
  assert.equal(line('something_newer'), 'Thay đổi khác');
});

test('times are shown for the reader, and a broken one does not break the list', () => {
  const shown = describeTime('2026-12-26T14:05:00+00:00', { timeZone: 'Asia/Ho_Chi_Minh' });
  assert.match(shown, /21:05/);
  assert.match(shown, /26\/12\/2026/);
  assert.equal(describeTime('hôm qua'), 'không rõ lúc nào');
});

test('the history comes from its own address and fails in its own words', async () => {
  const urls = [];
  const client = new PreferencesClient({
    fetchImpl: async (url) => {
      urls.push(url);
      return { ok: true, json: async () => ({ items: [1] }) };
    }
  });
  assert.deepEqual(await client.history(), [1]);
  assert.deepEqual(urls, ['/api/preferences/history']);
  const broken = new PreferencesClient({ fetchImpl: async () => null });
  await assert.rejects(broken.history(), /lịch sử/);
});
