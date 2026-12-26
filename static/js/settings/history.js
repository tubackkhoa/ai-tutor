// One line of words for each change of the settings. No DOM.
const AGE_GROUPS = {
  everyone: 'mọi lứa tuổi',
  '4-6': 'trẻ 4 đến 6 tuổi',
  '7-10': 'trẻ 7 đến 10 tuổi'
};
const age = (value) => AGE_GROUPS[value] || value || 'chưa rõ';
const samples = (kind) => ({ before, after }) =>
  before === after
    ? `Thu lại mẫu ${kind} (${after} mẫu)`
    : `Thu mẫu ${kind}: từ ${before ?? 0} thành ${after} mẫu`;

const WORDS = {
  age_group: ({ before, after }) => `Nhóm tuổi: từ ${age(before)} sang ${age(after)}`,
  voice_samples: samples('giọng'),
  face_samples: samples('khuôn mặt'),
  owner_forgotten: () => 'Xóa hết mẫu giọng và khuôn mặt',
  pin_set: () => 'Đặt mã PIN',
  pin_changed: () => 'Đổi mã PIN',
  pin_reset: () => 'Đặt lại mã PIN bằng mật khẩu',
  pin_removed: () => 'Bỏ mã PIN'
};

export function describeChange(change) {
  const words = WORDS[change.what];
  return words ? words(change) : 'Thay đổi khác';
}

export function describeTime(at, { timeZone = undefined } = {}) {
  const time = new Date(at);
  if (Number.isNaN(time.getTime())) return 'không rõ lúc nào';
  return time.toLocaleString('vi-VN', {
    hour: '2-digit', minute: '2-digit', day: '2-digit', month: '2-digit', year: 'numeric', timeZone
  });
}
