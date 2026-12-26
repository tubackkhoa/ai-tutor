// The window that asks for the PIN, or for a new one.
const TITLES = {
  unlock: ['Dành cho người lớn', 'Nhập mã PIN 4 số để mở khóa trong 15 phút.'],
  set: ['Đặt mã PIN người lớn', 'Trẻ sẽ cần mã này để đổi cài đặt, mẫu nhận diện và ký ức.'],
  forgot: ['Đặt lại mã PIN', 'Nhập mật khẩu của tài khoản để thay mã đã quên.']
};

export class PinDialog {
  constructor({ client, root = document }) {
    this.client = client;
    const find = (id) => root.getElementById(id);
    this.element = find('pinDialog');
    this.form = find('pinForm');
    this.title = find('pinTitle');
    this.note = find('pinNote');
    this.error = find('pinError');
    this.password = find('pinPassword');
    this.pin = find('pinInput');
    this.pinLabel = find('pinInputLabel');
    this.repeat = find('pinRepeat');
    this.submit = find('pinSubmit');
    this.forgot = find('pinForgot');
    this.finish = null;

    this.form.addEventListener('submit', (event) => {
      event.preventDefault();
      this._submit();
    });
    find('pinCancel').addEventListener('click', () => this.element.close());
    this.forgot.addEventListener('click', () => this._show('forgot'));
    this.element.addEventListener('close', () => this._done(false));
    this.pin.addEventListener('input', () => {
      if (this.mode === 'unlock' && /^\d{4}$/.test(this.pin.value)) this._submit();
    });
  }

  // Resolves to true once the server accepted it.
  ask(mode, status) {
    this._done(false);
    this.hasPassword = status.has_password;
    this.pinSet = status.pin_set;
    this._show(mode);
    if (!this.element.open) this.element.showModal();
    return new Promise((resolve) => {
      this.finish = resolve;
    });
  }

  _show(mode) {
    this.mode = mode;
    const [title, note] = TITLES[mode];
    this.title.textContent = title;
    this.note.textContent =
      mode === 'unlock' && !this.hasPassword
        ? `${note} Quên mã thì phải xóa mã trên máy chủ.`
        : note;
    const setting = mode !== 'unlock';
    // Whoever is unlocked has just given the PIN.
    this.needsPassword = setting && this.hasPassword && !(mode === 'set' && this.pinSet);
    this.password.closest('label').hidden = !this.needsPassword;
    this.repeat.closest('label').hidden = !setting;
    this.pinLabel.textContent = setting ? 'MÃ PIN MỚI' : 'MÃ PIN';
    this.forgot.hidden = setting || !this.hasPassword;
    this.submit.textContent = setting ? 'LƯU MÃ' : 'MỞ KHÓA';
    this._clear();
    (this.needsPassword ? this.password : this.pin).focus();
  }

  async _submit() {
    if (this.submit.disabled) return;
    const pin = this.pin.value;
    if (!/^\d{4}$/.test(pin)) return this._fail('Mã PIN gồm đúng 4 chữ số.', this.pin);
    if (this.mode !== 'unlock' && pin !== this.repeat.value) {
      this.repeat.value = '';
      return this._fail('Hai lần nhập không giống nhau.', this.repeat);
    }
    this.submit.disabled = true;
    try {
      if (this.mode === 'unlock') await this.client.unlock(pin);
      else await this.client.setPin(pin, this.needsPassword ? this.password.value : null);
    } catch (error) {
      this.submit.disabled = false;
      this.pin.value = '';
      this.repeat.value = '';
      return this._fail(error.message, this.pin);
    }
    this.submit.disabled = false;
    this._done(true);
    this.element.close();
  }

  _fail(text, field) {
    this.error.textContent = text;
    if (this.element.open) field.focus();
  }

  _clear() {
    this.error.textContent = '';
    for (const field of [this.password, this.pin, this.repeat]) field.value = '';
  }

  _done(result) {
    this._clear();
    const finish = this.finish;
    this.finish = null;
    finish?.(result);
  }
}
