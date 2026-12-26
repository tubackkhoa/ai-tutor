// The grown-ups' PIN of this profile. The server checks it and keeps the lock.
export class GrownUpClient {
  constructor({ fetchImpl = null } = {}) {
    this.fetchImpl = fetchImpl || globalThis.fetch.bind(globalThis);
  }

  async status() {
    return (await this._send('', { cache: 'no-store' })).json();
  }

  unlock(pin) {
    return this._send('/unlock', body('POST', { pin }));
  }

  lock() {
    return this._send('/lock', { method: 'POST' });
  }

  setPin(pin, password = null) {
    return this._send('/pin', body('PUT', { pin, password }));
  }

  removePin() {
    return this._send('/pin', { method: 'DELETE' });
  }

  async _send(path, options) {
    const response = await this.fetchImpl(`/api/grown-up${path}`, options).catch(() => null);
    if (response?.ok) return response;
    const payload = await response?.json().catch(() => null);
    throw new Error(
      typeof payload?.detail === 'string'
        ? payload.detail
        : 'Máy chủ không trả lời. Hãy thử lại.'
    );
  }
}

function body(method, payload) {
  return {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  };
}
