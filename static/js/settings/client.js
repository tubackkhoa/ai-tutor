// A grown-up's choices for this profile. The server keeps and applies them.
export class PreferencesClient {
  constructor({ fetchImpl = null } = {}) {
    this.fetchImpl = fetchImpl || globalThis.fetch.bind(globalThis);
  }

  load() {
    return this._json();
  }

  save(preferences) {
    return this._json({
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(preferences)
    });
  }

  async history() {
    return (await this._json(undefined, '/history')).items;
  }

  async _json(options = undefined, path = '') {
    // A lost connection is reported like any other failure, in words.
    const response = await this.fetchImpl(`/api/preferences${path}`, options).catch(() => null);
    const payload = await response?.json().catch(() => null);
    if (!response?.ok || !payload) {
      throw new Error(
        typeof payload?.detail === 'string'
          ? payload.detail
          : path
            ? 'Không tải được lịch sử.'
            : 'Máy chủ không trả lời, lựa chọn chưa đổi.'
      );
    }
    return payload;
  }
}
