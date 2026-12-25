// Owner recognition samples. The server keeps numeric embeddings only.
export class IdentityClient {
  constructor({ fetchImpl = null } = {}) {
    this.fetchImpl = fetchImpl || globalThis.fetch.bind(globalThis);
  }

  status() {
    return this._json('/api/identity');
  }

  enrollVoice(wavBuffer) {
    return this._json('/api/identity/voice', {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav' },
      body: wavBuffer
    });
  }

  enrollFace(image) {
    return this._json('/api/identity/face', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image })
    });
  }

  async forget() {
    const response = await this.fetchImpl('/api/identity', { method: 'DELETE' });
    if (!response.ok) throw new Error('Không xóa được mẫu nhận diện.');
  }

  async _json(url, options = undefined) {
    const response = await this.fetchImpl(url, options);
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(
        typeof payload.detail === 'string'
          ? payload.detail
          : 'Không đăng ký được mẫu nhận diện.'
      );
    }
    return payload;
  }
}
