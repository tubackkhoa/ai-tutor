export class MemoryClient {
  constructor({ fetchImpl = null } = {}) {
    this.fetchImpl = fetchImpl || globalThis.fetch.bind(globalThis);
  }

  async list() {
    const response = await this.fetchImpl('/api/memories');
    if (!response.ok) throw new Error('Không tải được bộ nhớ.');
    return (await response.json()).items;
  }

  async create({ name = null, text, kind = 'fact', importance = 0.7, share = undefined }) {
    const response = await this.fetchImpl('/api/memories', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, text, kind, importance, share })
    });
    if (!response.ok) throw new Error('Không lưu được bộ nhớ.');
    return response.json();
  }

  async update(id, patch) {
    const response = await this.fetchImpl(`/api/memories/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch)
    });
    if (!response.ok) throw new Error('Không cập nhật được bộ nhớ.');
    return response.json();
  }

  async delete(id) {
    const response = await this.fetchImpl(`/api/memories/${id}`, {
      method: 'DELETE'
    });
    if (!response.ok) throw new Error('Không xóa được bộ nhớ.');
  }

  async deleteByName(name) {
    const response = await this.fetchImpl(
      `/api/memories/by-name/${encodeURIComponent(name)}`,
      { method: 'DELETE' }
    );
    if (!response.ok) throw new Error('Không xóa được bộ nhớ theo tên.');
  }

  async compact() {
    const response = await this.fetchImpl('/api/memories/compact', {
      method: 'POST'
    });
    if (!response.ok) throw new Error('Không nén được bộ nhớ.');
    return response.json();
  }

  async reflect() {
    const response = await this.fetchImpl('/api/memories/reflect', {
      method: 'POST'
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || 'Không tổng hợp được hồ sơ ký ức.');
    }
    return response.json();
  }

  async clear() {
    const response = await this.fetchImpl('/api/memories', {
      method: 'DELETE'
    });
    if (!response.ok) throw new Error('Không xóa được bộ nhớ.');
  }

}

