export class MemoryClient {
  constructor({ fetchImpl = null } = {}) {
    this.fetchImpl = fetchImpl || globalThis.fetch.bind(globalThis);
  }

  async list() {
    const response = await this.fetchImpl('/api/memories');
    if (!response.ok) throw new Error('Không tải được bộ nhớ.');
    return (await response.json()).items;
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

  async clear() {
    const response = await this.fetchImpl('/api/memories', {
      method: 'DELETE'
    });
    if (!response.ok) throw new Error('Không xóa được bộ nhớ.');
  }

}

