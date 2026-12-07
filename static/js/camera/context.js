export class VisualContextCache {
  constructor({ ttlMs = 90000, maxItems = 3, now = () => Date.now() } = {}) {
    this.ttlMs = ttlMs;
    this.maxItems = maxItems;
    this.now = now;
    this.items = [];
  }

  add(attachments) {
    const incoming = Array.isArray(attachments) ? attachments : [attachments];
    for (const attachment of incoming) {
      if (!attachment?.data || !attachment.captured_at) continue;
      this.items = this.items.filter((item) => item.id !== attachment.id);
      this.items.unshift(attachment);
    }
    this.items.sort((left, right) => right.captured_at - left.captured_at);
    this._prune();
  }

  select({ preferRecent, maxAgeMs, maxImages }) {
    this._prune();
    const threshold = preferRecent
      ? maxAgeMs
      : Math.min(maxAgeMs, 3000);
    return this.items
      .filter(
        (item) => this.now() - item.captured_at <= threshold
      )
      .slice(0, Math.max(1, maxImages));
  }

  latest() {
    this._prune();
    return this.items[0] || null;
  }

  clear() {
    this.items = [];
  }

  _prune() {
    const cutoff = this.now() - this.ttlMs;
    this.items = this.items
      .filter((item) => item.captured_at >= cutoff)
      .slice(0, this.maxItems);
  }
}

