// The test page's end of the channel to the conversation page.
import {
  PING_EVERY_MS,
  SILENT_AFTER_MS,
  TO_ADMIN,
  channelName,
  message,
  readMessage
} from '../state/test_protocol.js';

export class ChatLink {
  constructor({
    profile,
    channel = new BroadcastChannel(channelName(profile)),
    now = () => performance.now()
  }) {
    this.channel = channel;
    this.now = now;
    this.lastHello = -Infinity;
    this.hello = null;
    this.listeners = { hello: [], turn: [], 'sim.state': [] };
    channel.onmessage = ({ data }) => this._receive(data);
    this.timer = setInterval(() => this.ping(), PING_EVERY_MS);
    this.ping();
  }

  on(type, listener) {
    this.listeners[type].push(listener);
  }

  send(type, fields) {
    this.channel.postMessage(message(type, fields));
  }

  ping() {
    this.send('ping');
  }

  /** Whether a conversation page answered lately. */
  get connected() {
    return this.now() - this.lastHello < SILENT_AFTER_MS;
  }

  _receive(data) {
    const report = readMessage(data, TO_ADMIN);
    if (!report) return;
    if (report.type === 'hello') {
      this.lastHello = this.now();
      this.hello = report;
    }
    for (const listener of this.listeners[report.type]) listener(report);
  }
}
