import { TurnSocketClient } from './turn_socket.js';

// Two turn sockets: the active one carries DORA's current reply, the candidate
// carries what someone says over it. The first transcript promotes the
// candidate; until then the active turn stays alive and can go on.
//
// handlers: every TurnSocketClient handler, called for the active turn only.
// candidateHandlers:
//   onSpoke(text)      words were heard; the caller drops the active turn.
//                      Return false to end the candidate too (a stop request).
//   onPromoted()       the candidate is the active turn; its transcript follows
//   onUndecided(info)  empty_transcript, error or close ended the candidate
export class TurnSocketPair {
  constructor(
    handlers,
    candidateHandlers,
    createClient = (wrapped) => new TurnSocketClient(wrapped)
  ) {
    this.handlers = handlers;
    this.candidateHandlers = candidateHandlers;
    this.active = this._client(createClient);
    this.candidate = this._client(createClient);
  }

  start(turn) {
    this.active.start(turn);
  }

  startCandidate(turn) {
    this.candidate.start(turn);
  }

  commit() {
    return this.active.commit();
  }

  commitCandidate() {
    return this.candidate.commit();
  }

  abort() {
    this.active.abort();
  }

  abortCandidate() {
    this.candidate.abort();
  }

  respondToVision(requestId, response) {
    this.active.respondToVision(requestId, response);
  }

  // The role is looked up for each event, because clients swap roles.
  _client(createClient) {
    const wrapped = {};
    const client = createClient(wrapped);
    for (const name of Object.keys(this.handlers)) {
      wrapped[name] = (...args) =>
        client === this.active ? this.handlers[name](...args) : undefined;
    }
    const undecided = (name, describe) => {
      wrapped[name] = (...args) => {
        if (client === this.active) return this.handlers[name]?.(...args);
        const info = describe(...args);
        client.abort();
        return this.candidateHandlers.onUndecided(info);
      };
    };
    undecided('onEmptyTranscript', ({ reason = null } = {}) => ({
      type: 'empty',
      reason
    }));
    undecided('onError', (_type, message) => ({ type: 'error', message }));
    undecided('onClose', () => ({ type: 'close' }));
    wrapped.shouldRetry = () =>
      client === this.active ? Boolean(this.handlers.shouldRetry?.()) : true;
    wrapped.onTranscript = (text) => {
      if (client !== this.active && !this._promote(client, text)) return;
      return this.handlers.onTranscript?.(text);
    };
    return client;
  }

  _promote(client, text) {
    if (this.candidateHandlers.onSpoke(text) === false) {
      client.abort();
      return false;
    }
    const previous = this.active;
    this.active = client;
    this.candidate = previous;
    previous.abort();
    this.candidateHandlers.onPromoted();
    return true;
  }
}
