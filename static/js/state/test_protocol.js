// Messages between the conversation page and the test page of one profile.
// BroadcastChannel stays inside this browser; nothing here reaches the server.

export const PROTOCOL_VERSION = 1;
export const PING_EVERY_MS = 2000;
// Without a word from the other window for this long, it counts as closed.
export const SILENT_AFTER_MS = 5000;

const VOICES = ['high', 'low'];
export const SOUND_IDS = Object.freeze(['dog', 'cat', 'bird', 'tv', 'fan']);

const isObject = (value) =>
  value !== null && typeof value === 'object' && !Array.isArray(value);
const isBoolean = (value) => typeof value === 'boolean';
const optional = (check) => (value) => value === undefined || check(value);
const between = (low, high) => (value) =>
  typeof value === 'number' && value >= low && value <= high;
const step = (value) => [1, 2, 3].includes(value);

const always = () => true;

// What the test page may ask of the conversation page.
export const TO_CHAT = Object.freeze({
  ping: always,
  'sim.voice': ({ value }) => value === 'off' || VOICES.includes(value),
  // on: false stops one sound; the others go on.
  'sim.sound': ({ id, level, loop, on }) =>
    SOUND_IDS.includes(id) &&
    optional(step)(level) &&
    optional(isBoolean)(loop) &&
    optional(isBoolean)(on),
  'sim.stop': always,
  'sim.record': ({ on }) => isBoolean(on),
  'sim.interject': ({ voice }) => VOICES.includes(voice),
  'face.preview': ({ id, intensity }) =>
    typeof id === 'string' && optional(step)(intensity),
  'turn.options': (options) =>
    optional((value) => ['owner', 'everyone'].includes(value))(options.respond_to) &&
    optional(isBoolean)(options.barge_in) &&
    optional(between(600, 2000))(options.silence_ms) &&
    optional(between(1, 10))(options.sensitivity) &&
    optional(isBoolean)(options.remember_simulated)
});

// What the conversation page reports.
export const TO_ADMIN = Object.freeze({
  hello: ({ visible, session }) => isBoolean(visible) && isBoolean(session),
  turn: ({ info, client }) =>
    isObject(info) && typeof info.turn_id === 'string' && isObject(client),
  'sim.state': ({ voice }) => voice === 'off' || VOICES.includes(voice)
});

export function channelName(profile) {
  return `dora-test:${profile}`;
}

/** The message if this side may act on it, otherwise null. */
export function readMessage(data, accepted) {
  if (!isObject(data) || data.v !== PROTOCOL_VERSION) return null;
  if (typeof data.type !== 'string' || !Object.hasOwn(accepted, data.type)) return null;
  return accepted[data.type](data) ? data : null;
}

export function message(type, fields = {}) {
  return { ...fields, v: PROTOCOL_VERSION, type };
}
