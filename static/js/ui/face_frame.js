// The page around the face: canvas size, animation loop, signs, subtitle,
// connection checks and the full-screen presentation.
import { DoraFace } from './dora_face.js';
import { FaceDirector } from './face_director.js';
import { onCornerHold } from './hold.js';

const LIBRARY_URL = '/static/data/expressions.json';
const LIBRARY_RETRY_MS = 3000;
// A failed turn or the browser's own "offline" event is noticed at once; this
// slow check only catches a server that went away while nobody was talking.
const CONNECTED_CHECK_MS = 20000;
const DISCONNECTED_CHECK_MS = 3000;
const CHECK_TIMEOUT_MS = 4000;

export function createFace({ playback, camera, gate = null }) {
  const stage = document.querySelector('#faceStage');
  const canvas = document.querySelector('#faceCanvas');
  const subtitle = document.querySelector('#faceSubtitle');
  const signs = {
    camera: document.querySelector('#faceSignCamera'),
    offline: document.querySelector('#faceSignOffline'),
    hardToHear: document.querySelector('#faceSignNoise')
  };
  const connection = new ConnectionCheck((down) => director.setServerDown(down));
  const presentation = new Presentation(stage, document.querySelector('#presentBtn'), gate);
  const director = new FaceDirector({
    playback,
    cameraIsLive: () =>
      Boolean(camera.stream?.getVideoTracks().some((track) => track.readyState === 'live')),
    checkConnection: () => connection.check(),
    onState: (state, label) => {
      stage.dataset.state = state;
      canvas.setAttribute('aria-label', label);
    },
    onSigns: ({ camera: capturing, offline, hardToHear }) => {
      signs.camera.hidden = !capturing;
      signs.offline.hidden = !offline;
      signs.hardToHear.hidden = !hardToHear;
      signs.hardToHear.dataset.level = hardToHear;
    }
  });
  const loop = new FrameLoop(() => {
    director.tick();
    director.face?.frame();
    const line = presentation.hint() || director.subtitle();
    if (subtitle.textContent !== line) subtitle.textContent = line;
  });

  const resize = () => {
    const { width, height } = canvas.getBoundingClientRect();
    director.face?.resize(width, height, window.devicePixelRatio);
    const size = parseFloat(getComputedStyle(subtitle).fontSize) || 16;
    director.subtitleMax = Math.max(16, Math.floor(subtitle.clientWidth / (size * 0.56)));
    loop.now();
  };
  new ResizeObserver(resize).observe(stage);

  const network = () => {
    director.setNetworkDown(navigator.onLine === false);
    if (navigator.onLine !== false) connection.check();
  };
  window.addEventListener('offline', network);
  window.addEventListener('online', network);
  director.setNetworkDown(navigator.onLine === false);

  loadLibrary().then((library) => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    const face = new DoraFace(canvas, library, { reducedMotion: reduced.matches });
    reduced.addEventListener('change', () => {
      face.reducedMotion = reduced.matches;
    });
    director.attach(face);
    resize();
  });
  return director;
}

async function loadLibrary() {
  for (;;) {
    try {
      const response = await fetch(LIBRARY_URL);
      if (response.ok) return await response.json();
    } catch {
      // Offline: the sign says so, and the face appears once it is back.
    }
    await new Promise((resolve) => setTimeout(resolve, LIBRARY_RETRY_MS));
  }
}

/** requestAnimationFrame only while the page can be seen. */
class FrameLoop {
  constructor(draw) {
    this.draw = draw;
    this.request = 0;
    document.addEventListener('visibilitychange', () => this._follow());
    this._follow();
  }

  /** Resizing clears a canvas; repaint before the browser shows it empty. */
  now() {
    if (!document.hidden) this.draw();
  }

  _follow() {
    cancelAnimationFrame(this.request);
    if (document.hidden) return;
    const next = () => {
      this.request = requestAnimationFrame(next);
      this.draw();
    };
    this.request = requestAnimationFrame(next);
  }
}

class ConnectionCheck {
  constructor(onDown) {
    this.onDown = onDown;
    this.timer = null;
    this.running = false;
    this.down = false;
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) this.check();
    });
    this._schedule();
  }

  async check() {
    if (this.running) return;
    this.running = true;
    clearTimeout(this.timer);
    this.down = !(await serverAnswers());
    this.running = false;
    this.onDown(this.down);
    this._schedule();
  }

  _schedule() {
    clearTimeout(this.timer);
    this.timer = setTimeout(
      () => (document.hidden ? this._schedule() : this.check()),
      this.down ? DISCONNECTED_CHECK_MS : CONNECTED_CHECK_MS
    );
  }
}

// A small static file, not /api/health: that one asks the language model's
// provider on every call. Any answer but a gateway error means "reachable".
async function serverAnswers() {
  const abort = new AbortController();
  const timeout = setTimeout(() => abort.abort(), CHECK_TIMEOUT_MS);
  try {
    const response = await fetch(LIBRARY_URL, {
      method: 'HEAD',
      cache: 'no-store',
      signal: abort.signal
    });
    return response.status < 500;
  } catch {
    return false;
  } finally {
    clearTimeout(timeout);
  }
}

/** Only the stage fills the screen: the face, one line of words, the signs. */
class Presentation {
  constructor(stage, button, gate) {
    this.gate = gate;
    this.stage = stage;
    this.button = button;
    this.filling = false;
    this.hintUntil = 0;
    button.addEventListener('click', () => this.enter());
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && this.filling && !this._kept()) this.leave();
    });
    // The way for grown-ups while only the face is shown.
    onCornerHold(stage, async () => {
      if (!this._shown() || !(await this.gate?.open())) return;
      if (document.fullscreenElement) await document.exitFullscreen().catch(() => {});
      this.leave();
    });
    // Without real full screen (iPhone) there is no Esc and no system gesture.
    stage.addEventListener('click', () => {
      if (!this.filling) return;
      if (this._kept()) this._hint();
      else this.leave();
    });
  }

  _shown() {
    return this.filling || document.fullscreenElement === this.stage;
  }

  // With a PIN set, a tap does not bring a child to the buttons. Real full screen
  // always has the browser's own way out.
  _kept() {
    return Boolean(this.gate?.pinSet);
  }

  _hint() {
    this.hintUntil = performance.now() + 2500;
  }

  async enter() {
    const request = this.stage.requestFullscreen || this.stage.webkitRequestFullscreen;
    try {
      if (!request) throw new Error('No full screen here.');
      await request.call(this.stage);
    } catch {
      this._fill(true);
    }
  }

  leave() {
    this._fill(false);
    this.button.focus();
  }

  hint() {
    if (performance.now() >= this.hintUntil) return '';
    return this._kept()
      ? 'Người lớn giữ góc trên bên trái 5 giây để thoát'
      : 'Chạm vào màn hình để thoát';
  }

  _fill(on) {
    this.filling = on;
    this.hintUntil = on ? performance.now() + 2500 : 0;
    this.stage.classList.toggle('filling', on);
    document.documentElement.classList.toggle('presenting', on);
  }
}
