// The parametric face: draws one frame from a handful of numbers. Knows nothing
// about turns, audio or the page; the director decides what to show and when.

export const PARAM_RANGES = Object.freeze({
  eyeL: [0, 1.5],
  eyeR: [0, 1.5],
  eyeSmile: [0, 1],
  pupil: [0.5, 1.5],
  browL: [-1, 1],
  browR: [-1, 1],
  // Negative raises the inner ends (care), positive lowers them (focus).
  browTilt: [-1, 1],
  gazeX: [-1, 1],
  // Negative looks up.
  gazeY: [-1, 1],
  // DORA is never sad: the mouth may flatten but not turn down.
  mouthCurve: [-0.15, 1],
  mouthOpen: [0, 1],
  mouthWidth: [0.4, 1.3],
  mouthSkew: [-1, 1],
  tilt: [-15, 15],
  lean: [-1, 1],
  blush: [0, 1]
});
const PARAMS = Object.keys(PARAM_RANGES);

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const lerp = (from, to, amount) => from + (to - from) * amount;

// Layer 1: the interaction phase. Only what differs from the defaults.
export const BASE_STATES = Object.freeze({
  idle: {},
  listening: { eyeL: 1.15, eyeR: 1.15, browL: 0.3, browR: 0.3, lean: 0.25, mouthWidth: 0.85 },
  thinking: { gazeX: 0.45, gazeY: -0.5, mouthCurve: 0.05, mouthWidth: 0.65, browR: 0.35 },
  speaking: { mouthCurve: 0.35 },
  unsure: { eyeL: 0.8, eyeR: 1.1, browL: -0.3, browR: 0.5, tilt: 8, mouthCurve: 0 },
  sleeping: { eyeL: 0, eyeR: 0, mouthCurve: 0.2, mouthWidth: 0.7, tilt: 4 }
});

// Short motions: offsets added to the pose, t in seconds since it started.
export const MOTIONS = Object.freeze({
  none: () => ({}),
  slow: (t) => ({ dy: Math.sin(t * 1.6) * 3 }),
  bounce: (t) => ({ dy: -Math.abs(Math.sin(t * 6)) * 10 * Math.exp(-t * 0.8) }),
  pop: (t) => ({ scale: 0.08 * Math.exp(-t * 6) }),
  nod: (t) => ({ dy: Math.max(0, Math.sin(t * 5)) * 9 * Math.exp(-t * 0.6) }),
  bow: (t) => ({ dy: 16 * Math.sin(Math.min(t / 0.8, 1) * Math.PI) }),
  sway: (t) => ({ rot: Math.sin(t * 4.2) * 5 * Math.exp(-t * 0.5) }),
  // 16 rad/s is 2.5 beats per second, under the limit of three.
  shake_soft: (t) => ({ dy: Math.sin(t * 16) * 2.5 * Math.exp(-t * 1.2) })
});

const INTENSITY = { 1: 0.55, 2: 0.8, 3: 1 };
// Time constants in seconds; a change covers 95% of its way in three of them.
const EASE_S = 0.06;
const MOUTH_EASE_S = 0.03;
const MOTION_EASE_S = 0.03;
const BLINK_MS = 160;
const BLINKS_PER_MINUTE = { listening: 26, default: 17 };
const MAX_DPR = 2;
const DRAWING_SIZE = 370;
const BAR_TONES = ['--blue', '--amber', '--red'];

export class DoraFace {
  /** library is expressions.json; now is the clock in milliseconds. */
  constructor(
    canvas,
    library,
    { now = () => performance.now(), random = Math.random, reducedMotion = false } = {}
  ) {
    Object.assign(this, { canvas, library, now, random, reducedMotion });
    this.ctx = canvas.getContext('2d');
    this.current = { ...library.defaults };
    this.offset = { dy: 0, rot: 0, scale: 0 };
    this.base = 'idle';
    this.expr = null;
    this.gaze = null;
    this.mouthLevel = 0;
    this.bars = [];
    this.barTone = 0;
    this.last = now();
    this.nextBlink = this.last + 2500;
    this.blinkStart = -1;
    this.refreshColors();
  }

  setBase(name) {
    if (Object.hasOwn(BASE_STATES, name)) this.base = name;
  }

  has(id) {
    return Object.hasOwn(this.library.expressions, id);
  }

  holdMs(id) {
    return this.has(id) ? this.library.expressions[id].hold_ms : 0;
  }

  /** intensity 1..3. An unknown id is neutral: back to the phase alone. */
  express(id, intensity = 2) {
    if (id === 'neutral' || !this.has(id)) {
      this.expr = null;
      return;
    }
    const step = clamp(Math.round(Number(intensity)) || 2, 1, 3);
    this.expr = {
      id,
      def: this.library.expressions[id],
      k: INTENSITY[step],
      start: this.now()
    };
  }

  clearExpression() {
    this.expr = null;
  }

  /** A glance of the phase itself; expressions that aim the eyes win. */
  setGaze(gaze) {
    this.gaze = gaze;
  }

  setMouthLevel(level) {
    this.mouthLevel = clamp(Number(level) || 0, 0, 1);
  }

  /** Microphone levels 0..1, one per bar; tone 0 normal, 1 noisy, 2 too noisy. */
  setBars(levels, tone = 0) {
    this.bars = levels;
    this.barTone = clamp(tone, 0, 2);
  }

  /** Match the backing store to the CSS size. */
  resize(width, height, devicePixelRatio = 1) {
    const ratio = clamp(devicePixelRatio || 1, 1, MAX_DPR);
    const w = Math.max(1, Math.round(width * ratio));
    const h = Math.max(1, Math.round(height * ratio));
    if (this.canvas.width !== w) this.canvas.width = w;
    if (this.canvas.height !== h) this.canvas.height = h;
    this.refreshColors();
  }

  /** Reading computed styles every frame would force a style pass. */
  refreshColors() {
    const css = getComputedStyle(this.canvas);
    const color = (name, fallback) => css.getPropertyValue(name).trim() || fallback;
    this.colors = {
      ink: color('--navy', '#071632'),
      paper: color('--paper', '#ffffff'),
      blush: color('--magenta', '#ae0092'),
      bars: BAR_TONES.map((name) => color(name, '#1767c5'))
    };
  }

  target() {
    const pose = { ...this.library.defaults, ...BASE_STATES[this.base] };
    if (this.gaze) {
      pose.gazeX = this.gaze.x;
      pose.gazeY = this.gaze.y;
    }
    if (this.expr && this.now() - this.expr.start > this.expr.def.hold_ms) {
      this.expr = null;
    }
    if (this.expr) {
      const { def, k } = this.expr;
      for (const [name, value] of Object.entries(def.params)) {
        // A half-strength wink is not a wink: closed eyes always close.
        const closes = (name === 'eyeL' || name === 'eyeR') && value <= 0.1;
        pose[name] = closes ? value : lerp(pose[name], value, k);
      }
    }
    return pose;
  }

  update() {
    const t = this.now();
    const dt = clamp((t - this.last) / 1000, 0, 0.1);
    this.last = t;
    const goal = this.target();
    const ease = 1 - Math.exp(-dt / EASE_S);
    const mouthEase = 1 - Math.exp(-dt / MOUTH_EASE_S);
    for (const name of PARAMS) {
      this.current[name] = lerp(
        this.current[name],
        goal[name],
        name === 'mouthOpen' ? mouthEase : ease
      );
    }

    // Eased, so a motion cut short by the next expression does not jump.
    const motion =
      this.expr && !this.reducedMotion
        ? MOTIONS[this.expr.def.motion]((t - this.expr.start) / 1000)
        : {};
    const motionEase = 1 - Math.exp(-dt / MOTION_EASE_S);
    for (const name of Object.keys(this.offset)) {
      this.offset[name] = lerp(this.offset[name], motion[name] ?? 0, motionEase);
    }
    this._updateBlink(t);
  }

  _updateBlink(t) {
    if (this.blinkStart < 0 && t >= this.nextBlink) this.blinkStart = t;
    if (this.blinkStart >= 0 && t - this.blinkStart > BLINK_MS) {
      const perMinute = BLINKS_PER_MINUTE[this.base] ?? BLINKS_PER_MINUTE.default;
      this.blinkStart = -1;
      this.nextBlink = t + (60000 / perMinute) * (0.5 + this.random());
    }
  }

  draw() {
    const { ctx, canvas, colors, offset } = this;
    const pose = this.current;
    const t = this.now();
    const unit = Math.min(canvas.width, canvas.height) / DRAWING_SIZE;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = colors.paper;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    this._drawBars(unit);

    const breathe = this.reducedMotion
      ? 0
      : Math.sin((t / 4000) * 2 * Math.PI) * 0.012;
    const zoom = unit * (1 + breathe + pose.lean * 0.06 + offset.scale);
    ctx.translate(canvas.width / 2, canvas.height / 2 + (offset.dy + 4) * unit);
    ctx.rotate(((pose.tilt + offset.rot) * Math.PI) / 180);
    ctx.scale(zoom, zoom);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const blink =
      this.blinkStart < 0
        ? 1
        : clamp(Math.abs((t - this.blinkStart) / (BLINK_MS / 2) - 1), 0, 1);
    this._drawEye(-1, clamp(pose.eyeL * blink, 0, 1.5), pose.browL);
    this._drawEye(1, clamp(pose.eyeR * blink, 0, 1.5), pose.browR);
    this._drawMouth();
  }

  frame() {
    this.update();
    this.draw();
  }

  _drawEye(side, open, brow) {
    const { ctx, colors } = this;
    const pose = this.current;
    const height = 46 * open;
    const x = pose.gazeX * 16;
    const y = pose.gazeY * 12;
    ctx.save();
    ctx.translate(side * 82, -30);
    ctx.fillStyle = colors.ink;
    ctx.strokeStyle = colors.ink;
    if (height < 7) {
      // Closed: one stroke, arched upwards when the eyes smile.
      ctx.lineWidth = 9;
      ctx.beginPath();
      ctx.moveTo(-34, 0);
      ctx.quadraticCurveTo(0, pose.eyeSmile > 0.2 ? -26 : 14, 34, 0);
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.ellipse(x, y, 33 * Math.sqrt(pose.pupil), height, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = colors.paper;
      ctx.beginPath();
      ctx.arc(
        pose.gazeX * 24 + 11,
        pose.gazeY * 18 - height * 0.38,
        8 * pose.pupil * Math.min(1, open),
        0,
        Math.PI * 2
      );
      ctx.fill();
      if (pose.eyeSmile > 0.03) {
        // The lower lid rises with a smile.
        ctx.beginPath();
        ctx.ellipse(
          x,
          y + height * (1.75 - pose.eyeSmile * 0.95),
          56,
          height * 0.95,
          0,
          0,
          Math.PI * 2
        );
        ctx.fill();
      }
    }

    const browY = -66 - brow * 20 - Math.max(0, open - 1) * 22;
    const inner = pose.browTilt * 15;
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(-side * 27, browY + inner);
    ctx.quadraticCurveTo(0, browY - 8, side * 27, browY - inner * 0.6);
    ctx.stroke();
    ctx.restore();

    if (pose.blush > 0.03) {
      ctx.globalAlpha = pose.blush * 0.28;
      ctx.fillStyle = colors.blush;
      ctx.beginPath();
      ctx.ellipse(side * 122, 40, 27, 15, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
    }
  }

  // One outline for every mouth, from a line to a grin to a round "oh", so
  // that no expression makes it switch shape between two frames.
  _drawMouth() {
    const { ctx, colors } = this;
    const pose = this.current;
    const open = Math.max(pose.mouthOpen, this.mouthLevel * 0.9);
    const curve = pose.mouthCurve * 34;
    const skew = pose.mouthSkew * 13;
    const middle = 78;
    const corner = middle - curve * 0.4;
    const round = clamp((0.3 - pose.mouthCurve) / 0.3, 0, 1);
    const width = 52 * pose.mouthWidth * (1 - 0.38 * round * Math.min(1, open / 0.3));
    const handleX = width * lerp(1 / 3, 1, round);
    const smileY = lerp(corner, middle + curve, 2 / 3);
    const grin = (open * 92 * 2) / 3;
    const oval = (open * 46 * 4) / 3;
    const upperY = lerp(smileY, smileY - oval, round);
    // A wide-open grin has a full lower lip, not a point.
    const lowerX = width * lerp(1 / 3 + 0.4 * Math.min(1, open / 0.4), 1, round);
    const lowerY = lerp(smileY + grin, smileY + oval, round);

    ctx.fillStyle = colors.ink;
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = 9;
    ctx.beginPath();
    ctx.moveTo(-width, corner + skew);
    ctx.bezierCurveTo(-handleX, upperY, handleX, upperY, width, corner - skew);
    if (open > 0.02) {
      ctx.bezierCurveTo(lowerX, lowerY, -lowerX, lowerY, -width, corner + skew);
      ctx.closePath();
      ctx.fill();
    }
    ctx.stroke();
  }

  _drawBars(unit) {
    const { ctx, canvas, bars } = this;
    if (!bars.length) return;
    const span = Math.min(canvas.width * 0.72, 420 * unit);
    const step = span / bars.length;
    const width = Math.max(1, step * 0.5);
    const bottom = canvas.height - 5 * unit;
    ctx.fillStyle = this.colors.bars[this.barTone];
    for (let index = 0; index < bars.length; index++) {
      const height = (2 + clamp(bars[index], 0, 1) * 26) * unit;
      ctx.fillRect(
        (canvas.width - span) / 2 + index * step + (step - width) / 2,
        bottom - height,
        width,
        height
      );
    }
  }
}
