// The deep-zoom stage's camera: where the view is, how it moves and how screen and picture
// pixels map. A drag pans it and a fling glides on; a wheel notch or a key eases the zoom
// toward its target about the pointer; a flight (fit, double-click) eases from one view to
// another along the window's ease-in-out curve, the zoom moving on a log scale so the picture
// seems to travel at one speed. The camera knows nothing of tiles or the DOM: the engine
// steps it once a frame.
import type { CameraMotion, Point, View } from './types';

// The zoom's range around the fit: out to this fraction of it, in to whichever is closer of
// this many screen pixels per full-size pixel or this multiple of the fit. The view's centre
// stays on the picture. A fit leaves this margin around the picture, in screen pixels.
export const ZOOM = { outOfFit: 0.5, maxScreenPerPx: 8, minInOfFit: 2, fitMarginPx: 12 } as const;

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

// A cubic Bezier timing curve from (0, 0) to (1, 1) through the control points (x1, y1) and
// (x2, y2), as CSS evaluates one: x is time, solved for the curve parameter by bisection.
export function bezier([x1, y1, x2, y2]: readonly [number, number, number, number]) {
  const at = (a: number, b: number, t: number) => 3 * a * t * (1 - t) ** 2 + 3 * b * t * t * (1 - t) + t ** 3;
  return (x: number) => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let lo = 0, hi = 1, t = x;
    for (let i = 0; i < 24; i += 1) {
      t = (lo + hi) / 2;
      if (at(x1, x2, t) < x) lo = t; else hi = t;
    }
    return at(y1, y2, t);
  };
}

type Flight = { from: View; to: View; t0: number; ms: number };

export class Camera {
  view: View = { x: 0, y: 0, s: 1 };
  vw = 1;
  vh = 1;
  width = 1;
  height = 1;
  dragging = false;
  private zoomTarget: number | null = null;
  private anchor: Point = { x: 0, y: 0 };
  private velocity: Point = { x: 0, y: 0 };
  private flight: Flight | null = null;
  private ease: (x: number) => number;

  constructor(private motion: CameraMotion, private reduced: () => boolean) {
    this.ease = bezier(motion.ease);
  }

  setPicture(width: number, height: number) { this.width = width; this.height = height; }
  setViewport(vw: number, vh: number) { this.vw = Math.max(1, vw); this.vh = Math.max(1, vh); }

  toImage(sx: number, sy: number): Point {
    return { x: this.view.x + (sx - this.vw / 2) / this.view.s, y: this.view.y + (sy - this.vh / 2) / this.view.s };
  }
  toScreen(x: number, y: number): Point {
    return { x: (x - this.view.x) * this.view.s + this.vw / 2, y: (y - this.view.y) * this.view.s + this.vh / 2 };
  }

  fitScale() {
    const m = ZOOM.fitMarginPx;
    return Math.max(1e-6, Math.min((this.vw - 2 * m) / this.width, (this.vh - 2 * m) / this.height));
  }
  fitView(): View { return { x: this.width / 2, y: this.height / 2, s: this.fitScale() }; }
  limits(): [number, number] {
    const fit = this.fitScale();
    return [fit * ZOOM.outOfFit, Math.max(fit * ZOOM.minInOfFit, ZOOM.maxScreenPerPx)];
  }
  // Whether the view is closer than the fit, so a new picture keeps it.
  zoomedIn() { return this.view.s > this.fitScale() * 1.05; }

  // Where the view is going: a flight's or an eased zoom's end, else where it is.
  target(): View {
    if (this.flight) return this.flight.to;
    if (this.zoomTarget != null) {
      const s = Math.exp(this.zoomTarget);
      const at = this.toImage(this.anchor.x, this.anchor.y);
      return { x: at.x - (this.anchor.x - this.vw / 2) / s, y: at.y - (this.anchor.y - this.vh / 2) / s, s };
    }
    return this.view;
  }

  stop() {
    if (this.zoomTarget != null) { this.view = this.target(); this.zoomTarget = null; }
    this.flight = null;
    this.velocity = { x: 0, y: 0 };
  }

  set(view: View, now: number, animate: boolean) {
    this.zoomTarget = null;
    this.velocity = { x: 0, y: 0 };
    const [lo, hi] = this.limits();
    const to = { ...view, s: clamp(view.s, lo, hi) };
    if (!animate || this.reduced()) { this.view = to; this.flight = null; this.keepOn(); }
    else this.flight = { from: { ...this.view }, to, t0: now, ms: this.motion.fly * 1000 };
  }

  panBy(dx: number, dy: number) {
    this.view = { ...this.view, x: this.view.x - dx / this.view.s, y: this.view.y - dy / this.view.s };
    this.keepOn();
  }

  // A fling's speed, in screen pixels per millisecond.
  fling(vx: number, vy: number) { if (!this.reduced()) this.velocity = { x: vx, y: vy }; }

  zoomAt(factor: number, sx: number, sy: number, smooth: boolean) {
    this.flight = null;
    const [lo, hi] = this.limits();
    const base = this.zoomTarget ?? Math.log(this.view.s);
    const z = clamp(base + Math.log(factor), Math.log(lo), Math.log(hi));
    if (!smooth || this.reduced()) {
      if (this.zoomTarget != null) this.view = this.target();
      this.zoomTarget = null;
      this.scaleAbout(Math.exp(z), sx, sy);
    } else {
      this.zoomTarget = z;
      this.anchor = { x: sx, y: sy };
    }
  }

  // Scales the view to s about the screen point (sx, sy), which stays over the same pixel.
  scaleAbout(s: number, sx: number, sy: number) {
    const at = this.toImage(sx, sy);
    const [lo, hi] = this.limits();
    const k = clamp(s, lo, hi);
    this.view = { x: at.x - (sx - this.vw / 2) / k, y: at.y - (sy - this.vh / 2) / k, s: k };
    this.keepOn();
  }

  // One frame of motion, dt milliseconds after the last; whether the view is still moving.
  step(dt: number, now: number): boolean {
    let moving = false;
    const f = this.flight;
    if (f) {
      const p = clamp((now - f.t0) / f.ms, 0, 1);
      const e = this.ease(p);
      const s = Math.exp(Math.log(f.from.s) + (Math.log(f.to.s) - Math.log(f.from.s)) * e);
      const k = f.from.s === f.to.s ? e : (1 / f.from.s - 1 / s) / (1 / f.from.s - 1 / f.to.s);
      this.view = { x: f.from.x + (f.to.x - f.from.x) * k, y: f.from.y + (f.to.y - f.from.y) * k, s };
      if (p >= 1) this.flight = null; else moving = true;
    }
    if (this.zoomTarget != null) {
      const z = Math.log(this.view.s);
      const k = 1 - Math.exp(-dt / (this.motion.zoomLag * 1000));
      let next = z + (this.zoomTarget - z) * k;
      if (Math.abs(this.zoomTarget - next) < 0.002) { next = this.zoomTarget; this.zoomTarget = null; } else moving = true;
      const at = this.toImage(this.anchor.x, this.anchor.y);
      const s = Math.exp(next);
      this.view = { x: at.x - (this.anchor.x - this.vw / 2) / s, y: at.y - (this.anchor.y - this.vh / 2) / s, s };
    }
    const v = this.velocity;
    if (!this.dragging && (Math.abs(v.x) > 0.01 || Math.abs(v.y) > 0.01)) {
      this.view = { ...this.view, x: this.view.x - (v.x * dt) / this.view.s, y: this.view.y - (v.y * dt) / this.view.s };
      const d = Math.exp(-dt / (this.motion.glide * 1000));
      this.velocity = { x: v.x * d, y: v.y * d };
      moving = true;
    } else if (!this.dragging) this.velocity = { x: 0, y: 0 };
    this.keepOn();
    return moving;
  }

  private keepOn() {
    this.view = { ...this.view, x: clamp(this.view.x, 0, this.width), y: clamp(this.view.y, 0, this.height) };
  }
}
