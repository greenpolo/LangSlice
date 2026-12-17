// The deep-zoom stage without a framework: give it an element and it fills it with the
// picture's canvas, the borders' fill, lines and hovered-region canvases, then pans and zooms
// on the element's own gestures. Feed it a tile source and the outlines reply; it draws a
// frame only when something moved or arrived, and says when the view changed and which region
// the pointer is over. Every place it takes or gives is in the picture's full-size pixels,
// except toImage's client coordinates and toScreen's element coordinates.
import { BORDER_LOOK, BorderPainter, type Frame } from './borders';
import { Camera } from './camera';
import { attachGestures } from './gestures';
import { readOutlines, regionAt } from './outlines';
import { httpTileLoader, TileRenderer, type TileLoader } from './tiles';
import type { BorderStyle, CameraMotion, DeepZoomSource, OutlinesReply, Outlines, Point, RegionHit, TileRetry, View } from './types';

export type EngineEvents = {
  view?: (view: View) => void;
  region?: (hit: RegionHit | null) => void;
  pointer?: (at: Point | null) => void;
};

export type EngineOptions = { motion: CameraMotion; retry: TileRetry; loader?: TileLoader; events?: EngineEvents };

// The borders' look unless told otherwise: their colour on a dark slide and on a bright one
// (the window's border inks), their width in screen pixels and opacity.
export const BORDER_DEFAULTS = { dark: 'rgb(232,234,250)', bright: 'rgb(44,52,120)', width: 1.25, opacity: 0.85 } as const;

const MAX_DPR = 3;

export class DeepZoomEngine {
  readonly camera: Camera;
  private tiles: TileRenderer;
  private painter = new BorderPainter();
  private canvases: { picture: HTMLCanvasElement; fill: HTMLCanvasElement; lines: HTMLCanvasElement; hover: HTMLCanvasElement };
  private ctx: { fill: CanvasRenderingContext2D; lines: CanvasRenderingContext2D; hover: CanvasRenderingContext2D };
  private detach: () => void;
  private resizeObserver: ResizeObserver;
  private reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  private dpr = 1;
  private queued = 0;
  private lastT = performance.now();
  private lastView = '';
  private bordersDirty = true;
  private hoverDirty = true;
  private sized = false;
  private placed = false;
  private pointerAt: Point | null = null;
  private hit: RegionHit | null = null;
  private outlinesAsked = 0;
  private retryTimer = 0;
  events: EngineEvents;
  style: BorderStyle = {
    borders: true, opacity: BORDER_DEFAULTS.opacity, layers: null, detail: null, fill: false,
    width: BORDER_DEFAULTS.width, hover: true, color: BORDER_DEFAULTS.dark,
  };
  private colorSet = false;
  keepView = true;

  constructor(private host: HTMLElement, options: EngineOptions) {
    this.events = options.events ?? {};
    const reduced = () => this.reduceMotion.matches;
    this.camera = new Camera(options.motion, reduced);
    const make = (name: string) => {
      const c = document.createElement('canvas');
      c.className = `dz-canvas dz-${name}`;
      host.appendChild(c);
      return c;
    };
    this.canvases = { picture: make('picture'), fill: make('fill'), lines: make('lines'), hover: make('hover') };
    this.ctx = {
      fill: this.canvases.fill.getContext('2d')!,
      lines: this.canvases.lines.getContext('2d')!,
      hover: this.canvases.hover.getContext('2d')!,
    };
    this.tiles = new TileRenderer(this.canvases.picture, options.loader ?? httpTileLoader(options.retry),
      options.motion.tileFade * 1000, () => this.request(), reduced);
    this.detach = attachGestures(host, this.camera, {
      frame: () => this.request(),
      pointer: (at, mouse) => { this.pointerAt = mouse ? at : null; this.hover(); },
      dragging: on => { if (on) this.setHit(null); },
    });
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    this.resize();
    this.applyOpacity();
  }

  get source() { return this.tiles.source; }
  get outlines(): Outlines | null { return this.painter.current; }

  setSource(source: DeepZoomSource | null) {
    const was = this.tiles.source;
    if (was && source && was.image === source.image && was.key === source.key) return;
    const now = performance.now();
    if (source && was && this.placed) {
      const view = this.camera.target();
      const zoomed = this.camera.zoomedIn();
      this.camera.setPicture(source.width, source.height);
      if (was.image === source.image) {
        const k = source.width / was.width;
        this.camera.set({ x: view.x * k, y: (view.y * source.height) / was.height, s: view.s / k }, now, false);
      } else if (this.keepView && zoomed) {
        const k = was.umPerPx && source.umPerPx ? source.umPerPx / was.umPerPx : was.width / source.width;
        this.camera.set({ x: (view.x / was.width) * source.width, y: (view.y / was.height) * source.height, s: view.s * k }, now, false);
      } else this.camera.set(this.camera.fitView(), now, false);
    } else if (source) {
      this.camera.setPicture(source.width, source.height);
      this.placed = this.sized;
      if (this.sized) this.camera.set(this.camera.fitView(), now, false);
    } else this.placed = false;
    if (source && !this.colorSet) this.style = { ...this.style, color: source.bright ? BORDER_DEFAULTS.bright : BORDER_DEFAULTS.dark };
    this.tiles.setSource(source, now);
    this.lastView = '';
    this.setHit(null);
    this.bordersDirty = true;
    this.request();
  }

  // Reads and shows outlines (null clears them); a reply superseded before it is read is
  // dropped.
  setOutlines(reply: OutlinesReply | null) {
    const ticket = ++this.outlinesAsked;
    if (!reply) { this.showOutlines(null); return; }
    void readOutlines(reply).then(o => { if (ticket === this.outlinesAsked) this.showOutlines(o); });
  }

  private showOutlines(o: Outlines | null) {
    this.painter.setOutlines(o);
    this.bordersDirty = true;
    this.hoverDirty = true;
    this.hover();
    this.request();
  }

  setStyle(style: Partial<BorderStyle>) {
    if (style.color !== undefined) this.colorSet = true;
    const next = { ...this.style, ...style };
    if (style.color === undefined && !this.colorSet && this.source) next.color = this.source.bright ? BORDER_DEFAULTS.bright : BORDER_DEFAULTS.dark;
    const was = this.style;
    this.style = next;
    if (was.opacity !== next.opacity || was.borders !== next.borders) this.applyOpacity();
    if (was.borders !== next.borders || was.fill !== next.fill || was.width !== next.width || was.detail !== next.detail
      || was.color !== next.color || String(was.layers) !== String(next.layers)) {
      this.bordersDirty = true;
      this.hoverDirty = true;
    }
    if (was.hover !== next.hover || was.borders !== next.borders || was.detail !== next.detail) this.hover();
    this.request();
  }

  private applyOpacity() {
    this.canvases.lines.style.opacity = String(this.style.opacity);
    this.canvases.hover.style.opacity = String(this.style.opacity);
    this.canvases.fill.style.opacity = String(BORDER_LOOK.fillOpacity);
  }

  fit(animate = true) {
    if (!this.source) return;
    this.camera.set(this.camera.fitView(), performance.now(), animate);
    this.request();
  }
  view(): View | null { return this.source ? { ...this.camera.target() } : null; }
  setView(view: View, animate = false) {
    if (!this.source) return;
    this.camera.set(view, performance.now(), animate);
    this.placed = true;
    this.request();
  }
  zoomBy(factor: number) {
    this.camera.zoomAt(factor, this.camera.vw / 2, this.camera.vh / 2, true);
    this.request();
  }
  toScreen(x: number, y: number): Point { return this.camera.toScreen(x, y); }
  toImage(clientX: number, clientY: number): Point {
    const r = this.host.getBoundingClientRect();
    return this.camera.toImage(clientX - r.left, clientY - r.top);
  }

  private resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    for (const c of Object.values(this.canvases)) {
      c.width = Math.round(w * this.dpr);
      c.height = Math.round(h * this.dpr);
    }
    const fitted = this.placed && !this.camera.zoomedIn();
    this.camera.setViewport(w, h);
    this.sized = true;
    if (this.source && (!this.placed || fitted)) { this.camera.set(this.camera.fitView(), performance.now(), false); this.placed = true; }
    this.bordersDirty = true;
    this.hoverDirty = true;
    this.lastView = '';
    this.request();
  }

  request() {
    if (this.queued) return;
    this.queued = requestAnimationFrame(t => this.frame(t));
  }

  private frameInfo(): Frame {
    return { view: this.camera.view, vw: this.camera.vw, vh: this.camera.vh, dpr: this.dpr, width: this.camera.width, height: this.camera.height };
  }

  private frame(t: number) {
    this.queued = 0;
    const dt = Math.min(64, t - this.lastT);
    this.lastT = t;
    const now = performance.now();
    const moving = this.camera.step(dt, now);
    const v = this.camera.view;
    const key = `${v.x},${v.y},${v.s},${this.camera.vw},${this.camera.vh}`;
    const viewChanged = key !== this.lastView;
    this.lastView = key;
    const fading = this.tiles.draw(v, this.camera.vw, this.camera.vh, this.dpr, now);
    if (viewChanged || this.bordersDirty) {
      this.painter.draw(this.ctx.lines, this.ctx.fill, this.frameInfo(), this.style, !!this.source?.bright);
      this.bordersDirty = false;
      this.hoverDirty = true;
    }
    if (this.hoverDirty) {
      this.painter.highlight(this.ctx.hover, this.frameInfo(), this.style, this.style.hover ? this.hit?.shown?.id ?? null : null);
      this.hoverDirty = false;
    }
    if (viewChanged) {
      const target = this.camera.target();
      this.tiles.schedule(target === v ? [v] : [target, v], this.camera.vw, this.camera.vh, this.dpr, now);
      if (this.source) this.events.view?.({ ...v });
      if (!moving) this.hover();
      else if (this.hit) this.setHit(null);
    }
    if (moving || fading) this.request();
    else if (this.tiles.waiting && !this.retryTimer) {
      this.retryTimer = window.setTimeout(() => { this.retryTimer = 0; this.lastView = ''; this.request(); }, 1000);
    }
  }

  // The region under the resting mouse, looked up again when it moved, the view settled or
  // the outlines or the style changed.
  private hover() {
    const at = this.pointerAt;
    this.events.pointer?.(at);
    const o = this.painter.current;
    if (!at || !o || !this.style.hover || !this.style.borders || this.camera.dragging) { this.setHit(null); return; }
    const p = this.camera.toImage(at.x, at.y);
    const layer = this.painter.shownLayers(this.style)[0];
    this.setHit(layer ? regionAt(o, layer, this.painter.detail(this.style), p.x, p.y) : null);
  }

  private setHit(hit: RegionHit | null) {
    const was = this.hit;
    if (was?.region.id === hit?.region.id && was?.shown?.id === hit?.shown?.id && was?.side === hit?.side) { this.hit = hit; return; }
    this.hit = hit;
    this.hoverDirty = true;
    this.events.region?.(hit);
    this.request();
  }

  dispose() {
    cancelAnimationFrame(this.queued);
    window.clearTimeout(this.retryTimer);
    this.detach();
    this.resizeObserver.disconnect();
    this.tiles.dispose();
    for (const c of Object.values(this.canvases)) c.remove();
  }
}
