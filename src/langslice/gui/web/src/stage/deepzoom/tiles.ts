// The picture's tiles: which to ask for, how to fetch them, and how to draw them. Each frame
// the level whose pixels are nearest the screen's is chosen; the coarsest level's one tile is
// asked for first, then the visible tiles two levels coarser, then the chosen level's, each
// nearest the view's centre first, a few at a time, and what the view has left is let go.
// Until a tile of the chosen level has arrived the coarser ones (or finer ones still held)
// stand in for it, and a tile arriving fades in. Tiles are drawn with WebGL2 (a mipmapped
// texture each, magnified pixel-sharp at the finest level) or, where WebGL2 is missing, with a
// 2D canvas. The held tiles are bounded by an estimate of their memory, least recently drawn
// let go first. A new key of the same image is laid over the old one, which goes once the
// new one's tiles at the chosen level cover the view.
import type { DeepZoomSource, TileRetry, View } from './types';

// The tiles asked for at once; the bound on the held tiles' memory, in bytes; how long a
// tile that failed waits before it is asked for again, and how long an old key's picture
// stays under a new one at most, in milliseconds; levels coarser than the chosen one asked
// for while it loads.
export const TILES = { inFlight: 4, memoryBytes: 256 * 1024 * 1024, failedWaitMs: 2500, overlayMaxMs: 6000, coarser: 2 } as const;

export type TileLoader = (url: string, signal: AbortSignal) => Promise<ImageBitmap>;

const sleep = (ms: number, signal: AbortSignal) => new Promise<void>((resolve, reject) => {
  const t = window.setTimeout(resolve, ms);
  signal.addEventListener('abort', () => { window.clearTimeout(t); reject(new DOMException('aborted', 'AbortError')); }, { once: true });
});

// Fetches a tile over HTTP, asking again on 503 (the server still drawing it).
export function httpTileLoader(retry: TileRetry): TileLoader {
  return async (url, signal) => {
    for (let attempt = 0; ; attempt += 1) {
      const r = await fetch(url, { signal });
      if (r.status === 503 && attempt < retry.tries) { await sleep(retry.ms, signal); continue; }
      if (!r.ok) throw new Error(`tile ${r.status}`);
      return createImageBitmap(await r.blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    }
  };
}

type Held = { tex: WebGLTexture | null; bmp: ImageBitmap | null; w: number; h: number; bytes: number; at: number; used: number };
type Failed = { failed: number };
type Layer = { source: DeepZoomSource; dims: [number, number][]; since: number };
type Want = { k: string; url: string; prio: number };

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

function dims(source: DeepZoomSource): [number, number][] {
  const out: [number, number][] = [];
  for (let L = 0; L < source.levels; L += 1) out.push([Math.ceil(source.width / 2 ** L), Math.ceil(source.height / 2 ** L)]);
  return out;
}

const VERTEX = `#version 300 es
in vec2 a;
uniform vec4 u_rect; uniform vec4 u_uv; uniform vec4 u_cam; uniform vec2 u_vp;
out vec2 v_uv;
void main() {
  vec2 w = mix(u_rect.xy, u_rect.zw, a);
  v_uv = mix(u_uv.xy, u_uv.zw, a);
  vec2 sp = (w - u_cam.xy) * u_cam.z + 0.5 * u_vp;
  gl_Position = vec4(sp.x / u_vp.x * 2.0 - 1.0, 1.0 - sp.y / u_vp.y * 2.0, 0.0, 1.0);
}`;
const FRAGMENT = `#version 300 es
precision highp float;
in vec2 v_uv; out vec4 o;
uniform sampler2D t0; uniform float u_alpha; uniform float u_sharp;
vec2 suv() {
  if (u_sharp <= 1.5) return v_uv;
  vec2 sz = vec2(textureSize(t0, 0));
  vec2 p = v_uv * sz;
  vec2 i = floor(p);
  vec2 d = clamp((p - i - 0.5) * u_sharp, -0.5, 0.5);
  return (i + 0.5 + d) / sz;
}
void main() {
  vec3 c = texture(t0, suv()).rgb;
  o = vec4(c * u_alpha, u_alpha);
}`;

class GlDraw {
  private prog: WebGLProgram;
  private uni: Record<string, WebGLUniformLocation | null> = {};
  constructor(public gl: WebGL2RenderingContext) {
    const shader = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? 'shader');
      return s;
    };
    const prog = gl.createProgram()!;
    gl.attachShader(prog, shader(gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FRAGMENT));
    gl.bindAttribLocation(prog, 0, 'a');
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? 'program');
    this.prog = prog;
    gl.useProgram(prog);
    for (const n of ['u_rect', 'u_uv', 'u_cam', 'u_vp', 'u_alpha', 'u_sharp', 't0']) this.uni[n] = gl.getUniformLocation(prog, n);
    gl.uniform1i(this.uni.t0, 0);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }
  texture(bmp: ImageBitmap): WebGLTexture {
    const gl = this.gl;
    const t = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }
  begin(view: View, vw: number, vh: number) {
    const gl = this.gl;
    gl.viewport(0, 0, gl.canvas.width, gl.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(this.prog);
    gl.uniform4f(this.uni.u_cam, view.x, view.y, view.s, 0);
    gl.uniform2f(this.uni.u_vp, vw, vh);
  }
  quad(tex: WebGLTexture, rect: number[], uv: number[], alpha: number, sharp: number) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform4f(this.uni.u_rect, rect[0], rect[1], rect[2], rect[3]);
    gl.uniform4f(this.uni.u_uv, uv[0], uv[1], uv[2], uv[3]);
    gl.uniform1f(this.uni.u_alpha, alpha);
    gl.uniform1f(this.uni.u_sharp, sharp);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
}

export class TileRenderer {
  private gl: GlDraw | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private tiles = new Map<string, Held | Failed>();
  private inflight = new Map<string, AbortController>();
  private memory = 0;
  private frame = 0;
  private layers: Layer[] = [];
  private wants: Want[] = [];
  private lost = false;

  constructor(private canvas: HTMLCanvasElement, private loader: TileLoader, private fadeMs: number,
    private changed: () => void, private reduced: () => boolean) {
    this.start();
    canvas.addEventListener('webglcontextlost', this.onLost);
    canvas.addEventListener('webglcontextrestored', this.onRestored);
  }

  private start() {
    const gl = this.canvas.getContext('webgl2', { alpha: true, antialias: false, premultipliedAlpha: true, preserveDrawingBuffer: false });
    if (gl) {
      try { this.gl = new GlDraw(gl); return; } catch { this.gl = null; }
    }
    this.ctx = this.canvas.getContext('2d');
  }
  private onLost = (e: Event) => { e.preventDefault(); this.lost = true; };
  private onRestored = () => {
    this.lost = false;
    this.dropAll();
    this.start();
    this.changed();
  };

  get source(): DeepZoomSource | null { return this.layers.at(-1)?.source ?? null; }

  // Shows source: over the shown picture when it is the same image under a new key, else in
  // its place.
  setSource(source: DeepZoomSource | null, now: number) {
    const top = this.source;
    if (top && source && top.image === source.image && top.key === source.key) return;
    const over = !!(top && source && top.image === source.image);
    if (!source) this.layers = [];
    else if (over) this.layers = [...this.layers.slice(-1), { source, dims: dims(source), since: now }];
    else this.layers = [{ source, dims: dims(source), since: now }];
    for (const [k, ac] of this.inflight) if (!this.layers.some(l => k.startsWith(this.prefix(l.source)))) { ac.abort(); this.inflight.delete(k); }
    this.changed();
  }

  private prefix(s: DeepZoomSource) { return `${s.image}\u0000${s.key}\u0000`; }
  private key(s: DeepZoomSource, L: number, c: number, r: number) { return `${this.prefix(s)}${L}/${c}_${r}`; }

  // The level whose pixels are nearest the screen's, finer when between two.
  level(layer: Layer, s: number, dpr: number) {
    const L = Math.floor(Math.log2(1 / (s * dpr)) + 1e-4);
    return clamp(L, 0, layer.dims.length - 1);
  }

  private range(layer: Layer, L: number, view: View, vw: number, vh: number): [number, number, number, number] | null {
    const { source } = layer;
    const [wL, hL] = layer.dims[L];
    const kx = wL / source.width, ky = hL / source.height, T = source.tileSize;
    const hw = vw / 2 / view.s, hh = vh / 2 / view.s;
    if (view.x + hw < 0 || view.x - hw > source.width || view.y + hh < 0 || view.y - hh > source.height) return null;
    const cols = Math.ceil(wL / T) - 1, rows = Math.ceil(hL / T) - 1;
    return [
      clamp(Math.floor(((view.x - hw) * kx) / T), 0, cols), clamp(Math.floor(((view.x + hw) * kx) / T), 0, cols),
      clamp(Math.floor(((view.y - hh) * ky) / T), 0, rows), clamp(Math.floor(((view.y + hh) * ky) / T), 0, rows),
    ];
  }

  private ready(k: string, now: number) {
    const t = this.tiles.get(k);
    return !!t && 'w' in t && (now - t.at >= this.fadeMs || this.reduced());
  }

  // Asks for the tiles the views need, the first view's first: the view now and where it is
  // going.
  schedule(views: View[], vw: number, vh: number, dpr: number, now: number) {
    const layer = this.layers.at(-1);
    if (!layer) return;
    const { source } = layer;
    const want = new Map<string, Want>();
    const add = (L: number, c: number, r: number, prio: number) => {
      const k = this.key(source, L, c, r);
      const t = this.tiles.get(k);
      if (t && 'w' in t) { t.used = this.frame; return; }
      if (t && 'failed' in t && now - t.failed < TILES.failedWaitMs) return;
      const old = want.get(k);
      if (!old || old.prio > prio) want.set(k, { k, url: source.tileUrl(L, c, r), prio });
    };
    const top = layer.dims.length - 1;
    views.forEach((view, n) => {
      const base = n * 10000;
      add(top, 0, 0, base);
      const L = this.level(layer, view.s, dpr);
      const levels = [[Math.min(top, L + TILES.coarser), 1], [L, 2]];
      for (const [lev, off] of levels) {
        const rg = this.range(layer, lev, view, vw, vh);
        if (!rg) continue;
        const [wL, hL] = layer.dims[lev];
        const cx = (view.x * wL) / source.width / source.tileSize, cy = (view.y * hL) / source.height / source.tileSize;
        for (let r = rg[2]; r <= rg[3]; r += 1) for (let c = rg[0]; c <= rg[1]; c += 1) {
          add(lev, c, r, base + off * 1000 + Math.hypot(c + 0.5 - cx, r + 0.5 - cy));
        }
      }
    });
    this.wants = [...want.values()].sort((a, b) => a.prio - b.prio);
    for (const [k, ac] of this.inflight) if (!want.has(k)) { ac.abort(); this.inflight.delete(k); }
    this.pump();
  }

  // Whether a tile that failed is waiting to be asked for again.
  get waiting() {
    for (const t of this.tiles.values()) if ('failed' in t) return true;
    return false;
  }

  private pump() {
    for (const w of this.wants) {
      if (this.inflight.size >= TILES.inFlight) break;
      if (this.inflight.has(w.k)) continue;
      const t = this.tiles.get(w.k);
      if (t && 'w' in t) continue;
      const ac = new AbortController();
      this.inflight.set(w.k, ac);
      this.loader(w.url, ac.signal).then(bmp => {
        if (this.inflight.get(w.k) !== ac) { bmp.close(); return; }
        this.hold(w.k, bmp);
      }).catch(() => {
        if (this.inflight.get(w.k) === ac && !ac.signal.aborted) this.tiles.set(w.k, { failed: performance.now() });
      }).finally(() => {
        if (this.inflight.get(w.k) === ac) this.inflight.delete(w.k);
        this.pump();
        this.changed();
      });
    }
  }

  private hold(k: string, bmp: ImageBitmap) {
    if (this.lost) { bmp.close(); return; }
    const bytes = bmp.width * bmp.height * 4 * (this.gl ? 1.34 : 1);
    const held: Held = { tex: null, bmp: null, w: bmp.width, h: bmp.height, bytes, at: performance.now(), used: this.frame };
    if (this.gl) { held.tex = this.gl.texture(bmp); bmp.close(); } else held.bmp = bmp;
    this.tiles.set(k, held);
    this.memory += bytes;
    if (this.memory > TILES.memoryBytes) this.evict();
  }

  private release(k: string) {
    const t = this.tiles.get(k);
    if (t && 'w' in t) {
      if (t.tex) this.gl?.gl.deleteTexture(t.tex);
      t.bmp?.close();
      this.memory -= t.bytes;
    }
    this.tiles.delete(k);
  }

  private evict() {
    const tops = new Set(this.layers.map(l => this.key(l.source, l.dims.length - 1, 0, 0)));
    const old = [...this.tiles.entries()]
      .filter(([k, t]) => 'w' in t && t.used < this.frame - 1 && !tops.has(k))
      .sort((a, b) => (a[1] as Held).used - (b[1] as Held).used);
    for (const [k] of old) {
      if (this.memory <= TILES.memoryBytes * 0.85) break;
      this.release(k);
    }
  }

  private dropAll() {
    for (const ac of this.inflight.values()) ac.abort();
    this.inflight.clear();
    for (const k of [...this.tiles.keys()]) this.release(k);
    this.tiles.clear();
    this.memory = 0;
  }

  // Draws the picture at view; whether a tile is still fading in.
  draw(view: View, vw: number, vh: number, dpr: number, now: number): boolean {
    this.frame += 1;
    if (this.lost) return false;
    if (this.gl) this.gl.begin(view, vw, vh);
    else if (this.ctx) {
      this.ctx.setTransform(1, 0, 0, 1, 0, 0);
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      const k = dpr * view.s;
      this.ctx.setTransform(k, 0, 0, k, dpr * (vw / 2 - view.x * view.s), dpr * (vh / 2 - view.y * view.s));
      this.ctx.imageSmoothingEnabled = view.s * dpr < 2;
    }
    const top = this.layers.at(-1);
    if (!top) return false;
    let fading = false;
    const under = this.layers.length > 1;
    if (under && this.covers(top, view, vw, vh, dpr, now)) this.layers = [top];
    else if (under && now - top.since > TILES.overlayMaxMs) this.layers = [top];
    this.layers.forEach((layer, i) => {
      const newest = i === this.layers.length - 1;
      fading = this.drawLayer(layer, top.source, view, vw, vh, dpr, now, newest && this.layers.length > 1) || fading;
    });
    return fading;
  }

  // Whether layer's tiles at the chosen level cover the view, all faded in.
  private covers(layer: Layer, view: View, vw: number, vh: number, dpr: number, now: number) {
    const L = this.level(layer, view.s, dpr);
    const rg = this.range(layer, L, view, vw, vh);
    if (!rg) return true;
    for (let r = rg[2]; r <= rg[3]; r += 1) for (let c = rg[0]; c <= rg[1]; c += 1) {
      if (!this.ready(this.key(layer.source, L, c, r), now)) return false;
    }
    return true;
  }

  private drawLayer(layer: Layer, shown: DeepZoomSource, view: View, vw: number, vh: number, dpr: number, now: number, over: boolean): boolean {
    const { source } = layer;
    const sx = shown.width / source.width, sy = shown.height / source.height;
    const lview = { x: view.x / sx, y: view.y / sy, s: view.s * sx };
    const L = this.level(layer, lview.s, dpr);
    const T = source.tileSize, OV = source.overlap;
    const rgL = this.range(layer, L, lview, vw, vh);
    const covered = (x0: number, y0: number, x1: number, y1: number) => {
      if (!rgL) return true;
      const [wL, hL] = layer.dims[L];
      const kx = wL / source.width / T, ky = hL / source.height / T;
      const c0 = Math.max(rgL[0], Math.floor(x0 * kx)), c1 = Math.min(rgL[1], Math.floor((x1 - 1e-6) * kx));
      const r0 = Math.max(rgL[2], Math.floor(y0 * ky)), r1 = Math.min(rgL[3], Math.floor((y1 - 1e-6) * ky));
      for (let r = r0; r <= r1; r += 1) for (let c = c0; c <= c1; c += 1) if (!this.ready(this.key(source, L, c, r), now)) return false;
      return true;
    };
    const order: number[] = [];
    if (!over) for (let l = layer.dims.length - 1; l > L; l -= 1) order.push(l);
    if (L > 0) order.push(L - 1);
    order.push(L);
    let fading = false;
    for (const lev of order) {
      const rg = this.range(layer, lev, lview, vw, vh);
      if (!rg) continue;
      const [wL, hL] = layer.dims[lev];
      const fx = source.width / wL, fy = source.height / hL;
      const texelsPerDevice = 1 / (lview.s * dpr * fx);
      const sharp = lev === 0 && texelsPerDevice < 0.5 ? 1 / texelsPerDevice : 0;
      for (let r = rg[2]; r <= rg[3]; r += 1) for (let c = rg[0]; c <= rg[1]; c += 1) {
        const x0 = c * T, x1 = Math.min((c + 1) * T, wL), y0 = r * T, y1 = Math.min((r + 1) * T, hL);
        if (lev !== L && covered(x0 * fx, y0 * fy, x1 * fx, y1 * fy)) continue;
        const t = this.tiles.get(this.key(source, lev, c, r));
        if (!t || !('w' in t)) continue;
        t.used = this.frame;
        let alpha = 1;
        if (lev === L || lev === L - 1 || over) {
          const age = now - t.at;
          if (age < this.fadeMs && !this.reduced()) { alpha = age / this.fadeMs; fading = true; }
        }
        const x0e = x0 > 0 ? x0 - OV : 0, y0e = y0 > 0 ? y0 - OV : 0;
        const rect = [x0 * fx * sx, y0 * fy * sy, x1 * fx * sx, y1 * fy * sy];
        if (this.gl && t.tex) {
          this.gl.quad(t.tex, rect, [(x0 - x0e) / t.w, (y0 - y0e) / t.h, (x1 - x0e) / t.w, (y1 - y0e) / t.h], alpha, sharp);
        } else if (this.ctx && t.bmp) {
          this.ctx.globalAlpha = alpha;
          this.ctx.drawImage(t.bmp, x0 - x0e, y0 - y0e, x1 - x0, y1 - y0, rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]);
          this.ctx.globalAlpha = 1;
        }
      }
    }
    return fading;
  }

  dispose() {
    this.dropAll();
    this.canvas.removeEventListener('webglcontextlost', this.onLost);
    this.canvas.removeEventListener('webglcontextrestored', this.onRestored);
  }
}
