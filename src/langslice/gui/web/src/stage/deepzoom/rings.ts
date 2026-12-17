// The border rings decoded and packed for drawing, as the run viewer does it: each ring's
// integer steps summed and scaled by the reply's unit into full-size pixels, rounded by two
// passes of Chaikin's corner cutting (each corner cut at a quarter of its two edges), and
// every detail level's regions laid into flat typed arrays with their boxes, which move to
// the page without a copy. Pure functions: the worker runs them, and the page when it cannot
// start one.
import type { OutlinesReply, PackedLevel, PackedOutlines } from './types';

export const SMOOTHING_PASSES = 2;

function points(steps: number[], unit: number): Float64Array {
  const out = new Float64Array(steps.length);
  let x = 0, y = 0;
  for (let k = 0; k + 1 < steps.length; k += 2) {
    x += steps[k];
    y += steps[k + 1];
    out[k] = x * unit;
    out[k + 1] = y * unit;
  }
  return out;
}

function smooth(ring: Float64Array, passes: number): Float64Array {
  let g = ring;
  for (let t = 0; t < passes; t += 1) {
    const n = g.length >> 1;
    if (n < 3) return g;
    const o = new Float64Array(n * 4);
    for (let i = 0; i < n; i += 1) {
      const j = (i + 1) % n;
      const ax = g[i * 2], ay = g[i * 2 + 1], bx = g[j * 2], by = g[j * 2 + 1];
      o[i * 4] = 0.75 * ax + 0.25 * bx;
      o[i * 4 + 1] = 0.75 * ay + 0.25 * by;
      o[i * 4 + 2] = 0.25 * ax + 0.75 * bx;
      o[i * 4 + 3] = 0.25 * ay + 0.75 * by;
    }
    g = o;
  }
  return g;
}

function pack(regions: [number, number[][]][], unit: number): PackedLevel {
  const rings = regions.map(([id, list]) => [id, list.map(r => smooth(points(r, unit), SMOOTHING_PASSES))] as const);
  const n = rings.length;
  let nRings = 0, nPts = 0;
  for (const [, list] of rings) { nRings += list.length; for (const g of list) nPts += g.length >> 1; }
  const ids = new Int32Array(n), regRing = new Uint32Array(n + 1), ringPt = new Uint32Array(nRings + 1);
  const xy = new Float32Array(nPts * 2), bb = new Float32Array(n * 4), rbb = new Float32Array(nRings * 4);
  let ri = 0, pi = 0;
  for (let i = 0; i < n; i += 1) {
    const [id, list] = rings[i];
    ids[i] = id;
    regRing[i] = ri;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const g of list) {
      ringPt[ri] = pi;
      let a0 = Infinity, b0 = Infinity, a1 = -Infinity, b1 = -Infinity;
      for (let k = 0; k < g.length; k += 2) {
        const x = g[k], y = g[k + 1];
        xy[pi * 2] = x;
        xy[pi * 2 + 1] = y;
        pi += 1;
        a0 = Math.min(a0, x); a1 = Math.max(a1, x); b0 = Math.min(b0, y); b1 = Math.max(b1, y);
      }
      rbb.set([a0, b0, a1, b1], ri * 4);
      x0 = Math.min(x0, a0); y0 = Math.min(y0, b0); x1 = Math.max(x1, a1); y1 = Math.max(y1, b1);
      ri += 1;
    }
    bb.set([x0, y0, x1, y1], i * 4);
  }
  ringPt[ri] = pi;
  regRing[n] = ri;
  return { ids, regRing, ringPt, xy, bb, rbb, n };
}

export function packBorders(borders: OutlinesReply['borders'], unit: number): PackedOutlines {
  const out: PackedOutlines = { layers: {}, left: {} };
  for (const [key, levels] of Object.entries(borders.layers ?? {})) out.layers[key] = levels.map(level => pack(level, unit));
  for (const [key, rings] of Object.entries(borders.left ?? {})) out.left[key] = pack([[0, rings]], unit);
  return out;
}

// The buffers of packed outlines, to hand to postMessage as transferables.
export function buffers(packed: PackedOutlines): ArrayBuffer[] {
  const all: ArrayBuffer[] = [];
  const add = (p: PackedLevel) => { for (const a of [p.ids, p.regRing, p.ringPt, p.xy, p.bb, p.rbb]) all.push(a.buffer as ArrayBuffer); };
  for (const levels of Object.values(packed.layers)) levels.forEach(add);
  for (const p of Object.values(packed.left)) add(p);
  return all;
}
