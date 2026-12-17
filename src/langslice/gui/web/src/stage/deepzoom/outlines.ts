// A picture's atlas outlines made ready to draw and to ask: the rings packed in a worker (on
// the page's thread when no worker can start), the region table read, and the region under a
// place found by the even-odd rule over the packed rings, each region's and ring's box tested
// first.
import { packBorders } from './rings';
import type { Outlines, OutlinesReply, PackedLevel, PackedOutlines, Region, RegionHit } from './types';

type Waiting = { resolve: (p: PackedOutlines) => void; reject: (e: Error) => void };

let worker: Worker | null = null;
let workerFailed = false;
let asked = 0;
const waiting = new Map<number, Waiting>();

function startWorker(): Worker | null {
  if (worker || workerFailed) return worker;
  try {
    worker = new Worker(new URL('./outlines.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (event: MessageEvent<{ id: number; packed?: PackedOutlines; error?: string }>) => {
      const w = waiting.get(event.data.id);
      waiting.delete(event.data.id);
      if (!w) return;
      if (event.data.packed) w.resolve(event.data.packed); else w.reject(new Error(event.data.error ?? 'The outlines could not be read.'));
    };
    worker.onerror = () => {
      workerFailed = true;
      worker?.terminate();
      worker = null;
      for (const w of waiting.values()) w.reject(new Error('worker'));
      waiting.clear();
    };
  } catch {
    workerFailed = true;
    worker = null;
  }
  return worker;
}

function packed(reply: OutlinesReply): Promise<PackedOutlines> {
  const w = startWorker();
  if (!w) return Promise.resolve(packBorders(reply.borders, reply.unit));
  const id = ++asked;
  return new Promise<PackedOutlines>((resolve, reject) => {
    waiting.set(id, { resolve, reject });
    w.postMessage({ id, borders: reply.borders, unit: reply.unit });
  }).catch(() => packBorders(reply.borders, reply.unit));
}

export function regionTable(reply: OutlinesReply): Map<number, Region> {
  const regions = new Map<number, Region>();
  for (const [key, [acronym, name, rgb, parent, depth]] of Object.entries(reply.regions ?? {})) {
    const id = Number(key);
    regions.set(id, { id, acronym, name, rgb, css: `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`, parent: Number(parent) || 0, depth });
  }
  return regions;
}

export async function readOutlines(reply: OutlinesReply): Promise<Outlines> {
  return { levels: reply.levels, layers: reply.layers, regions: regionTable(reply), packed: await packed(reply) };
}

// The index of the region of level whose rings hold (x, y), or -1.
export function regionIndexAt(level: PackedLevel | undefined, x: number, y: number): number {
  if (!level) return -1;
  const { bb, rbb, regRing, ringPt, xy } = level;
  for (let i = 0; i < level.n; i += 1) {
    if (x < bb[i * 4] || x > bb[i * 4 + 2] || y < bb[i * 4 + 1] || y > bb[i * 4 + 3]) continue;
    let inside = false;
    for (let r = regRing[i]; r < regRing[i + 1]; r += 1) {
      if (x < rbb[r * 4] || x > rbb[r * 4 + 2] || y < rbb[r * 4 + 1] || y > rbb[r * 4 + 3]) continue;
      const a = ringPt[r], z = ringPt[r + 1];
      let j = z - 1;
      for (let k = a; k < z; k += 1) {
        const xi = xy[k * 2], yi = xy[k * 2 + 1], xj = xy[j * 2], yj = xy[j * 2 + 1];
        if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
        j = k;
      }
    }
    if (inside) return i;
  }
  return -1;
}

// The region's ancestors from the top down, below the atlas's root and its broad divisions.
export function ancestry(regions: Map<number, Region>, id: number): Region[] {
  const out: Region[] = [];
  const first = regions.get(id);
  let r = first ? regions.get(first.parent) : undefined;
  while (r && r.parent) { out.unshift(r); r = regions.get(r.parent); }
  return out.filter(a => a.depth >= 2);
}

// The region of layer under (x, y): the finest level's, and the detail level's.
export function regionAt(outlines: Outlines, layer: string, detail: number, x: number, y: number): RegionHit | null {
  const levels = outlines.packed.layers[layer];
  if (!levels?.length) return null;
  const finest = levels[levels.length - 1];
  const i = regionIndexAt(finest, x, y);
  if (i < 0) return null;
  const region = outlines.regions.get(finest.ids[i]);
  if (!region) return null;
  const at = levels[Math.min(levels.length - 1, Math.max(0, detail))];
  const j = at === finest ? i : regionIndexAt(at, x, y);
  const shown = j >= 0 ? outlines.regions.get(at.ids[j]) ?? null : null;
  const left = outlines.packed.left[layer];
  const side = left ? (regionIndexAt(left, x, y) >= 0 ? 'Left' : 'Right') : '';
  return { region, shown, ancestry: ancestry(outlines.regions, region.id), side };
}
