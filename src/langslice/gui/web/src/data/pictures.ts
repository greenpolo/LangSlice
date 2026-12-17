// The sections' pictures the server draws. A job draws one picture at a time and the
// browser keeps six connections to the server, so at most three load at once (the polls
// keep theirs), the lowest rank first. A loaded picture is decoded before it is handed
// out and kept (the newest `KEPT`), so a picture fetched ahead of its focus is shown the
// moment its focus is: the pictures are drawn on canvases from these images, never asked
// for again.

const MAX = 3;
const KEPT = 240;
const TRIES = 12;
const AGAIN_MS = 700;

type Waiting = { url: string; rank: number; tries: number; done: ((img: HTMLImageElement | null) => void)[] };

const ready = new Map<string, HTMLImageElement>();
// Each section's newest picture at any size, by job and section (brains often share file
// names): shown at once while the exact one comes.
const newest = new Map<string, HTMLImageElement>();
// The sizes pictures are drawn at, so a section shown a little smaller keeps its picture.
const EDGES = [256, 512, 768, 1024, 1280];

// The edge to draw a picture shown *width* CSS pixels wide.
export function snapEdge(width: number): number {
  const need = width * Math.min(2, window.devicePixelRatio || 1);
  return EDGES.find(e => e >= need * 0.9) ?? EDGES[EDGES.length - 1];
}

// A section's newest picture, whatever its size or registration; null before any.
export function newestOf(job: number, id: string): HTMLImageElement | null {
  return newest.get(`${job}/${id}`) ?? null;
}

// The width over the height of these sections' pictures (their median), once every one of
// them has been drawn, else *fallback*: a sagittal brain's sections are wider than a coronal
// one's, and a brain's pictures differ in shape (the olfactory bulb is tall), so the tiles
// change shape once, when all are in, not with each picture that arrives.
export function aspectOf(job: number, ids: string[], fallback: number): number {
  const pictures = ids.map(id => newest.get(`${job}/${id}`));
  if (!pictures.length || pictures.some(img => !img?.naturalHeight)) return fallback;
  const shapes = pictures.map(img => img!.naturalWidth / img!.naturalHeight).sort((a, b) => a - b);
  return Math.min(2.4, Math.max(0.6, shapes[Math.floor(shapes.length / 2)]));
}
const flying = new Map<string, Waiting>();
let queue: Waiting[] = [];
let running = 0;

export function cached(url: string): HTMLImageElement | null {
  const img = ready.get(url);
  if (img) { ready.delete(url); ready.set(url, img); }
  return img ?? null;
}

// The picture at *url*, decoded; null when it cannot be drawn (the server's refusal).
export function picture(url: string, rank = 1): Promise<HTMLImageElement | null> {
  const img = cached(url);
  if (img) return Promise.resolve(img);
  return new Promise(resolve => {
    const known = flying.get(url);
    if (known) { known.rank = Math.min(known.rank, rank); known.done.push(resolve); return; }
    const item: Waiting = { url, rank, tries: 0, done: [resolve] };
    flying.set(url, item);
    queue.push(item);
    pump();
  });
}

function pump() {
  while (running < MAX && queue.length) {
    queue.sort((a, b) => a.rank - b.rank);
    const item = queue.shift()!;
    running += 1;
    fetchOne(item).finally(() => { running -= 1; pump(); });
  }
}

async function fetchOne(item: Waiting) {
  const img = new Image();
  img.decoding = 'async';
  const ok = await new Promise<boolean>(resolve => {
    img.onload = () => resolve(true);
    img.onerror = () => resolve(false);
    img.src = item.url;
  });
  if (ok) {
    await img.decode().catch(() => {});
    ready.set(item.url, img);
    while (ready.size > KEPT) ready.delete(ready.keys().next().value!);
    const id = sectionOf(item.url);
    if (id) newest.set(id, img);
    finish(item, img);
    return;
  }
  // Still being drawn (503) or drawn meanwhile: ask again after a pause; a refusal ends it.
  let status = 0;
  try { status = (await fetch(item.url, { cache: 'no-store' })).status; } catch { status = 0; }
  item.tries += 1;
  if ((status === 503 || status === 200) && item.tries < TRIES) {
    setTimeout(() => { queue.push(item); pump(); }, status === 200 ? 0 : AGAIN_MS);
    return;
  }
  finish(item, null);
}

function finish(item: Waiting, img: HTMLImageElement | null) {
  flying.delete(item.url);
  for (const done of item.done) done(img);
}

// The job and section a whole overlay or its tissue is of; null for a thumbnail or another part,
// which never stands in for a section's picture.
function sectionOf(url: string): string | null {
  const m = url.match(/jobs\/(\d+)\/render\/overlay\/([^?]+)/);
  if (!m || /[?&]part=(borders|marks|regions)/.test(url)) return null;
  return `${m[1]}/${decodeURIComponent(m[2])}`;
}

// The address of a section's picture under its current registration.
export function overlayUrl(job: number, id: string, edge: number, key: string | null | undefined) {
  return `jobs/${job}/render/overlay/${encodeURIComponent(id)}?edge=${edge}&key=${encodeURIComponent(String(key ?? ''))}`;
}

// A section's overlay as the three parts the stage lays over one another (gui/
// pictures/parts.py): the tissue, the atlas borders and what the job marked on it, so the
// stage can move one without the others. `image` draws the tissue from a made image.
export type Part = 'tissue' | 'borders' | 'marks';
export type PartUrls = Record<Part, string>;
export function partUrls(job: number, id: string, edge: number, key: string | null | undefined, image = ''): PartUrls {
  const base = overlayUrl(job, id, edge, key);
  const made = image ? `&image=${encodeURIComponent(image)}` : '';
  return { tissue: `${base}&part=tissue${made}`, borders: `${base}&part=borders${made}`, marks: `${base}&part=marks${made}` };
}

// The outlines of the atlas regions the agent's words name, over a section's picture (the
// same grid as its parts).
export function regionUrl(job: number, id: string, edge: number, key: string | null | undefined, regions: string[]): string {
  return `${overlayUrl(job, id, edge, key)}&part=regions&regions=${encodeURIComponent(regions.join(','))}`;
}
