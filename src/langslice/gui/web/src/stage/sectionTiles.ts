// A section's deep-zoom picture as the window's server gives it, for the deep-zoom stage:
// its tile pyramid (GET jobs/<n>/tiles/<section>, drawn by gui/pictures/tiles.py) and its atlas
// borders as vector rings in the pyramid's full-size pixels (GET .../outlines, traced by
// gui/pictures/outlines.py). Both are plain GETs beside the polled store, asked again when the
// section or its registration (its render key) changes. Another section's borders are
// dropped at once; the same section's old ones stay until the new registration's arrive.
import { useEffect, useMemo, useState } from 'react';
import type { DeepZoomSource, OutlinesReply } from './deepzoom/types';

export type Tiled = {
  section: string; key: string; width: number; height: number; tile: number; max_level: number;
  base: [number, number]; um_per_px: number; bright: boolean;
};
export type Outlined = OutlinesReply & { section: string; key: string };

// The outlines take a few seconds the first time (the atlas loading); while the server is
// tracing them it answers 503, and is asked again this often, this many times.
const OUTLINES_RETRY = { tries: 150, ms: 1000 };

const sectionUrl = (job: number, section: string) => `jobs/${job}/tiles/${encodeURIComponent(section)}`;
const wait = (ms: number) => new Promise(resolve => window.setTimeout(resolve, ms));

// The pyramid as the stage counts it: level 0 full size, down to the first level in one tile.
// The server numbers levels as OpenSeadragon does, max_level being full size.
export function tileSource(job: number, info: Tiled): DeepZoomSource {
  const fit = Math.max(0, Math.ceil(Math.log2(Math.max(info.width, info.height) / info.tile)));
  const levels = Math.min(info.max_level, fit) + 1;
  const base = sectionUrl(job, info.section);
  return {
    image: `${job}/${info.section}`, key: info.key, width: info.width, height: info.height,
    tileSize: info.tile, overlap: 0, levels,
    tileUrl: (level, col, row) => `${base}/${info.max_level - level}/${col}_${row}.jpg?key=${info.key}`,
    umPerPx: info.um_per_px || null, bright: info.bright,
  };
}

// The stage's source and outlines for section id of job, and why it cannot be drawn when it
// cannot.
export function useSectionTiles(job: number | null, id: string | null, renderKey: string | null | undefined) {
  const [info, setInfo] = useState<{ job: number; tiled: Tiled } | null>(null);
  const [outlines, setOutlines] = useState<Outlined | null>(null);
  const [problem, setProblem] = useState('');

  useEffect(() => {
    if (job === null || !id) return;
    let alive = true;
    setProblem('');
    fetch(sectionUrl(job, id), { cache: 'no-store' })
      .then(async r => {
        const answer = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(answer.error || 'This section cannot be drawn yet.');
        return answer as Tiled;
      })
      .then(next => {
        if (!alive) return;
        setInfo(old => (old && old.job === job && old.tiled.section === next.section && old.tiled.key === next.key ? old : { job, tiled: next }));
      })
      .catch(error => { if (alive) setProblem((error as Error).message); });
    return () => { alive = false; };
  }, [job, id, renderKey]);

  const source = useMemo(() => (info ? tileSource(info.job, info.tiled) : null), [info]);

  const shownJob = info?.job, section = info?.tiled.section, key = info?.tiled.key;
  useEffect(() => {
    if (shownJob === undefined || section === undefined) return;
    let alive = true;
    setOutlines(old => (old && old.section === section ? old : null));
    (async () => {
      for (let attempt = 0; alive && attempt <= OUTLINES_RETRY.tries; attempt += 1) {
        const r = await fetch(`${sectionUrl(shownJob, section)}/outlines`, { cache: 'no-store' }).catch(() => null);
        if (r?.ok) {
          const reply = (await r.json()) as Outlined;
          if (alive) setOutlines(reply);
          return;
        }
        if (r && r.status !== 503) return;
        await wait(OUTLINES_RETRY.ms);
      }
    })();
    return () => { alive = false; };
  }, [shownJob, section, key]);

  return { source, outlines: outlines && outlines.section === section ? outlines : null, problem };
}
