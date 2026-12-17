// The deep-zoom stage's shapes, shared by its engine modules and whoever feeds them. Every
// place on a picture is in its full-size pixels: x right and y down from the top left, pixel
// i covering [i, i + 1), which is how the tiles, the border rings and the view all count.

// One picture as a tile pyramid. Level 0 is full size (width x height); level L is level 0
// halved L times, ceil(width / 2^L) by ceil(height / 2^L), cut into tileSize squares from the
// top left, each extended by overlap pixels on every side that is not the level's edge.
// image names the picture: a source of another image replaces the shown one, a source of the
// same image with another key (the same section registered again) is laid over it until its
// tiles have drawn.
export type DeepZoomSource = {
  image: string;
  key: string;
  width: number;
  height: number;
  tileSize: number;
  overlap: number;
  levels: number;
  tileUrl: (level: number, col: number, row: number) => string;
  umPerPx: number | null;
  bright: boolean;
};

// The view: the full-size pixel at the stage's centre and how many screen pixels one
// full-size pixel spans.
export type View = { x: number; y: number; s: number };
export type Point = { x: number; y: number };

// The camera's motion, in seconds: a flight to a view (fit, double-click) on the window's
// ease-in-out curve, the lag of a smoothed wheel zoom, the time constant of a fling's glide
// and a tile's fade as it arrives.
export type CameraMotion = {
  fly: number;
  zoomLag: number;
  glide: number;
  tileFade: number;
  ease: readonly [number, number, number, number];
};

// A tile the server is still drawing answers 503: asked again this often, this many times.
export type TileRetry = { tries: number; ms: number };

// The outlines as the server sends them, the run viewer zip's borders.json and run.json in
// one reply: per layer, per detail level (coarse to fine), [region id, rings]; a ring is a
// flat list of integers, its first point and then each point's step from the one before, in
// units of `unit` full-size pixels. regions: id -> [acronym, name, rgb, parent id, depth].
export type OutlinesReply = {
  unit: number;
  levels: { key: string; label: string; depth: number | null }[];
  layers: { key: string; label: string }[];
  borders: { layers: Record<string, [number, number[][]][][]>; left: Record<string, number[][]> };
  regions: Record<string, [string, string, [number, number, number], number, number]>;
};

// One detail level's rings, packed flat: region i has rings regRing[i] to regRing[i + 1],
// ring r has points ringPt[r] to ringPt[r + 1] in xy, smoothed and in full-size pixels; bb is
// each region's box and rbb each ring's, as x0, y0, x1, y1.
export type PackedLevel = {
  ids: Int32Array;
  regRing: Uint32Array;
  ringPt: Uint32Array;
  xy: Float32Array;
  bb: Float32Array;
  rbb: Float32Array;
  n: number;
};
export type PackedOutlines = { layers: Record<string, PackedLevel[]>; left: Record<string, PackedLevel> };

export type Region = {
  id: number;
  acronym: string;
  name: string;
  rgb: [number, number, number];
  css: string;
  parent: number;
  depth: number;
};

export type Outlines = {
  levels: OutlinesReply['levels'];
  layers: OutlinesReply['layers'];
  regions: Map<number, Region>;
  packed: PackedOutlines;
};

// The region under a place: the finest region there, the region the shown detail level draws
// there (the same or an ancestor), the finest one's ancestors from the top down (the brain's
// broad divisions left out) and, when the outlines say which side is left, the side.
export type RegionHit = {
  region: Region;
  shown: Region | null;
  ancestry: Region[];
  side: 'Left' | 'Right' | '';
};

// How the borders are drawn: shown or not, their opacity, the layers shown (each in its own
// colour when more than one is), the detail level (an index into the outlines' levels, coarse
// to fine), the regions filled in their atlas colours, the line width in screen pixels, the
// region under the pointer looked up (and outlined), and the colour of a single layer's lines.
export type BorderStyle = {
  borders: boolean;
  opacity: number;
  layers: string[] | null;
  detail: number | null;
  fill: boolean;
  width: number;
  hover: boolean;
  color: string;
};
