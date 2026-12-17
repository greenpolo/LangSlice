// The slides' own ground (the strip's `ground`: the glass of the job's middle section, as
// pictures/parts.py reads it). The window takes it for its own ground, as ABBA's
// brightfield and darkfield modes do, so the pictures are shown as their files hold them,
// never cut out of a ground of ours: bright glass makes the light look, dark glass the dark.
export type Ground = { key: string; rgb: [number, number, number]; bright: boolean };

const BRIGHT = 0.55;
// The most colour the window takes from the glass (its channels' spread, of 255): a slide's
// slight tint is kept, but a stretched fluorescence channel's noise never turns the whole
// window cyan or magenta; a stronger tint is drawn towards the grey of its brightness.
const TINT = 28;

export function groundOf(glass: [number, number, number] | null): Ground | null {
  if (!glass) return null;
  const [r, g, b] = glass;
  const lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
  const spread = Math.max(r, g, b) - Math.min(r, g, b);
  const keep = spread > TINT ? TINT / spread : 1;
  const grey = lum * 255;
  const rgb = glass.map(c => Math.round(grey + (c - grey) * keep)) as [number, number, number];
  return { key: rgb.join(','), rgb, bright: lum > BRIGHT };
}
