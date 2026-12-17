// The atlas borders drawn as vectors at the screen's own resolution, every frame the view
// changes, so they stay sharp and smooth however far in the view goes. Each detail level of
// each layer becomes Path2D objects once, in full-size pixels (one per region and one of them
// all); a frame sets the canvas transform to the view and strokes them with a line width
// divided by the zoom. Zoomed in, only the regions whose boxes meet the view are drawn. One
// layer is drawn in the border colour; several each in their own. The regions can be filled
// in their atlas colours, and the region under the pointer is outlined over the rest.
import type { BorderStyle, Outlines, PackedLevel, View } from './types';

// The layers' colours when more than one is shown, on a dark slide and on a bright one. The
// fill's opacity, the hovered region's (its fill and its line) and how much wider its line
// is, in screen pixels. Zoomed in to under cullBelow of the picture's area, regions are culled
// by their boxes.
export const BORDER_LOOK = {
  layersDark: ['#ffffff', '#ff45f0', '#35d7ff', '#ffd60a', '#5cff7a', '#ff8c42'],
  layersBright: ['#0a5cff', '#ff7a00', '#00a36c', '#d0109b', '#6b3cff', '#8a6d00'],
  fillOpacity: 0.32,
  hoverFill: 0.16,
  hoverLine: 0.95,
  hoverWiden: 0.9,
  cullBelow: 0.35,
} as const;

type Paths = { all: Path2D; regs: Path2D[]; level: PackedLevel };

export type Frame = { view: View; vw: number; vh: number; dpr: number; width: number; height: number };

export class BorderPainter {
  private paths = new Map<string, Paths>();
  private outlines: Outlines | null = null;

  setOutlines(outlines: Outlines | null) {
    if (outlines === this.outlines) return;
    this.outlines = outlines;
    this.paths.clear();
  }
  get current() { return this.outlines; }

  // The layers drawn, in the outlines' order: those asked for that the outlines hold, else
  // the first one that is not the linear fit, else the first.
  shownLayers(style: BorderStyle): string[] {
    const o = this.outlines;
    if (!o) return [];
    const have = o.layers.map(l => l.key).filter(k => o.packed.layers[k]);
    const asked = style.layers?.filter(k => have.includes(k)) ?? [];
    if (asked.length) return asked;
    const first = have.find(k => k !== 'linear') ?? have[0];
    return first ? [first] : [];
  }

  detail(style: BorderStyle): number {
    const n = this.outlines?.levels.length ?? 0;
    if (!n) return 0;
    return Math.min(n - 1, Math.max(0, style.detail ?? n - 1));
  }

  private pathsFor(layer: string, detail: number): Paths | null {
    const key = `${layer}/${detail}`;
    const held = this.paths.get(key);
    if (held) return held;
    const level = this.outlines?.packed.layers[layer]?.[detail];
    if (!level) return null;
    const all = new Path2D();
    const regs: Path2D[] = [];
    for (let i = 0; i < level.n; i += 1) {
      const p = new Path2D();
      for (let r = level.regRing[i]; r < level.regRing[i + 1]; r += 1) {
        const a = level.ringPt[r], z = level.ringPt[r + 1];
        if (z <= a) continue;
        p.moveTo(level.xy[a * 2], level.xy[a * 2 + 1]);
        for (let k = a + 1; k < z; k += 1) p.lineTo(level.xy[k * 2], level.xy[k * 2 + 1]);
        p.closePath();
      }
      regs.push(p);
      all.addPath(p);
    }
    const made = { all, regs, level };
    this.paths.set(key, made);
    return made;
  }

  private static place(ctx: CanvasRenderingContext2D, f: Frame) {
    const k = f.dpr * f.view.s;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    ctx.setTransform(k, 0, 0, k, f.dpr * (f.vw / 2 - f.view.x * f.view.s), f.dpr * (f.vh / 2 - f.view.y * f.view.s));
  }

  private static box(f: Frame): [number, number, number, number] {
    const hw = f.vw / 2 / f.view.s, hh = f.vh / 2 / f.view.s;
    return [f.view.x - hw, f.view.y - hh, f.view.x + hw, f.view.y + hh];
  }

  private static meets(level: PackedLevel, i: number, b: [number, number, number, number]) {
    const bb = level.bb;
    return !(bb[i * 4 + 2] < b[0] || bb[i * 4] > b[2] || bb[i * 4 + 3] < b[1] || bb[i * 4 + 1] > b[3]);
  }

  layerColor(layer: string, bright: boolean): string {
    const keys = this.outlines?.layers.map(l => l.key) ?? [];
    const order = keys.filter(k => k !== 'linear').concat(keys.filter(k => k === 'linear'));
    const palette = bright ? BORDER_LOOK.layersBright : BORDER_LOOK.layersDark;
    return palette[Math.max(0, order.indexOf(layer)) % palette.length];
  }

  // The lines on lines and the fill on fill, both cleared first.
  draw(lines: CanvasRenderingContext2D, fill: CanvasRenderingContext2D, f: Frame, style: BorderStyle, bright: boolean) {
    BorderPainter.place(lines, f);
    BorderPainter.place(fill, f);
    if (!this.outlines || !style.borders) return;
    const shown = this.shownLayers(style);
    const detail = this.detail(style);
    const b = BorderPainter.box(f);
    const cull = (b[2] - b[0]) * (b[3] - b[1]) < f.width * f.height * BORDER_LOOK.cullBelow;
    if (style.fill && shown.length) {
      const p = this.pathsFor(shown[0], detail);
      if (p) {
        for (let i = 0; i < p.level.n; i += 1) {
          if (cull && !BorderPainter.meets(p.level, i, b)) continue;
          fill.fillStyle = this.outlines.regions.get(p.level.ids[i])?.css ?? '#888';
          fill.fill(p.regs[i], 'evenodd');
        }
      }
    }
    lines.lineJoin = 'round';
    lines.lineCap = 'round';
    lines.lineWidth = style.width / f.view.s;
    for (const layer of shown) {
      const p = this.pathsFor(layer, detail);
      if (!p) continue;
      lines.strokeStyle = shown.length > 1 ? this.layerColor(layer, bright) : style.color;
      if (!cull) lines.stroke(p.all);
      else for (let i = 0; i < p.level.n; i += 1) if (BorderPainter.meets(p.level, i, b)) lines.stroke(p.regs[i]);
    }
  }

  // The region id drawn at the detail level, outlined and lightly filled on ctx (cleared first).
  highlight(ctx: CanvasRenderingContext2D, f: Frame, style: BorderStyle, id: number | null) {
    BorderPainter.place(ctx, f);
    if (!this.outlines || !style.borders || id == null) return;
    const layer = this.shownLayers(style)[0];
    const p = layer ? this.pathsFor(layer, this.detail(style)) : null;
    if (!p) return;
    const i = p.level.ids.indexOf(id);
    if (i < 0) return;
    ctx.lineJoin = 'round';
    ctx.fillStyle = style.color;
    ctx.globalAlpha = BORDER_LOOK.hoverFill;
    ctx.fill(p.regs[i], 'evenodd');
    ctx.globalAlpha = BORDER_LOOK.hoverLine;
    ctx.strokeStyle = style.color;
    ctx.lineWidth = (style.width + BORDER_LOOK.hoverWiden) / f.view.s;
    ctx.stroke(p.regs[i]);
    ctx.globalAlpha = 1;
  }
}
