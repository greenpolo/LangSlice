// The deep-zoom stage as a React component: the engine (engine.ts) in an element of its own,
// fed the props, with what the window lays over it: the region under the pointer named
// (acronym, name and its ancestors), a scale bar when the pixel size is known, and the
// parent's own overlays (children), placed through toScreen in full-size pixels and drawn
// again whenever the view moves. The parent keeps the camera through the handle: fit, read or
// set the view, map client points to the picture and back.
import { useEffect, useImperativeHandle, useLayoutEffect, useRef, useState, type ReactNode, type Ref } from 'react';
import { DEEP_ZOOM } from '../../ui/motion';
import { DeepZoomEngine } from './engine';
import type { DeepZoomSource, OutlinesReply, Point, RegionHit, TileRetry, View } from './types';
import './deepzoom.css';

export type { DeepZoomSource, OutlinesReply, Point, RegionHit, View } from './types';

export type DeepZoomHandle = {
  fit: (animate?: boolean) => void;
  view: () => View | null;
  setView: (view: View, animate?: boolean) => void;
  zoomBy: (factor: number) => void;
  toScreen: (x: number, y: number) => Point | null;
  toImage: (clientX: number, clientY: number) => Point | null;
};

// What an overlay is given to place itself: the picture's full size, the view, the stage
// element's size and the map from full-size pixels to the stage element's pixels.
export type StageOverlay = {
  width: number; height: number; view: View; stageWidth: number; stageHeight: number;
  toScreen: (x: number, y: number) => Point;
};

// A tile the server is still drawing answers 503: asked again this often, this many times.
export const TILE_RETRY: TileRetry = { tries: 8, ms: 650 };
// Scale bar lengths are 1, 2 or 5 times a power of ten micrometres, at most this wide.
const BAR_MAX_PX = 128;
// The region tip sits this far right of and below the pointer, flipped near the stage's edge.
const TIP = { dx: 14, dy: 16, edge: 8 };

export function DeepZoomStage({
  source, outlines = null, borders = true, opacity, names = true, layers = null, detail = null, fill = false,
  borderWidth, borderColor, scaleBar = true, keepView = true, retry = TILE_RETRY, onView, onRegion,
  className, label = 'Section picture', children, ref,
}: {
  source: DeepZoomSource | null;
  outlines?: OutlinesReply | null;
  borders?: boolean;
  opacity?: number;
  names?: boolean;
  layers?: string[] | null;
  detail?: number | null;
  fill?: boolean;
  borderWidth?: number;
  borderColor?: string;
  scaleBar?: boolean;
  keepView?: boolean;
  retry?: TileRetry;
  onView?: (view: View) => void;
  onRegion?: (hit: RegionHit | null) => void;
  className?: string;
  label?: string;
  children?: ReactNode | ((stage: StageOverlay) => ReactNode);
  ref?: Ref<DeepZoomHandle>;
}) {
  const surface = useRef<HTMLDivElement>(null);
  const tip = useRef<HTMLDivElement>(null);
  const engine = useRef<DeepZoomEngine | null>(null);
  const [view, setView] = useState<View | null>(null);
  const [hit, setHit] = useState<RegionHit | null>(null);
  const callbacks = useRef({ onView, onRegion });
  callbacks.current = { onView, onRegion };
  const pointer = useRef<Point | null>(null);

  const placeTip = () => {
    const el = tip.current, at = pointer.current, host = surface.current;
    if (!el || !at || !host) return;
    const w = el.offsetWidth, h = el.offsetHeight;
    let x = at.x + TIP.dx, y = at.y + TIP.dy;
    if (x + w > host.clientWidth - TIP.edge) x = at.x - TIP.dx - w;
    if (y + h > host.clientHeight - TIP.edge) y = at.y - TIP.dy - h;
    el.style.transform = `translate(${Math.round(Math.max(TIP.edge, x))}px, ${Math.round(Math.max(TIP.edge, y))}px)`;
  };

  useLayoutEffect(() => {
    const e = new DeepZoomEngine(surface.current!, { motion: DEEP_ZOOM, retry });
    engine.current = e;
    return () => { e.dispose(); engine.current = null; };
  }, [retry]);

  useLayoutEffect(() => {
    const e = engine.current;
    if (!e) return;
    e.events = {
      view: v => { setView(v); callbacks.current.onView?.(v); },
      region: h => { setHit(h); callbacks.current.onRegion?.(h); },
      pointer: at => { pointer.current = at; placeTip(); },
    };
  });

  useLayoutEffect(() => {
    const e = engine.current;
    if (!e) return;
    e.keepView = keepView;
    e.setSource(source);
    setView(e.view());
  }, [source, keepView, retry]);

  useEffect(() => { engine.current?.setOutlines(outlines); }, [outlines, retry]);

  useEffect(() => {
    engine.current?.setStyle({
      borders, layers, detail, fill, hover: names,
      ...(opacity !== undefined ? { opacity } : {}),
      ...(borderWidth !== undefined ? { width: borderWidth } : {}),
      ...(borderColor !== undefined ? { color: borderColor } : {}),
    });
  }, [borders, opacity, names, String(layers), detail, fill, borderWidth, borderColor, retry]);

  useLayoutEffect(placeTip, [hit]);

  useImperativeHandle(ref, () => ({
    fit: (animate = true) => engine.current?.fit(animate),
    view: () => engine.current?.view() ?? null,
    setView: (v, animate = false) => engine.current?.setView(v, animate),
    zoomBy: factor => engine.current?.zoomBy(factor),
    toScreen: (x, y) => (engine.current?.source ? engine.current.toScreen(x, y) : null),
    toImage: (cx, cy) => (engine.current?.source ? engine.current.toImage(cx, cy) : null),
  }), []);

  const e = engine.current;
  const overlay: StageOverlay | null = e && source && view
    ? {
      width: source.width, height: source.height, view, stageWidth: e.camera.vw, stageHeight: e.camera.vh,
      toScreen: (x, y) => e.toScreen(x, y),
    }
    : null;
  const bar = scaleBar && view && source?.umPerPx ? scaleLength(source.umPerPx / view.s) : null;
  const shownTip = names && borders && hit;
  return (
    <div className={'dz' + (className ? ' ' + className : '')}>
      <div className="dz-surface" ref={surface} tabIndex={0} role="img" aria-label={label} />
      <div className="dz-over">{overlay && (typeof children === 'function' ? children(overlay) : children)}</div>
      {shownTip && (
        <div className="dz-tip" ref={tip}>
          <span className="dz-tip-name"><b>{hit.region.acronym}</b> {hit.region.name}{hit.side ? `, ${hit.side.toLowerCase()}` : ''}</span>
          {hit.ancestry.length > 0 && (
            <span className="dz-tip-path">
              {hit.ancestry.map((a, i) => (
                <span key={a.id} className={a.id === hit.shown?.id && hit.shown.id !== hit.region.id ? 'shown' : undefined}>{i ? ' › ' : ''}{a.acronym}</span>
              ))}
            </span>
          )}
        </div>
      )}
      {bar && (
        <div className="dz-scale" aria-label={`Scale bar, ${bar.label}`}>
          <span className="dz-scale-line" style={{ width: bar.px }} />
          <span className="dz-scale-label">{bar.label}</span>
        </div>
      )}
    </div>
  );
}

// The longest round length, 1, 2 or 5 times a power of ten micrometres, that fits under
// BAR_MAX_PX at umPerScreenPx.
function scaleLength(umPerScreenPx: number) {
  if (!(umPerScreenPx > 0) || !Number.isFinite(umPerScreenPx)) return null;
  const most = BAR_MAX_PX * umPerScreenPx;
  const p = 10 ** Math.floor(Math.log10(most));
  const um = [5, 2, 1].map(m => m * p).find(n => n <= most) ?? p;
  const label = um >= 1000 ? `${+(um / 1000).toPrecision(3)} mm` : um >= 1 ? `${+um.toPrecision(3)} µm` : `${+um.toPrecision(2)} µm`;
  return { px: Math.round(um / umPerScreenPx), label };
}
