// One section under its current registration, deep-zoomable to its image file's own pixels.
// The server cuts the section's overlay into a tile pyramid (gui/pictures/tiles.py): the
// section's pixels as one tiled image and the atlas borders, drawn again at each tile's
// resolution, as a second one over it, so the borders stay sharp however far in you go and
// a slide is never loaded whole. OpenSeadragon pans and zooms them (drag, wheel, pinch, the
// keyboard). Comment boxes are fractions of the overlay, as review.json keeps them, laid over
// the picture through the viewport; Shift+drag (or the Comment button) draws one. Hovering
// names the atlas region under the pointer, asked of the server once the pointer rests.
import OpenSeadragon from 'openseadragon';
import { AnimatePresence, motion } from 'motion/react';
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { DUR, EASE_OUT } from '../ui/motion';
import { sendComment, type Comment } from '../data/run';

export type Tiled = {
  section: string; key: string; width: number; height: number; tile: number; max_level: number;
  base: [number, number]; um_per_px: number; bright: boolean;
};
type Region = { id: number; name: string; acronym: string };
type Box = [number, number, number, number];
type Spot = { x: number; y: number };

// The pointer rests this long before the region under it is asked for.
const NAME_MS = 110;
// A tile the server is still drawing answers 503: asked again this often, this many times.
const RETRY = { tries: 8, ms: 650 };
// Scale bar lengths to choose from, micrometres; the bar is at most this wide on screen.
const BAR_UM = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
const BAR_MAX_PX = 128;

const tileUrl = (job: number, info: Tiled, ext: 'jpg' | 'webp') => (level: number, x: number, y: number) =>
  `jobs/${job}/tiles/${encodeURIComponent(info.section)}/${level}/${x}_${y}.${ext}?key=${info.key}`;

function source(job: number, info: Tiled, ext: 'jpg' | 'webp') {
  return {
    width: info.width, height: info.height, tileSize: info.tile, tileOverlap: 0,
    minLevel: 0, maxLevel: info.max_level, getTileUrl: tileUrl(job, info, ext),
  };
}

export function DeepZoom({ job, id, renderKey, comments, borders, opacity, names, commenting, fit, onCommented }: {
  job: number; id: string; renderKey: string | null | undefined; comments: Comment[];
  borders: boolean; opacity: number; names: boolean; commenting: boolean; fit: number; onCommented: () => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<OpenSeadragon.Viewer | null>(null);
  const info = useRef<Tiled | null>(null);
  const shownId = useRef<string>('');
  const [ready, setReady] = useState<Tiled | null>(null);
  const [problem, setProblem] = useState('');
  const [, setFrame] = useState(0);
  const [shift, setShift] = useState(false);
  const [draft, setDraft] = useState<Box | null>(null);
  const [composing, setComposing] = useState(false);
  const [text, setText] = useState('');
  const [refusal, setRefusal] = useState('');
  const [region, setRegion] = useState<{ at: Spot; found: Region | null } | null>(null);
  const start = useRef<Spot | null>(null);
  const borderLayer = useRef({ borders, opacity });
  borderLayer.current = { borders, opacity };
  const borderItems = useRef(new WeakSet<OpenSeadragon.TiledImage>());

  // The viewer, made once: the window's own controls stand in for OpenSeadragon's.
  useLayoutEffect(() => {
    const v = OpenSeadragon({
      element: host.current!,
      drawer: 'canvas',
      showNavigationControl: false,
      animationTime: 0.7,
      springStiffness: 9,
      blendTime: 0.12,
      zoomPerScroll: 1.35,
      zoomPerClick: 2,
      maxZoomPixelRatio: 3,
      minZoomImageRatio: 0.7,
      visibilityRatio: 0.3,
      imageLoaderLimit: 4,
      maxImageCacheCount: 180,
      tileRetryMax: RETRY.tries,
      tileRetryDelay: RETRY.ms,
      preserveImageSizeOnResize: true,
      gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true },
      gestureSettingsTouch: { pinchRotate: false },
    } as OpenSeadragon.Options);
    viewer.current = v;
    let frame = 0;
    const redraw = () => {
      if (frame) return;
      frame = requestAnimationFrame(() => { frame = 0; setFrame(n => n + 1); });
    };
    v.addHandler('update-viewport', redraw);
    // The borders' tiled images are known by their tiles' type, and drawn as the toggle says.
    v.world.addHandler('add-item', (e: any) => {
      if (!String(e.item.source?.getTileUrl?.(0, 0, 0) ?? '').includes('.webp')) return;
      borderItems.current.add(e.item);
      const { borders: on, opacity: alpha } = borderLayer.current;
      e.item.setOpacity(on ? alpha : 0);
    });
    v.addHandler('resize', redraw);
    // OpenSeadragon's keys that mean something else here: the arrows step through sections,
    // and r, f, j, k would rotate, flip or page.
    v.addHandler('canvas-key', (e: any) => {
      const key = String(e.originalEvent?.key ?? '');
      if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'r', 'R', 'f', 'F', 'j', 'J', 'k', 'K', 'b', 'B', 'c', 'C', 'n', 'N'].includes(key)) {
        e.preventDefaultAction = true;
      }
    });
    return () => { cancelAnimationFrame(frame); v.destroy(); viewer.current = null; };
  }, []);

  // The section's pyramid: asked for when the section or its registration changes. A new
  // section opens in place of the last at the same view when you were zoomed in, so the same
  // place can be compared across sections; a new registration of the same section is laid
  // over the old one, which goes once the new one has drawn.
  useEffect(() => {
    let alive = true;
    setProblem('');
    fetch(`jobs/${job}/tiles/${encodeURIComponent(id)}`, { cache: 'no-store' })
      .then(async r => {
        const answer = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(answer.error || 'This section cannot be drawn yet.');
        return answer as Tiled;
      })
      .then(next => {
        const v = viewer.current;
        if (!alive || !v) return;
        const same = shownId.current === next.section && v.world.getItemCount() > 0;
        const old = info.current;
        if (same && old?.key === next.key) return;
        const zoomed = v.world.getItemCount() > 0 && v.viewport.getZoom() > v.viewport.getHomeZoom() * 1.05;
        const bounds = zoomed ? v.viewport.getBounds() : null;
        info.current = next;
        shownId.current = next.section;
        const layers = [{ tileSource: source(job, next, 'jpg') }, { tileSource: source(job, next, 'webp') }];
        if (same) {
          const before = Array.from({ length: v.world.getItemCount() }, (_, i) => v.world.getItemAt(i));
          const drop = () => { for (const item of before) if (v.world.getIndexOfItem(item) >= 0) v.world.removeItem(item); };
          v.addTiledImage({
            ...layers[0],
            success: (event: any) => {
              event.item.addOnceHandler('fully-loaded-change', drop);
              window.setTimeout(drop, 6000);
            },
          });
          v.addTiledImage(layers[1]);
        } else {
          v.open(layers as any);
          if (bounds) v.addOnceHandler('open', () => v.viewport.fitBounds(bounds, true));
        }
        setReady(next);
      })
      .catch(error => { if (alive) setProblem((error as Error).message); });
    return () => { alive = false; };
  }, [job, id, renderKey]);

  // The borders' layer follows the toggle and the opacity at once, without new tiles.
  useEffect(() => {
    const v = viewer.current;
    if (!v) return;
    for (let i = 0; i < v.world.getItemCount(); i += 1) {
      const item = v.world.getItemAt(i);
      if (borderItems.current.has(item)) item.setOpacity(borders ? opacity : 0);
    }
  }, [borders, opacity, ready]);

  // Fit asks the whole section back into view.
  useEffect(() => { if (fit) viewer.current?.viewport.goHome(); }, [fit]);

  // Shift held turns a drag into a comment box.
  useEffect(() => {
    const down = (e: KeyboardEvent) => { if (e.key === 'Shift') setShift(true); };
    const up = (e: KeyboardEvent) => { if (e.key === 'Shift') setShift(false); };
    const away = () => setShift(false);
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    window.addEventListener('blur', away);
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up); window.removeEventListener('blur', away); };
  }, []);

  // Fractions of the overlay <-> pixels of the viewer, through the current view.
  const toPixel = useCallback((x: number, y: number): Spot | null => {
    const v = viewer.current, held = info.current;
    if (!v || !held || !v.world.getItemCount()) return null;
    const p = v.viewport.pixelFromPoint(new OpenSeadragon.Point(x, (y * held.height) / held.width), true);
    return { x: p.x, y: p.y };
  }, []);
  const toFraction = useCallback((clientX: number, clientY: number): Spot | null => {
    const v = viewer.current, held = info.current, el = host.current;
    if (!v || !held || !el || !v.world.getItemCount()) return null;
    const r = el.getBoundingClientRect();
    const p = v.viewport.pointFromPixel(new OpenSeadragon.Point(clientX - r.left, clientY - r.top), true);
    return { x: p.x, y: (p.y * held.width) / held.height };
  }, []);

  // The region under a resting pointer.
  const naming = useRef(0);
  const asked = useRef(0);
  const onHover = (e: React.PointerEvent) => {
    if (!names || start.current || e.buttons) { if (region) setRegion(null); return; }
    const el = host.current!.getBoundingClientRect();
    const at = { x: e.clientX - el.left, y: e.clientY - el.top };
    setRegion(old => (old ? { ...old, at } : null));
    window.clearTimeout(naming.current);
    const f = toFraction(e.clientX, e.clientY);
    if (!f || f.x < 0 || f.y < 0 || f.x > 1 || f.y > 1) { setRegion(null); return; }
    naming.current = window.setTimeout(() => {
      const ticket = ++asked.current;
      fetch(`jobs/${job}/tiles/${encodeURIComponent(id)}/region?x=${f.x.toFixed(5)}&y=${f.y.toFixed(5)}`, { cache: 'no-store' })
        .then(r => (r.ok ? r.json() : {}))
        .then((found: Partial<Region>) => {
          if (ticket !== asked.current) return;
          setRegion({ at, found: found && found.name ? (found as Region) : null });
        })
        .catch(() => {});
    }, NAME_MS);
  };
  useEffect(() => () => window.clearTimeout(naming.current), []);
  useEffect(() => { if (!names) setRegion(null); }, [names]);

  // Drawing a comment box.
  const drawing = commenting || shift || !!start.current;
  const onDown = (e: React.PointerEvent) => {
    if (e.button !== 0 || composing) return;
    const at = toFraction(e.clientX, e.clientY);
    if (!at) return;
    start.current = at;
    setDraft(null);
    setRegion(null);
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
  };
  const onMove = (e: React.PointerEvent) => {
    const s = start.current;
    if (!s) return;
    const at = toFraction(e.clientX, e.clientY);
    if (!at) return;
    const c = (n: number) => Math.min(1, Math.max(0, n));
    setDraft([c(Math.min(s.x, at.x)), c(Math.min(s.y, at.y)), c(Math.max(s.x, at.x)), c(Math.max(s.y, at.y))]);
  };
  const onUp = () => {
    if (!start.current) return;
    start.current = null;
    if (draft && draft[2] - draft[0] > 0.005 && draft[3] - draft[1] > 0.005) { setComposing(true); setText(''); setRefusal(''); }
    else setDraft(null);
  };
  const cancel = () => { setDraft(null); setComposing(false); setText(''); setRefusal(''); };
  const keep = async () => {
    if (!draft || !text.trim()) return;
    const refused = await sendComment({ section: id, box: draft, text: text.trim() });
    if (refused) setRefusal(refused);
    else { cancel(); onCommented(); }
  };
  useEffect(() => { cancel(); }, [id]);

  const place = (box: number[]): React.CSSProperties | undefined => {
    const a = toPixel(box[0], box[1]), b = toPixel(box[2], box[3]);
    if (!a || !b) return undefined;
    return { left: a.x, top: a.y, width: Math.max(2, b.x - a.x), height: Math.max(2, b.y - a.y) };
  };
  const scale = scaleBar(viewer.current, info.current);
  const composerAt = draft && composing ? toPixel(draft[0], draft[1]) : null;
  const width = host.current?.clientWidth ?? 600;
  return (
    <div className={'deep' + (drawing ? ' drawing' : '')} onPointerMove={onHover} onPointerLeave={() => { window.clearTimeout(naming.current); setRegion(null); }}>
      <div className="deep-host" ref={host} />
      <div className="deep-marks" aria-hidden={!comments.length}>
        <AnimatePresence>
          {ready && comments.map(c => (
            <motion.div key={c.id} className={'mark' + (c.revised ? ' revised' : '')} style={place(c.box)}
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, transition: { duration: DUR.quick } }}
              transition={{ duration: DUR.enter, ease: EASE_OUT }}>
              <span className="mark-chip">
                {c.revised && <span className="mark-state">Revised</span>}
                <span className="mark-text">{c.text}</span>
                <button className="mark-remove" aria-label={'Remove the comment ' + c.text} onClick={() => sendComment({ remove: c.id })}>×</button>
              </span>
            </motion.div>
          ))}
        </AnimatePresence>
        {draft && <div className="mark draft" style={place(draft)} />}
      </div>
      {drawing && !composing && (
        <div className="deep-draw" onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={cancel} />
      )}
      <AnimatePresence>
        {composing && composerAt && (
          <motion.form className="composer"
            style={{ left: Math.min(Math.max(8, composerAt.x), width - 348), top: Math.max(8, composerAt.y - 84) }}
            initial={{ opacity: 0, y: 4, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, transition: { duration: 0.12 } }} transition={{ duration: 0.18, ease: EASE_OUT }}
            onSubmit={e => { e.preventDefault(); keep(); }}>
            <input autoFocus className="composer-input" maxLength={500} placeholder="What should change here?"
              aria-label="Review comment" value={text} onChange={e => setText(e.target.value)}
              onKeyDown={e => { e.stopPropagation(); if (e.key === 'Escape') { e.preventDefault(); cancel(); } }} />
            <span className="composer-note">{refusal || 'Enter saves the comment. Esc cancels.'}</span>
          </motion.form>
        )}
      </AnimatePresence>
      {region?.found && (
        <div className="region-tip" style={{ transform: `translate(${Math.round(region.at.x + 14)}px, ${Math.round(region.at.y + 16)}px)` }}>
          <b>{region.found.acronym}</b> {region.found.name}
        </div>
      )}
      {scale && (
        <div className="scale-bar" aria-label={`Scale bar, ${scale.label}`}>
          <span className="scale-line" style={{ width: scale.px }} />
          <span className="scale-label">{scale.label}</span>
        </div>
      )}
      {problem && <p className="deep-problem" role="status">{problem}</p>}
    </div>
  );
}

// The longest round length that fits under BAR_MAX_PX at the current zoom.
function scaleBar(v: OpenSeadragon.Viewer | null, held: Tiled | null) {
  if (!v || !held || !v.world.getItemCount() || !held.um_per_px) return null;
  const item = v.world.getItemAt(0);
  const screenPerImage = item.viewportToImageZoom(v.viewport.getZoom(true));
  const umPerScreen = held.um_per_px / screenPerImage;
  const um = [...BAR_UM].reverse().find(n => n / umPerScreen <= BAR_MAX_PX);
  if (!um) return null;
  return { px: Math.round(um / umPerScreen), label: um >= 1000 ? `${um / 1000} mm` : `${um} µm` };
}
