// One section under its current registration, deep-zoomable to its image file's own pixels, on
// the shared deep-zoom stage (stage/deepzoom), fed by stage/sectionTiles.ts: the server cuts
// the section's overlay into a tile pyramid and traces its atlas borders as vector rings in the
// pyramid's full-size pixels; the stage draws the tiles and strokes the rings at the screen's
// resolution, so the borders stay sharp however far in you go, names the region under the
// pointer from the same rings, and keeps the view when you step to another section while
// zoomed in. A new registration of the same section is laid over the old one until its tiles
// have drawn. Comment boxes are fractions of the picture's width and height, as review.json
// keeps them; Shift+drag (or the Comment button) draws one.
import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useRef, useState } from 'react';
import { DUR, EASE_OUT } from '../ui/motion';
import { sendComment, type Comment } from '../data/run';
import { DeepZoomStage, type DeepZoomHandle, type StageOverlay } from '../stage/deepzoom/DeepZoomStage';
import { useSectionTiles } from '../stage/sectionTiles';

type Box = [number, number, number, number];
type Spot = { x: number; y: number };

// A box narrower or shorter than this fraction of the picture is a click, not a box.
const MIN_BOX = 0.005;

export function DeepZoom({ job, id, renderKey, comments, borders, opacity, names, commenting, fit, onCommented }: {
  job: number; id: string; renderKey: string | null | undefined; comments: Comment[];
  borders: boolean; opacity: number; names: boolean; commenting: boolean; fit: number; onCommented: () => void;
}) {
  const stage = useRef<DeepZoomHandle>(null);
  const { source, outlines, problem } = useSectionTiles(job, id, renderKey);
  const [shift, setShift] = useState(false);
  const [draft, setDraft] = useState<Box | null>(null);
  const [composing, setComposing] = useState(false);
  const [text, setText] = useState('');
  const [refusal, setRefusal] = useState('');
  const start = useRef<Spot | null>(null);

  // Fit asks the whole section back into view.
  useEffect(() => { if (fit) stage.current?.fit(); }, [fit]);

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

  // A client point as fractions of the picture's width and height.
  const toFraction = (clientX: number, clientY: number): Spot | null => {
    const p = stage.current?.toImage(clientX, clientY);
    if (!p || !source) return null;
    return { x: p.x / source.width, y: p.y / source.height };
  };

  // Drawing a comment box.
  const drawing = commenting || shift || !!start.current;
  const onDown = (e: React.PointerEvent) => {
    if (e.button !== 0 || composing) return;
    const at = toFraction(e.clientX, e.clientY);
    if (!at) return;
    start.current = at;
    setDraft(null);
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
    if (draft && draft[2] - draft[0] > MIN_BOX && draft[3] - draft[1] > MIN_BOX) { setComposing(true); setText(''); setRefusal(''); }
    else setDraft(null);
  };
  const cancel = () => { start.current = null; setDraft(null); setComposing(false); setText(''); setRefusal(''); };
  const keep = async () => {
    if (!draft || !text.trim()) return;
    const refused = await sendComment({ section: id, box: draft, text: text.trim() });
    if (refused) setRefusal(refused);
    else { cancel(); onCommented(); }
  };
  useEffect(() => { cancel(); }, [id]);

  const marks = (at: StageOverlay) => {
    const place = (box: number[]): React.CSSProperties => {
      const a = at.toScreen(box[0] * at.width, box[1] * at.height), b = at.toScreen(box[2] * at.width, box[3] * at.height);
      return { left: a.x, top: a.y, width: Math.max(2, b.x - a.x), height: Math.max(2, b.y - a.y) };
    };
    const composerAt = draft && composing ? at.toScreen(draft[0] * at.width, draft[1] * at.height) : null;
    return (
      <>
        <AnimatePresence>
          {comments.map(c => (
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
        {drawing && !composing && (
          <div className="deep-draw" onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={cancel} />
        )}
        <AnimatePresence>
          {composing && composerAt && (
            <motion.form className="composer"
              style={{ left: Math.min(Math.max(8, composerAt.x), at.stageWidth - 348), top: Math.max(8, composerAt.y - 84) }}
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
      </>
    );
  };

  return (
    <div className={'deep' + (drawing ? ' drawing' : '')}>
      <DeepZoomStage ref={stage} source={source} outlines={outlines}
        borders={borders} opacity={opacity} names={names && !drawing} label={`Section ${id}`}>
        {marks}
      </DeepZoomStage>
      {problem && <p className="deep-problem" role="status">{problem}</p>}
    </div>
  );
}
