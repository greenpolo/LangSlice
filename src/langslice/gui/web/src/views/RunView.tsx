// The Run tab: one stage that shows what the agent is working on, and little else.
//
// The stage shows the sections the agent works on (the ones its scripts write, its engines
// fit, its tools name), drawn live under their current registration, so a write lands on
// screen as it happens. While it runs a script, or changes a file, a glass editor opens on
// the left with the code and pushes the sections to the right; when the script is done they
// come back. The editor is as wide and as tall as its code, so the sections keep the most of
// the stage, and they use the height beside the agent's words when that makes them larger.
// Its latest words are a bubble at the bottom left, the regions they name outlined in the
// sections and listed in the bubble; under them what it is doing, a button with the
// pictures it looked at itself, and a pill for each script or engine still running behind
// it. The foot has each brain's progress (placed, aligned, warped) and the activity log,
// which opens as a sheet.
//
// The person can take the view: a section clicked opens deep-zoomable with its atlas
// borders and region names; the pictures button opens the agent's pictures, and a picture
// clicked zooms; a brain clicked shows all its sections. "Return to agent view" (or Esc)
// gives the stage back.
import { AnimatePresence, motion } from 'motion/react';
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from 'react';
import { look, lookAway } from '../data/looking';
import { naturalCompare, useProjects } from '../data/projects';
import { chooseJob, short, useRun, type Call, type Job, type Progress, type Row } from '../data/run';
import { agentLabel } from '../panels/start/Agents';
import { REGION_TILES, Stage, useBox, useDirector, type Box, type Inset } from '../stage/Stage';
import { Icon } from '../ui/Icon';
import { GlassCard } from '../ui/liquid-glass/glass-card';
import { followGlass, type GlassOptics } from '../ui/liquid-glass/glass-layer';
import { DUR, EASE_OUT, LAYOUT_SPRING } from '../ui/motion';
import { DeepZoomStage, type DeepZoomHandle } from '../stage/deepzoom/DeepZoomStage';
import { useSectionTiles } from '../stage/sectionTiles';
import { Journal } from './Journal';
import { openReview } from './ReviewTab';
import './run.css';

const DWELL_MS = 2200;     // a group of pictures stays at least this long before the next
const LINGER_MS = 12000;   // the editor stays open this long after its script ends, so a run of scripts keeps it docked
const BEHIND_MS = 6000;    // a script the agent moved on from this long after it began is in the background
const LOOKING_MS = 9000;   // "Looking at" says what the stage shows for this long after
const GIVEN_UP_MS = 6 * 3600 * 1000;
const GAP = 14;
const PILLS = 3;
// The stage's margins, and the voice's distance from its left and bottom edges (run.css).
const EDGE = { top: 20, docked: 60, side: 28, bottom: 16, voiceLeft: 24, voiceBottom: 16, clear: 20 };
// The editor's code (run.css .glass-code): a character's width and a line's height at its
// font, its padding, and the height of its header and bar. The editor is one of two widths,
// *narrow* when the code fits it, else *wide*: as wide as the voice's column (run.css
// .voice), so the two share one right edge; never more than *share* of the stage.
const CODE = { charPx: 6.95, linePx: 18.7, padX: 38, wrapIndent: 4, chromeH: 78, narrow: 360, wide: 502, share: 0.36, minH: 132 };
// The voice's height is held at least this from its first words (a bubble of five lines with
// its key line, what the agent does and the pictures' button), so the stage does not move
// as longer words come.
const VOICE_FLOOR = 262;
// While scripts keep coming (one within this long of the last) the editor keeps the widest
// width they had, so the sections beside it hold still.
const EDITOR_KEEP_MS = 45000;
type Kept = { width: number; at: number };

export type Shown = { url: string; title: string; caption?: string };
type Taken = { kind: 'picture'; url: string } | { kind: 'seen'; urls: string[] } | { kind: 'sections' } | { kind: 'section'; id: string } | null;
const NONE: string[] = [];
const OPACITY = { initial: 0.85, min: 0.15 };

// The person's choice outlives the Viewer, which starts again with each job: a view taken
// while choosing another brain is carried to that brain's Viewer, and a brain the person
// chose is not left for the agent's until they return to the agent view.
let carried: Taken = null;
let personChose = false;
// A Viewer that starts with nothing carried (the person came back from another tab) shows
// the agent's view, so it follows the agent again.
export const takeCarried = (): Taken => {
  const t = carried;
  carried = null;
  if (!t) personChose = false;
  return t;
};

export function RunView({ taken, onTake, onPictures }: {
  taken: Taken; onTake: (taken: Taken) => void; onPictures: (items: Shown[], start: number) => void;
}) {
  const job = useRun(s => s.job);
  const [stageRef, box] = useBox<HTMLElement>();
  const [voiceRef, voice] = useBox<HTMLDivElement>();
  const [sheet, setSheet] = useState(false);
  const scene = useScene(job);
  const stage = useRef<HTMLElement | null>(null);
  const stageRefs = useCallback((el: HTMLElement | null) => { stage.current = el; stageRef(el); }, [stageRef]);
  const take = useCallback((next: Taken) => {
    if (next === null) {
      personChose = false;
      requestAnimationFrame(() => stage.current?.focus({ preventScroll: true }));
    }
    onTake(next);
  }, [onTake]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || (e.target as HTMLElement)?.closest('input, textarea, select, dialog')) return;
      if (sheet) setSheet(false);
      else if (taken) take(null);
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [sheet, taken, take]);
  useEffect(() => lookAway, []);
  useGlassBackdrop(stage);
  const band = useMost(voice?.height ? Math.max(VOICE_FLOOR, voice.height) : 0);
  const reach = useMost(voice?.width ?? 0);
  const docked = useProjects(s => Object.keys(s.view?.project?.agents ?? {}).length > 1);
  const room = box ? { width: box.width, height: box.height, voice: band, voiceWidth: reach, docked } : null;
  const [outlined, setOutlined] = useState(false);
  const unreadable = useRun(s => s.unreadable);
  const chooseBrain = (index: number) => {
    personChose = true;
    if (index === job) take({ kind: 'sections' });
    else { carried = { kind: 'sections' }; chooseJob(index); }
  };
  return (
    <main className="run">
      <section className="run-stage" tabIndex={-1} ref={stageRefs} aria-label="What the agent is working on">
        <Dock />
        <AnimatePresence>
          {taken && (
            <motion.button key="return" type="button" className="return-pill" onClick={() => take(null)} autoFocus
              initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }}
              transition={{ duration: DUR.indicator, ease: EASE_OUT }}>
              <Icon name="back" size={15} />Return to agent view
            </motion.button>
          )}
        </AnimatePresence>
        {!taken && room && job !== null && (unreadable
          ? <p className="stage-loading stage-problem" role="alert">This brain's folder can't be read: {unreadable}</p>
          : <AgentStage job={job} scene={scene} room={room} onSection={id => take({ kind: 'section', id })} onOutlined={setOutlined} />)}
        {taken?.kind === 'seen' && room && <PictureGrid urls={taken.urls} area={{ x: 32, y: 64, w: room.width - 64, h: room.height - 96 }} onPicture={url => take({ kind: 'picture', url })} />}
        {taken?.kind === 'picture' && box && <TakenPicture url={taken.url} box={box} />}
        {taken?.kind === 'sections' && job !== null && (unreadable
          ? <p className="stage-loading stage-problem" role="alert">This brain's folder can't be read: {unreadable}</p>
          : <Sections job={job} box={box} onSection={id => take({ kind: 'section', id })} />)}
        {taken?.kind === 'section' && job !== null && <TakenSection job={job} id={taken.id} />}
        {!taken && <Voice voiceRef={voiceRef} scene={scene} outlined={outlined} onSeen={() => take({ kind: 'seen', urls: scene.pictures })} />}
      </section>
      <Foot sheet={sheet} onSheet={() => setSheet(s => !s)} onBrain={chooseBrain} />
      <AnimatePresence>
        {sheet && (
          <motion.aside key="sheet" className="activity-sheet" aria-label="Activity"
            initial={{ x: '102%' }} animate={{ x: 0 }} exit={{ x: '102%' }} transition={{ duration: DUR.enter, ease: EASE_OUT }}>
            <button type="button" className="ghost-button sheet-close" aria-label="Close activity" onClick={() => setSheet(false)}><Icon name="close" size={15} /></button>
            <Journal onPictures={onPictures} onSection={id => openReview(job, id)} />
          </motion.aside>
        )}
      </AnimatePresence>
    </main>
  );
}

// ---------------------------------------------------------------- what the stage shows

type Scene = {
  pictures: string[];      // the latest group of pictures the agent saw
  group: string;           // which group that is (the call that gave them back)
  groupAt: number;         // when it arrived
  editor: Call | null;     // the script or the change the editor shows
  behind: Call[];          // what still runs behind the agent: scripts, engines, background commands
  running: Call | null;    // the newest call the agent is in, when it is none of those
  now: number;
};

function useScene(job: number | null): Scene {
  const calls = useRun(s => s.calls);
  const seen = useRun(s => s.seen);
  const now = useNow(500);
  const latest = useMemo(() => {
    if (job === null) return { urls: [] as string[], group: '', at: 0 };
    const last = seen.at(-1);
    if (last) {
      const numbers = seen.filter(s => s.call === last.call && last.call).map(s => s.number);
      const shown = numbers.length ? numbers : [last.number];
      return { urls: shown.map(n => `jobs/${job}/seen/${n}`), group: `seen:${last.call || last.number}`, at: last.seenAt };
    }
    const drew = [...calls].reverse().find(c => c.pictures.length);
    return drew
      ? { urls: drew.pictures.map(n => `jobs/${job}/picture/${n}`), group: `call:${drew.key}`, at: drew.seenAt ?? 0 }
      : { urls: [] as string[], group: '', at: 0 };
  }, [seen, calls, job]);
  const shown = useDwell(latest, DWELL_MS);
  const lastSeenAt = seen.at(-1)?.seenAt ?? 0;
  const movedOn = (c: Call) => {
    const begun = c.seenAt ?? 0;
    return lastSeenAt > begun + BEHIND_MS
      || calls.some(o => o !== c && (o.seenAt ?? 0) > begun + BEHIND_MS && o.activity !== 'waiting');
  };
  const alive = (c: Call) => c.running && now - (c.seenAt ?? now) < GIVEN_UP_MS;
  const coded = [...calls].reverse().find(c => c.code);
  const editor = coded && (alive(coded) ? !movedOn(coded) : now - (coded.endedAt || 0) < LINGER_MS) ? coded : null;
  const behind = calls.filter(c => alive(c) && c !== editor && (
    c.activity === 'script' && Boolean(c.code) || ['fit', 'warp', 'search'].includes(c.activity ?? '') || Boolean(c.background)));
  const running = [...calls].reverse().find(c => alive(c) && c !== editor && !behind.includes(c)) ?? null;
  return { pictures: shown.urls, group: shown.group, groupAt: shown.at, editor, behind, running, now };
}

// The room kept for the voice: the most it has taken on this job, so the sections do not
// move each time the agent speaks and its bubble is briefly smaller or gone.
function useMost(size: number): number {
  const most = useRef(0);
  most.current = Math.max(most.current, size);
  return most.current;
}

// The latest value, held: a new one replaces the shown one only once that has been up for
// *ms*, so a burst of groups reads as steps.
function useDwell<T extends { group: string }>(latest: T, ms: number): T {
  const [shown, setShown] = useState(latest);
  const since = useRef(0);
  useEffect(() => {
    if (latest.group === shown.group) return;
    const wait = since.current + ms - Date.now();
    const apply = () => { since.current = Date.now(); setShown(latest); };
    if (wait <= 0) { apply(); return; }
    const timer = window.setTimeout(apply, wait);
    return () => window.clearTimeout(timer);
  }, [latest, shown.group, ms]);
  return latest.group === shown.group ? latest : shown;
}

type Room = Box & { voice: number; voiceWidth: number; docked: boolean };
type Rect = { x: number; y: number; w: number; h: number };

// The pictures' places: the column count that makes them largest in the area, centred.
function grid(n: number, area: Rect, aspect: number): Rect[] {
  if (!n) return [];
  let best = { cols: 1, size: 0 };
  for (let cols = 1; cols <= n; cols++) {
    const rows = Math.ceil(n / cols);
    const w = (area.w - GAP * (cols - 1)) / cols, h = (area.h - GAP * (rows - 1)) / rows;
    const size = Math.min(w, h * aspect);
    if (size > best.size) best = { cols, size };
  }
  const w = Math.max(24, best.size), h = w / aspect, rows = Math.ceil(n / best.cols);
  const top = area.y + (area.h - (rows * h + (rows - 1) * GAP)) / 2;
  return Array.from({ length: n }, (_, i) => {
    const row = Math.floor(i / best.cols), inRow = Math.min(best.cols, n - row * best.cols);
    const left = area.x + (area.w - (inRow * w + (inRow - 1) * GAP)) / 2;
    return { x: Math.round(left + (i % best.cols) * (w + GAP)), y: Math.round(top + row * (h + GAP)), w: Math.round(w), h: Math.round(h) };
  });
}

// The sections the agent works on: the latest it wrote, fit or named, every section before
// it names any, and every section once it submitted; the sections its words name between
// tool calls, or when it spoke since the focus last moved (a script runs behind it for long).
function useWanted(): string[] {
  const rows = useRun(s => s.rows);
  const focus = useRun(s => s.focus);
  const done = useRun(s => s.status === 'Submitted');
  const named = useRun(s => s.words?.pointed?.sections ?? NONE);
  const saidAt = useRun(s => s.words?.seenAt ?? 0);
  const focusAt = useRun(s => s.focusAt);
  const busy = useRun(s => s.calls.some(c => c.running));
  return useMemo(() => {
    const all = rows.map(r => r.id);
    if (!all.length) return all;
    if (done) return all;
    const known = new Set(all);
    const spoken = named.filter(id => known.has(id));
    if (spoken.length && (!busy || saidAt > focusAt)) return spoken;
    const working = [...new Set((focus ?? []).filter(id => known.has(id)))];
    return working.length ? working : all;
  }, [rows, focus, done, named, busy, saidAt, focusAt]);
}

function AgentStage({ job, scene, room, onSection, onOutlined }: {
  job: number; scene: Scene; room: Room; onSection: (id: string) => void; onOutlined: (outlined: boolean) => void;
}) {
  const rows = useRun(s => s.rows);
  const named = useRun(s => (s.words?.pointed?.regions?.length ?? 0) > 0);
  const wanted = useWanted();
  const kept = useRef<Kept>({ width: 0, at: 0 });
  const { editor, area, taken, held } = layout(room, scene.editor?.code ?? null, kept.current, scene.now);
  kept.current = held;
  const takenKey = taken.map(t => `${t.top},${t.bottom},${t.right}`).join(';');
  const box = useMemo<Box>(() => ({ width: Math.max(120, Math.round(area.w)), height: Math.max(120, Math.round(area.h)), taken }),
    [area.w, area.h, takenKey]);
  const shown = useDirector(job, wanted, rows, box, true);
  const outlined = named && shown.length > 0 && shown.length <= REGION_TILES;
  useEffect(() => { onOutlined(outlined); }, [outlined, onOutlined]);
  useEffect(() => () => onOutlined(false), [onOutlined]);
  useEffect(() => { look({ shown, section: '' }); }, [shown.join('\n')]);
  return (
    <>
      <motion.div className="agent-sections" initial={false}
        animate={{ left: area.x, top: area.y, width: box.width, height: box.height }} transition={LAYOUT_SPRING}>
        <Stage job={job} shown={shown} rows={rows} box={box} onPick={onSection} />
      </motion.div>
      <AnimatePresence>
        {scene.editor && editor && <Editor key="editor" call={scene.editor} rect={editor} now={scene.now} />}
      </AnimatePresence>
    </>
  );
}

// Where the editor and the sections go. The editor is as wide as its longest line (wrapping
// past a cap, and never narrower than the scripts just before it) and as tall as its code,
// above the voice. The sections take the whole stage but what the editor and the voice
// take of its left edge: a row beside either starts right of it.
function layout(room: Room, code: string | null, prev: Kept, now: number):
  { editor: Rect | null; area: Rect; taken: Inset[]; held: Kept } {
  const top = room.docked ? EDGE.docked : EDGE.top;
  const voiceTop = room.height - EDGE.voiceBottom - room.voice;
  const voiceRight = EDGE.voiceLeft + room.voiceWidth + EDGE.clear;
  const recent = prev.width > 0 && now - prev.at < EDITOR_KEEP_MS ? prev.width : 0;
  const editor = code === null ? null : editorRect(code, room.width, EDGE.side, top, voiceTop - EDGE.clear, recent);
  const area: Rect = { x: EDGE.side, y: top, w: room.width - 2 * EDGE.side, h: room.height - EDGE.bottom - top };
  const taken: Inset[] = [];
  if (editor) taken.push({ top: 0, bottom: editor.h + EDGE.clear, right: editor.w + EDGE.clear + 8 });
  if (room.voice) taken.push({ top: voiceTop - EDGE.clear - top, bottom: area.h, right: voiceRight - EDGE.side });
  return { editor, area, taken, held: { width: editor ? editor.w : recent, at: editor ? now : prev.at } };
}

// The editor's place: at the left under the top margin, as wide as its longest line up to a
// share of the stage (and at least *least*, within that share), as tall as its lines once
// wrapped, never past *bottom*.
function editorRect(code: string, width: number, x: number, top: number, bottom: number, least: number): Rect {
  const lines = code.replace(/\s+$/, '').split('\n');
  const longest = Math.max(...lines.map(line => line.length), 24);
  const cap = Math.max(CODE.narrow, Math.min(CODE.wide, width * CODE.share));
  const fits = CODE.padX + longest * CODE.charPx <= CODE.narrow;
  const w = Math.round(Math.min(cap, Math.max(least, fits ? CODE.narrow : cap)));
  const perRow = Math.max(20, Math.floor((w - CODE.padX) / CODE.charPx));
  const rows = lines.reduce((n, line) => n + 1 + Math.max(0, Math.ceil((line.length - perRow) / (perRow - CODE.wrapIndent))), 0);
  const h = Math.max(CODE.minH, Math.min(bottom - top, CODE.chromeH + rows * CODE.linePx));
  return { x, y: top, w, h: Math.round(h) };
}

// A group of pictures laid out by how many there are; a picture clicked zooms.
function PictureGrid({ urls, area, onPicture }: { urls: string[]; area: Rect; onPicture: (url: string) => void }) {
  const sizes = useSizes(urls);
  const aspect = median(urls.map(u => sizes[u]).filter(Boolean)) ?? 4 / 3;
  const rects = grid(urls.length, area, aspect);
  const many = urls.length > 12;
  return (
    <AnimatePresence>
      {urls.map((url, i) => (
        <motion.button key={url} type="button" className="seen-picture" aria-label="Look at this picture"
          onClick={() => onPicture(url)}
          initial={{ opacity: 0, scale: 0.96, left: rects[i].x, top: rects[i].y, width: rects[i].w, height: rects[i].h }}
          animate={{ opacity: 1, scale: 1, left: rects[i].x, top: rects[i].y, width: rects[i].w, height: rects[i].h }}
          exit={{ opacity: 0, scale: 0.97, transition: { duration: DUR.quick } }}
          transition={{ default: LAYOUT_SPRING, opacity: { duration: DUR.enter, ease: EASE_OUT, delay: Math.min(i, 20) * (many ? 0.02 : 0.045) } }}>
          <img src={url} alt="" draggable={false} />
        </motion.button>
      ))}
    </AnimatePresence>
  );
}

function useSizes(urls: string[]) {
  const [sizes, setSizes] = useState<Record<string, number>>({});
  useEffect(() => {
    let live = true;
    for (const url of urls) {
      if (sizes[url]) continue;
      const img = new Image();
      img.onload = () => { if (live && img.naturalHeight) setSizes(s => ({ ...s, [url]: img.naturalWidth / img.naturalHeight })); };
      img.src = url;
    }
    return () => { live = false; };
  }, [urls.join('\n')]);
  return sizes;
}

const median = (values: number[]) => (values.length ? [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)] : null);

// ---------------------------------------------------------------- the glass editor

// One card for as long as the editor is open: a new call's file, state and code crossfade
// inside it (stacked in one grid cell, run.css) while the card glides to the new call's size,
// so two cards never blur through each other. The card itself opens and closes.
function Editor({ call, rect, now }: { call: Call; rect: Rect; now: number }) {
  const lines = (call.code ?? '').replace(/\s+$/, '').split('\n');
  const state = call.diff ? (call.activity === 'writing' ? 'Changed' : 'Edited')
    : call.running ? `Running ${clock((now - (call.seenAt ?? now)) / 1000)}`
      : call.failed ? 'Failed' : 'Done';
  const place = { left: rect.x, top: rect.y, width: rect.w, height: rect.h };
  const follow = useFollow<HTMLDivElement>();
  return (
    <GlassPane className="glass-editor" role="region" aria-label={`The code of ${call.file || 'the script'}`}
      ref={follow.ref} onUpdate={follow.onUpdate} blur={EDITOR_GLASS.blur} tint={EDITOR_GLASS.tint} optics={EDITOR_GLASS.optics}
      initial={{ opacity: 0, scale: 0.92, filter: 'blur(6px)', ...place }}
      animate={{ opacity: 1, scale: 1, filter: 'blur(0px)', ...place }}
      exit={{ opacity: 0, scale: 0.4, filter: 'blur(8px)', transition: { duration: DUR.enter, ease: EASE_OUT } }}
      transition={{ duration: DUR.enter, ease: EASE_OUT, left: LAYOUT_SPRING, top: LAYOUT_SPRING, width: LAYOUT_SPRING, height: LAYOUT_SPRING }}>
      <header className="glass-top">
        <AnimatePresence initial={false}>
          <motion.div key={call.key} className="glass-head"
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={CALL_SWAP}>
            <span className="glass-tab">{call.file || 'script'}</span>
            <span className={'glass-state' + (call.failed ? ' failed' : '')}>{state}</span>
          </motion.div>
        </AnimatePresence>
      </header>
      <div className="glass-body">
        <AnimatePresence initial={false}>
          <motion.pre key={call.key} className="glass-code"
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={CALL_SWAP}>
            {lines.map((line, i) => (
              <span key={i} className={'code-line' + (call.diff ? diffClass(line) : '')} style={{ animationDelay: `${Math.min(i, 30) * 14}ms` }}>
                {highlight(line)}{'\n'}
              </span>
            ))}
          </motion.pre>
        </AnimatePresence>
      </div>
      {call.running && <div className="glass-bar" aria-hidden="true"><i /></div>}
    </GlassPane>
  );
}

// The editor and the bubble are liquid glass (ui/liquid-glass, the Liquid Glass kit's card):
// it bends and frosts the stage under it, in the panel's colour, and keeps the CSS look of
// run.css until its first frame, or for good without WebGL2. The card is the motion element
// itself, so the glass has the springs' size; its place is followed while they move
// (followGlass), and what lies under it is pictured again when the stage changes
// (useGlassBackdrop) rather than on every frame.
const GlassPane = motion.create(GlassCard);
// Clear glass in the panel's colour (run.css sets --glass-tint): the editor frosted enough
// that code reads over a section, the bubble a little more covered for its serif words. The
// rim catches the light (the kit's card has none), so it reads as glass over the plain
// ground too; it does not follow the pointer, so a moving pointer draws nothing.
const PANE_OPTICS: GlassOptics = { light: 1, cursorLight: false };
const EDITOR_GLASS = { blur: 10, tint: 0.74, optics: PANE_OPTICS };
const BUBBLE_GLASS = { blur: 10, tint: 0.82, optics: PANE_OPTICS };

// The glass of the card a spring moves is drawn where the card is on each of its frames.
function useFollow<T extends Element>() {
  const ref = useRef<T>(null);
  const onUpdate = useCallback(() => { if (ref.current) followGlass(ref.current); }, []);
  return { ref, onUpdate };
}

// What lies under the glass is pictured again when the stage under it changes (its pictures
// move, arrive or are redrawn), and once more a moment after the last change, so the glass
// shows where they came to rest; never on a timer. Changes inside a glass card are its own.
const BACKDROP_SETTLE_MS = 160;
function useGlassBackdrop(stage: { current: HTMLElement | null }) {
  useEffect(() => {
    const root = stage.current;
    if (!root) return;
    let timer = 0;
    const poke = () => root.querySelectorAll('[data-glass-host]').forEach(host => host.dispatchEvent(new Event('glass-measure')));
    const watch = new MutationObserver(records => {
      if (records.every(r => r.target instanceof Element && r.target.closest('[data-glass-host]'))) return;
      poke();
      window.clearTimeout(timer);
      timer = window.setTimeout(poke, BACKDROP_SETTLE_MS);
    });
    watch.observe(root, { subtree: true, childList: true, attributes: true, attributeFilter: ['style', 'class', 'src', 'width', 'height'] });
    return () => { watch.disconnect(); window.clearTimeout(timer); };
  }, [stage]);
}

const CALL_SWAP = { duration: DUR.quick, ease: EASE_OUT } as const;

const diffClass = (line: string) => (line.startsWith('@@') ? ' hunk' : line.startsWith('+') ? ' add' : line.startsWith('-') ? ' del' : '');
const TOKENS = /(#.*$)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(import|from|for|in|if|else|elif|def|return|with|as|and|or|not|lambda|while|try|except|True|False|None|class|yield|raise)\b|\b(\d+\.?\d*)\b/g;
function highlight(line: string) {
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of line.matchAll(TOKENS)) {
    const at = m.index ?? 0;
    if (at > last) out.push(line.slice(last, at));
    const kind = m[1] ? 'c' : m[2] ? 's' : m[3] ? 'k' : 'n';
    out.push(<span key={at} className={'tok-' + kind}>{m[0]}</span>);
    last = at + m[0].length;
  }
  if (last < line.length) out.push(line.slice(last));
  return out;
}

// ---------------------------------------------------------------- the agent's voice

function Voice({ voiceRef, scene, outlined, onSeen }: {
  voiceRef: (el: HTMLDivElement | null) => void; scene: Scene; outlined: boolean; onSeen: () => void;
}) {
  const words = useRun(s => s.words);
  const status = useRun(s => s.status);
  const sentence = useRun(s => s.sentence);
  const model = useModel();
  const done = status === 'Submitted';
  const said = words ? Date.parse(words.at) || words.seenAt : 0;
  const line = doingLine(scene, done, sentence);
  const follow = useFollow<HTMLDivElement>();
  return (
    <div className="voice" ref={voiceRef}>
      <img className="voice-mark" src="logomark.svg" alt="" />
      <AnimatePresence mode="wait" initial={false}>
        {words && (
          <GlassPane key={words.n} className="bubble" aria-live="polite"
            ref={follow.ref} onUpdate={follow.onUpdate} blur={BUBBLE_GLASS.blur} tint={BUBBLE_GLASS.tint} optics={BUBBLE_GLASS.optics}
            initial={{ opacity: 0, scale: 0.96, y: 6 }} animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, transition: { duration: DUR.quick / 2 } }}
            transition={{ duration: DUR.enter, ease: EASE_OUT }}>
            {model && <span className="bubble-model">{model}</span>}
            <span className="bubble-words">{outlined ? marked(words.text, words.pointed?.region_words ?? []) : words.text}</span>
            {outlined && Boolean(words.pointed?.region_names?.length) && (
              <span className="bubble-key"><i className="key-ring" aria-hidden="true" />Outlined in the sections: {words.pointed!.region_names!.join(', ')}</span>
            )}
            <span className="bubble-age">{ago(scene.now - said)}</span>
          </GlassPane>
        )}
      </AnimatePresence>
      <p className={'doing-line' + (done ? ' done' : '')}>
        {!done && line.busy && <span className="dots" aria-hidden="true"><i /><i /><i /></span>}
        {done && <i className="done-dot" aria-hidden="true" />}
        <span>{line.text}</span>
        {line.clock && <span className="doing-clock">{line.clock}</span>}
        {line.error && <span className="doing-error">{line.error}</span>}
      </p>
      <div className="pills">
        {scene.pictures.length > 0 && <SeenButton scene={scene} onOpen={onSeen} />}
        <AnimatePresence initial={false}>
          {scene.behind.slice(-PILLS).map(c => <Pill key={c.key} call={c} now={scene.now} />)}
          {scene.behind.length > PILLS && <motion.span key="more" className="pill more">and {scene.behind.length - PILLS} more</motion.span>}
        </AnimatePresence>
      </div>
    </div>
  );
}

// The model the agent runs on, by its name: the one its session gives, else the one the
// project sets for the agent followed.
function useModel(): string {
  const session = useRun(s => s.model);
  const project = useProjects(s => s.view?.project ?? null);
  const { agent } = useFollowed();
  const set = agent ? project?.agents[agent]?.model ?? '' : '';
  return session || modelName(set);
}

const modelName = (id: string) => (/^gpt-/i.test(id)
  ? id.split('-').slice(1).map((w, i) => (i ? w[0].toUpperCase() + w.slice(1) : 'GPT-' + w)).join(' ')
  : id);

// The words of *text* that name the regions outlined, marked in the outlines' colour.
function marked(text: string, said: string[]): ReactNode {
  const words = said.filter(Boolean).map(w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  if (!words.length) return text;
  const pattern = new RegExp(`(?<![A-Za-z0-9])(?:${words.join('|')})(?![A-Za-z0-9])`, 'gi');
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(pattern)) {
    const at = m.index ?? 0;
    if (at > last) out.push(text.slice(last, at));
    out.push(<mark key={at} className="said-region">{m[0]}</mark>);
    last = at + m[0].length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

// The pictures the agent looked at last, as a small button under its words: the first of
// them and how many; it opens them all.
function SeenButton({ scene, onOpen }: { scene: Scene; onOpen: () => void }) {
  const n = scene.pictures.length;
  return (
    <button type="button" className="seen-button" onClick={onOpen}
      aria-label={n === 1 ? 'Open the picture the agent looked at' : `Open the ${n} pictures the agent looked at`}>
      <span className="seen-button-picture">
        <AnimatePresence initial={false}>
          <motion.img key={scene.group} src={scene.pictures[0]} alt="" draggable={false}
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: DUR.enter, ease: EASE_OUT }} />
        </AnimatePresence>
      </span>
      What it looked at{n > 1 && <span className="seen-button-count">{n}</span>}
    </button>
  );
}

function doingLine(scene: Scene, done: boolean, sentence: string): { text: string; clock?: string; error?: string; busy: boolean } {
  if (done) return { text: 'Submitted', busy: false };
  const e = scene.editor;
  if (e?.diff && e.running) return { text: `Changing ${e.file || 'a file'}`, busy: true };
  if (e?.running) return { text: `Running ${e.file || 'a script'}`, clock: clock((scene.now - (e.seenAt ?? scene.now)) / 1000), busy: true };
  const n = scene.pictures.length;
  const lookedAt = scene.groupAt && scene.now - scene.groupAt < LOOKING_MS && (!scene.running || (scene.running.seenAt ?? 0) <= scene.groupAt)
    && (!e || scene.groupAt > (e.endedAt || 0));
  if (n && lookedAt) return { text: n === 1 ? 'Looking at a picture' : `Looking at ${n} pictures`, busy: true };
  const r = scene.running;
  if (r) return { text: r.title, clock: clock((scene.now - (r.seenAt ?? scene.now)) / 1000), busy: true };
  if (e) return { text: e.diff ? `Changed ${e.file || 'a file'}` : `Ran ${e.file || 'a script'}`, error: e.failed ? 'it failed' : undefined, busy: false };
  return { text: sentence || 'Waiting for the agent', busy: false };
}

function Pill({ call, now }: { call: Call; now: number }) {
  const total = call.total ?? null, done = call.done ?? 0;
  const count = total ? `${done} of ${total}` : done ? `${done} saved` : '';
  return (
    <motion.span className="pill" layout initial={{ opacity: 0, scale: 0.6 }} animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.8, transition: { duration: DUR.quick } }} transition={{ duration: DUR.enter, ease: EASE_OUT }}>
      <span className="pill-name">{call.file || call.title}</span>
      {total ? <span className="pill-meter"><i style={{ transform: `scaleX(${Math.min(1, done / total)})` }} /></span> : null}
      {count && <span className="pill-count">{count}</span>}
      <span className="pill-clock">{clock((now - (call.seenAt ?? now)) / 1000)}</span>
    </motion.span>
  );
}

// ---------------------------------------------------------------- the person's view

function TakenPicture({ url, box }: { url: string; box: Box }) {
  const [view, setView] = useState({ s: 1, x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number } | null>(null);
  const frame = { x: 32, y: 64, w: box.width - 64, h: box.height - 96 };
  return (
    <motion.div className="taken-picture" style={{ left: frame.x, top: frame.y, width: frame.w, height: frame.h }}
      initial={{ opacity: 0, scale: 0.98 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: DUR.enter, ease: EASE_OUT }}
      onWheel={e => {
        const k = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        setView(v => ({ ...v, s: Math.min(10, Math.max(1, v.s * k)) }));
      }}
      onPointerDown={(e: ReactPointerEvent) => { drag.current = { x: e.clientX - view.x, y: e.clientY - view.y }; (e.target as Element).setPointerCapture?.(e.pointerId); }}
      onPointerMove={(e: ReactPointerEvent) => { if (drag.current) setView(v => ({ ...v, x: e.clientX - drag.current!.x, y: e.clientY - drag.current!.y })); }}
      onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}>
      <img src={url} alt="" draggable={false} style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.s})` }} />
      <span className="taken-hint">Scroll to zoom, drag to move</span>
    </motion.div>
  );
}

function Sections({ job, box, onSection }: { job: number; box: Box | null; onSection: (id: string) => void }) {
  const rows = useRun(s => s.rows);
  const ids = rows.map(r => r.id);
  const inner = box ? { width: box.width - 64, height: box.height - 110 } : null;
  const shown = useDirector(job, ids, rows, inner, false);
  useEffect(() => { look({ shown: ids, section: '' }); }, [ids.join('\n')]);
  return (
    <div className="taken-sections">
      <Stage job={job} shown={shown} rows={rows} box={inner} onPick={onSection} detailed />
    </div>
  );
}

// One section taken: deep-zoomable under its current registration, redrawn as the agent
// writes it, with its atlas borders (B), their opacity, the region names on hover (N) and
// a fit (0). Review & export opens it with the review tools.
function TakenSection({ job, id }: { job: number; id: string }) {
  const rows = useRun(s => s.rows);
  const row = rows.find(r => r.id === id);
  const [borders, setBorders] = useState(true);
  const [opacity, setOpacity] = useState(OPACITY.initial);
  const [names, setNames] = useState(true);
  const zoom = useRef<DeepZoomHandle>(null);
  const { source, outlines, problem } = useSectionTiles(job, id, row?.render_key);
  const fit = () => zoom.current?.fit(true);
  useEffect(() => { look({ section: id, shown: [id] }); }, [id]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || (e.target as HTMLElement)?.closest('input, textarea, select, dialog')) return;
      if (e.key === 'b' || e.key === 'B') setBorders(v => !v);
      else if (e.key === 'n' || e.key === 'N') setNames(v => !v);
      else if (e.key === '0') zoom.current?.fit(true);
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, []);
  return (
    <motion.div className="taken-section" initial={{ opacity: 0, scale: 0.985 }} animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: DUR.enter, ease: EASE_OUT }}>
      <header className="taken-tools">
        <span className="taken-name" title={id}>{short(id)}</span>
        {typeof row?.position_mm === 'number' && <span className="taken-where">{row.position_source === 'initial' ? 'Initial ' : ''}{row.position_mm.toFixed(2)} mm</span>}
        <span className="taken-toggles" role="group" aria-label="View">
          <button type="button" className="ghost-button" aria-pressed={borders} onClick={() => setBorders(v => !v)} title="Atlas borders (B)">Borders</button>
          <input type="range" className="opacity" min={OPACITY.min} max={1} step={0.05} value={opacity} disabled={!borders}
            aria-label="Border opacity" onChange={e => setOpacity(Number(e.target.value))} />
          <button type="button" className="ghost-button" aria-pressed={names} onClick={() => setNames(v => !v)} title="Region names on hover (N)">Names</button>
          <button type="button" className="ghost-button" onClick={fit} title="Fit the section (0)">Fit</button>
          <button type="button" className="ghost-button" onClick={() => openReview(job, id)}>Review</button>
        </span>
      </header>
      <div className="taken-zoom">
        {problem
          ? <p className="stage-loading" role="status">{problem}</p>
          : <DeepZoomStage ref={zoom} source={source} outlines={outlines} borders={borders} opacity={opacity}
            names={names} label={`Section ${short(id)}`} />}
      </div>
    </motion.div>
  );
}

// ---------------------------------------------------------------- agents and brains

// The agents of a project's run, one small pill each, for following another; and the brain
// the followed agent works on, chosen as the window's job.
function Dock() {
  const project = useProjects(s => s.view?.project ?? null);
  const run = useProjects(s => s.run);
  const job = useRun(s => s.job);
  const followed = useFollowed();
  if (!project) return null;
  const agents = Object.keys(project.agents).sort(naturalCompare);
  if (agents.length < 2) return null;
  return (
    <nav className="dock" aria-label="Agents">
      {agents.map(a => {
        const state = run?.agents[a];
        const current = state?.current ? run?.brains[state.current]?.job ?? null : null;
        const on = a === followed.agent;
        const label = agentLabel(a);
        return (
          <button key={a} type="button" className={'dock-agent' + (on ? ' on' : '')} title={label} aria-pressed={on}
            disabled={current === null && !on} onClick={() => { followed.follow(a); if (current !== null && current !== job) chooseJob(current); }}>
            <i className={'agent-dot ' + (state?.doing ? 'busy' : state?.state === 'Submitted' ? 'done' : '')} aria-hidden="true" />
            {on ? label : label.replace(/^Agent /, '')}
          </button>
        );
      })}
    </nav>
  );
}

let followedAgent: { project: string; agent: string } | null = null;
// The agent last seen working: between its calls it is still the one shown, so a pause
// never hands the stage to an agent that is idle or has not started.
let lastWorking: { project: string; agent: string } | null = null;
const followers = new Set<() => void>();

// Which agent the stage follows: the one the person chose, else the one working.
function useFollowed() {
  const [, redraw] = useState(0);
  useEffect(() => { const f = () => redraw(n => n + 1); followers.add(f); return () => { followers.delete(f); }; }, []);
  const project = useProjects(s => s.view?.project ?? null);
  const folder = useProjects(s => s.view?.folder ?? '');
  const run = useProjects(s => s.run);
  const agents = project ? Object.keys(project.agents).sort(naturalCompare) : [];
  const working = agents.filter(a => run?.agents[a]?.doing);
  const before = lastWorking?.project === folder && agents.includes(lastWorking.agent) ? lastWorking.agent : null;
  const active = (before && (working.includes(before) || !working.length) ? before : working[0])
    ?? agents.find(a => run?.agents[a]?.current) ?? agents[0] ?? null;
  if (active && working.includes(active) && active !== before) lastWorking = { project: folder, agent: active };
  const chosen = followedAgent && followedAgent.project === folder && agents.includes(followedAgent.agent) ? followedAgent.agent : null;
  return {
    agent: chosen ?? active,
    follow: (a: string) => { followedAgent = { project: folder, agent: a }; personChose = false; for (const f of followers) f(); },
  };
}

// Keep the window's job on the brain the followed agent works on (else the first brain
// started), unless the person took the view or chose a brain themselves.
export function FollowBrain({ taken }: { taken: boolean }) {
  const run = useProjects(s => s.run);
  const job = useRun(s => s.job);
  const { agent } = useFollowed();
  const current = agent ? run?.agents[agent]?.current : null;
  const first = run ? Object.values(run.brains).find(b => b.job != null)?.job ?? null : null;
  const own = current ? run?.brains[current]?.job : undefined;
  const target = own ?? first;
  useEffect(() => {
    if (!taken && !personChose && target != null && target !== job) chooseJob(target);
  }, [target, taken, job]);
  return null;
}

// Without a project, follow the agent from brain to brain: once the shown job is submitted or
// fails, the next listed job that runs is shown, unless the person chose a job since. A job
// only waiting (quiet a while) is still the agent's.
export function FollowJobs({ taken }: { taken: boolean }) {
  const jobs = useRun(s => s.jobs);
  const job = useRun(s => s.job);
  const status = useRun(s => s.status);
  const was = useRef<{ job: number | null; status: string } | null>(null);
  const left = useRef(false);
  useEffect(() => {
    const before = was.current;
    was.current = { job, status };
    if (!before || before.job !== job) left.current = false;
    else if (before.status && before.status !== 'Submitted' && before.status !== 'Failed' && (status === 'Submitted' || status === 'Failed')) left.current = true;
    if (taken || personChose || !jobs || !left.current) return;
    const next = shownJobs(jobs).filter(j => j.index !== job && j.status === 'Running')
      .sort((a, b) => (b.changed_at ?? 0) - (a.changed_at ?? 0))[0];
    if (next) chooseJob(next.index);
  }, [jobs, job, status, taken]);
  return null;
}

const shownJobs = (jobs: Job[]) => (jobs.some(j => j.given) ? jobs.filter(j => j.given) : jobs);

type BrainLine = { name: string; job: number | null; progress?: Progress; status?: string };

function Foot({ sheet, onSheet, onBrain }: { sheet: boolean; onSheet: () => void; onBrain: (job: number) => void }) {
  const project = useProjects(s => s.view?.project ?? null);
  const run = useProjects(s => s.run);
  const jobs = useRun(s => s.jobs);
  const job = useRun(s => s.job);
  const rows = useRun(s => s.rows);
  const tasks = useRun(s => s.header.tasks);
  const { agent } = useFollowed();
  const brains: BrainLine[] = project
    ? (agent ? project.agents[agent]?.brains ?? [] : Object.keys(project.brains)).map(name => ({
      name, job: run?.brains[name]?.job ?? null, progress: run?.brains[name]?.progress, status: run?.brains[name]?.status,
    }))
    : shownJobs(jobs ?? []).map(j => ({ name: j.name.split('/').pop() || j.name, job: j.index, progress: j.progress, status: j.status }));
  const asked = Array.isArray(tasks) ? (tasks as string[]) : null;
  const steps = STEPS.filter(s => !asked || asked.includes(s.task));
  return (
    <footer className="run-foot">
      <div className="foot-brains">
        {brains.map(b => {
          const shown = b.job !== null && b.job === job;
          const progress = shown ? fromRows(rows) ?? b.progress : b.progress;
          return (
            <button key={b.name} type="button" className={'foot-brain' + (shown ? ' shown' : '')} disabled={b.job === null}
              title={`Show the sections of ${b.name}`} onClick={() => b.job !== null && onBrain(b.job)}>
              <span className="foot-name">{b.name}<small>{b.status === 'Submitted' ? 'Submitted' : b.job === null ? 'Not started' : b.status || ''}</small></span>
              <span className="foot-steps">
                {steps.map(step => {
                  const of = progress?.sections ?? 0, n = progress ? progress[step.key] : 0;
                  return (
                    <span key={step.key} className={'foot-step' + (of && n === of ? ' full' : '')}>
                      <span className="foot-label">{step.label}</span>
                      <span className="foot-bar"><motion.i initial={false} animate={{ scaleX: of ? n / of : 0 }} transition={{ duration: DUR.morph, ease: EASE_OUT }} /></span>
                      <span className="foot-count">{of ? `${n} of ${of}` : ''}</span>
                    </span>
                  );
                })}
              </span>
            </button>
          );
        })}
      </div>
      <button type="button" className={'ghost-button foot-activity' + (sheet ? ' on' : '')} aria-expanded={sheet} onClick={onSheet}>Activity</button>
    </footer>
  );
}

const STEPS = [
  { task: 'position', key: 'placed', label: 'Placed' },
  { task: 'transform', key: 'aligned', label: 'Aligned' },
  { task: 'nonlinear', key: 'warped', label: 'Warped' },
] as const;

function fromRows(rows: Row[]): Progress | null {
  if (!rows.length) return null;
  return {
    sections: rows.length,
    placed: rows.filter(r => typeof r.position_mm === 'number' && r.position_source !== 'initial').length,
    aligned: rows.filter(r => Boolean(r.transform)).length,
    warped: rows.filter(r => Boolean(r.deformation)).length,
    checked: 0,
  };
}

// ---------------------------------------------------------------- small things

function useNow(ms: number) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const t = setInterval(() => setNow(Date.now()), ms); return () => clearInterval(t); }, [ms]);
  return now;
}

function clock(seconds: number) {
  const s = Math.max(0, Math.round(seconds));
  const m = Math.floor(s / 60), h = Math.floor(m / 60);
  return h ? `${h} h ${String(m % 60).padStart(2, '0')} min` : `${m}:${String(s % 60).padStart(2, '0')}`;
}

function ago(ms: number) {
  const s = ms / 1000;
  if (!Number.isFinite(s) || s < 20) return 'just now';
  if (s < 90) return `${Math.round(s)} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  return `${Math.round(s / 3600)} h ago`;
}

