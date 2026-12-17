import { AnimatePresence, LayoutGroup, motion } from 'motion/react';
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type MouseEvent, type PointerEvent, type RefObject } from 'react';
import { createPortal } from 'react-dom';
import { look, lookAway } from '../../data/looking';
import { pick as choose, type PickKind } from '../../data/pick';
import { conversionLine, edit, fileName, isMarked, naturalCompare, thumbUrl, useProjects, type Brain, type EditOp, type ImageRow, type ProjectView } from '../../data/projects';
import { Dialog } from '../../ui/Dialog';
import { Icon, SlideStack } from '../../ui/Icon';
import { ContextMenu, Menu, type MenuItem } from '../../ui/Menu';
import { useDrag } from '../../ui/drag';
import { DUR, EASE_OUT, LAYOUT_SPRING } from '../../ui/motion';
import { BrainDetails } from './BrainDetails';
import { GroupImages } from './Grouping';

const THUMB_EDGE = 220;
const GAP = 8;
const SPRING_OPEN_MS = 650;
const BRAIN_ROOM = 340;
const TRAY_ROOM = 220;

type Drop = { to: 'brain'; brain: string; index: number; row: boolean } | { to: 'new' } | { to: 'unsorted' };
type Local = { version: number; brains: Record<string, string[]>; unsorted: string[] };
type Box = { x: number; y: number; w: number; h: number };
type Marquee = { pointer: number; x: number; y: number; top: number; base: string[]; active: boolean };
type Run = (...ops: EditOp[]) => Promise<void>;
type ThumbActions = {
  onPick: (e: MouseEvent, path: string) => void;
  onGrab: (e: PointerEvent, path: string) => void;
  onLook: (path: string) => void;
  onMenu: (e: MouseEvent, path: string) => void;
};
type Opened = { x: number; y: number; items: MenuItem[] };

function freeName(taken: string[], base = 'Brain') {
  for (let n = 1; ; n++) if (!taken.includes(`${base} ${n}`)) return `${base} ${n}`;
}

function insertAt(list: string[], moving: string[], index: number) {
  const kept = list.filter(p => !moving.includes(p));
  const before = list.slice(0, index).filter(p => !moving.includes(p)).length;
  return [...kept.slice(0, before), ...moving, ...kept.slice(before)];
}

function plural(n: number, word: string) {
  return `${n} ${word}${n === 1 ? '' : 's'}`;
}

function fit(width: number, n: number, room: number, least = 64, most = 120) {
  const edge = (cols: number) => (width - (cols - 1) * GAP) / cols;
  let cols = Math.max(1, Math.floor((width + GAP) / (most + GAP)));
  if (!width || n <= cols) return { cols: Math.max(1, n), edge: Math.min(most, edge(Math.max(1, cols))) };
  for (; edge(cols) >= least; cols++) {
    const rows = Math.ceil(n / cols);
    if (rows * edge(cols) * 0.75 + (rows - 1) * GAP <= room) return { cols, edge: edge(cols) };
  }
  cols = Math.max(1, Math.floor((width + GAP) / (least + GAP)));
  return { cols, edge: edge(cols) };
}

function useWidth(ref: RefObject<HTMLElement | null>) {
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const node = ref.current;
    if (!node) return;
    setWidth(node.clientWidth);
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(node);
    return () => observer.disconnect();
  }, [ref]);
  return width;
}

function ownSettings(brain: Brain | undefined) {
  if (!brain) return '';
  const pixel = brain.pixel_size_um;
  return [
    brain.atlas,
    brain.plane,
    brain.thickness_um !== null && `${brain.thickness_um} µm thick`,
    brain.interval_um !== null && `every ${brain.interval_um} µm`,
    pixel !== null && (typeof pixel === 'number' ? `${pixel} µm pixels` : 'pixel size per file'),
    brain.cells.length > 0 && plural(brain.cells.length, 'cell map'),
  ].filter(Boolean).join(' · ');
}

export function Brains({ view }: { view: ProjectView }) {
  const project = view.project!;
  const sections = view.sections ?? {};
  const marked = useProjects(s => s.marked);
  const [selected, setSelected] = useState<string[]>([]);
  const [anchor, setAnchor] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [peek, setPeek] = useState<string | null>(null);
  const [details, setDetails] = useState<string | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [local, setLocal] = useState<Local | null>(null);
  const [choosing, setChoosing] = useState(false);
  const [unreached, setUnreached] = useState('');
  const [grouping, setGrouping] = useState(false);
  const [inspect, setInspect] = useState<string | null>(null);
  const [box, setBox] = useState<Box | null>(null);
  const [pending, setPending] = useState<string[]>([]);
  const [menu, setMenu] = useState<Opened | null>(null);
  const [removingBrain, setRemovingBrain] = useState<string | null>(null);
  const scope = useRef<HTMLDivElement>(null);
  const marquee = useRef<Marquee | null>(null);
  const draggedBrain = useRef<string | null>(null);

  const current = local && local.version === view.version ? local : null;
  const order = useMemo(() => {
    const base: Record<string, string[]> = Object.fromEntries(Object.entries(project.brains).map(([name, b]) => [name, b.images]));
    for (const name of pending) base[name] ??= [];
    return current ? { ...base, ...current.brains } : base;
  }, [project, current, pending]);
  const filled = Object.keys(order).filter(name => order[name].length);
  const waiting = pending.filter(name => !filled.includes(name));
  const names = [...filled, ...waiting];
  const inBrains = useMemo(() => new Set(Object.values(order).flat()), [order]);
  const unsorted = useMemo(
    () => (current ? current.unsorted : project.unsorted ?? []).filter(path => !inBrains.has(path)),
    [current, project, inBrains]);
  const rows = useMemo(() => {
    const byPath: Record<string, ImageRow> = {};
    for (const list of Object.values(sections)) for (const row of list) byPath[row.path] = row;
    for (const row of view.unsorted ?? []) byPath[row.path] = row;
    return byPath;
  }, [sections, view.unsorted]);
  const all = useMemo(() => [...unsorted, ...names.flatMap(name => order[name])], [unsorted, names, order]);

  const images = useDrag<Drop>('image', locate, dropOn, (items, over) => <DragStack items={items} index={view.index} over={over} />);
  const brainDrag = useDrag<string>('brain', locateBrain, (items, into) => merge(items[0], into),
    (items, over) => <span className="drag-count">{over ? `Merge into ${over}` : items[0]}</span>);
  const hover = images.over?.to === 'brain' && images.over.row ? images.over.brain : null;

  const selectedNow = useRef(selected);
  selectedNow.current = selected;

  useEffect(() => { setSelected(s => s.filter(p => all.includes(p))); }, [view.version]);
  useEffect(() => { setPending(list => list.filter(n => !project.brains[n]?.images.length)); }, [view.version]);
  useEffect(() => { look({ brain: open ?? '', section: inspect ? fileName(inspect) : '' }); }, [open, inspect]);
  useEffect(() => lookAway, []);
  useEffect(() => {
    const pane = scope.current?.closest<HTMLElement>('.setup-scroll');
    if (!pane) return;
    const end = () => { marquee.current = null; setBox(null); };
    const down = (e: globalThis.PointerEvent) => {
      if (e.button !== 0 || !e.isPrimary) return;
      if ((e.target as HTMLElement).closest('[data-thumb], [data-head], button, input, textarea, select, a, label, dialog, .popover, .action-bar, .brain-details')) return;
      const additive = e.shiftKey || e.metaKey || e.ctrlKey;
      e.preventDefault();
      (document.activeElement as HTMLElement | null)?.blur();
      marquee.current = { pointer: e.pointerId, x: e.clientX, y: e.clientY, top: pane.scrollTop, base: additive ? selectedNow.current : [], active: false };
      pane.setPointerCapture(e.pointerId);
    };
    const move = (e: globalThis.PointerEvent) => {
      const m = marquee.current;
      if (!m || m.pointer !== e.pointerId || !scope.current) return;
      const startY = m.y - (pane.scrollTop - m.top);
      if (!m.active && Math.hypot(e.clientX - m.x, e.clientY - startY) < 4) return;
      m.active = true;
      const edge = pane.getBoundingClientRect();
      if (e.clientY < edge.top + 32) pane.scrollTop -= 18;
      if (e.clientY > edge.bottom - 32) pane.scrollTop += 18;
      const r = { x: Math.min(m.x, e.clientX), y: Math.min(startY, e.clientY), w: Math.abs(e.clientX - m.x), h: Math.abs(e.clientY - startY) };
      setBox(r);
      const hits = [...scope.current.querySelectorAll<HTMLElement>('[data-path]')].filter(node => {
        const b = node.getBoundingClientRect();
        return b.right > r.x && b.left < r.x + r.w && b.bottom > r.y && b.top < r.y + r.h;
      }).map(node => node.dataset.path!);
      setSelected([...new Set([...m.base, ...hits])]);
    };
    const up = (e: globalThis.PointerEvent) => {
      const m = marquee.current;
      if (!m || m.pointer !== e.pointerId) return;
      if (!m.active && !m.base.length) setSelected([]);
      end();
    };
    pane.addEventListener('pointerdown', down);
    pane.addEventListener('pointermove', move);
    pane.addEventListener('pointerup', up);
    pane.addEventListener('pointercancel', end);
    return () => {
      pane.removeEventListener('pointerdown', down);
      pane.removeEventListener('pointermove', move);
      pane.removeEventListener('pointerup', up);
      pane.removeEventListener('pointercancel', end);
    };
  }, []);
  useEffect(() => {
    if (!hover || hover === open || hover === peek) return;
    const timer = window.setTimeout(() => setPeek(hover), SPRING_OPEN_MS);
    return () => window.clearTimeout(timer);
  }, [hover, open, peek]);
  useEffect(() => { if (!images.dragging) setPeek(null); }, [images.dragging]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest('input, textarea, select, [role=menu]') || document.querySelector('dialog[open]')) return;
      if (e.key === 'Escape') setSelected([]);
      if ((e.key === 'Delete' || e.key === 'Backspace') && selected.length) {
        e.preventDefault();
        run({ op: 'remove', images: all.filter(p => selected.includes(p)) });
        setSelected([]);
      }
      if (e.key === ' ' && selected.length === 1) {
        e.preventDefault();
        setInspect(selected[0]);
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'a') {
        const scopeImages = open ? order[open] ?? [] : unsorted;
        if (!scopeImages.length) return;
        e.preventDefault();
        setSelected(scopeImages);
      }
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [selected, open, order, unsorted, all]);

  async function run(...ops: EditOp[]) {
    const error = await edit(...ops);
    if (error) setLocal(null);
  }

  async function addImages(kind: PickKind) {
    setChoosing(true);
    setUnreached('');
    const picked = await choose(kind);
    setUnreached(picked.error);
    setChoosing(false);
    if (picked.paths.length) await run({ op: 'add', paths: picked.paths, group: 'unsorted' });
  }
  async function addInto(brain: string) {
    setChoosing(true);
    setUnreached('');
    const picked = await choose('image-files');
    setUnreached(picked.error);
    setChoosing(false);
    if (picked.paths.length) await run({ op: 'add', paths: picked.paths, brain });
  }
  function newBrain() {
    const name = freeName([...Object.keys(project.brains), ...pending]);
    setPending(list => [...list, name]);
    setOpen(name);
  }
  const adders = (first: string) => <>
    <button type="button" className={first} disabled={choosing} onClick={() => addImages('image-files')}><Icon name="plus" />Add images</button>
    <button type="button" className="button" disabled={choosing} onClick={() => addImages('image-folder')}><Icon name="folder" />Add a folder</button>
    <button type="button" className="button" onClick={newBrain}><Icon name="plus" />New brain</button>
  </>;

  function pick(e: MouseEvent, path: string) {
    if (e.shiftKey && anchor && all.includes(anchor)) {
      const a = all.indexOf(anchor), b = all.indexOf(path);
      const span = all.slice(Math.min(a, b), Math.max(a, b) + 1);
      setSelected(s => [...new Set([...s, ...span])]);
      return;
    }
    setAnchor(path);
    if (e.metaKey || e.ctrlKey) setSelected(s => (s.includes(path) ? s.filter(p => p !== path) : [...s, path]));
    else setSelected(s => (s.length === 1 && s[0] === path ? [] : [path]));
  }

  function grabImages(e: PointerEvent, path: string) {
    images.grab(e, selected.includes(path) ? all.filter(p => selected.includes(p)) : [path]);
  }

  function grabBrain(e: PointerEvent, name: string) {
    if ((e.target as HTMLElement).closest('input, .popover')) return;
    draggedBrain.current = name;
    brainDrag.grab(e, [name]);
  }

  function locate(at: Element, point: { x: number; y: number }): Drop | null {
    if (at.closest('.new-brain-zone')) return { to: 'new' };
    if (at.closest('[data-tray]')) return { to: 'unsorted' };
    const grid = at.closest<HTMLElement>('[data-grid]');
    const gridBrain = grid?.dataset.grid;
    if (grid && gridBrain) {
      const tiles = [...grid.querySelectorAll<HTMLElement>('[data-thumb]')];
      let index = tiles.length;
      for (let i = 0; i < tiles.length; i++) {
        const r = tiles[i].getBoundingClientRect();
        if (point.y < r.bottom && (point.y < r.top || point.x < r.left + r.width / 2)) { index = i; break; }
      }
      return { to: 'brain', brain: gridBrain, index, row: false };
    }
    const brain = at.closest<HTMLElement>('[data-brain]')?.dataset.brain;
    return brain && order[brain] ? { to: 'brain', brain, index: order[brain].length, row: true } : null;
  }

  function locateBrain(at: Element): string | null {
    const brain = at.closest<HTMLElement>('[data-brain]')?.dataset.brain;
    return brain && brain !== draggedBrain.current ? brain : null;
  }

  function without(moving: string[], except = '') {
    return Object.fromEntries(names.filter(n => n !== except && order[n].some(p => moving.includes(p)))
      .map(n => [n, order[n].filter(p => !moving.includes(p))]));
  }

  function dropOn(moving: string[], target: Drop) {
    if (!moving.length) return;
    setSelected(moving);
    const tray = unsorted.filter(p => !moving.includes(p));
    if (target.to === 'unsorted') {
      const leaving = moving.filter(p => inBrains.has(p));
      if (!leaving.length) return;
      setLocal({ version: view.version, brains: without(leaving), unsorted: [...tray, ...leaving] });
      run({ op: 'unsort', images: leaving });
      return;
    }
    if (target.to === 'new') {
      const to = freeName(Object.keys(project.brains));
      setLocal({ version: view.version, brains: { ...without(moving), [to]: moving }, unsorted: tray });
      run({ op: 'move', images: moving, to });
      return;
    }
    const { brain, index } = target;
    const held = order[brain];
    const next = insertAt(held, moving, index);
    const from = without(moving, brain);
    const fromTray = moving.some(p => unsorted.includes(p));
    setLocal({ version: view.version, brains: { ...from, [brain]: next }, unsorted: tray });
    if (!Object.keys(from).length && !fromTray) {
      if (next.join('\n') !== held.join('\n')) run({ op: 'order', brain, images: next });
      return;
    }
    run({ op: 'move', images: moving, to: brain, order: next });
  }

  function merge(from: string, into: string) {
    draggedBrain.current = null;
    if (!order[from]?.length || !order[into] || from === into) return;
    setLocal({ version: view.version, brains: { [from]: [], [into]: [...order[into], ...order[from]] }, unsorted });
    if (open === from) setOpen(into);
    run({ op: 'merge', brains: [from], into });
  }

  function imageItems(paths: string[]): MenuItem[] {
    const elsewhere = names.filter(n => !paths.every(p => order[n].includes(p)));
    const items: MenuItem[] = paths.length === 1 ? [{ label: 'Preview', onPick: () => setInspect(paths[0]) }, 'line'] : [];
    items.push(...elsewhere.map(n => ({ label: `Move to ${n}`, onPick: () => dropOn(paths, { to: 'brain', brain: n, index: order[n].length, row: true }) })));
    if (paths.some(p => inBrains.has(p))) items.push({ label: 'Move to Unsorted', onPick: () => dropOn(paths, { to: 'unsorted' }) });
    items.push({ label: `New brain from ${paths.length === 1 ? 'this image' : `these ${paths.length}`}`, onPick: () => dropOn(paths, { to: 'new' }) });
    items.push('line', {
      label: paths.length === 1 ? 'Remove from project' : `Remove ${paths.length} from project`,
      onPick: () => { run({ op: 'remove', images: paths }); setSelected([]); },
    });
    return items;
  }
  function brainItems(name: string): MenuItem[] {
    const held = order[name] ?? [];
    const sorted = [...held].sort((a, b) => naturalCompare(fileName(a), fileName(b)));
    const real = name in project.brains;
    return [
      { label: 'Add images…', disabled: choosing, onPick: () => addInto(name) },
      { label: 'Rename', onPick: () => setRenaming(name) },
      { label: details === name ? 'Hide brain settings' : 'Brain settings', disabled: !real, onPick: () => { setOpen(name); setDetails(d => (d === name ? null : name)); } },
      'line',
      { label: 'Sort by file name', disabled: sorted.join('\n') === held.join('\n'), onPick: () => run({ op: 'order', brain: name, images: sorted }) },
      { label: 'Reverse order', disabled: held.length < 2, onPick: () => run({ op: 'order', brain: name, images: [...held].reverse() }) },
      'line',
      { label: 'Move images to Unsorted', disabled: !held.length, onPick: () => run({ op: 'unsort', images: held }) },
      { label: 'Remove brain', onPick: () => (real ? setRemovingBrain(name) : setPending(list => list.filter(n => n !== name))) },
    ];
  }
  function openMenu(e: MouseEvent, items: MenuItem[]) {
    e.preventDefault();
    e.stopPropagation();
    setMenu({ x: e.clientX, y: e.clientY, items });
  }
  function imageMenu(e: MouseEvent, path: string) {
    const paths = selected.includes(path) ? all.filter(p => selected.includes(p)) : [path];
    if (!selected.includes(path)) setSelected([path]);
    openMenu(e, imageItems(paths));
  }
  async function renamed(name: string, to: string) {
    setRenaming(null);
    if (!to || to === name) return;
    if (open === name) setOpen(to);
    if (!(name in project.brains)) {
      setPending(list => list.map(n => (n === name ? to : n)));
      return;
    }
    await run({ op: 'rename', brain: name, to });
  }

  function toggle(name: string) {
    setOpen(o => (o === name ? null : name));
    if (details !== name) setDetails(null);
  }

  const actions: ThumbActions = { onPick: pick, onGrab: grabImages, onLook: setInspect, onMenu: imageMenu };
  const empty = !names.length && !unsorted.length;
  const converting = conversionLine(view.conversion);
  const closeMenu = useCallback(() => setMenu(null), []);

  return (
    <div className="brains" ref={scope}
      onPointerMove={e => { images.events.onPointerMove(e); brainDrag.events.onPointerMove(e); }}
      onPointerUp={e => { images.events.onPointerUp(e); brainDrag.events.onPointerUp(e); }}
      onPointerCancel={() => { images.events.onPointerCancel(); brainDrag.events.onPointerCancel(); }}
      onLostPointerCapture={() => { images.events.onLostPointerCapture(); brainDrag.events.onLostPointerCapture(); }}
      onClickCapture={e => { images.events.onClickCapture(e); brainDrag.events.onClickCapture(e); }}
      onPointerDownCapture={() => { images.events.onPointerDownCapture(); brainDrag.events.onPointerDownCapture(); }}>
      {images.badge}
      {brainDrag.badge}
      {box && createPortal(<div className="marquee" style={{ left: box.x, top: box.y, width: box.w, height: box.h }} />, document.body)}
      {empty ? (
        <div className="empty-images">
          <SlideStack />
          <h2>Add section images</h2>
          <p>Choose image files, slides, QuPath projects or a folder. Your files are not moved or changed; slides are converted into the project folder.</p>
          <div className="empty-actions">{adders('button primary')}</div>
        </div>
      ) : (
        <div className="brains-bar">{adders('button')}</div>
      )}
      {converting && <p className={'said converting' + (converting.bad ? ' bad' : '')} aria-live="polite">{converting.text}</p>}
      {unreached && <p className="said bad" role="alert">{unreached}</p>}
      <LayoutGroup>
        <AnimatePresence initial={false}>
          {unsorted.length > 0 && (
            <motion.section key="tray" layout="position" className={'tray' + (images.over?.to === 'unsorted' ? ' over' : '')} data-tray
              initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, scale: 0.98 }}
              transition={{ duration: DUR.enter, ease: EASE_OUT }}>
              <header className="tray-head">
                <h2>Unsorted</h2>
                <span className="brain-count">{plural(unsorted.length, 'image')}</span>
                <button type="button" className="button small" onClick={() => setGrouping(true)}>Make brains…</button>
              </header>
              <FitGrid paths={unsorted} room={TRAY_ROOM} view={view} rows={rows} selected={selected} marked={marked} drop={null} actions={actions} />
              <p className="tray-hint">{names.length
                ? 'Drag images onto a brain. Right-click for more.'
                : 'Choose New brain and drag images into it, or choose Make brains to group them by folder or file name.'}</p>
            </motion.section>
          )}
        </AnimatePresence>
        <div className="brain-list">
          <AnimatePresence initial={false}>
            {names.map(name => (
              <BrainRow key={name} name={name} images={order[name]} rows={rows} view={view} open={open === name || peek === name}
                details={details === name && open === name} renaming={renaming === name}
                selected={selected} marked={marked}
                over={hover === name || brainDrag.over === name}
                drop={images.over?.to === 'brain' && images.over.brain === name && !images.over.row ? images.over.index : null}
                actions={actions} run={run} items={brainItems(name)} adding={choosing}
                onToggle={toggle} onGrab={grabBrain}
                onRename={n => setRenaming(n)}
                onRenamed={to => renamed(name, to)}
                onMenu={e => openMenu(e, brainItems(name))}
                onAdd={() => addInto(name)} />
            ))}
            {images.dragging && (
              <motion.div key="new-brain" className={'new-brain-zone' + (images.over?.to === 'new' ? ' over' : '')}
                initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 52 }} exit={{ opacity: 0, height: 0 }}
                transition={{ duration: DUR.quick, ease: EASE_OUT }}>
                <Icon name="plus" size={15} />New brain
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </LayoutGroup>
      <div className="action-dock">
        <AnimatePresence>
          {selected.length > 0 && !images.dragging && (
            <motion.div className="action-bar" initial={{ opacity: 0, y: 14, scale: 0.97 }} animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 10, scale: 0.98 }} transition={{ duration: DUR.quick, ease: EASE_OUT }}>
              <span className="selection-count">{selected.length} selected</span>
              <span className="selection-hint">Right-click for options</span>
              <button type="button" className="action-close" aria-label="Clear selection" onClick={() => setSelected([])}><Icon name="close" size={15} /></button>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
      {menu && <ContextMenu x={menu.x} y={menu.y} items={menu.items} onClose={closeMenu} />}
      {removingBrain && (
        <Dialog className="remove-brain" title="Remove brain" onClose={() => setRemovingBrain(null)}>
          <header className="sheet-head">
            <h2 className="sheet-title">Remove {removingBrain}?</h2>
            <p className="lead">Its images can go back to Unsorted or leave the project. Your files on disk are not deleted.</p>
          </header>
          <footer className="sheet-foot">
            <button className="button quiet" onClick={() => setRemovingBrain(null)}>Cancel</button>
            <button className="button" onClick={() => { run({ op: 'unsort', images: order[removingBrain] ?? [] }); setRemovingBrain(null); }}>Keep images in Unsorted</button>
            <button className="button primary" onClick={() => { run({ op: 'remove', images: order[removingBrain] ?? [] }); setRemovingBrain(null); }}>Remove images too</button>
          </footer>
        </Dialog>
      )}
      {inspect && (
        <Dialog className="image-preview" title={fileName(inspect)} onClose={() => setInspect(null)}>
          <header className="sheet-head"><h2 className="sheet-title">{fileName(inspect)}</h2></header>
          <img src={thumbUrl(view.index, inspect, 640)} alt={fileName(inspect)} />
          <footer className="sheet-foot">
            <span className="path">{inspect}</span>
            <button type="button" className="button" onClick={() => setInspect(null)}>Close</button>
          </footer>
        </Dialog>
      )}
      {grouping && (
        <Dialog title="Make brains" className="make-brains" onClose={() => setGrouping(false)}>
          <GroupImages paths={unsorted} close={() => setGrouping(false)} />
        </Dialog>
      )}
    </div>
  );
}

function BrainRow({ name, images, rows, view, open, details, renaming, selected, marked, over, drop, actions, run, items, adding, onToggle, onGrab, onRename, onRenamed, onMenu, onAdd }: {
  name: string; images: string[]; rows: Record<string, ImageRow>; view: ProjectView; open: boolean; details: boolean; renaming: boolean;
  selected: string[]; marked: Record<string, number>; over: boolean; drop: number | null; actions: ThumbActions; run: Run;
  items: MenuItem[]; adding: boolean;
  onToggle: (name: string) => void; onGrab: (e: PointerEvent, name: string) => void; onRename: (name: string) => void;
  onRenamed: (to: string) => void; onMenu: (e: MouseEvent) => void; onAdd: () => void;
}) {
  const brain = view.project!.brains[name];
  const changed = isMarked(marked, 'brain', name) || isMarked(marked, 'order', name) || isMarked(marked, 'facts', name);
  const missing = images.filter(p => rows[p] && !rows[p].exists).length;
  const chosenHere = images.filter(p => selected.includes(p)).length;
  const own = ownSettings(brain);
  return (
    <motion.section layout="position" data-brain={name}
      className={'brain-row' + (open ? ' open' : '') + (over ? ' over' : '') + (changed ? ' marked' : '')}
      initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, scale: 0.98 }}
      transition={{ duration: DUR.enter, ease: EASE_OUT }}>
      <header className="brain-row-head" data-head onPointerDown={e => onGrab(e, name)} onContextMenu={onMenu}
        onClick={e => { if (e.detail <= 1) onToggle(name); }}>
        <span className="disclosure" aria-hidden="true"><Icon name="right" size={15} /></span>
        <div className="brain-title">
          {renaming
            ? <RenameField name={name} onDone={onRenamed} />
            : <button type="button" className="brain-name" aria-expanded={open}
              onDoubleClick={e => { e.stopPropagation(); onRename(name); }}
              onClick={e => { e.stopPropagation(); if (e.detail <= 1) onToggle(name); }}>{name}</button>}
          <span className="brain-count">
            {chosenHere ? `${chosenHere} of ${images.length} selected` : plural(images.length, 'section')}
            {missing > 0 && <span className="bad-word"> · {missing} missing</span>}
            {own && ` · ${own}`}
          </span>
        </div>
        {open ? <span className="spacer" /> : <Filmstrip images={images} index={view.index} selected={selected} />}
        <AnimatePresence>
          {changed && (
            <motion.span className="agent-tag" initial={{ opacity: 0, x: -4 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0 }} transition={{ duration: DUR.quick }}>
              Updated by your agent
            </motion.span>
          )}
        </AnimatePresence>
        <Menu label={`More for ${name}`} className="row-menu" items={items}><Icon name="more" /></Menu>
      </header>
      <AnimatePresence initial={false}>
        {details && <BrainDetails key="details" name={name} view={view} run={run} />}
      </AnimatePresence>
      {open && (
        <div className="brain-body">
          {images.length ? <>
            <FitGrid name={name} paths={images} room={BRAIN_ROOM} view={view} rows={rows} selected={selected} marked={marked} drop={drop} actions={actions} numbered />
            {brain && <BrainNotes name={name} notes={brain.notes} run={run} />}
          </> : <div className="brain-empty">
            Drag images here, or
            <button type="button" className="button small" disabled={adding} onClick={onAdd}><Icon name="plus" size={14} />Add images</button>
          </div>}
        </div>
      )}
    </motion.section>
  );
}

function FitGrid({ name, paths, room, view, rows, selected, marked, drop, actions, numbered = false }: {
  name?: string; paths: string[]; room: number; view: ProjectView; rows: Record<string, ImageRow>; selected: string[];
  marked: Record<string, number>; drop: number | null; actions: ThumbActions; numbered?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const width = useWidth(ref);
  const { cols, edge } = fit(width, paths.length, room);
  return (
    <div ref={ref} className={'fit-grid' + (drop !== null ? ' dropping' : '')} data-grid={name}
      style={{ gridTemplateColumns: `repeat(${cols}, ${Math.floor(edge)}px)` }}>
      {paths.map((path, i) => (
        <Thumb key={path} path={path} index={view.index} n={numbered ? i + 1 : null} row={rows[path]}
          selected={selected.includes(path)} fresh={isMarked(marked, 'image', path)}
          before={drop === i} after={drop === paths.length && i === paths.length - 1} {...actions} />
      ))}
    </div>
  );
}

const Filmstrip = memo(function Filmstrip({ images, index, selected }: { images: string[]; index: number; selected: string[] }) {
  return (
    <div className="filmstrip" aria-hidden="true">
      {images.map(path => (
        <motion.span key={path} layoutId={path} transition={LAYOUT_SPRING} className={'strip-tile' + (selected.includes(path) ? ' selected' : '')}>
          <img src={thumbUrl(index, path, THUMB_EDGE)} alt="" loading="lazy" decoding="async" draggable={false} />
        </motion.span>
      ))}
    </div>
  );
});

const Thumb = memo(function Thumb({ path, index, n, row, selected, fresh, before, after, onPick, onGrab, onLook, onMenu }: {
  path: string; index: number; n: number | null; row?: ImageRow; selected: boolean; fresh: boolean; before: boolean; after: boolean;
} & ThumbActions) {
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  const missing = row && !row.exists;
  return (
    <motion.figure layoutId={path} transition={LAYOUT_SPRING} data-thumb data-path={path}
      className={'thumb' + (selected ? ' selected' : '') + (fresh ? ' fresh' : '') + (before ? ' drop-before' : '') + (after ? ' drop-after' : '')}>
      <button type="button" className="thumb-hit" onPointerDown={e => onGrab(e, path)} onClick={e => onPick(e, path)}
        onContextMenu={e => onMenu(e, path)}
        onDoubleClick={() => onLook(path)} title={row?.section ?? fileName(path)} aria-label={fileName(path)} aria-pressed={selected}>
        <span className="thumb-picture">
          {missing || failed
            ? <span className="thumb-missing">{missing ? 'Missing' : 'Unreadable'}</span>
            : <img src={thumbUrl(index, path, THUMB_EDGE)} alt="" loading="lazy" decoding="async" draggable={false}
              className={loaded ? 'ready' : ''} onLoad={() => setLoaded(true)} onError={() => setFailed(true)} />}
          {n !== null && <span className="thumb-n">{n}</span>}
        </span>
      </button>
    </motion.figure>
  );
});

function DragStack({ items, index, over }: { items: string[]; index: number; over: Drop | null }) {
  const shown = items.slice(0, 3);
  return (
    <div className={'drag-stack' + (over ? ' over' : '')}>
      {shown.map((path, i) => (
        <img key={path} src={thumbUrl(index, path, THUMB_EDGE)} alt="" style={{ rotate: `${(i - (shown.length - 1) / 2) * 7}deg` }} />
      ))}
      <span className="drag-badge">{items.length}</span>
    </div>
  );
}

function RenameField({ name, onDone }: { name: string; onDone: (to: string) => void }) {
  const [value, setValue] = useState(name);
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => { ref.current?.select(); }, []);
  return (
    <input ref={ref} className="input brain-rename" value={value} aria-label="Brain name" spellCheck={false}
      onClick={e => e.stopPropagation()}
      onChange={e => setValue(e.target.value)}
      onBlur={() => onDone(value.trim())}
      onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur(); if (e.key === 'Escape') onDone(name); }} />
  );
}

function BrainNotes({ name, notes, run }: { name: string; notes: string; run: Run }) {
  const [value, setValue] = useState(notes);
  const [focused, setFocused] = useState(false);
  useEffect(() => { if (!focused) setValue(notes); }, [notes, focused]);
  return (
    <textarea className="brain-notes" rows={1} value={value} spellCheck
      aria-label={`Notes for ${name}`} placeholder="Notes for this brain, e.g. sections 8 and 9 are torn"
      onFocus={() => setFocused(true)}
      onChange={e => setValue(e.target.value)}
      onBlur={() => { setFocused(false); if (value !== notes) run({ op: 'facts', brain: name, facts: { notes: value } }); }} />
  );
}
