import { AnimatePresence, motion } from 'motion/react';
import { memo, useEffect, useMemo, useRef, useState, type DragEvent, type MouseEvent } from 'react';
import { edit, fileName, isMarked, naturalCompare, stem, thumbUrl, useProjects, type EditOp, type ImageRow, type ProjectView } from '../../data/projects';
import { Select } from '../../ui/controls';
import { DUR, EASE_OUT, LAYOUT_SPRING } from '../../ui/motion';
import { Browser, Sheet } from '../browse/Browser';
import { BrainDetails } from './BrainDetails';

const THUMB_EDGE = 220;
const DRAG_TYPE = 'application/x-langslice-images';

type Drop = { brain: string; index: number } | { brain: null; index: 0 };

function freeName(taken: string[], base = 'Brain') {
  for (let n = 1; ; n++) if (!taken.includes(`${base} ${n}`)) return `${base} ${n}`;
}

function insertAt(list: string[], moving: string[], index: number) {
  const kept = list.filter(p => !moving.includes(p));
  const before = list.slice(0, index).filter(p => !moving.includes(p)).length;
  return [...kept.slice(0, before), ...moving, ...kept.slice(before)];
}

export function Brains({ view, home }: { view: ProjectView; home: string }) {
  const project = view.project!;
  const sections = view.sections ?? {};
  const marked = useProjects(s => s.marked);
  const [selected, setSelected] = useState<string[]>([]);
  const [anchor, setAnchor] = useState<string | null>(null);
  const [drop, setDrop] = useState<Drop | null>(null);
  const [local, setLocal] = useState<{ version: number; brains: Record<string, string[]> } | null>(null);
  const [adding, setAdding] = useState(false);
  const [said, setSaid] = useState('');
  const dragging = useRef<string[]>([]);

  const order = useMemo(() => {
    const base: Record<string, string[]> = Object.fromEntries(Object.entries(project.brains).map(([name, b]) => [name, b.images]));
    return local && local.version === view.version ? { ...base, ...local.brains } : base;
  }, [project, local, view.version]);
  const rows = useMemo(() => {
    const byPath: Record<string, ImageRow> = {};
    for (const list of Object.values(sections)) for (const row of list) byPath[row.path] = row;
    return byPath;
  }, [sections]);
  const names = Object.keys(order).filter(name => order[name].length);
  const all = names.flatMap(name => order[name]);

  useEffect(() => { setSelected(s => s.filter(p => all.includes(p))); }, [view.version]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest('input, textarea, select')) return;
      if (e.key === 'Escape') setSelected([]);
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, []);

  async function run(...ops: EditOp[]) {
    const error = await edit(...ops);
    setSaid(error);
    if (error) setLocal(null);
  }

  function pick(e: MouseEvent, path: string) {
    if (e.shiftKey && anchor) {
      const a = all.indexOf(anchor), b = all.indexOf(path);
      const span = all.slice(Math.min(a, b), Math.max(a, b) + 1);
      setSelected(s => [...new Set([...s, ...span])]);
      return;
    }
    setAnchor(path);
    if (e.metaKey || e.ctrlKey) setSelected(s => (s.includes(path) ? s.filter(p => p !== path) : [...s, path]));
    else setSelected(s => (s.length === 1 && s[0] === path ? [] : [path]));
  }

  function startDrag(e: DragEvent, path: string) {
    const moving = selected.includes(path) ? all.filter(p => selected.includes(p)) : [path];
    if (!selected.includes(path)) setSelected([path]);
    dragging.current = moving;
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData(DRAG_TYPE, JSON.stringify(moving));
    e.dataTransfer.setData('text/plain', moving.map(fileName).join('\n'));
  }

  function overGrid(e: DragEvent<HTMLDivElement>, brain: string) {
    if (!dragging.current.length) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    const tiles = [...e.currentTarget.querySelectorAll<HTMLElement>('[data-thumb]')];
    let index = tiles.length;
    for (let i = 0; i < tiles.length; i++) {
      const r = tiles[i].getBoundingClientRect();
      if (e.clientY < r.bottom && (e.clientY < r.top || e.clientX < r.left + r.width / 2)) { index = i; break; }
    }
    if (!drop || drop.brain !== brain || drop.index !== index) setDrop({ brain, index });
  }

  function dropOn(brain: string | null, index: number) {
    const moving = dragging.current;
    dragging.current = [];
    setDrop(null);
    if (!moving.length) return;
    if (brain === null) {
      const to = freeName(Object.keys(project.brains));
      setLocal({ version: view.version, brains: { ...Object.fromEntries(names.map(n => [n, order[n].filter(p => !moving.includes(p))])), [to]: moving } });
      run({ op: 'move', images: moving, to });
      return;
    }
    const target = order[brain];
    const next = insertAt(target, moving, index);
    const from = names.filter(n => n !== brain && order[n].some(p => moving.includes(p)));
    setLocal({
      version: view.version,
      brains: { ...Object.fromEntries(from.map(n => [n, order[n].filter(p => !moving.includes(p))])), [brain]: next },
    });
    if (!from.length) {
      if (next.join('\n') !== target.join('\n')) run({ op: 'order', brain, images: next });
      return;
    }
    run({ op: 'move', images: moving, to: brain }, { op: 'order', brain, images: next });
  }

  const selectedBrains = names.filter(n => order[n].some(p => selected.includes(p)));
  const one = selected.length === 1 ? selected[0] : null;
  const oneBrain = one ? names.find(n => order[n].includes(one)) ?? null : null;
  const canSplit = one !== null && oneBrain !== null && order[oneBrain][0] !== one;

  return (
    <div className="brains">
      <div className="brains-bar">
        <button type="button" className="button primary" onClick={() => setAdding(true)}>Add images…</button>
        <p className="help brains-hint">
          {names.length
            ? 'Drag images to reorder them or to move them to another brain. Click to select, Shift or Ctrl to select more.'
            : 'Pick image files or whole folders, from anywhere. LangSlice groups them into brains by name and folder; nothing is copied or moved.'}
        </p>
      </div>
      <AnimatePresence>
        {selected.length > 0 && (
          <motion.div className="selection-bar" initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }}
            transition={{ duration: DUR.quick, ease: EASE_OUT }}>
            <span className="selection-count">{selected.length} selected</span>
            <Select value="" aria-label="Move the selected images to a brain" onChange={e => {
              const to = e.target.value === '\u0000new' ? freeName(Object.keys(project.brains)) : e.target.value;
              if (to) run({ op: 'move', images: all.filter(p => selected.includes(p)), to });
            }}>
              <option value="">Move to…</option>
              {names.filter(n => !(selectedBrains.length === 1 && selectedBrains[0] === n)).map(n => <option key={n} value={n}>{n}</option>)}
              <option value={'\u0000new'}>A new brain</option>
            </Select>
            {canSplit && oneBrain && (
              <button type="button" className="button" onClick={() => run({ op: 'split', brain: oneBrain, from: one!, to: freeName(Object.keys(project.brains), oneBrain) })}>
                Split brain here
              </button>
            )}
            <button type="button" className="button" onClick={() => { run({ op: 'remove', images: selected }); setSelected([]); }}>Remove from project</button>
            <button type="button" className="button quiet" onClick={() => setSelected([])}>Clear</button>
          </motion.div>
        )}
      </AnimatePresence>
      {said && <p className="said bad">{said}</p>}
      <motion.div className="brain-cards" layout>
        <AnimatePresence initial={false}>
          {names.map(name => (
            <BrainCard key={name} name={name} images={order[name]} rows={rows} view={view} home={home}
              others={names.filter(n => n !== name)}
              selected={selected} marked={isMarked(marked, 'brain', name) || isMarked(marked, 'order', name) || isMarked(marked, 'facts', name)}
              markedImages={marked} drop={drop && drop.brain === name ? drop.index : null}
              onPick={pick} onDragStart={startDrag} onDragOver={e => overGrid(e, name)}
              onDragLeave={() => setDrop(d => (d && d.brain === name ? null : d))}
              onDrop={() => dropOn(name, drop && drop.brain === name ? drop.index : order[name].length)}
              onDragEnd={() => { dragging.current = []; setDrop(null); }}
              run={run} />
          ))}
        </AnimatePresence>
        {names.length > 0 && (
          <div className={'new-brain-zone' + (drop && drop.brain === null ? ' over' : '')}
            onDragOver={e => { if (dragging.current.length) { e.preventDefault(); if (!drop || drop.brain !== null) setDrop({ brain: null, index: 0 }); } }}
            onDragLeave={() => setDrop(d => (d && d.brain === null ? null : d))}
            onDrop={e => { e.preventDefault(); dropOn(null, 0); }}>
            Drop images here to start a new brain
          </div>
        )}
      </motion.div>
      <Sheet open={adding}>
        <Browser mode="images" title="Add images" action="Add to the project" start={home}
          onClose={() => setAdding(false)}
          onPick={paths => { setAdding(false); run({ op: 'add', paths }); }} />
      </Sheet>
    </div>
  );
}

function BrainCard({ name, images, rows, view, home, others, selected, marked, markedImages, drop, onPick, onDragStart, onDragOver, onDragLeave, onDrop, onDragEnd, run }: {
  name: string; images: string[]; rows: Record<string, ImageRow>; view: ProjectView; home: string; others: string[];
  selected: string[]; marked: boolean; markedImages: Record<string, number>; drop: number | null;
  onPick: (e: MouseEvent, path: string) => void; onDragStart: (e: DragEvent, path: string) => void;
  onDragOver: (e: DragEvent<HTMLDivElement>) => void; onDragLeave: () => void; onDrop: () => void; onDragEnd: () => void;
  run: (...ops: EditOp[]) => Promise<void>;
}) {
  const [renaming, setRenaming] = useState(false);
  const [details, setDetails] = useState(false);
  const brain = view.project!.brains[name];
  const notes = brain?.notes ?? '';
  const missing = images.filter(p => rows[p] && !rows[p].exists).length;
  const sorted = [...images].sort((a, b) => naturalCompare(fileName(a), fileName(b)));
  const isSorted = sorted.join('\n') === images.join('\n');
  return (
    <motion.section className={'brain-card' + (marked ? ' marked' : '')} layout="position"
      initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, scale: 0.98 }}
      transition={{ duration: DUR.enter, ease: EASE_OUT }}>
      <header className="brain-head">
        {renaming
          ? <RenameField name={name} onDone={async to => { setRenaming(false); if (to && to !== name) await run({ op: 'rename', brain: name, to }); }} />
          : <button type="button" className="brain-name" title="Rename" onClick={() => setRenaming(true)}>{name}</button>}
        <span className="brain-count">{images.length} section{images.length === 1 ? '' : 's'}{missing ? <span className="bad-word"> · {missing} missing</span> : null}</span>
        <AnimatePresence>
          {marked && (
            <motion.span className="agent-tag" initial={{ opacity: 0, x: -4 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0 }} transition={{ duration: DUR.quick }}>
              Updated by your agent
            </motion.span>
          )}
        </AnimatePresence>
        <div className="brain-actions">
          <button type="button" className="text-button" disabled={isSorted} onClick={() => run({ op: 'order', brain: name, images: sorted })}>Sort by name</button>
          <button type="button" className="text-button" disabled={images.length < 2} onClick={() => run({ op: 'order', brain: name, images: [...images].reverse() })}>Reverse</button>
          {others.length > 0 && (
            <Select className="menu-select" value="" aria-label={`Merge ${name} into another brain`}
              onChange={e => { if (e.target.value) run({ op: 'merge', brains: [name], into: e.target.value }); }}>
              <option value="">Merge into…</option>
              {others.map(n => <option key={n} value={n}>{n}</option>)}
            </Select>
          )}
          <button type="button" className={'text-button' + (details ? ' on' : '')} aria-expanded={details} onClick={() => setDetails(d => !d)}>Details</button>
        </div>
      </header>
      <AnimatePresence initial={false}>
        {details && <BrainDetails key="details" name={name} view={view} run={run} />}
      </AnimatePresence>
      <div className={'thumbs' + (drop !== null ? ' dropping' : '')} onDragOver={onDragOver} onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget as Node)) onDragLeave(); }}
        onDrop={e => { e.preventDefault(); onDrop(); }}>
        {images.map((path, i) => (
          <Thumb key={path} path={path} index={view.index} n={i + 1} row={rows[path]} selected={selected.includes(path)}
            fresh={isMarked(markedImages, 'image', path)} before={drop === i} after={drop === images.length && i === images.length - 1}
            onPick={onPick} onDragStart={onDragStart} onDragEnd={onDragEnd} home={home} />
        ))}
      </div>
      <BrainNotes name={name} notes={notes} run={run} />
    </motion.section>
  );
}

const Thumb = memo(function Thumb({ path, index, n, row, selected, fresh, before, after, onPick, onDragStart, onDragEnd }: {
  path: string; index: number; n: number; row?: ImageRow; selected: boolean; fresh: boolean; before: boolean; after: boolean; home: string;
  onPick: (e: MouseEvent, path: string) => void; onDragStart: (e: DragEvent, path: string) => void; onDragEnd: () => void;
}) {
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  const missing = row && !row.exists;
  return (
    <motion.figure className={'thumb' + (selected ? ' selected' : '') + (fresh ? ' fresh' : '') + (before ? ' drop-before' : '') + (after ? ' drop-after' : '')}
      layout transition={LAYOUT_SPRING} data-thumb>
      <div className="thumb-hit" draggable onDragStart={e => onDragStart(e, path)} onDragEnd={onDragEnd}
        onClick={e => onPick(e, path)} title={path} role="option" aria-selected={selected}>
        <div className="thumb-picture">
          {missing || failed
            ? <span className="thumb-missing">{missing ? 'Missing' : 'Unreadable'}</span>
            : <img src={thumbUrl(index, path, THUMB_EDGE)} alt="" loading="lazy" decoding="async" draggable={false}
                className={loaded ? 'ready' : ''} onLoad={() => setLoaded(true)} onError={() => setFailed(true)} />}
          <span className="thumb-n">{n}</span>
        </div>
        <figcaption className="thumb-name">{row?.section ? stem(row.section) : stem(path)}</figcaption>
      </div>
    </motion.figure>
  );
});

function RenameField({ name, onDone }: { name: string; onDone: (to: string) => void }) {
  const [value, setValue] = useState(name);
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => { ref.current?.select(); }, []);
  return (
    <input ref={ref} className="input brain-rename" value={value} aria-label="Brain name" spellCheck={false}
      onChange={e => setValue(e.target.value)}
      onBlur={() => onDone(value.trim())}
      onKeyDown={e => { if (e.key === 'Enter') onDone(value.trim()); if (e.key === 'Escape') onDone(name); }} />
  );
}

function BrainNotes({ name, notes, run }: { name: string; notes: string; run: (...ops: EditOp[]) => Promise<void> }) {
  const [value, setValue] = useState(notes);
  const [focused, setFocused] = useState(false);
  useEffect(() => { if (!focused) setValue(notes); }, [notes, focused]);
  return (
    <textarea className="brain-notes" rows={1} value={value} spellCheck
      placeholder="Notes on this brain, e.g. DAPI and cFos · left hemisphere nicked with a blade · sections 8 and 9 torn · the cFos cell table is in µm"
      onFocus={() => setFocused(true)}
      onChange={e => setValue(e.target.value)}
      onBlur={() => { setFocused(false); if (value !== notes) run({ op: 'facts', brain: name, facts: { notes: value } }); }} />
  );
}
