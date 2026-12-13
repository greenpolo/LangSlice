import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { browse, displayPath, fileName, useProjects, type Listing } from '../../data/projects';
import { Tick } from '../../ui/controls';
import { DUR, EASE_OUT } from '../../ui/motion';
import './browse.css';

type Mode = 'folder' | 'images' | 'cells';

export function Browser({ mode, title, action, start, onPick, onClose }: {
  mode: Mode; title: string; action: string; start: string;
  onPick: (paths: string[]) => void; onClose: () => void;
}) {
  const home = useProjects(s => s.home);
  const [listing, setListing] = useState<Listing | null>(null);
  const [typed, setTyped] = useState(start);
  const [error, setError] = useState('');
  const [chosen, setChosen] = useState<Record<string, 'folder' | 'image'>>({});
  const [table, setTable] = useState<string | null>(null);
  const picked = Object.keys(chosen);
  const asked = useRef(0);

  async function go(path: string) {
    const n = ++asked.current;
    try {
      const next = await browse(path);
      if (n !== asked.current) return;
      setListing(next);
      setTyped(next.path);
      setTable(null);
      setError('');
    } catch (e) {
      if (n === asked.current) setError(String((e as Error).message || e));
    }
  }
  useEffect(() => { go(start); }, []);
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [onClose]);

  const toggle = (path: string, kind: 'folder' | 'image') => setChosen(c => {
    const next = { ...c };
    if (next[path]) delete next[path];
    else next[path] = kind;
    return next;
  });
  const folders = picked.filter(p => chosen[p] === 'folder');
  const images = picked.length - folders.length;
  const summary = mode === 'cells'
    ? (table ? fileName(table) : 'Every section\'s cells in this folder, or one table')
    : mode === 'folder'
    ? (listing ? displayPath(listing.path, home) : '')
    : picked.length === 0
      ? 'Tick images or folders of images'
      : [images && `${images} image${images === 1 ? '' : 's'}`, folders.length && `${folders.length} folder${folders.length === 1 ? '' : 's'}`].filter(Boolean).join(' and ') + ' chosen';
  const allImages = listing?.images ?? [];
  const everyImage = allImages.length > 0 && allImages.every(i => chosen[i.path]);
  const places = useMemo(() => (listing?.roots ?? []).map(r => ({ path: r, name: r === home ? 'Home' : r })), [listing?.roots, home]);

  return (
    <motion.div className="sheet-scrim" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: DUR.quick }}
      onMouseDown={e => { if (e.target === e.currentTarget) onClose(); }}>
      <motion.div className="sheet browser" role="dialog" aria-label={title}
        initial={{ opacity: 0, scale: 0.97, y: 8 }} animate={{ opacity: 1, scale: 1, y: 0 }} exit={{ opacity: 0, scale: 0.98 }}
        transition={{ duration: DUR.enter, ease: EASE_OUT }}>
        <header className="sheet-head">
          <h2 className="sheet-title">{title}</h2>
          <form className="browser-where" onSubmit={e => { e.preventDefault(); go(typed); }}>
            <button type="button" className="icon-button" aria-label="Up one folder" disabled={!listing?.parent} onClick={() => listing?.parent && go(listing.parent)}>
              <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 12.5V3.5M4 7.5l4-4 4 4" /></svg>
            </button>
            <input className="input path" value={typed} spellCheck={false} onChange={e => setTyped(e.target.value)} aria-label="Folder" />
          </form>
        </header>
        <div className="browser-body">
          <nav className="browser-places" aria-label="Places">
            {places.map(p => (
              <button key={p.path} type="button" className={'place' + (listing?.path === p.path ? ' on' : '')} onClick={() => go(p.path)}>{p.name}</button>
            ))}
          </nav>
          <div className="browser-list" role="listbox" aria-multiselectable={mode === 'images'}>
            {error && <p className="said bad">{error}</p>}
            {listing && !listing.folders.length && !listing.images.length && !(mode === 'cells' && listing.tables.length) && <p className="browser-empty">This folder is empty.</p>}
            {listing?.folders.map(f => (
              <div key={f.path} className={'entry-row folder' + (chosen[f.path] ? ' picked' : '')} onDoubleClick={() => go(f.path)}>
                {mode === 'images' && <PickBox on={!!chosen[f.path]} onChange={() => toggle(f.path, 'folder')} label={`Add every image in ${f.name}`} />}
                <button type="button" className="entry-open" onClick={() => go(f.path)}>
                  <FolderGlyph />
                  <span className="entry-name">{f.name}</span>
                  <span className="entry-go" aria-hidden="true" />
                </button>
              </div>
            ))}
            {mode === 'images' && allImages.length > 0 && (
              <div className="entry-group">
                <span>{allImages.length} image{allImages.length === 1 ? '' : 's'} here</span>
                <button type="button" className="link" onClick={() => setChosen(c => {
                  const next = { ...c };
                  for (const i of allImages) { if (everyImage) delete next[i.path]; else next[i.path] = 'image'; }
                  return next;
                })}>
                  {everyImage ? 'Untick all' : 'Tick all'}
                </button>
              </div>
            )}
            {mode === 'cells' && listing?.tables.map(t => (
              <div key={t.path} className={'entry-row table' + (table === t.path ? ' picked' : '')} onClick={() => setTable(v => (v === t.path ? null : t.path))}
                onDoubleClick={() => onPick([t.path])}>
                <span className="entry-open"><TableGlyph /><span className="entry-name">{t.name}</span></span>
              </div>
            ))}
            {listing?.images.map(i => (
              <div key={i.path} className={'entry-row image' + (chosen[i.path] ? ' picked' : '') + (mode !== 'images' ? ' quiet' : '')}
                onClick={() => mode === 'images' && toggle(i.path, 'image')}>
                {mode === 'images' && <PickBox on={!!chosen[i.path]} onChange={() => toggle(i.path, 'image')} label={i.name} />}
                <span className="entry-open"><ImageGlyph /><span className="entry-name">{i.name}</span></span>
              </div>
            ))}
            {listing?.more && <p className="browser-empty">This folder holds more entries than are listed.</p>}
          </div>
        </div>
        <footer className="sheet-foot">
          <span className="sheet-summary">{summary}</span>
          <button type="button" className="button quiet" onClick={onClose}>Cancel</button>
          <button type="button" className="button primary"
            disabled={mode === 'images' ? picked.length === 0 : !listing}
            onClick={() => onPick(mode === 'images' ? picked : table ? [table] : listing ? [listing.path] : [])}>
            {mode === 'cells' ? (table ? 'Use this table' : 'Use this folder') : action}
          </button>
        </footer>
      </motion.div>
    </motion.div>
  );
}

function PickBox({ on, onChange, label }: { on: boolean; onChange: () => void; label: string }) {
  return (
    <label className="pick" onClick={e => e.stopPropagation()}>
      <input type="checkbox" className="native" checked={on} onChange={onChange} aria-label={label} />
      <Tick />
    </label>
  );
}

function FolderGlyph() {
  return <svg className="glyph" viewBox="0 0 16 16" aria-hidden="true"><path d="M1.5 4.5v8h13v-6.5h-6.5l-1.5-1.5z" /></svg>;
}

function TableGlyph() {
  return <svg className="glyph" viewBox="0 0 16 16" aria-hidden="true"><rect x="2" y="2.5" width="12" height="11" rx="1.5" /><path d="M2 6.5h12M2 10h12M6.5 2.5v11" /></svg>;
}

function ImageGlyph() {
  return <svg className="glyph" viewBox="0 0 16 16" aria-hidden="true"><rect x="2" y="2.5" width="12" height="11" rx="1.5" /><path d="M3 12l3.5-4 2.5 2.5 1.5-1.5 2.5 3" /></svg>;
}

export function Sheet({ open, children }: { open: boolean; children: React.ReactNode }) {
  return <AnimatePresence>{open && children}</AnimatePresence>;
}
