import { useEffect, useRef, useState, type ReactNode } from 'react';
import { browse, displayPath, edit, fileName, useProjects, type Listing } from '../../data/projects';
import { Tick } from '../../ui/controls';
import './browse.css';

type BrowserProps = { title: string; start: string; onClose: () => void } & (
  | { mode: 'images'; action?: never; onPick?: never }
  | { mode: 'folder' | 'cells'; action: string; onPick: (paths: string[]) => void }
);

export function Dialog({ title, onClose, className, children }: {
  title: string; onClose: () => void; className: string; children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = ref.current!;
    node.showModal();
    return () => node.close();
  }, []);
  return (
    <dialog ref={ref} className={'sheet ' + className} aria-label={title}
      onCancel={e => { e.preventDefault(); onClose(); }}
      onMouseDown={e => {
        if (e.target !== e.currentTarget) return;
        const box = e.currentTarget.getBoundingClientRect();
        if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) onClose();
      }}>
      {children}
    </dialog>
  );
}

export function Browser({ mode, title, action, start, onPick, onClose }: BrowserProps) {
  const home = useProjects(s => s.home);
  const [listing, setListing] = useState<Listing | null>(null);
  const [typed, setTyped] = useState(start);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [chosen, setChosen] = useState<Record<string, 'folder' | 'image'>>({});
  const [adding, setAdding] = useState(false);
  const [table, setTable] = useState<string | null>(null);
  const asked = useRef(0);

  async function go(path: string) {
    const n = ++asked.current;
    setLoading(true);
    setTyped(path);
    setError('');
    try {
      const next = await browse(path);
      if (n !== asked.current) return;
      setListing(next);
      setTyped(next.path);
      setTable(null);
    } catch (e) {
      if (n === asked.current) setError((e as Error).message);
    } finally {
      if (n === asked.current) setLoading(false);
    }
  }
  useEffect(() => { go(start); }, []);
  const pending = loading || !listing || typed !== listing.path || !!error;
  const picked = Object.keys(chosen);
  const pick = (paths: string[], kind: 'folder' | 'image', checked: boolean) => {
    setChosen(current => {
      const next = { ...current };
      for (const path of paths) {
        if (checked) next[path] = kind;
        else delete next[path];
      }
      return next;
    });
  };
  async function add() {
    setAdding(true);
    const failure = await edit({ op: 'add', paths: picked, group: 'unsorted' });
    setAdding(false);
    if (failure) setError(failure);
    else onClose();
  }
  const images = mode === 'images' ? listing?.images ?? [] : [];
  const tables = mode === 'cells' ? listing?.tables ?? [] : [];
  const all = images.every(i => chosen[i.path]);
  const folders = picked.filter(p => chosen[p] === 'folder').length;
  const files = picked.length - folders;
  const summary = mode === 'images'
    ? [files && `${files} image${files === 1 ? '' : 's'}`, folders && `${folders} folder${folders === 1 ? '' : 's'}`].filter(Boolean).join(' and ') || 'Select images or folders'
    : table ? fileName(table) : displayPath(typed, home);
  return (
    <Dialog title={title} className="browser" onClose={onClose}>
      <>
        <header className="sheet-head">
          <h2 className="sheet-title">{title}</h2>
          <div className="browser-where">
            <button type="button" className="icon-button" aria-label="Up one folder" disabled={!listing?.parent} onClick={() => listing?.parent && go(listing.parent)}>
              <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 12.5V3.5M4 7.5l4-4 4 4" /></svg>
            </button>
            <input className="input path" value={typed} spellCheck={false} aria-label="Folder" autoFocus
              onFocus={e => e.target.select()} onChange={e => {
                asked.current++;
                setLoading(false);
                setTyped(e.target.value);
                setError('');
              }} onKeyDown={e => {
                if (e.key === 'Enter') { e.preventDefault(); go(typed); }
              }} />
            <button type="button" className="button" disabled={loading} onClick={() => go(typed)}>Go</button>
          </div>
        </header>
        <div className="browser-body">
          <nav className="browser-places" aria-label="Places">
            {(listing?.roots ?? [home]).map(path => (
              <button key={path} type="button" className={'place' + (listing?.path === path ? ' on' : '')}
                onClick={() => go(path)}>{path === home ? 'Home' : path}</button>
            ))}
          </nav>
          <div key={listing?.path} className="browser-list" aria-busy={loading}>
            {error ? <p role="alert" className="said bad">{error}</p>
              : loading ? <p className="browser-empty">Opening folder…</p>
              : pending ? <p className="browser-empty">Press Enter to open this folder.</p>
              : <>
                {!listing.folders.length && !images.length && !tables.length &&
                  <p className="browser-empty">No matching items in this folder.</p>}
                {listing.folders.map(f => (
                  <div key={f.path} className={'entry-row folder' + (chosen[f.path] ? ' picked' : '')}>
                    {mode === 'images' && <PickBox on={!!chosen[f.path]} onChange={() => pick([f.path], 'folder', !chosen[f.path])} label={`Select images in ${f.name}`} />}
                    <button type="button" className="entry-open" onClick={() => go(f.path)}>
                      <FolderGlyph /><span className="entry-name">{f.name}</span><span className="entry-go" aria-hidden="true" />
                    </button>
                  </div>
                ))}
                {tables.map(t => (
                  <button key={t.path} type="button" aria-pressed={table === t.path}
                    className={'entry-row table' + (table === t.path ? ' picked' : '')}
                    onClick={() => setTable(table === t.path ? null : t.path)}>
                    <TableGlyph /><span className="entry-name">{t.name}</span>
                  </button>
                ))}
                {images.length > 0 && <div className="entry-group">
                  <span>{images.length} image{images.length === 1 ? '' : 's'}</span>
                  <button type="button" className="link" onClick={() => pick(images.map(i => i.path), 'image', !all)}>
                    {all ? 'Deselect all' : 'Select all'}
                  </button>
                </div>}
                {images.map(i => (
                  <label key={i.path} className={'entry-row image' + (chosen[i.path] ? ' picked' : '')}>
                    <input type="checkbox" className="native" checked={!!chosen[i.path]} onChange={e => pick([i.path], 'image', e.target.checked)} />
                    <Tick /><ImageGlyph /><span className="entry-name">{i.name}</span>
                  </label>
                ))}
                {listing.more && <p className="browser-empty">Only the first part of this folder is shown.</p>}
              </>}
          </div>
        </div>
        <footer className="sheet-foot">
          <span className="sheet-summary" title={summary}>{summary}</span>
          {!!picked.length && <button type="button" className="link" onClick={() => setChosen({})}>Clear all</button>}
          <button type="button" className="button quiet" onClick={onClose}>Cancel</button>
          <button type="button" className="button primary"
            disabled={pending || adding || (mode === 'images' && !picked.length)}
            onClick={() => mode === 'images' ? add() : onPick([table ?? listing!.path])}>
            {mode === 'images' ? 'Add' : mode === 'cells' && table ? 'Use this table' : action}
          </button>
        </footer>
      </>
    </Dialog>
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
  return open ? children : null;
}
