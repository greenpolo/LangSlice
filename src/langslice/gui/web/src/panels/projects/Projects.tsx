import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useId, useRef, useState } from 'react';
import { go } from '../../data/nav';
import { chooseProject, displayPath, joinPath, newProject, openProject, parentName, useProjects, type ProjectRow } from '../../data/projects';
import { DUR, EASE_OUT } from '../../ui/motion';
import { Browser, Sheet } from '../browse/Browser';
import './projects.css';

const LOCATION_KEY = 'langslice.projects.location';

function ago(seconds: number) {
  if (!seconds) return '';
  const s = Math.max(0, Date.now() / 1000 - seconds);
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  const days = Math.round(s / 86400);
  return days === 1 ? 'yesterday' : `${days} days ago`;
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;

export function Projects() {
  const list = useProjects(s => s.list);
  const home = useProjects(s => s.home);
  const [making, setMaking] = useState(false);
  const [opening, setOpening] = useState(false);
  const [said, setSaid] = useState('');
  const open = (row: ProjectRow) => {
    chooseProject(row.index);
    go({ tab: row.state === 'Running' || row.state === 'Finished' ? 'viewer' : 'start' });
  };
  const empty = list !== null && list.length === 0;
  return (
    <div className="page projects">
      <header className="projects-head">
        <div>
          <h1 className="hero-title">Projects</h1>
          <p className="lead">A project is one experiment: its brains, the agents that register them, and what they should do.</p>
        </div>
        <div className="projects-actions">
          <button type="button" className="button" onClick={() => setOpening(true)}>Open…</button>
          <button type="button" className="button primary" onClick={() => setMaking(m => !m)} aria-expanded={making}>New project</button>
        </div>
      </header>
      <AnimatePresence initial={false}>
        {making && <NewProject key="new" home={home} onDone={() => setMaking(false)} />}
      </AnimatePresence>
      {said && <p className="said bad">{said}</p>}
      {empty && !making && (
        <div className="projects-empty">
          <p className="empty-title">No projects yet</p>
          <p className="help">Make one for your next experiment, or open a folder that already holds one.</p>
        </div>
      )}
      {list && list.length > 0 && (
        <ul className="project-list" aria-label="Projects">
          {list.map((row, i) => (
            <motion.li key={row.folder} className="project-row" layout
              initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
              transition={{ duration: DUR.enter, ease: EASE_OUT, delay: Math.min(i, 8) * 0.03 }}>
              <button type="button" className="project-open" onClick={() => open(row)}>
                <span className="project-main">
                  <span className="project-name">{row.name}</span>
                  <span className="project-folder">{displayPath(row.folder, home)}</span>
                </span>
                <span className="project-counts">
                  <span>{plural(row.brains, 'brain')}</span>
                  <span>{plural(row.images, 'image')}</span>
                  <span>{plural(row.agents, 'agent')}</span>
                </span>
                <span className={'project-state state-' + row.state.toLowerCase().replace(/\s+/g, '-')}>
                  <i aria-hidden="true" />{row.state}
                </span>
                <span className="project-when">{ago(row.changed_at)}</span>
                <span className="project-chevron" aria-hidden="true" />
              </button>
            </motion.li>
          ))}
        </ul>
      )}
      <Sheet open={opening}>
        <Browser mode="folder" title="Open a project folder" action="Open" start={home}
          onClose={() => setOpening(false)}
          onPick={async ([folder]) => {
            setOpening(false);
            const error = await openProject(folder);
            setSaid(error);
            if (!error) go({ tab: 'start' });
          }} />
      </Sheet>
    </div>
  );
}

function NewProject({ home, onDone }: { home: string; onDone: () => void }) {
  const ids = useId();
  const [name, setName] = useState('');
  const [where, setWhere] = useState(() => {
    try { return localStorage.getItem(LOCATION_KEY) || ''; } catch { return ''; }
  });
  const [browsing, setBrowsing] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const nameRef = useRef<HTMLInputElement>(null);
  useEffect(() => { nameRef.current?.focus(); }, []);
  const location = where || home;
  const folder = name.trim() ? joinPath(location, name.trim()) : '';
  async function make() {
    if (!folder || busy) return;
    setBusy(true);
    const said = await newProject(folder, name.trim());
    setBusy(false);
    if (said) { setError(said); return; }
    try { localStorage.setItem(LOCATION_KEY, location); } catch { /* not kept */ }
    onDone();
    go({ tab: 'start' });
  }
  return (
    <motion.form className="new-project"
      initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }} exit={{ opacity: 0, height: 0 }}
      transition={{ duration: DUR.disclose, ease: EASE_OUT }}
      onSubmit={e => { e.preventDefault(); make(); }}>
      <div className="new-project-inner">
        <div className="field">
          <label className="label" htmlFor={`${ids}-name`}>Name</label>
          <input id={`${ids}-name`} ref={nameRef} className="input big" value={name} placeholder="Exp12 cFos"
            onChange={e => { setName(e.target.value); setError(''); }} autoComplete="off" spellCheck={false} />
        </div>
        <div className="field">
          <span className="label">Where</span>
          <div className="where-row">
            <span className="where-path" title={location}>{displayPath(location, home) || '…'}</span>
            <button type="button" className="button" onClick={() => setBrowsing(true)}>Choose…</button>
          </div>
        </div>
        <p className="help new-project-note">
          {folder
            ? <>LangSlice makes the folder <span className="path">{displayPath(folder, home)}</span>. Your images stay where they are; the project lists them.</>
            : <>The project gets a folder of its own, named after it, in {parentName(joinPath(location, 'x')) || 'this folder'}.</>}
        </p>
        {error && <p className="said bad">{error}</p>}
        <div className="new-project-actions">
          <button type="button" className="button quiet" onClick={onDone}>Cancel</button>
          <button type="submit" className="button primary" disabled={!folder || busy}>Create project</button>
        </div>
      </div>
      <Sheet open={browsing}>
        <Browser mode="folder" title="Where the project's folder goes" action="Choose this folder" start={location}
          onClose={() => setBrowsing(false)} onPick={([path]) => { setWhere(path); setBrowsing(false); }} />
      </Sheet>
    </motion.form>
  );
}
