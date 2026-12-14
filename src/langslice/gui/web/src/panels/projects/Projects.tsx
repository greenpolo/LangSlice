import { useId, useState } from 'react';
import { go } from '../../data/nav';
import { chooseProject, displayPath, joinPath, newProject, openProject, useProjects, type ProjectRow } from '../../data/projects';
import { Icon, SlideStack } from '../../ui/Icon';
import { Browser, Dialog } from '../browse/Browser';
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
  const [search, setSearch] = useState('');
  const open = (row: ProjectRow) => {
    chooseProject(row.index);
    go({ tab: row.state === 'Setting up' ? 'start' : 'viewer', step: 'images' });
  };
  const matches = list?.filter(row => [row.name, row.folder, row.atlas].some(field =>
    field.toLowerCase().includes(search.trim().toLowerCase())));
  const empty = list?.length === 0;
  const actions = <div className="projects-actions">
    <button type="button" className="button primary" onClick={() => setMaking(true)}><Icon name="plus" />New project</button>
    <button type="button" className="button" onClick={() => setOpening(true)}><Icon name="folder" />Open folder</button>
  </div>;
  return (
    <main className={'page projects' + (empty ? ' welcome' : '')}>
      {empty ? (
        <section className="projects-empty">
          <SlideStack />
          <h1 className="hero-title">Register brain sections</h1>
          <p className="lead">Create a project to group your images, choose an atlas and assign brains to agents.</p>
          {actions}
        </section>
      ) : (
        <header className="projects-head">
          <h1 className="hero-title">Projects</h1>
          {actions}
        </header>
      )}
      {said && <p className="said bad" role="alert">{said}</p>}
      {!list && <p role="status">Loading projects…</p>}
      {!!list?.length && <>
        <div className="project-search">
          <span>Recent projects</span>
          <label><Icon name="search" /><input type="search" className="input" placeholder="Search projects"
            aria-label="Search projects" value={search} onChange={e => setSearch(e.target.value)} /></label>
        </div>
        {!matches?.length && <p>No projects match “{search}”.</p>}
        <ul className="project-list" aria-label="Projects">
          {matches?.map(row => (
            <li key={row.folder} className="project-row">
              <button type="button" className="project-open" onClick={() => open(row)}>
                <span className="project-symbol"><Icon name="images" size={24} /></span>
                <span className="project-main">
                  <span className="project-name">{row.name}</span>
                  <span className="project-folder" title={row.folder}>{displayPath(row.folder, home)}</span>
                </span>
                <span className="project-counts">
                  <span>{plural(row.brains, 'brain')} · {plural(row.images, 'image')}</span>
                  <span>{row.atlas}</span>
                </span>
                <span className={'project-state state-' + row.state.toLowerCase().replace(/\s+/g, '-')}>
                  <i aria-hidden="true" />{row.state}
                </span>
                <span className="project-when">{ago(row.changed_at)}</span>
                <Icon name="right" />
              </button>
            </li>
          ))}
        </ul>
      </>}
      {making && <NewProject home={home} onDone={() => setMaking(false)} />}
      {opening && <Browser mode="folder" title="Open project folder" action="Open project" start={home}
        onClose={() => setOpening(false)}
        onPick={async ([folder]) => {
          setOpening(false);
          const error = await openProject(folder);
          setSaid(error);
          if (!error) go({ tab: 'start', step: 'images' });
        }} />}
    </main>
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
  const location = where || home;
  const invalid = /[\\/]/.test(name) || ['.', '..'].includes(name.trim());
  const folder = location && name.trim() && !invalid ? joinPath(location, name.trim()) : '';
  async function make() {
    if (!folder || busy) return;
    setBusy(true);
    const said = await newProject(folder, name.trim());
    setBusy(false);
    if (said) { setError(said); return; }
    try { localStorage.setItem(LOCATION_KEY, location); } catch { /* not kept */ }
    onDone();
    go({ tab: 'start', step: 'images' });
  }
  return (
    <Dialog title="New project" className="new-project" onClose={() => { if (!busy) onDone(); }}>
      <form onSubmit={e => { e.preventDefault(); make(); }}>
        <div className="new-project-inner">
          <h2 className="sheet-title">New project</h2>
          <div className="field">
            <label className="label" htmlFor={`${ids}-name`}>Project name</label>
            <input id={`${ids}-name`} className="input big" value={name} placeholder="e.g. Myelin study" autoFocus
              onChange={e => { setName(e.target.value); setError(''); }} autoComplete="off" spellCheck={false} />
          </div>
          <div className="field">
            <label className="label" htmlFor={`${ids}-where`}>Save in</label>
            <div className="where-row">
              <input id={`${ids}-where`} className="input path" value={location} readOnly onFocus={e => e.target.select()} />
              <button type="button" className="button" onClick={() => setBrowsing(true)}>Browse</button>
            </div>
            <p className="help">{folder ? <>New folder <span className="path">{displayPath(folder, home)}</span></>
              : 'LangSlice creates a folder with the project name.'}</p>
          </div>
          {(invalid || error) && <p className="said bad" role="alert">{invalid ? 'Enter a name without a folder path.' : error}</p>}
        </div>
        <footer className="sheet-foot">
          <button type="button" className="button quiet" disabled={busy} onClick={onDone}>Cancel</button>
          <button type="submit" className="button primary" disabled={!folder || busy}>{busy ? 'Creating…' : 'Create project'}</button>
        </footer>
      </form>
      {browsing && <Browser mode="folder" title="Choose a project location" action="Choose folder" start={location}
        onClose={() => setBrowsing(false)} onPick={([path]) => { setWhere(path); setError(''); setBrowsing(false); }} />}
    </Dialog>
  );
}
