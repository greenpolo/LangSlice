import { useId, useState } from 'react';
import { go } from '../../data/nav';
import { pick } from '../../data/pick';
import { chooseProject, chosenFolder, displayPath, fileName, newProject, useProjects, type Chosen, type ProjectRow } from '../../data/projects';
import { Dialog } from '../../ui/Dialog';
import { Icon, SlideStack } from '../../ui/Icon';
import './projects.css';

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
  const [search, setSearch] = useState('');
  const open = (row: ProjectRow) => {
    chooseProject(row.index);
    go({ tab: row.state === 'Setting up' ? 'start' : 'viewer', step: 'images' });
  };
  const matches = list?.filter(row => [row.name, row.folder, row.atlas].some(field =>
    field.toLowerCase().includes(search.trim().toLowerCase())));
  const empty = list?.length === 0;
  const create = <button type="button" className="button primary" onClick={() => setMaking(true)}><Icon name="plus" />New project</button>;
  return (
    <main className={'page projects' + (empty ? ' welcome' : '')}>
      {empty ? (
        <section className="projects-empty">
          <SlideStack />
          <h1 className="hero-title">Register brain sections</h1>
          <p className="lead">A project is a folder. Make a new, empty folder wherever your experiment lives and choose it. Your images stay where they are.</p>
          <div className="projects-actions">{create}</div>
        </section>
      ) : (
        <header className="projects-head">
          <h1 className="hero-title">Projects</h1>
          <div className="projects-actions">{create}</div>
        </header>
      )}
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
    </main>
  );
}

function NewProject({ home, onDone }: { home: string; onDone: () => void }) {
  const ids = useId();
  const [chosen, setChosen] = useState<Chosen | null>(null);
  const [name, setName] = useState('');
  const [error, setError] = useState('');
  const [choosing, setChoosing] = useState(false);
  const [busy, setBusy] = useState(false);
  const opens = chosen?.state === 'project';
  const ready = chosen !== null && (opens || (chosen.state === 'new' && name.trim() !== ''));
  async function choose() {
    setChoosing(true);
    setError('');
    const picked = await pick('project-folder');
    const folder = picked.paths[0];
    if (picked.error) setError(picked.error);
    else if (folder) {
      try {
        const found = await chosenFolder(folder);
        setChosen(found);
        setName(fileName(found.folder));
      } catch (e) { setError((e as Error).message); }
    }
    setChoosing(false);
  }
  async function make() {
    if (!chosen || !ready || busy) return;
    setBusy(true);
    const made = await newProject(chosen.folder, name.trim());
    setBusy(false);
    if (made.error) { setError(made.error); return; }
    onDone();
    go({ tab: 'start', step: 'images' });
  }
  return (
    <Dialog title="New project" className="new-project" onClose={() => { if (!busy) onDone(); }}>
      <form onSubmit={e => { e.preventDefault(); make(); }}>
        <div className="new-project-inner">
          <h2 className="sheet-title">New project</h2>
          <p className="lead">Make a new, empty folder wherever your experiment lives, then choose it. That folder becomes the project. Your images stay where they are.</p>
          <div className="where-row">
            <input className="input path" value={chosen ? displayPath(chosen.folder, home) : ''} readOnly
              placeholder="No folder chosen" aria-label="Project folder" title={chosen?.folder} tabIndex={-1} />
            <button type="button" className={'button' + (chosen ? '' : ' primary')} disabled={choosing || busy}
              onClick={choose}>{choosing ? 'Choosing…' : chosen ? 'Change…' : 'Choose folder…'}</button>
          </div>
          {chosen?.state === 'new' && (
            <div className="field">
              <label className="label" htmlFor={`${ids}-name`}>Project name</label>
              <input id={`${ids}-name`} className="input big" value={name} autoComplete="off" spellCheck={false}
                onChange={e => { setName(e.target.value); setError(''); }} />
            </div>
          )}
          {opens && <p className="said">This folder already holds the project “{chosen.name}”. Opening it keeps it as it is.</p>}
          {chosen?.state === 'occupied' && <p className="said bad" role="alert">
            This folder isn’t empty and isn’t a LangSlice project. Make a new, empty folder and choose it.
          </p>}
          {chosen?.state === 'unreadable' && <p className="said bad" role="alert">{chosen.error}</p>}
          {error && <p className="said bad" role="alert">{error}</p>}
        </div>
        <footer className="sheet-foot">
          <button type="button" className="button quiet" disabled={busy} onClick={onDone}>Cancel</button>
          <button type="submit" className="button primary" disabled={!ready || busy}>
            {busy ? 'Working…' : opens ? 'Open project' : 'Create project'}
          </button>
        </footer>
      </form>
    </Dialog>
  );
}
