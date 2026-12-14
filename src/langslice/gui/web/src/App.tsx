import { MotionConfig, motion } from 'motion/react';
import { useEffect, useState, type ReactNode } from 'react';
import { Export } from './panels/export/Export';
import { DUR, EASE_IN_OUT } from './ui/motion';
import { go, useNav, type Tab } from './data/nav';
import { chooseJob, start, useRun } from './data/run';
import { Settings } from './panels/settings/Settings';
import { Viewer } from './views/Viewer';
import { groundOf } from './data/ground';
import { startProjects, useProjects } from './data/projects';
import { Projects } from './panels/projects/Projects';
import { Start } from './panels/start/Start';
import { BrainStrip, WatchNone } from './views/BrainStrip';


export function App() {
  const nav = useNav();
  const jobs = useRun(s => s.jobs);
  const job = useRun(s => s.job);
  const connected = useRun(s => s.connected);
  const done = useRun(s => s.status === 'Submitted');
  const [visited, setVisited] = useState<Set<Tab>>(() => new Set([nav.tab]));
  // The look follows the slides: a brightfield job's window is light, a darkfield job's
  // dark, and its ground is the slides' own glass (data/ground.ts).
  const [theme, setTheme] = useState(() => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'));
  const ground = groundOf(useRun(s => s.strip?.ground ?? null));
  useEffect(() => {
    if (!ground) return;
    const root = document.documentElement;
    const next = ground.bright ? 'light' : 'dark';
    const rgb = `rgb(${ground.rgb.join(' ')})`;
    for (const name of ['--ground', '--stage', '--picture']) root.style.setProperty(name, rgb);
    if (next !== theme) {
      root.dataset.theme = next;
      try { localStorage.setItem('langslice.theme', next); } catch { /* not kept */ }
      setTheme(next);
    }
  }, [ground?.key]);
  const shownJob = jobs?.find(j => j.index === job);
  const project = useProjects(s => s.view?.project ?? null);
  const projectIndex = useProjects(s => s.index);
  const started = useProjects(s => (s.run ? Object.values(s.run.brains).some(b => b.job !== null) : null));
  useEffect(() => { start(); startProjects(); }, []);
  useEffect(() => { document.documentElement.classList.toggle('run-done', done); }, [done]);
  useEffect(() => { setVisited(v => (v.has(nav.tab) ? v : new Set([...v, nav.tab]))); }, [nav.tab]);
  return (
    <MotionConfig reducedMotion="user">
      <div className="window">
        <header className="bar">
          <img className="lockup" src={theme === 'light' ? 'lockup-light.svg' : 'lockup.svg'} alt="LangSlice" />
          <nav className="tabs" aria-label="Tabs">
            <TabButton tab="projects" current={nav.tab}>Projects</TabButton>
            <TabButton tab="start" current={nav.tab}>Start</TabButton>
            <TabButton tab="viewer" current={nav.tab}>Watch</TabButton>
          </nav>
          {project && nav.tab !== 'projects' && <span className="bar-project" title={project.name}>{project.name}</span>}
          <div className="bar-end">
            {nav.tab !== 'viewer' ? null : jobs && jobs.length > 1 ? (
              <select className="job" value={job ?? ''} onChange={e => chooseJob(Number(e.target.value))} aria-label="Job">
                {jobs.map(j => <option key={j.index} value={j.index}>{j.name}</option>)}
              </select>
            ) : shownJob && <span className="job-name" title={shownJob.path}>{shownJob.name}</span>}
            {nav.tab === 'viewer' && <Export />}
            <TabButton tab="settings" current={nav.tab}>Settings</TabButton>
          </div>
        </header>
        {nav.tab === 'projects' && <div className="pane"><Projects /></div>}
        {nav.tab === 'start' && <div className="pane"><Start /></div>}
        {nav.tab === 'viewer' && projectIndex !== null && <BrainStrip />}
        {nav.tab === 'viewer' && (projectIndex !== null && started === false ? <WatchNone /> : <Viewer key={theme} />)}
        {visited.has('settings') && <div className="pane" hidden={nav.tab !== 'settings'}><Settings shown={nav.tab === 'settings'} /></div>}
        <footer className="foot">
          <span>{connected ? 'Connected locally' : 'Waiting for LangSlice…'}</span>
          <span>Closing this window does not stop the run.</span>
        </footer>
      </div>
    </MotionConfig>
  );
}

function TabButton({ tab, current, children }: { tab: Tab; current: Tab; children: ReactNode }) {
  const on = tab === current;
  return (
    <button type="button" className={'tab' + (on ? ' active' : '')} aria-current={on ? 'page' : undefined} onClick={() => go({ tab })}>
      {children}
      {on && <motion.span layoutId="tab-line" className="tab-line" transition={{ duration: DUR.indicator, ease: EASE_IN_OUT }} />}
    </button>
  );
}
