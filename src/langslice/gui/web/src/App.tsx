import { MotionConfig, motion } from 'motion/react';
import { useEffect, useState } from 'react';
import { Reporter } from './data/looking';
import { Icon } from './ui/Icon';
import { DUR, EASE_IN_OUT } from './ui/motion';
import { go, useNav } from './data/nav';
import { chooseJob, onlyJobs, start, useRun } from './data/run';
import { Viewer } from './views/Viewer';
import { ReviewTab } from './views/ReviewTab';
import { groundOf } from './data/ground';
import { chooseProject, displayPath, startProjects, useProjects } from './data/projects';
import { Projects } from './panels/projects/Projects';
import { Start } from './panels/start/Start';
import { WatchNone } from './views/WatchNone';
import { FollowBrain, FollowJobs } from './views/RunView';

const TAB_NAMES = { start: 'Setup', viewer: 'Run', review: 'Review & export' } as const;
const TAB_ICONS = { start: 'settings', viewer: 'pulse', review: 'search' } as const;

export function App() {
  const nav = useNav();
  const jobs = useRun(s => s.jobs);
  const job = useRun(s => s.job);
  const connected = useRun(s => s.connected);
  const done = useRun(s => s.status === 'Submitted');
  const page = nav.tab;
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
  const run = useProjects(s => s.run);
  const home = useRun(s => s.home);
  const projectMode = projectIndex !== null && page !== 'projects';
  const standalone = (page === 'viewer' || page === 'review') && !projectMode;
  const tabs = projectMode ? (['start', 'viewer', 'review'] as const) : standalone ? (['viewer', 'review'] as const) : [];
  const started = run && Object.values(run.brains).some(b => b.job !== null);
  const projectJobs = projectIndex === null ? null : run
    ? Object.values(run.brains).flatMap(b => (b.job == null ? [] : [b.job])).sort((a, b) => a - b).join(',')
    : '';
  useEffect(() => { onlyJobs(projectJobs === null ? null : projectJobs.split(',').filter(Boolean).map(Number)); }, [projectJobs]);
  const showViewer = page === 'viewer' && (standalone || (run && Object.values(run.brains).some(b => b.job !== null && b.job === job)));
  const [inspecting, setInspecting] = useState(false);
  useEffect(() => { start(); startProjects(); }, []);
  useEffect(() => { document.documentElement.classList.toggle('run-done', done); }, [done]);
  return (
    <MotionConfig reducedMotion="user">
      <div className="window">
        <Reporter />
        <header className="bar">
          <div className="crumbs">
            <button type="button" className="brand" aria-label="LangSlice projects" onClick={() => go({ tab: 'projects' })}>
              <img className="lockup" src={theme === 'light' ? 'lockup-light.svg' : 'lockup.svg'} alt="LangSlice" />
            </button>
            {nav.tab !== 'projects' && <>
              <button className="crumb" type="button" onClick={() => go({ tab: 'projects' })}>Projects</button>
              <Icon name="right" size={14} />
              {standalone ? jobs && jobs.length > 1 ? (
                <select className="job" value={job ?? ''} onChange={e => chooseJob(Number(e.target.value))} aria-label="Registration job">
                  {jobs.map(j => <option key={j.index} value={j.index}>{j.name} · {displayPath(j.path, home)}</option>)}
                </select>
              ) : <span className="crumb-name" title={shownJob?.path}>{shownJob?.name ?? 'Runs'}</span>
                : <span className="crumb-name" title={projectMode ? project?.name : undefined}>
                  {project?.name ?? 'Setup'}
                </span>}
            </>}
          </div>
          {tabs.length > 0 && <nav className="segments project-modes" aria-label={projectMode ? 'Project' : 'Job'}>
            {tabs.map(tab => (
              <button type="button" key={tab} aria-current={nav.tab === tab ? 'page' : undefined}
                className={'segment' + (nav.tab === tab ? ' on' : '')} onClick={() => go({ tab })}>
                {nav.tab === tab && <motion.span layoutId="project-mode" className="segment-ground"
                  transition={{ duration: DUR.indicator, ease: EASE_IN_OUT }} />}
                <span className="segment-text">
                  <Icon name={TAB_ICONS[tab]} size={16} />
                  {TAB_NAMES[tab]}
                </span>
              </button>
            ))}
          </nav>}
          <div className="bar-end">
            {!connected && <span role="status">Reconnecting…</span>}
            {nav.tab === 'projects' && !!jobs?.length &&
              <button className="crumb" type="button" onClick={() => { chooseProject(null); go({ tab: 'viewer' }); }}>
                <Icon name="pulse" />Recent jobs
              </button>}
          </div>
        </header>
        {page === 'projects' && <div className="pane"><Projects /></div>}
        {page === 'start' && <div className="pane"><Start key={projectIndex} /></div>}
        {page === 'viewer' && projectIndex !== null && <FollowBrain key={`project-${projectIndex}`} taken={inspecting} />}
        {page === 'viewer' && projectIndex === null && <FollowJobs taken={inspecting} />}
        {page === 'viewer' && projectMode && started === false && <WatchNone />}
        {showViewer && <Viewer key={`job-${job}`} onInspect={setInspecting} />}
        {page === 'review' && (projectMode || standalone) && <ReviewTab key={`review-${projectIndex}`} projectMode={projectMode} />}
      </div>
    </MotionConfig>
  );
}
