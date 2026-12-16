import { MotionConfig, motion } from 'motion/react';
import { Activity, useEffect, useState } from 'react';
import { Reporter } from './data/looking';
import { Export } from './panels/export/Export';
import { Icon } from './ui/Icon';
import { DUR, EASE_IN_OUT } from './ui/motion';
import { go, useNav, type Tab } from './data/nav';
import { chooseJob, start, useRun } from './data/run';
import { Settings } from './panels/settings/Settings';
import { Viewer } from './views/Viewer';
import { groundOf } from './data/ground';
import { chooseProject, displayPath, startProjects, useProjects } from './data/projects';
import { Projects } from './panels/projects/Projects';
import { Start } from './panels/start/Start';
import { BrainStrip, WatchNone } from './views/BrainStrip';


export function App() {
  const nav = useNav();
  const jobs = useRun(s => s.jobs);
  const job = useRun(s => s.job);
  const connected = useRun(s => s.connected);
  const done = useRun(s => s.status === 'Submitted');
  const [returnTab, setReturnTab] = useState<Tab>('projects');
  const settings = nav.tab === 'settings';
  const page = settings ? returnTab : nav.tab;
  const [openedSettings, setOpenedSettings] = useState(settings);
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
  const projectMode = projectIndex !== null && (page === 'viewer' || page === 'start');
  const standalone = page === 'viewer' && !projectMode;
  const started = run && Object.values(run.brains).some(b => b.job !== null);
  const showViewer = standalone || (page === 'viewer' && run && Object.values(run.brains).some(b => b.job !== null && b.job === job));
  const [inspecting, setInspecting] = useState(false);
  const switchSettings = () => {
    if (nav.tab === 'settings') go({ tab: returnTab });
    else { setOpenedSettings(true); setReturnTab(nav.tab); go({ tab: 'settings' }); }
  };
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
              {!settings && standalone ? jobs && jobs.length > 1 ? (
                <select className="job" value={job ?? ''} onChange={e => chooseJob(Number(e.target.value))} aria-label="Registration job">
                  {jobs.map(j => <option key={j.index} value={j.index}>{j.name} · {displayPath(j.path, home)}</option>)}
                </select>
              ) : <span className="crumb-name" title={shownJob?.path}>{shownJob?.name ?? 'Runs'}</span>
                : <span className="crumb-name" title={projectMode ? project?.name : undefined}>
                  {nav.tab === 'settings' ? 'Settings' : project?.name ?? 'Setup'}
                </span>}
            </>}
          </div>
          {!settings && projectMode && <nav className="segments project-modes" aria-label="Project">
            {(['start', 'viewer'] as const).map(tab => (
              <button type="button" key={tab} aria-current={nav.tab === tab ? 'page' : undefined}
                className={'segment' + (nav.tab === tab ? ' on' : '')} onClick={() => go({ tab })}>
                {nav.tab === tab && <motion.span layoutId="project-mode" className="segment-ground"
                  transition={{ duration: DUR.indicator, ease: EASE_IN_OUT }} />}
                <span className="segment-text">
                  <Icon name={tab === 'start' ? 'settings' : 'pulse'} size={16} />
                  {tab === 'start' ? 'Setup' : 'Run'}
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
            {!settings && showViewer && job !== null && <Export />}
            <button type="button" className="crumb" onClick={switchSettings}>
              {nav.tab === 'settings' ? <><Icon name="close" />Done</> : <><Icon name="settings" />Settings</>}
            </button>
          </div>
        </header>
        <Activity mode={settings ? 'hidden' : 'visible'}>
          {page === 'projects' && <div className="pane"><Projects /></div>}
          {page === 'start' && <div className="pane"><Start key={projectIndex} /></div>}
          {page === 'viewer' && projectIndex !== null && <BrainStrip key={`project-${projectIndex}`} inspecting={inspecting} />}
          {page === 'viewer' && projectMode && started === false && <WatchNone />}
          {showViewer && <Viewer key={`job-${job}`} onInspect={setInspecting} />}
        </Activity>
        {openedSettings && <div className="pane" hidden={!settings}><Settings shown={settings} /></div>}
      </div>
    </MotionConfig>
  );
}
