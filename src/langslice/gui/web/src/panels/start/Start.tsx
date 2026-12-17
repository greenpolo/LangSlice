import { useEffect, useState } from 'react';
import { go, STEPS, useNav, type Step } from '../../data/nav';
import { displayPath, edit, useProjects, type ProjectView } from '../../data/projects';
import { Icon } from '../../ui/Icon';
import { Agents, agentLabel } from './Agents';
import { Brains } from './Brains';
import { Experiment, WhatToDo } from './Experiment';
import './start.css';

const steps = {
  images: { title: 'Brains & images', icon: 'images' },
  registration: { title: 'Registration', icon: 'target' },
  agents: { title: 'Agents', icon: 'agents' },
  launch: { title: 'Review run', icon: 'copy' },
} as const;

const count = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;
const show = (step: Step) => go({ tab: 'start', step });

export function Start() {
  const { step } = useNav();
  const { index, view, home, saving, synced, failure } = useProjects();
  if (index === null || !view?.project) {
    return <main className="page start-none">
      <p role="status">{index === null ? 'Choose a project to set up a registration.' :
        view?.error || 'Opening project…'}</p>
      <button className="button" onClick={() => go({ tab: 'projects' })}>Back to projects</button>
    </main>;
  }
  const project = view.project;
  const brains = Object.values(project.brains);
  const total = brains.reduce((n, b) => n + b.images.length, 0);
  const unsorted = project.unsorted?.length ?? 0;
  const assigned = brains.length - (view.unassigned?.length ?? 0);
  const descriptions = {
    images: unsorted ? [brains.length && count(brains.length, 'brain'), `${unsorted} unsorted`].filter(Boolean).join(' · ')
      : total ? `${count(brains.length, 'brain')} · ${count(total, 'image')}` : 'Add section images',
    registration: project.atlas,
    agents: `${assigned} of ${brains.length} assigned`,
    launch: assigned ? count(assigned, 'brain') + ' in run' : 'No brains assigned',
  };
  const next = STEPS[STEPS.indexOf(step) + 1];
  return (
    <main className="setup">
      <aside className="setup-rail">
        <ProjectTitle view={view} home={home} />
        <nav aria-label="Project setup">
          {STEPS.map(id => <button type="button" key={id} className="rail-link"
            aria-current={step === id ? 'step' : undefined} onClick={() => show(id)}>
            <Icon name={steps[id].icon} size={20} />
            <span>{steps[id].title}<small title={descriptions[id]}>{descriptions[id]}</small></span>
          </button>)}
        </nav>
        <div className="save-state" role="status">
          {failure ? <span className="bad-word">Change not saved</span> : !synced ? 'Reconnecting…' :
            saving ? 'Saving…' : <><span className="saved"><Icon name="check" size={15} />Saved locally</span>
              <span className="unsaved">A measurement is not valid, so it was not saved</span></>}
        </div>
      </aside>
      <section className="setup-panel">
        <header className="setup-heading">
          <h1 className="hero-title">{steps[step].title}</h1>
          {next && <button type="button" className="button" onClick={() => show(next)}>
            {next === 'launch' ? 'Review run' : next === 'agents' ? 'Assign brains' : 'Registration'}<Icon name="arrow" />
          </button>}
        </header>
        <div className="setup-scroll" key={step}>
          <div className="setup-content">
            {failure && <p className="said bad" role="alert">{failure}</p>}
            {step === 'images' && <Brains view={view} />}
            {step === 'registration' && <>
              <Experiment view={view} />
              <h2 className="setup-subhead">Registration steps</h2>
              <WhatToDo view={view} />
            </>}
            {step === 'agents' && <Agents view={view} />}
            {step === 'launch' && <Handoff view={view} />}
          </div>
        </div>
      </section>
    </main>
  );
}

function ProjectTitle({ view, home }: { view: ProjectView; home: string }) {
  const project = view.project!;
  const [name, setName] = useState<string | null>(null);
  const commit = () => {
    setName(null);
    if (name?.trim() && name.trim() !== project.name) edit({ op: 'settings', settings: { name: name.trim() } });
  };
  return <div className="project-title">
    {name === null ? <button type="button" onClick={() => setName(project.name)} title="Rename project">
      <span>{project.name}</span><Icon name="edit" size={15} />
    </button> : <input className="input" value={name} autoFocus onFocus={e => e.target.select()}
      onChange={e => setName(e.target.value)} onBlur={commit} aria-label="Project name"
      onKeyDown={e => {
        if (e.key === 'Enter') e.currentTarget.blur();
        if (e.key === 'Escape') setName(null);
      }} />}
    <span className="start-folder" title={view.folder}>{displayPath(view.folder, home)}</span>
  </div>;
}

export function Handoff({ view }: { view: ProjectView }) {
  const project = view.project!;
  const line = view.handoff ?? '';
  const [copied, setCopied] = useState(false);
  const [manual, setManual] = useState(false);
  const { saving, synced, choices, run } = useProjects();
  const jobs = Object.values(run?.brains ?? {}).filter(brain => brain.job !== null);
  const running = jobs.some(brain => brain.status === 'Running');
  const active = Object.entries(project.agents).filter(([, a]) => a.brains.length);
  const empty = !Object.keys(project.brains).length;
  const problems = view.problems ?? [];
  const ready = !!active.length && !problems.length && !saving && synced && !!line;
  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 2500);
    return () => window.clearTimeout(timer);
  }, [copied]);
  async function copy() {
    try {
      await navigator.clipboard.writeText(line);
      setCopied(true);
      setManual(false);
    } catch { setManual(true); }
  }
  return (
    <div className="handoff">
      {jobs.length > 0 && <div className="run-link">
        <p>{running ? 'Registration is in progress.' : `${count(jobs.length, 'job')} in this project.`}</p>
        <button className="button primary" type="button" onClick={() => go({ tab: 'viewer' })}>
          View run<Icon name="arrow" />
        </button>
      </div>}
      {active.length > 0 && <>
        <div className="run-summary">
          <div><strong>Default atlas</strong><span>{project.atlas} · {project.plane}</span></div>
          <div><strong>Steps</strong><span>{choices?.tasks.filter(t => project.tasks.includes(t.name)).map(t => t.label).join(', ') || 'None selected'}</span></div>
          {active.map(([name, a]) => <div key={name}><strong>{agentLabel(name)}</strong><span>{a.brains.join(', ')}</span></div>)}
          {!!view.unassigned?.length && <div><strong>Unassigned</strong><span>{view.unassigned.join(', ')}</span></div>}
          {!!project.unsorted?.length && <div><strong>Unsorted</strong><span>{count(project.unsorted.length, 'image')} in no brain, not registered</span></div>}
        </div>
      </>}
      {problems.map(p => <p key={p} className="said bad">{p}</p>)}
      {(!active.length || !!problems.length) ? <div className="not-ready">
        <p>{problems.length ? 'Resolve the issues above before starting.' : empty ? 'Add section images to get started.' : 'Assign at least one brain to include it in this run.'}</p>
        <button type="button" className="button primary" onClick={() => show(empty || problems.length ? 'images' : 'agents')}>
          {empty || problems.length ? 'Brains & images' : 'Assign brains'}<Icon name="arrow" />
        </button>
      </div> : <>
        <h2 className="setup-subhead">{jobs.length ? 'Project prompt' : 'Start registration'}</h2>
        {!running && <p className="lead">Send this prompt in Claude Code, Codex or Antigravity to start registration.</p>}
        <div className="copy-box">
          <p className="copy-line">{line}</p>
          <button type="button" className={jobs.length ? 'button' : 'button primary'} onClick={copy} disabled={!ready}>
            <Icon name={copied ? 'check' : 'copy'} />{copied ? 'Copied' : 'Copy prompt'}
          </button>
        </div>
        {manual && <p role="alert">Select the prompt above and copy it with your keyboard.</p>}
        <p className="help">Closing LangSlice won’t stop a run.</p>
      </>}
    </div>
  );
}
