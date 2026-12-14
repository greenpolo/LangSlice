import { motion } from 'motion/react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { go } from '../../data/nav';
import { displayPath, edit, useProjects, type ProjectView } from '../../data/projects';
import { DUR, EASE_OUT } from '../../ui/motion';
import { Agents } from './Agents';
import { Brains } from './Brains';
import { Experiment, WhatToDo } from './Experiment';
import './start.css';

export function Start() {
  const view = useProjects(s => s.view);
  const index = useProjects(s => s.index);
  const home = useProjects(s => s.home);
  if (index === null) {
    return (
      <div className="page start">
        <div className="start-none">
          <p className="empty-title">No project is open</p>
          <p className="help">Open one on the Projects page, or make a new one there.</p>
          <button type="button" className="button primary" onClick={() => go({ tab: 'projects' })}>Projects</button>
        </div>
      </div>
    );
  }
  if (!view) return <div className="page start" aria-busy="true" />;
  if (!view.project) {
    return (
      <div className="page start">
        <p className="said bad">{view.error || 'The project could not be read.'}</p>
      </div>
    );
  }
  const brains = Object.keys(view.project.brains).length;
  return (
    <div className="page start">
      <StartHead view={view} home={home} />
      <Step n={1} title="Brains" sub={brains ? `${brains} brain${brains === 1 ? '' : 's'}, ${Object.values(view.project.brains).reduce((s, b) => s + b.images.length, 0)} images` : 'Add the section images'}>
        <Brains view={view} home={home} />
      </Step>
      <Step n={2} title="The experiment" sub="The atlas and the sections' facts">
        <Experiment view={view} />
      </Step>
      <Step n={3} title="What to do">
        <WhatToDo view={view} />
      </Step>
      <Step n={4} title="Agents">
        <Agents view={view} />
      </Step>
      <Step n={5} title="Hand it to your agent" last>
        <Handoff view={view} />
      </Step>
    </div>
  );
}

function StartHead({ view, home }: { view: ProjectView; home: string }) {
  const project = view.project!;
  const synced = useProjects(s => s.synced);
  const [naming, setNaming] = useState(false);
  const [name, setName] = useState(project.name);
  useEffect(() => { if (!naming) setName(project.name); }, [project.name, naming]);
  const commit = () => { setNaming(false); if (name.trim() && name.trim() !== project.name) edit({ op: 'settings', settings: { name: name.trim() } }); };
  return (
    <header className="start-head">
      <div className="start-title">
        {naming
          ? <input className="input hero-input" value={name} autoFocus onChange={e => setName(e.target.value)} onBlur={commit}
              onKeyDown={e => { if (e.key === 'Enter') commit(); if (e.key === 'Escape') { setName(project.name); setNaming(false); } }} aria-label="Project name" />
          : <h1 className="hero-title" onClick={() => setNaming(true)} title="Rename">{project.name}</h1>}
        <span className="start-folder">{displayPath(view.folder, home)}</span>
      </div>
      <span className={'sync' + (synced ? ' on' : '')} title="The window and your agent read and write the same project file.">
        <i aria-hidden="true" />{synced ? 'Synced · your agent sees changes here' : 'Reconnecting…'}
      </span>
    </header>
  );
}

function Step({ n, title, sub, children, last }: { n: number; title: string; sub?: string; children: ReactNode; last?: boolean }) {
  return (
    <motion.section className={'start-step' + (last ? ' last' : '')}
      initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: DUR.enter, ease: EASE_OUT, delay: n * 0.04 }}>
      <div className="start-step-head">
        <span className="start-step-n">{n}</span>
        <h2 className="start-step-title">{title}</h2>
        {sub && <span className="start-step-sub">{sub}</span>}
      </div>
      <div className="start-step-body">{children}</div>
    </motion.section>
  );
}

function Handoff({ view }: { view: ProjectView }) {
  const problems = view.problems ?? [];
  const project = view.project!;
  const line = view.handoff ?? '';
  const [copied, setCopied] = useState(false);
  const timer = useRef(0);
  const assigned = Object.values(project.agents).some(a => a.brains.length);
  const empty = Object.keys(project.brains).length === 0;
  async function copy() {
    try { await navigator.clipboard.writeText(line); } catch {
      const area = document.createElement('textarea');
      area.value = line; document.body.appendChild(area); area.select();
      document.execCommand('copy'); area.remove();
    }
    setCopied(true);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setCopied(false), 1600);
  }
  return (
    <div className="handoff">
      {problems.map(p => <p key={p} className="said bad">{p[0].toUpperCase() + p.slice(1)}.</p>)}
      {!empty && !assigned && <p className="said">No brain is on an agent yet: drag brains onto an agent above.</p>}
      <div className={'copy-box' + (empty ? ' idle' : '')}>
        <p className="copy-line">{line}</p>
        <button type="button" className="button primary copy-button" onClick={copy} disabled={empty}>
          <span className="swap" data-on={copied || undefined}><span>Copy</span><span>Copied</span></span>
        </button>
      </div>
      <p className="help">Paste it into Claude Code, Codex or Antigravity. Your agent reads this project, starts one registration agent per agent above, and you can follow them on the Watch tab.</p>
    </div>
  );
}
