import { motion } from 'motion/react';
import { useEffect, useRef, useState } from 'react';
import { go } from '../data/nav';
import { chooseJob, useRun } from '../data/run';
import { doingLine, naturalCompare, useProjects, type BrainRun, type Progress } from '../data/projects';
import { Select } from '../ui/controls';
import { DUR, EASE_OUT } from '../ui/motion';
import { agentLabel } from '../panels/start/Agents';

const STEPS: { key: keyof Progress; label: string; about: string }[] = [
  { key: 'placed', label: 'Place', about: 'Sections placed along the cutting axis' },
  { key: 'aligned', label: 'Align', about: 'Sections aligned to the atlas plane' },
  { key: 'warped', label: 'Warp', about: 'Sections with a deformable registration' },
  { key: 'checked', label: 'Check', about: 'Sections the agent has viewed' },
];

export function BrainStrip({ inspecting }: { inspecting: boolean }) {
  const view = useProjects(s => s.view);
  const run = useProjects(s => s.run);
  const job = useRun(s => s.job);
  const project = view?.project;
  const agents = project ? Object.keys(project.agents).sort(naturalCompare) : [];
  const [following, setFollowing] = useState<string | null>(null);
  const auto = agents.find(a => run?.agents[a]?.doing) ?? agents.find(a => run?.agents[a]?.current);
  const followed = following && agents.includes(following) ? following : auto;
  const current = followed ? run?.agents[followed]?.current : null;
  const first = run && Object.values(run.brains).find(b => b.job != null)?.job;
  const currentJob = current ? run?.brains[current]?.job : null;
  const pinned = following === '' && run && Object.values(run.brains).some(b => b.job === job);

  useEffect(() => {
    const target = currentJob ?? first;
    if (!inspecting && !pinned && target != null && target !== job) chooseJob(target);
  }, [currentJob, first, pinned, job, inspecting]);

  if (!project) return null;
  const brains = Object.keys(project.brains);
  const agentOf = (brain: string) => agents.find(a => project.agents[a].brains.includes(brain)) ?? null;
  if (first == null) return null;
  return (
    <div className="brain-strip">
      <div className="strip-follow">
        <span className="follow-sentence">{brains.length === 1 ? '1 brain' : `${brains.length} brains`} · {agents.length === 1 ? '1 agent' : `${agents.length} agents`}</span>
        <Select className="follow-pill" disabled={inspecting} value={inspecting || pinned ? '/pin' : following && agents.includes(following) ? following : ''}
          aria-label="Brain to follow" onChange={e => setFollowing(e.target.value === '/pin' ? '' : e.target.value || null)}>
          <option value="">Follow active agent</option>
          {agents.map(a => <option key={a} value={a} disabled={!run?.agents[a]?.current}>Follow {agentLabel(a)}</option>)}
          <option value="/pin">Stay on this brain</option>
        </Select>
      </div>
      <div className="strip-cards">
        {brains.map((name, i) => (
          <BrainCard key={name} name={name} i={i} sections={project.brains[name].images.length} agent={agentOf(name)}
            onSelect={index => { setFollowing(''); chooseJob(index); }} run={run?.brains[name]} shown={run?.brains[name]?.job === job && job !== null} />
        ))}
      </div>
    </div>
  );
}

function BrainCard({ name, i, sections, agent, run, shown, onSelect }: {
  name: string; i: number; sections: number; agent: string | null; run?: BrainRun; shown: boolean; onSelect: (index: number) => void;
}) {
  const button = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (shown) button.current?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [shown]);
  const progress = run?.progress;
  const status = !agent ? 'Not in this run' : run?.status || 'Not started';
  const open = run?.job != null;
  return (
    <motion.button ref={button} type="button" className={'strip-card' + (shown ? ' shown' : '') + (open ? '' : ' idle')}
      aria-pressed={shown} title={name} disabled={!open} onClick={() => run?.job != null && onSelect(run.job)}
      initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: DUR.enter, ease: EASE_OUT, delay: Math.min(i, 10) * 0.03 }}>
      <span className="strip-top">
        <span className="strip-name">{name}</span>
        {agent && <span className="agent-badge">{agentLabel(agent)}</span>}
      </span>
      <span className="strip-status">
        <i className={'dot ' + (agent ? run?.status || '' : '')} aria-hidden="true" />
        <span className="strip-word" title={run?.doing ? doingLine(run.doing) : undefined}>{run?.doing ? doingLine(run.doing) : status === 'Submitted' ? 'Done' : status}</span>
        {!run?.doing && <span className="strip-n">{sections} sections</span>}
      </span>
      <span className="strip-steps">
        {STEPS.map(step => {
          const n = progress ? progress[step.key] : 0;
          const of = progress?.sections || sections;
          return (
            <span key={step.key} className="strip-step" title={`${step.label}: ${n} of ${of}. ${step.about}.`}>
              <span className="strip-bar"><motion.span className="strip-fill" initial={false} animate={{ scaleX: of ? n / of : 0 }} transition={{ duration: DUR.morph, ease: EASE_OUT }} /></span>
              <span className="strip-label">{step.label}</span>
            </span>
          );
        })}
      </span>
    </motion.button>
  );
}

export function WatchNone() {
  const view = useProjects(s => s.view);
  const assigned = view?.project && Object.values(view.project.agents).some(a => a.brains.length);
  return (
    <div className="watch-none">
      <h1 className="empty-title">Registration hasn’t started</h1>
      <p className="help">{assigned
        ? 'Send the project prompt in your agent app. Progress will appear here as each brain starts.'
        : 'Add images and assign brains in Setup to prepare this run.'}</p>
      <button type="button" className="button primary" onClick={() => go({ tab: 'start', step: assigned ? 'launch' : 'images' })}>
        {assigned ? 'View prompt' : 'Open setup'}
      </button>
    </div>
  );
}
