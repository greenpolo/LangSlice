import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useRef, useState } from 'react';
import { go } from '../data/nav';
import { chooseJob, useRun } from '../data/run';
import { doingLine, naturalCompare, useProjects, type BrainRun, type Progress } from '../data/projects';
import { Select } from '../ui/controls';
import { DUR, EASE_OUT } from '../ui/motion';
import { agentLabel } from '../panels/start/Agents';

const STEPS: { key: keyof Progress; label: string; about: string }[] = [
  { key: 'placed', label: 'Place', about: 'Sections given their place along the atlas' },
  { key: 'aligned', label: 'Align', about: 'Sections turned, moved and scaled onto their atlas plane' },
  { key: 'warped', label: 'Warp', about: 'Sections with the atlas bent onto them' },
  { key: 'checked', label: 'Check', about: 'Sections the agent has looked at in a picture' },
];

export function BrainStrip() {
  const view = useProjects(s => s.view);
  const run = useProjects(s => s.run);
  const job = useRun(s => s.job);
  const project = view?.project;
  const agents = project ? Object.keys(project.agents).sort(naturalCompare) : [];
  const [following, setFollowing] = useState<string | null>(null);
  const lastFollowed = useRef<number | null>(null);
  const followed = following ?? agents.find(a => run?.agents[a]?.doing) ?? agents.find(a => run?.agents[a]?.current) ?? null;
  const current = followed ? run?.agents[followed]?.current ?? null : null;
  const currentJob = current ? run?.brains[current]?.job ?? null : null;

  useEffect(() => {
    if (currentJob === null || currentJob === lastFollowed.current) return;
    lastFollowed.current = currentJob;
    if (currentJob !== job) chooseJob(currentJob);
  }, [currentJob]);

  if (!project) return null;
  const brains = Object.keys(project.brains);
  const agentOf = (brain: string) => agents.find(a => project.agents[a].brains.includes(brain)) ?? null;
  const started = brains.some(b => run?.brains[b]?.job != null);
  return (
    <div className="brain-strip">
      <div className="strip-follow">
        {agents.length > 1
          ? (
            <Select className="follow-pill" value={followed ?? ''} aria-label="The agent the viewer follows" onChange={e => { setFollowing(e.target.value || null); lastFollowed.current = null; }}>
              {agents.map(a => <option key={a} value={a}>Following {agentLabel(a)}</option>)}
            </Select>
          )
          : <span className="follow-word">{started ? `Following ${agentLabel(agents[0] ?? 'agent-1')}` : 'Not started'}</span>}
        {followed && run?.agents[followed] && (
          <AnimatePresence mode="wait" initial={false}>
            <motion.span key={run.agents[followed].doing?.title ?? run.agents[followed].sentence} className={'follow-sentence' + (run.agents[followed].doing ? ' now' : '')}
              initial={{ opacity: 0, y: 3 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -3 }} transition={{ duration: DUR.quick, ease: EASE_OUT }}>
              {run.agents[followed].doing ? doingLine(run.agents[followed].doing!) : run.agents[followed].sentence}
            </motion.span>
          </AnimatePresence>
        )}
      </div>
      <div className="strip-cards">
        {brains.map((name, i) => (
          <BrainCard key={name} name={name} i={i} sections={project.brains[name].images.length} agent={agentOf(name)}
            run={run?.brains[name]} shown={run?.brains[name]?.job === job && job !== null} />
        ))}
      </div>
    </div>
  );
}

function BrainCard({ name, i, sections, agent, run, shown }: {
  name: string; i: number; sections: number; agent: string | null; run?: BrainRun; shown: boolean;
}) {
  const progress = run?.progress;
  const status = !agent ? 'Not in this run' : run?.status || 'Not started';
  const open = run?.job != null;
  return (
    <motion.button type="button" className={'strip-card' + (shown ? ' shown' : '') + (open ? '' : ' idle')}
      disabled={!open} onClick={() => open && chooseJob(run!.job!)}
      initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: DUR.enter, ease: EASE_OUT, delay: Math.min(i, 10) * 0.03 }}>
      <span className="strip-top">
        <span className="strip-name">{name}</span>
        {agent && <span className="agent-badge">{agentLabel(agent).replace('Agent ', 'A')}</span>}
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
