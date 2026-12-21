import { motion } from 'motion/react';
import { useState } from 'react';
import { edit, isMarked, naturalCompare, thumbUrl, useProjects, type AgentProgram, type EditOp, type Model, type Program, type ProjectView } from '../../data/projects';
import { Select, Tick } from '../../ui/controls';
import { LAYOUT_SPRING } from '../../ui/motion';
import { useDrag } from '../../ui/drag';
import { Icon } from '../../ui/Icon';
import { go } from '../../data/nav';
import { Dialog } from '../../ui/Dialog';
import { estimate } from '../../data/runTime';
import { EffortSlider, EstimateLine } from './AgentTime';

const unique = (items: string[]) => [...new Set(items)];

export const agentLabel = (name: string) => {
  const m = /^agent-(\d+)$/.exec(name);
  return m ? `Agent ${m[1]}` : name;
};

function nextAgent(taken: string[]) {
  for (let n = 1; ; n++) if (!taken.includes(`agent-${n}`)) return `agent-${n}`;
}

export function Agents({ view }: { view: ProjectView }) {
  const project = view.project!;
  const marked = useProjects(s => s.marked);
  const busy = useProjects(s => s.saving > 0);
  const [picked, setPicked] = useState<string[]>([]);
  const { over, grab, events, badge } = useDrag('brain',
    at => at.closest<HTMLElement>('[data-agent]')?.dataset.agent ?? null,
    (items, name) => drop(name, items));
  const [removing, setRemoving] = useState('');
  const [open, setOpen] = useState('');
  const programs = useProjects(s => s.programs);
  const [choosing, setChoosing] = useState(false);
  const [asked, setAsked] = useState(false);
  const using = programs?.filter(p => project.programs.length ? project.programs.includes(p.name) : p.found) ?? [];
  const asking = choosing || (programs !== null && using.length === 0 && !asked);
  const models = using.flatMap(p => p.models);
  const effortsFor = (model: string) => model
    ? models.find(m => m.name === model)?.efforts ?? unique(using.flatMap(p => p.efforts))
    : unique(using.flatMap(p => p.efforts));
  function setModel(agent: string, model: string, effort: string) {
    const kept = !effort || effortsFor(model).includes(effort);
    edit({ op: 'agent', agent, settings: kept ? { model } : { model, effort: '' } });
  }
  const running = Object.values(project.agents).filter(a => a.brains.length).length;
  const programOf = (model: string) => (model ? using.find(p => p.models.some(m => m.name === model)) : using[0])?.name;
  const real = Object.keys(project.agents).sort(naturalCompare);
  const agents = real.length ? real : ['agent-1'];
  const brains = Object.keys(project.brains);
  const unassigned = view.unassigned ?? [];
  const size = (brain: string) => project.brains[brain]?.images.length ?? 0;
  const held = picked.filter(name => brains.includes(name));

  function addAgent() {
    const names = real.length ? [nextAgent(real)] : ['agent-1', 'agent-2'];
    edit(...names.map((agent): EditOp => ({ op: 'agent', agent, settings: {} })));
  }
  function cancel() {
    setPicked([]);
  }
  function toggle(brain: string) {
    setPicked(list => list.includes(brain) ? list.filter(n => n !== brain) : [...list, brain]);
  }
  const sections = (n: number) => `${n} section${n === 1 ? '' : 's'}`;
  function drop(target: string, selection = held) {
    const ops: EditOp[] = [];
    for (const brain of selection) {
      if (!target && !unassigned.includes(brain)) ops.push({ op: 'unassign', brain });
      if (target && !project.agents[target]?.brains.includes(brain)) ops.push({ op: 'assign', brain, agent: target });
    }
    if (ops.length) edit(...ops);
    cancel();
  }
  function chip(brain: string) {
    const images = project.brains[brain]?.images;
    const cover = images?.[Math.floor(images.length / 2)];
    return <motion.div key={brain} layoutId={`chip-${brain}`} transition={LAYOUT_SPRING}>
      <button type="button" className="brain-chip" aria-pressed={held.includes(brain)}
      onClick={() => toggle(brain)}
      onPointerDown={e => grab(e, held.includes(brain) ? held : [brain])}>
      <Icon name="grip" />
      {cover && <img alt="" draggable={false} src={thumbUrl(view.index, cover, 96)} />}
      <span>{brain}<small>{sections(size(brain))}</small></span>
      {held.includes(brain) && <Icon name="check" />}
    </button>
    </motion.div>;
  }
  function member(brain: string) {
    return <li key={brain}>
      <button type="button" className="member" aria-pressed={held.includes(brain)}
        onClick={() => toggle(brain)} onPointerDown={e => grab(e, held.includes(brain) ? held : [brain])}>
        <Icon name="grip" size={14} />{brain}<small>{sections(size(brain))}</small>
      </button>
      <button type="button" className="text-button" aria-label={`Unassign ${brain}`} disabled={busy}
        onClick={() => edit({ op: 'unassign', brain })}><Icon name="close" size={14} /></button>
    </li>;
  }
  function leaveOut() {
    const n = held.filter(b => !unassigned.includes(b)).length;
    if (n) return (
      <button className="drop-target ready" type="button" onClick={() => drop('')}>
        <Icon name="down" />Leave {n} out of this run
      </button>
    );
    if (!unassigned.length) return <span className="drop-target">All brains are assigned</span>;
    return null;
  }

  if (!brains.length) return <div className="not-ready">
    <p>Add images before assigning brains to agents.</p>
    <button type="button" className="button primary" onClick={() => go({ step: 'images' })}>Brains & images<Icon name="arrow" /></button>
  </div>;

  return (
    <div className="agents" {...events} onKeyDown={e => { if (e.key === 'Escape') cancel(); }}>
      {badge}
      <div className="agents-bar">
        {picked.length ? <span role="status">{held.length} selected · <button className="link" onClick={cancel}>Clear selection</button></span>
          : <p className="lead">Drag brains onto an agent, or click several and assign them together.</p>}
        <div className="agents-tools">
          {programs !== null && <button className="button quiet" type="button" onClick={() => setChoosing(true)}>
            Models from {using.length ? using.map(p => p.label).join(', ') : 'no agent yet'}
          </button>}
          <button className="button" type="button" disabled={busy} onClick={addAgent}><Icon name="plus" />Add agent</button>
        </div>
      </div>
      <div className="agent-cards">
        {agents.map(name => {
          const agent = project.agents[name] ?? { brains: [], model: '', effort: '' };
          const total = agent.brains.reduce((sum, b) => sum + size(b), 0);
          const label = agentLabel(name);
          const shown = open === name && agent.brains.length > 0;
          const n = held.filter(b => !agent.brains.includes(b)).length;
          return (
            <section key={name} data-agent={name}
              className={'agent-card' + (over === name ? ' over' : '') + (isMarked(marked, 'agent', name) ? ' marked' : '') + (shown ? ' open' : '')}>
              <header className="agent-card-head">
                <img className="agent-mark" src="logomark.svg" alt="" />
                <h2>{label}</h2>
                {agents.length > 1 && <button type="button" className="text-button" aria-label={`Remove ${label}`}
                  disabled={busy} onClick={() => setRemoving(name)}><Icon name="close" /></button>}
              </header>
              {n ? <button className="agent-summary ready" type="button" onClick={() => drop(name)}>
                <Icon name="down" size={14} />Assign {n} here
              </button> : agent.brains.length ? <button className="agent-summary" type="button" aria-expanded={shown}
                onClick={() => setOpen(shown ? '' : name)}>
                {agent.brains.length} brain{agent.brains.length === 1 ? '' : 's'} · {sections(total)}
                <Icon name="down" size={14} />
              </button> : <span className="agent-summary empty">Drop brains here</span>}
              {shown && <ul className="agent-members">{[...agent.brains].sort(naturalCompare).map(member)}</ul>}
              <div className="agent-settings">
                <label>Model
                  <Select value={agent.model} aria-label={`${label} model`} onChange={e => setModel(name, e.target.value, agent.effort)}>
                    <option value="">Session default</option>
                    {using.length > 1 ? using.map(p => <optgroup key={p.name} label={p.label}>
                      {p.models.map(m => <option key={m.name} value={m.name}>{m.label}</option>)}
                    </optgroup>) : models.map(m => <option key={m.name} value={m.name}>{m.label}</option>)}
                    {agent.model && !models.some(m => m.name === agent.model) && <option value={agent.model}>{agent.model}</option>}
                  </Select>
                </label>
                <EffortSlider label={label} efforts={effortsFor(agent.model)} value={agent.effort}
                  disabled={!effortsFor(agent.model).length}
                  onCommit={effort => edit({ op: 'agent', agent: name, settings: { effort } })} />
                <EstimateLine sections={total}
                  estimate={estimate(agent.model, agent.effort, total, running, programOf(agent.model))} />
              </div>
            </section>
          );
        })}
      </div>
      <Reviewer view={view} using={using} models={models} effortsFor={effortsFor} />
      <section className={'brain-pool' + (over === '' ? ' over' : '')} data-agent="">
        <header className="pool-head"><h2>Unassigned</h2><span>{unassigned.length}</span></header>
        {unassigned.length > 0 && <p className="help">Unassigned brains won’t be registered.</p>}
        {leaveOut()}
        <div className="brain-cards">{unassigned.map(chip)}</div>
      </section>
      {asking && programs && <ProgramsDialog programs={programs} using={using.map(p => p.name)}
        onClose={() => { setChoosing(false); setAsked(true); }} />}
      {removing && <Dialog className="remove-agent" title="Remove agent" onClose={() => setRemoving('')}>
        <header className="sheet-head">
          <h2 className="sheet-title">Remove {agentLabel(removing)}?</h2>
          <p className="lead">Its brains will return to Unassigned.</p>
        </header>
        <footer className="sheet-foot">
          <button className="button quiet" onClick={() => setRemoving('')}>Cancel</button>
          <button className="button primary" onClick={() => { edit({ op: 'remove_agent', agent: removing }); setRemoving(''); }}>Remove agent</button>
        </footer>
      </Dialog>}
    </div>
  );
}

function Reviewer({ view, using, models, effortsFor }: {
  view: ProjectView; using: Program[]; models: Model[]; effortsFor: (model: string) => string[];
}) {
  const review = view.project!.review;
  const busy = useProjects(s => s.saving > 0);
  const marked = useProjects(s => s.marked);
  const preferred = useProjects(s => s.reviewModel);
  const rounds = review?.rounds ?? 2;
  function turn(on: boolean) {
    const model = models.some(m => m.name === preferred) ? preferred : '';
    edit({ op: 'settings', settings: { review: on ? { model, effort: '', rounds } : null } });
  }
  function change(settings: { model?: string; effort?: string }) {
    if (!review) return;
    const next = { ...review, ...settings };
    if (settings.model !== undefined && next.effort && !effortsFor(next.model).includes(next.effort)) next.effort = '';
    edit({ op: 'settings', settings: { review: next } });
  }
  const efforts = effortsFor(review?.model ?? '');
  return (
    <section className={'reviewer-card' + (review ? ' on' : '') + (isMarked(marked, 'project', 'review') ? ' marked' : '')}>
      <label className="check">
        <input type="checkbox" className="native" checked={!!review} disabled={busy} onChange={e => turn(e.target.checked)} />
        <Tick />
        <span className="check-words"><span className="check-text">Review each brain with fresh eyes</span>
          <span className="help">When a brain is done, a new agent critiques it and the brain’s agent fixes the worst problem.
            A second new agent then sees each changed section before and after, unlabeled, and the fix stays only where it wins.
            {` At most ${rounds} round${rounds === 1 ? '' : 's'}.`}</span></span>
      </label>
      {review && <div className="agent-settings reviewer-settings">
        <label>Reviewer model
          <Select value={review.model} aria-label="Reviewer model" onChange={e => change({ model: e.target.value })}>
            <option value="">Session default</option>
            {using.length > 1 ? using.map(p => <optgroup key={p.name} label={p.label}>
              {p.models.map(m => <option key={m.name} value={m.name}>{m.label}</option>)}
            </optgroup>) : models.map(m => <option key={m.name} value={m.name}>{m.label}</option>)}
            {review.model && !models.some(m => m.name === review.model) && <option value={review.model}>{review.model}</option>}
          </Select>
        </label>
        <EffortSlider label="Reviewer" efforts={efforts} value={review.effort}
          disabled={!efforts.length} onCommit={effort => change({ effort })} />
      </div>}
    </section>
  );
}

function ProgramsDialog({ programs, using, onClose }: {
  programs: Program[]; using: AgentProgram[]; onClose: () => void;
}) {
  const [ticked, setTicked] = useState<AgentProgram[]>(using);
  const none = !programs.some(p => p.found);
  const toggle = (name: AgentProgram) =>
    setTicked(list => list.includes(name) ? list.filter(n => n !== name) : [...list, name]);
  function save() {
    edit({ op: 'settings', settings: { programs: programs.map(p => p.name).filter(n => ticked.includes(n)) } });
    onClose();
  }
  return <Dialog className="choose-programs" title="Which agent do you use?" onClose={onClose}>
    <header className="sheet-head">
      <h2 className="sheet-title">Which agent do you use?</h2>
      <p className="lead">{none
        ? 'LangSlice found no Claude Code, Codex or Antigravity on this computer. Pick the ones you use, and each agent offers their models.'
        : 'Each agent offers the models of the programs you pick.'}</p>
    </header>
    <div className="program-ticks">
      {programs.map(p => <label key={p.name} className="check">
        <input type="checkbox" className="native" checked={ticked.includes(p.name)} onChange={() => toggle(p.name)} />
        <Tick />
        <span className="check-words"><span className="check-text">{p.label}</span>
          <span className="help">{p.found ? `Installed (${p.command})` : 'Not found on this computer'}</span></span>
      </label>)}
    </div>
    <footer className="sheet-foot">
      <button className="button quiet" type="button" onClick={onClose}>Cancel</button>
      <button className="button primary" type="button" disabled={!ticked.length} onClick={save}>Use these</button>
    </footer>
  </Dialog>;
}
