import { motion } from 'motion/react';
import { useState } from 'react';
import { edit, isMarked, naturalCompare, thumbUrl, useProjects, type EditOp, type ProjectView } from '../../data/projects';
import { Select } from '../../ui/controls';
import { LAYOUT_SPRING } from '../../ui/motion';
import { useDrag } from '../../ui/drag';
import { Icon } from '../../ui/Icon';
import { go } from '../../data/nav';
import { Dialog } from '../browse/Browser';

const MODELS = ['opus', 'sonnet', 'fable', 'haiku'];
const EFFORTS = ['low', 'medium', 'high', 'xhigh', 'max'];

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
      onClick={() => setPicked(list => list.includes(brain) ? list.filter(n => n !== brain) : [...list, brain])}
      onPointerDown={e => grab(e, held.includes(brain) ? held : [brain])}>
      <Icon name="grip" />
      {cover && <img alt="" draggable={false} src={thumbUrl(view.index, cover, 96)} />}
      <span>{brain}<small>{size(brain)} section{size(brain) === 1 ? '' : 's'}</small></span>
      {held.includes(brain) && <Icon name="check" />}
    </button>
    </motion.div>;
  }
  function target(name: string, members: string[]) {
    const n = held.filter(b => !members.includes(b)).length;
    if (n) return (
      <button className="drop-target ready" type="button" onClick={() => drop(name)}>
        <Icon name="down" />{name ? `Drop ${n} on ${agentLabel(name)}` : `Leave ${n} out of this run`}
      </button>
    );
    if (!members.length) return <span className="drop-target">{name ? 'Drop brains here' : 'All brains assigned'}</span>;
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
          : <p className="lead">Drag brains to an agent, or select them and choose where to drop them.</p>}
        <button className="button" type="button" disabled={busy} onClick={addAgent}><Icon name="plus" />Add agent</button>
      </div>
      <div className="agent-board">
        <section className={'agent-lane unassigned' + (over === '' ? ' over' : '')} data-agent="">
          <header className="lane-head"><h2>Unassigned</h2><span>{unassigned.length}</span></header>
          <p className="help">Brains here stay out of the run.</p>
          {target('', unassigned)}
          {unassigned.map(chip)}
        </section>
        <div className="agent-lanes">
          {agents.map(name => {
            const agent = project.agents[name] ?? { brains: [], model: '', effort: '' };
            const total = agent.brains.reduce((sum, b) => sum + size(b), 0);
            const label = agentLabel(name);
            return (
              <section key={name} className={'agent-lane' + (over === name ? ' over' : '') + (isMarked(marked, 'agent', name) ? ' marked' : '')} data-agent={name}>
                <header className="lane-head">
                  <h2>{label}</h2>
                  <span>{agent.brains.length} brain{agent.brains.length === 1 ? '' : 's'} · {total} section{total === 1 ? '' : 's'}</span>
                  {agents.length > 1 && <button type="button" className="text-button" aria-label={`Remove ${label}`}
                    disabled={busy} onClick={() => setRemoving(name)}><Icon name="close" /></button>}
                </header>
                {target(name, agent.brains)}
                {agent.brains.map(chip)}
                <div className="lane-settings">
                  <label>Model
                    <Select value={agent.model} aria-label={`${label} model`} onChange={e => edit({ op: 'agent', agent: name, settings: { model: e.target.value } })}>
                      <option value="">Session default</option>
                      {MODELS.map(m => <option key={m} value={m}>{m[0].toUpperCase() + m.slice(1)}</option>)}
                      {agent.model && !MODELS.includes(agent.model) && <option value={agent.model}>{agent.model}</option>}
                    </Select>
                  </label>
                  <label>Effort
                    <Select value={agent.effort} aria-label={`${label} effort`} onChange={e => edit({ op: 'agent', agent: name, settings: { effort: e.target.value } })}>
                      <option value="">Session default</option>
                      {EFFORTS.map(x => <option key={x} value={x}>{x[0].toUpperCase() + x.slice(1)}</option>)}
                      {agent.effort && !EFFORTS.includes(agent.effort) && <option value={agent.effort}>{agent.effort}</option>}
                    </Select>
                  </label>
                </div>
              </section>
            );
          })}
        </div>
      </div>
      {removing && <Dialog className="remove-agent" title="Remove agent" onClose={() => setRemoving('')}>
        <header className="sheet-head">
          <h2 className="sheet-title">Remove {agentLabel(removing)}?</h2>
          <p className="lead">Any brains assigned to this agent will move to Unassigned.</p>
        </header>
        <footer className="sheet-foot">
          <button className="button quiet" onClick={() => setRemoving('')}>Cancel</button>
          <button className="button primary" onClick={() => { edit({ op: 'remove_agent', agent: removing }); setRemoving(''); }}>Remove agent</button>
        </footer>
      </Dialog>}
    </div>
  );
}
