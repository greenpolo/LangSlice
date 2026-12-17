import { motion } from 'motion/react';
import { useState } from 'react';
import { edit, isMarked, naturalCompare, thumbUrl, useProjects, type EditOp, type ProjectView } from '../../data/projects';
import { Select } from '../../ui/controls';
import { LAYOUT_SPRING } from '../../ui/motion';
import { useDrag } from '../../ui/drag';
import { Icon } from '../../ui/Icon';
import { go } from '../../data/nav';
import { Dialog } from '../../ui/Dialog';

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
  const [open, setOpen] = useState('');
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
        <button className="button" type="button" disabled={busy} onClick={addAgent}><Icon name="plus" />Add agent</button>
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
      <section className={'brain-pool' + (over === '' ? ' over' : '')} data-agent="">
        <header className="pool-head"><h2>Unassigned</h2><span>{unassigned.length}</span></header>
        {unassigned.length > 0 && <p className="help">Unassigned brains won’t be registered.</p>}
        {leaveOut()}
        <div className="brain-cards">{unassigned.map(chip)}</div>
      </section>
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
