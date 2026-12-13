import { AnimatePresence, motion } from 'motion/react';
import { useRef, useState, type DragEvent } from 'react';
import { edit, isMarked, naturalCompare, useProjects, type EditOp, type ProjectView } from '../../data/projects';
import { Select } from '../../ui/controls';
import { DUR, EASE_OUT, LAYOUT_SPRING } from '../../ui/motion';

const MODELS = ['opus', 'sonnet', 'fable', 'haiku'];
const EFFORTS = ['low', 'medium', 'high', 'xhigh', 'max'];
const DRAG_TYPE = 'application/x-langslice-brain';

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
  const [said, setSaid] = useState('');
  const [over, setOver] = useState<string | null>(null);
  const dragging = useRef<string | null>(null);
  const real = Object.keys(project.agents).sort(naturalCompare);
  const agents = real.length ? real : ['agent-1'];
  const agentOf = (name: string) => project.agents[name] ?? { brains: [], model: '', effort: '' };
  const brains = Object.keys(project.brains);
  const unassigned = view.unassigned ?? brains.filter(b => !real.some(a => project.agents[a].brains.includes(b)));
  const size = (brain: string) => project.brains[brain]?.images.length ?? 0;

  async function run(...ops: EditOp[]) { setSaid(await edit(...ops)); }

  const more = () => (real.length
    ? run({ op: 'agent', agent: nextAgent(real), settings: {} })
    : run({ op: 'agent', agent: 'agent-1', settings: {} }, { op: 'agent', agent: 'agent-2', settings: {} }));
  const fewer = () => { const last = agents[agents.length - 1]; if (last && agents.length > 1) run({ op: 'remove_agent', agent: last }); };

  const lane = (target: string | null) => ({
    onDragOver: (e: DragEvent) => { if (dragging.current) { e.preventDefault(); e.dataTransfer.dropEffect = 'move'; setOver(target ?? '\u0000out'); } },
    onDragLeave: (e: DragEvent) => { if (!(e.currentTarget as HTMLElement).contains(e.relatedTarget as Node)) setOver(null); },
    onDrop: (e: DragEvent) => {
      e.preventDefault();
      const brain = dragging.current;
      dragging.current = null;
      setOver(null);
      if (!brain) return;
      if (target === null) run({ op: 'unassign', brain });
      else if (!agentOf(target).brains.includes(brain)) run({ op: 'assign', brain, agent: target });
    },
  });
  const chip = (brain: string) => (
    <motion.span key={brain} layout layoutId={`chip-${brain}`} transition={LAYOUT_SPRING} className="chip-slot">
      <span className={'brain-chip' + (isMarked(marked, 'agent', brain) ? ' fresh' : '')} draggable
        onDragStart={e => { dragging.current = brain; e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData(DRAG_TYPE, brain); e.dataTransfer.setData('text/plain', brain); }}
        onDragEnd={() => { dragging.current = null; setOver(null); }}>
        <span className="chip-name">{brain}</span>
        <span className="chip-count">{size(brain)}</span>
      </span>
    </motion.span>
  );

  return (
    <div className="agents">
      <div className="agents-bar">
        <span className="label">Agents in this run</span>
        <div className="stepper" role="group" aria-label="Number of agents">
          <button type="button" onClick={fewer} disabled={agents.length <= 1} aria-label="One agent fewer">−</button>
          <span className="stepper-n" aria-live="polite">{agents.length}</span>
          <button type="button" onClick={more} aria-label="One agent more">+</button>
        </div>
        <p className="help agents-hint">Drag brains onto the agent that should register them. Each agent works in its own session, side by side.</p>
      </div>
      <div className="agent-lanes">
        <AnimatePresence initial={false}>
          {agents.map(name => {
            const agent = agentOf(name);
            const total = agent.brains.reduce((sum, b) => sum + size(b), 0);
            return (
              <motion.div key={name} className={'agent-lane' + (over === name ? ' over' : '') + (isMarked(marked, 'agent', name) ? ' marked' : '')} layout
                initial={{ opacity: 0, scale: 0.98 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.98 }}
                transition={{ duration: DUR.enter, ease: EASE_OUT }} {...lane(name)}>
                <div className="lane-head">
                  <span className="lane-name">{agentLabel(name)}</span>
                  <span className="lane-total">{agent.brains.length ? `${agent.brains.length} brain${agent.brains.length === 1 ? '' : 's'} · ${total} sections` : 'No brains yet'}</span>
                </div>
                <div className="lane-chips">
                  {agent.brains.map(chip)}
                  {!agent.brains.length && <span className="lane-empty">Drop brains here</span>}
                </div>
                <div className="lane-settings">
                  <ModelField value={agent.model} onSet={model => run({ op: 'agent', agent: name, settings: { model } })} />
                  <Select value={agent.effort} aria-label={`${agentLabel(name)}'s effort`} onChange={e => run({ op: 'agent', agent: name, settings: { effort: e.target.value } })}>
                    <option value="">Effort: as your session</option>
                    {EFFORTS.map(x => <option key={x} value={x}>Effort: {x}</option>)}
                  </Select>
                </div>
              </motion.div>
            );
          })}
        </AnimatePresence>
      </div>
      <div className={'not-in-run' + (over === '\u0000out' ? ' over' : '')} {...lane(null)}>
        <span className="lane-name">Not in this run</span>
        <div className="lane-chips">
          {unassigned.map(chip)}
          {!unassigned.length && <span className="lane-empty">Every brain is on an agent. Drag one here to leave it out.</span>}
        </div>
      </div>
      {said && <p className="said bad">{said}</p>}
    </div>
  );
}

function ModelField({ value, onSet }: { value: string; onSet: (v: string) => void }) {
  return (
    <Select value={MODELS.includes(value) || !value ? value : value} aria-label="Model" onChange={e => onSet(e.target.value)}>
      <option value="">Model: as your session</option>
      {MODELS.map(m => <option key={m} value={m}>Model: {m[0].toUpperCase() + m.slice(1)}</option>)}
      {value && !MODELS.includes(value) && <option value={value}>Model: {value}</option>}
    </Select>
  );
}
