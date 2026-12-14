import { motion } from 'motion/react';
import { useEffect, useId, useState } from 'react';
import { edit, useProjects, type Atlas, type Plane, type ProjectView, type Settings, type Task } from '../../data/projects';
import { Select, Tick } from '../../ui/controls';
import { DUR, EASE_IN_OUT } from '../../ui/motion';
import { NumberFact } from './BrainDetails';

export function AtlasOptions({ atlases }: { atlases: Atlas[] }) {
  const groups = [...new Set(atlases.map(a => a.species))];
  return (
    <>
      {groups.map(g => (
        <optgroup key={g} label={g}>
          {atlases.filter(a => a.species === g).map(a => <option key={a.name} value={a.name}>{a.name}</option>)}
        </optgroup>
      ))}
    </>
  );
}

function useSet() {
  const [said, setSaid] = useState('');
  const set = async (settings: Partial<Settings>) => setSaid(await edit({ op: 'settings', settings }));
  return { said, set };
}

export function Experiment({ view }: { view: ProjectView }) {
  const project = view.project!;
  const choices = useProjects(s => s.choices);
  const marked = useProjects(s => s.marked);
  const ids = useId();
  const { said, set } = useSet();
  const about = choices?.atlases.find(a => a.name === project.atlas)?.about ?? '';
  const planes: Plane[] = choices?.planes ?? ['coronal', 'sagittal', 'horizontal'];
  const fresh = (name: string) => (marked[`project\u0000${name}`] ?? 0) > Date.now();
  return (
    <div className="experiment">
      <div className={'field' + (fresh('atlas') ? ' fresh-field' : '')}>
        <label className="label" htmlFor={`${ids}-atlas`}>Atlas</label>
        <Select id={`${ids}-atlas`} value={project.atlas} onChange={e => set({ atlas: e.target.value })}>
          {choices ? <AtlasOptions atlases={choices.atlases} /> : <option value={project.atlas}>{project.atlas}</option>}
        </Select>
        {about && <p className="help clamp">{about}</p>}
      </div>
      <div className={'field' + (fresh('plane') ? ' fresh-field' : '')}>
        <span className="label">Cutting plane</span>
        <Segments value={project.plane} options={planes} onPick={plane => set({ plane })} />
      </div>
      <div className={'experiment-units' + (['thickness_um', 'interval_um', 'pixel_size_um'].some(fresh) ? ' fresh-field' : '')}>
        <NumberFact label="Section thickness" unit="µm" value={project.thickness_um} shared={null} onSet={v => set({ thickness_um: v })} />
        <NumberFact label="Interval between sections" unit="µm" value={project.interval_um} shared={null} onSet={v => set({ interval_um: v })} />
        <NumberFact label="Pixel size" unit="µm" value={project.pixel_size_um} shared={null} detected={view.detected?.all} onSet={v => set({ pixel_size_um: v })} />
      </div>
      <p className="help">The same for every brain. A brain that differs says so under its own Details.</p>
      {said && <p className="said bad">{said}</p>}
    </div>
  );
}

export function Segments<T extends string>({ value, options, onPick }: { value: T; options: T[]; onPick: (v: T) => void }) {
  const id = useId();
  return (
    <div className="segments" role="radiogroup">
      {options.map(o => (
        <button key={o} type="button" role="radio" aria-checked={o === value} className={'segment' + (o === value ? ' on' : '')} onClick={() => onPick(o)}>
          {o === value && <motion.span layoutId={`${id}-ground`} className="segment-ground" transition={{ duration: DUR.indicator, ease: EASE_IN_OUT }} />}
          <span className="segment-text">{o[0].toUpperCase() + o.slice(1)}</span>
        </button>
      ))}
    </div>
  );
}

export function WhatToDo({ view }: { view: ProjectView }) {
  const project = view.project!;
  const choices = useProjects(s => s.choices);
  const marked = useProjects(s => s.marked);
  const { said, set } = useSet();
  const tasks = choices?.tasks ?? [];
  const toggle = (task: Task) => {
    const on = project.tasks.includes(task);
    const next = tasks.map(t => t.name).filter(t => (t === task ? !on : project.tasks.includes(t)));
    set({ tasks: next });
  };
  const fresh = (name: string) => (marked[`project\u0000${name}`] ?? 0) > Date.now();
  return (
    <div className="what">
      <div className={'task-cards' + (fresh('tasks') ? ' fresh-field' : '')}>
        {tasks.map((t, i) => {
          const on = project.tasks.includes(t.name);
          return (
            <label key={t.name} className={'task-card' + (on ? ' on' : '')}>
              <input type="checkbox" className="native" checked={on} onChange={() => toggle(t.name)} />
              <span className="task-top"><span className="task-n">{i + 1}</span><Tick /></span>
              <span className="task-label">{t.label}</span>
              <span className="task-about">{t.about}</span>
            </label>
          );
        })}
      </div>
      {choices && (
        <div className={'field' + (fresh('exports') ? ' fresh-field' : '')}>
          <span className="label">Where you'll use the results</span>
          <div className="export-ticks">
            {choices.exports.map(x => {
              const on = project.exports.includes(x.name);
              return (
                <label key={x.name} className="check">
                  <input type="checkbox" className="native" checked={on}
                    onChange={() => set({ exports: choices.exports.map(e => e.name).filter(n => (n === x.name ? !on : project.exports.includes(n))) })} />
                  <Tick />
                  <span className="check-words"><span className="check-text">{x.label}</span><span className="help">{x.about}</span></span>
                </label>
              );
            })}
          </div>
          <p className="help">Once a brain is checked, your agent prepares the files these programs open.</p>
        </div>
      )}
      <Instructions view={view} fresh={fresh('instructions')} onSet={instructions => set({ instructions })} />
      {said && <p className="said bad">{said}</p>}
    </div>
  );
}

function Instructions({ view, fresh, onSet }: { view: ProjectView; fresh: boolean; onSet: (text: string) => void }) {
  const held = view.project!.instructions;
  const choices = useProjects(s => s.choices);
  const [text, setText] = useState(held);
  const [focused, setFocused] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const id = useId();
  useEffect(() => { if (!focused) setText(held); }, [held, focused]);
  const lines = held.split('\n');
  const engineOff = (line: string) => lines.some(l => l.trim() === line);
  const toggleEngine = (line: string) => {
    const next = engineOff(line) ? lines.filter(l => l.trim() !== line) : [...lines.filter((l, i) => l.trim() || i < lines.length - 1), line];
    onSet(next.join('\n').replace(/^\n+/, ''));
  };
  return (
    <div className={'field' + (fresh ? ' fresh-field' : '')}>
      <label className="label" htmlFor={id}>Tell the agents</label>
      <textarea id={id} className="input notes" rows={4} value={text} spellCheck
        placeholder={'Anything about this experiment the agents should know, as you would tell a colleague.\nFor example: the left hemisphere is marked with a blade cut; sections 30 to 34 are torn.'}
        onFocus={() => setFocused(true)} onChange={e => setText(e.target.value)}
        onBlur={() => { setFocused(false); if (text !== held) onSet(text); }} />
      <p className="help">Given to every agent as you wrote it. Notes on one brain go under that brain.</p>
      <button type="button" className="disclosure-summary advanced-toggle" aria-expanded={advanced} onClick={() => setAdvanced(a => !a)}>
        <span className="chevron" aria-hidden="true" />Advanced
      </button>
      {advanced && choices && (
        <motion.div className="advanced-body" initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }} transition={{ duration: DUR.disclose }}>
          <p className="help">Engines the agents may use. Turning one off adds a line to what the agents are told.</p>
          <div className="engine-ticks">
            {choices.engines.map(engine => {
              const on = !engineOff(engine.line);
              return (
                <label key={engine.name} className="check">
                  <input type="checkbox" className="native" checked={on} onChange={() => toggleEngine(engine.line)} />
                  <Tick />
                  <span className="check-words"><span className="check-text">{engine.name}</span><span className="help">{engine.about}</span></span>
                </label>
              );
            })}
          </div>
        </motion.div>
      )}
    </div>
  );
}
