import { motion } from 'motion/react';
import { useEffect, useId, useState } from 'react';
import { useProjects, type Brain, type DetectedSize, type EditOp, type ProjectView } from '../../data/projects';
import { Select } from '../../ui/controls';
import { DUR, EASE_OUT } from '../../ui/motion';
import { CellMaps } from './CellMaps';
import { AtlasOptions } from './Experiment';

type Facts = Partial<Omit<Brain, 'images'>>;

export function BrainDetails({ name, view, run }: { name: string; view: ProjectView; run: (...ops: EditOp[]) => Promise<void> }) {
  const project = view.project!;
  const brain = project.brains[name];
  const choices = useProjects(s => s.choices);
  const ids = useId();
  const set = (facts: Facts) => run({ op: 'facts', brain: name, facts });
  if (!brain) return null;
  return (
    <motion.div className="brain-details" initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
      transition={{ duration: DUR.disclose, ease: EASE_OUT }}>
      <div className="brain-details-inner">
        <p className="help brain-details-lead">Only what differs for {name}. Left empty, the experiment's value holds.</p>
        <div className="detail-grid">
          <label className="detail" htmlFor={`${ids}-atlas`}>
            <span className="detail-label">Atlas</span>
            <Select id={`${ids}-atlas`} value={brain.atlas ?? ''} onChange={e => set({ atlas: e.target.value || null })}>
              <option value="">As the experiment ({project.atlas})</option>
              {choices && <AtlasOptions atlases={choices.atlases} />}
            </Select>
          </label>
          <label className="detail" htmlFor={`${ids}-plane`}>
            <span className="detail-label">Cutting plane</span>
            <Select id={`${ids}-plane`} value={brain.plane ?? ''} onChange={e => set({ plane: (e.target.value || null) as Brain['plane'] })}>
              <option value="">As the experiment ({project.plane})</option>
              {(choices?.planes ?? ['coronal', 'sagittal', 'horizontal']).map(p => <option key={p} value={p}>{p[0].toUpperCase() + p.slice(1)}</option>)}
            </Select>
          </label>
          <NumberFact label="Thickness" unit="µm" value={brain.thickness_um} shared={project.thickness_um} onSet={v => set({ thickness_um: v })} />
          <NumberFact label="Interval" unit="µm" value={brain.interval_um} shared={project.interval_um} onSet={v => set({ interval_um: v })} />
          <NumberFact label="Pixel size" unit="µm" value={typeof brain.pixel_size_um === 'number' ? brain.pixel_size_um : null}
            perFile={brain.pixel_size_um !== null && typeof brain.pixel_size_um === 'object' ? Object.keys(brain.pixel_size_um).length : 0}
            shared={project.pixel_size_um} detected={view.detected?.brains[name]} onSet={v => set({ pixel_size_um: v })} />
          <TextFact label="Stain" value={brain.stain} placeholder="DAPI, Nissl, cFos…" onSet={v => set({ stain: v })} />
          <TextFact label="Start from a registration" value={brain.registration} placeholder="QuickNII, VisuAlign or DeepSlice file" mono wide onSet={v => set({ registration: v })} />
        </div>
        <CellMaps name={name} cells={brain.cells} near={brain.images[0] ?? ''} onSet={cells => set({ cells })} />
      </div>
    </motion.div>
  );
}

function emptyWords(perFile: number, shared: number | null, sharedWord: string, detected?: DetectedSize): string {
  if (perFile > 0) return `Per file (${perFile} ${perFile === 1 ? 'file' : 'files'})`;
  if (shared !== null) return `${shared} (${sharedWord})`;
  if (!detected) return '';
  const { pixel_size_um: size, tagged, files, sizes } = detected;
  if (size !== null) return tagged === files ? `${size} (auto-detected)` : `${size} (auto-detected in ${tagged} of ${files})`;
  if (sizes > 1) return `Auto-detected per file (${sizes} sizes)`;
  return 'Not in the files';
}

export function NumberFact({ label, unit, value, shared, onSet, sharedWord = 'experiment', perFile = 0, detected }: {
  label: string; unit: string; value: number | null; shared: number | null; onSet: (v: number | null) => void; sharedWord?: string; perFile?: number;
  detected?: DetectedSize;
}) {
  const id = useId();
  const [text, setText] = useState(value === null ? '' : String(value));
  const [focused, setFocused] = useState(false);
  useEffect(() => { if (!focused) setText(value === null ? '' : String(value)); }, [value, focused]);
  const commit = () => {
    setFocused(false);
    const v = text.trim() === '' ? null : Number(text);
    if ((v === null && perFile > 0) || (v !== null && !(Number.isFinite(v) && v > 0))) { setText(value === null ? '' : String(value)); return; }
    if (v !== value) onSet(v);
  };
  return (
    <label className="detail" htmlFor={id}>
      <span className="detail-label">{label}</span>
      <span className="unit">
        <input id={id} className="unit-input" inputMode="decimal" value={text}
          placeholder={emptyWords(perFile, shared, sharedWord, detected)}
          onFocus={() => setFocused(true)} onChange={e => setText(e.target.value)} onBlur={commit}
          onKeyDown={e => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); }} />
        <span className="unit-name">{unit}</span>
      </span>
    </label>
  );
}

export function TextFact({ label, value, placeholder, onSet, mono, wide }: {
  label: string; value: string; placeholder: string; onSet: (v: string) => void; mono?: boolean; wide?: boolean;
}) {
  const id = useId();
  const [text, setText] = useState(value);
  const [focused, setFocused] = useState(false);
  useEffect(() => { if (!focused) setText(value); }, [value, focused]);
  return (
    <label className={'detail' + (wide ? ' wide' : '')} htmlFor={id}>
      <span className="detail-label">{label}</span>
      <input id={id} className={'input' + (mono ? ' path' : '')} value={text} placeholder={placeholder} spellCheck={!mono}
        onFocus={() => setFocused(true)} onChange={e => setText(e.target.value)}
        onBlur={() => { setFocused(false); if (text !== value) onSet(text.trim()); }}
        onKeyDown={e => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); }} />
    </label>
  );
}
