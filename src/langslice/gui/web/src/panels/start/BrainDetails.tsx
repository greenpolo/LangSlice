import { motion } from 'motion/react';
import { useEffect, useId, useState } from 'react';
import { inheritedNumber, recordedLine, useProjects, type Brain, type EditOp, type ProjectView } from '../../data/projects';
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
  const pixel = brain.pixel_size_um;
  const perFile = pixel !== null && typeof pixel === 'object' ? Object.keys(pixel).length : 0;
  const planes = choices?.planes ?? ['coronal', 'sagittal', 'horizontal'];
  return (
    <motion.div className="brain-details" initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
      transition={{ duration: DUR.disclose, ease: EASE_OUT }}>
      <div className="brain-details-inner">
        <p className="help brain-details-lead">Settings for {name} only. Leave fields blank to use project settings or image metadata.</p>
        <div className="detail-grid">
          <label className="detail" htmlFor={`${ids}-atlas`}>
            <span className="detail-label">Atlas</span>
            <Select id={`${ids}-atlas`} className={brain.atlas ? '' : 'inherited'} value={brain.atlas ?? ''} onChange={e => set({ atlas: e.target.value || null })}>
              <option value="">{project.atlas}</option>
              {choices && <AtlasOptions atlases={choices.atlases.filter(a => a.name !== project.atlas || brain.atlas === project.atlas)} />}
            </Select>
          </label>
          <label className="detail" htmlFor={`${ids}-plane`}>
            <span className="detail-label">Cutting plane</span>
            <Select id={`${ids}-plane`} className={brain.plane ? '' : 'inherited'} value={brain.plane ?? ''} onChange={e => set({ plane: (e.target.value || null) as Brain['plane'] })}>
              <option value="">{capital(project.plane)}</option>
              {planes.filter(p => p !== project.plane || brain.plane === project.plane).map(p => <option key={p} value={p}>{capital(p)}</option>)}
            </Select>
          </label>
          <NumberFact label="Thickness" unit="µm" value={brain.thickness_um} fallback={inheritedNumber(project.thickness_um) ?? 'Not set'} onSet={v => set({ thickness_um: v })} />
          <NumberFact label="Interval" unit="µm" value={brain.interval_um} fallback={inheritedNumber(project.interval_um) ?? 'Not set'} onSet={v => set({ interval_um: v })} />
          <NumberFact label="Pixel size" unit="µm" value={typeof pixel === 'number' ? pixel : null} keep={perFile > 0}
            fallback={perFile ? `Per file (${perFile} ${perFile === 1 ? 'file' : 'files'})` : inheritedNumber(project.pixel_size_um) ?? recordedLine(view.pixels?.[name])}
            onSet={v => set({ pixel_size_um: v })} />
        </div>
        <CellMaps name={name} cells={brain.cells} near={brain.images[0] ?? ''} onSet={cells => set({ cells })} />
      </div>
    </motion.div>
  );
}

const capital = (word: string) => word[0].toUpperCase() + word.slice(1);

export function NumberFact({ label, unit, value, fallback, onSet, keep = false }: {
  label: string; unit: string; value: number | null; fallback: string; onSet: (v: number | null) => void; keep?: boolean;
}) {
  const id = useId();
  const [text, setText] = useState(value === null ? '' : String(value));
  const [focused, setFocused] = useState(false);
  const [invalid, setInvalid] = useState(false);
  const number = text.trim() === '' ? null : Number(text);
  const valid = number === null || (Number.isFinite(number) && number > 0);
  useEffect(() => {
    if (!focused && !invalid) setText(value === null ? '' : String(value));
  }, [value, focused, invalid]);
  const commit = () => {
    setFocused(false);
    if (!valid) { setInvalid(true); return; }
    if (number !== value && !(keep && number === null)) onSet(number);
  };
  return (
    <label className="detail" htmlFor={id}>
      <span className="detail-label">{label}</span>
      <span className="unit">
        <input id={id} className="unit-input" inputMode="decimal" value={text} placeholder={fallback}
          aria-invalid={invalid} aria-describedby={invalid ? id + '-problem' : undefined}
          onFocus={() => setFocused(true)} onBlur={commit}
          onChange={e => { setInvalid(false); setText(e.target.value); }}
          onKeyDown={e => {
            if (e.key === 'Enter') e.currentTarget.blur();
            if (e.key === 'Escape') {
              setText(value === null ? '' : String(value));
              setInvalid(false);
            }
          }} />
        <span className="unit-name">{unit}</span>
      </span>
      {invalid && <span id={id + '-problem'} className="measurement-error" role="alert">
        Not saved. Enter a number above zero or press Esc to reset.
      </span>}
    </label>
  );
}
