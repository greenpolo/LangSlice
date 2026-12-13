// A brain's cell maps: one row per channel of segmented cells, each with its name, what it
// marks, where its cells are (a folder of files, each matched to a section by name, or one
// table with a column naming each row's section) and the units of their coordinates. They
// become the brain's job's `inputs.cells`; the server checks every row.
import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useId, useState } from 'react';
import { displayPath, fileName, useProjects, type Cells } from '../../data/projects';
import { Browser, Sheet } from '../browse/Browser';
import { Select } from '../../ui/controls';
import { DUR, EASE_OUT } from '../../ui/motion';

const TABLE = /\.(csv|tsv|csv\.gz|tsv\.gz|parquet)$/i;
const NAME_MAX = 26;
type Units = 'px' | 'um' | 'other';

const folderOf = (path: string) => path.replace(/[\\/][^\\/]*$/, '');

function channelName(path: string, taken: string[]) {
  const base = fileName(path).replace(TABLE, '').replace(/\.[^.]+$/, '');
  const clean = base.replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^[_-]+/, '').slice(0, NAME_MAX) || 'cells';
  let name = clean;
  for (let n = 2; taken.includes(name); n += 1) name = `${clean.slice(0, NAME_MAX - String(n).length - 1)}_${n}`;
  return name;
}

export function CellMaps({ name, cells, near, onSet }: { name: string; cells: Cells[]; near: string; onSet: (cells: Cells[]) => Promise<void> }) {
  const home = useProjects(s => s.home);
  const [browsing, setBrowsing] = useState<number | 'new' | null>(null);
  const last = cells[cells.length - 1];
  const start = last ? folderOf(last.table || last.folder) : near ? folderOf(folderOf(near)) : home;
  const change = (i: number, row: Partial<Cells>) => onSet(cells.map((c, k) => (k === i ? { ...c, ...row } : c)));
  const placed = (path: string): Partial<Cells> => (TABLE.test(path)
    ? { table: path, folder: '' }
    : { folder: path, table: '', section_column: '' });
  const pick = (paths: string[]) => {
    const path = paths[0];
    const target = browsing;
    setBrowsing(null);
    if (!path || target === null) return;
    if (target === 'new') {
      const row: Cells = { channel: channelName(path, cells.map(c => c.channel)), marker: '', folder: '', table: '', section_column: '', units: 'px', pixel_size_um: null };
      onSet([...cells, { ...row, ...placed(path) }]);
    } else change(target, placed(path));
  };
  return (
    <div className="cell-maps">
      <div className="cell-maps-head">
        <span className="detail-label">Cell maps</span>
        <button type="button" className="link" onClick={() => setBrowsing('new')}>Add cell maps…</button>
      </div>
      {!cells.length && <p className="help">Segmented cells of {name}, one channel each (a folder of files named like the sections, or one table). The agents can register on them, and every cell is placed in the atlas.</p>}
      <AnimatePresence initial={false}>
        {cells.map((c, i) => (
          <motion.div key={`${i}-${c.table || c.folder}`} className="cell-row" layout
            initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }} exit={{ opacity: 0, height: 0 }}
            transition={{ duration: DUR.disclose, ease: EASE_OUT }}>
            <div className="cell-row-inner">
              <Field label="Channel" value={c.channel} onSet={v => change(i, { channel: v })} />
              <Field label="What it marks" value={c.marker} placeholder="TH: dopamine neurons" onSet={v => change(i, { marker: v })} />
              <div className="detail wide">
                <span className="detail-label">{c.table ? 'Table' : 'Folder'}</span>
                <span className="cell-place">
                  <span className="cell-path" title={c.table || c.folder}>{displayPath(c.table || c.folder, home)}</span>
                  <button type="button" className="link" onClick={() => setBrowsing(i)}>Change…</button>
                </span>
              </div>
              {c.table && <Field label="Section column" value={c.section_column} placeholder="Found from the table" onSet={v => change(i, { section_column: v })} />}
              <UnitsField cells={c} onSet={row => change(i, row)} />
              <button type="button" className="icon-button cell-remove" aria-label={`Remove cell map ${c.channel}`} onClick={() => onSet(cells.filter((_, k) => k !== i))}>×</button>
            </div>
          </motion.div>
        ))}
      </AnimatePresence>
      <Sheet open={browsing !== null}>
        <Browser mode="cells" title={browsing === 'new' ? `Cell maps of ${name}` : 'Where this channel\'s cells are'} action="Use this folder"
          start={start} onPick={pick} onClose={() => setBrowsing(null)} />
      </Sheet>
    </div>
  );
}

function UnitsField({ cells, onSet }: { cells: Cells; onSet: (row: Partial<Cells>) => void }) {
  const id = useId();
  const units: Units = cells.units === 'um' ? 'um' : cells.pixel_size_um !== null ? 'other' : 'px';
  const [size, setSize] = useState(cells.pixel_size_um === null ? '' : String(cells.pixel_size_um));
  const [other, setOther] = useState(units === 'other');
  useEffect(() => { setSize(cells.pixel_size_um === null ? '' : String(cells.pixel_size_um)); setOther(units === 'other'); }, [cells.pixel_size_um, units]);
  const pickUnits = (next: Units) => {
    if (next === 'other') { setOther(true); return; }
    setOther(false);
    onSet({ units: next, pixel_size_um: null });
  };
  const commitSize = () => {
    const v = Number(size);
    if (size.trim() && Number.isFinite(v) && v > 0 && v !== cells.pixel_size_um) onSet({ units: 'px', pixel_size_um: v });
  };
  return (
    <label className="detail" htmlFor={id}>
      <span className="detail-label">Coordinates in</span>
      <span className="cell-units">
        <Select id={id} value={other ? 'other' : units} onChange={e => pickUnits(e.target.value as Units)}>
          <option value="px">Pixels of the section images</option>
          <option value="um">Micrometres</option>
          <option value="other">Pixels of another size</option>
        </Select>
        {other && (
          <span className="unit cell-size">
            <input className="unit-input" inputMode="decimal" value={size} placeholder="Pixel size" aria-label="Pixel size of the cell coordinates"
              onChange={e => setSize(e.target.value)} onBlur={commitSize} onKeyDown={e => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); }} />
            <span className="unit-name">µm</span>
          </span>
        )}
      </span>
    </label>
  );
}

function Field({ label, value, placeholder, onSet }: { label: string; value: string; placeholder?: string; onSet: (v: string) => void }) {
  const id = useId();
  const [text, setText] = useState(value);
  const [focused, setFocused] = useState(false);
  useEffect(() => { if (!focused) setText(value); }, [value, focused]);
  return (
    <label className="detail" htmlFor={id}>
      <span className="detail-label">{label}</span>
      <input id={id} className="input" value={text} placeholder={placeholder}
        onFocus={() => setFocused(true)} onChange={e => setText(e.target.value)}
        onBlur={() => { setFocused(false); if (text.trim() !== value) onSet(text.trim()); }}
        onKeyDown={e => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); }} />
    </label>
  );
}
