// A brain's cell maps: the files of its segmented cells, a folder of files each named like
// its section, or one table. Each becomes a channel of the brain's job's `inputs.cells`,
// named after its file; what the cells mark, their units and the like the person writes in
// the brain's notes, where the agent reads them.
import { AnimatePresence, motion } from 'motion/react';
import { useState } from 'react';
import { displayPath, fileName, useProjects, type Cells } from '../../data/projects';
import { Browser, Sheet } from '../browse/Browser';
import { DUR, EASE_OUT } from '../../ui/motion';

const TABLE = /\.(csv|tsv|csv\.gz|tsv\.gz|parquet)$/i;
const NAME_MAX = 26;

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
    } else onSet(cells.map((c, k) => (k === target ? { ...c, ...placed(path) } : c)));
  };
  return (
    <div className="cell-maps">
      <div className="cell-maps-head">
        <span className="detail-label">Cell maps</span>
        <button type="button" className="link" onClick={() => setBrowsing('new')}>Add cell maps…</button>
      </div>
      {!cells.length && <p className="help">Segmented cells of {name}: a folder of files named like the sections, or one table. Every cell is placed in the atlas.</p>}
      <AnimatePresence initial={false}>
        {cells.map((c, i) => (
          <motion.div key={`${i}-${c.table || c.folder}`} className="cell-row" layout
            initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }} exit={{ opacity: 0, height: 0 }}
            transition={{ duration: DUR.disclose, ease: EASE_OUT }}>
            <div className="cell-place">
              <span className="cell-path" title={c.table || c.folder}>{displayPath(c.table || c.folder, home)}</span>
              <button type="button" className="link" onClick={() => setBrowsing(i)}>Change…</button>
              <button type="button" className="icon-button cell-remove" aria-label={`Remove cell map ${c.channel}`} onClick={() => onSet(cells.filter((_, k) => k !== i))}>×</button>
            </div>
          </motion.div>
        ))}
      </AnimatePresence>
      {cells.length > 0 && <p className="help">What each marks, its units or anything else about it goes in the brain's notes.</p>}
      <Sheet open={browsing !== null}>
        <Browser mode="cells" title={browsing === 'new' ? `Cell maps of ${name}` : 'Where these cells are'} action="Use this folder"
          start={start} onPick={pick} onClose={() => setBrowsing(null)} />
      </Sheet>
    </div>
  );
}
