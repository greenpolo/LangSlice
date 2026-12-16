// A brain's cell maps: the files of its segmented cells, a folder of files each named like
// its section, or one table. Each becomes a channel of the brain's job's `inputs.cells`,
// named after its file; what the cells mark, their units and the like the person writes in
// the brain's notes, where the agent reads them.
import { AnimatePresence, motion } from 'motion/react';
import { useState } from 'react';
import { pick, type PickKind } from '../../data/pick';
import { displayPath, fileName, useProjects, type Cells } from '../../data/projects';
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

export function CellMaps({ cells, near, onSet }: { cells: Cells[]; near: string; onSet: (cells: Cells[]) => Promise<void> }) {
  const home = useProjects(s => s.home);
  const [choosing, setChoosing] = useState(false);
  const [unreached, setUnreached] = useState('');
  const last = cells[cells.length - 1];
  const start = last ? folderOf(last.table || last.folder) : near ? folderOf(folderOf(near)) : '';
  const placed = (path: string): Partial<Cells> => (TABLE.test(path)
    ? { table: path, folder: '' }
    : { folder: path, table: '', section_column: '' });
  async function choose(kind: PickKind, target: number | 'new') {
    setChoosing(true);
    setUnreached('');
    const picked = await pick(kind, start);
    setUnreached(picked.error);
    setChoosing(false);
    const path = picked.paths[0];
    if (!path) return;
    if (target === 'new') {
      const row: Cells = { channel: channelName(path, cells.map(c => c.channel)), marker: '', folder: '', table: '', section_column: '', units: 'px', pixel_size_um: null };
      await onSet([...cells, { ...row, ...placed(path) }]);
    } else await onSet(cells.map((c, k) => (k === target ? { ...c, ...placed(path) } : c)));
  }
  return (
    <div className="cell-maps">
      <div className="cell-maps-head">
        <span className="detail-label">Cell maps</span>
        <span className="cell-adders">
          <button type="button" className="link" disabled={choosing} onClick={() => choose('cell-table', 'new')}>Add a table…</button>
          <button type="button" className="link" disabled={choosing} onClick={() => choose('cell-folder', 'new')}>Add a folder…</button>
        </span>
      </div>
      {unreached && <p className="said bad" role="alert">{unreached}</p>}
      {!cells.length && <p className="help">Choose a single table or a folder with one file per section. Match the filenames to the section names.</p>}
      <AnimatePresence initial={false}>
        {cells.map((c, i) => (
          <motion.div key={`${i}-${c.table || c.folder}`} className="cell-row" layout
            initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }} exit={{ opacity: 0, height: 0 }}
            transition={{ duration: DUR.disclose, ease: EASE_OUT }}>
            <div className="cell-place">
              <span className="cell-path" title={c.table || c.folder}>{displayPath(c.table || c.folder, home)}</span>
              <button type="button" className="link" disabled={choosing}
                onClick={() => choose(c.table ? 'cell-table' : 'cell-folder', i)}>Change…</button>
              <button type="button" className="icon-button cell-remove" aria-label={`Remove cell map ${c.channel}`} onClick={() => onSet(cells.filter((_, k) => k !== i))}>×</button>
            </div>
          </motion.div>
        ))}
      </AnimatePresence>
      {cells.length > 0 && <p className="help">Include the markers and units in this brain’s notes.</p>}
    </div>
  );
}
