import { commonPrefix } from '../ui/names';
import { motion } from 'motion/react';
import { useEffect, useState, type ReactNode } from 'react';
import { EASE_OUT } from '../ui/motion';
import { Icon } from '../ui/Icon';
import { Select } from '../ui/controls';
import { look, lookAway } from '../data/looking';
import { short, useRun, type Row } from '../data/run';
import { CuttingAxis } from '../stage/CuttingAxis';
import { Speaker } from '../stage/Speaker';
import { Stage, useBox, useDirector } from '../stage/Stage';
import { justSwitched, setStageMode, STAGE_IN, STAGE_SHOWN, useStageMode } from '../stage/space/mode';
import { SpaceStage } from '../stage/space/SpaceStage';
import type { Focus } from './focus';
import { Journal } from './Journal';

const PAGE = 4;

export function Workspace({ focus, review, lightbox, onPictures, onReview }: {
  focus: Focus; review: ReactNode; lightbox: boolean;
  onPictures: (numbers: number[], start: number) => void; onReview: (section: string) => void;
}) {
  const run = useRun();
  const [stageRef, box] = useBox<HTMLDivElement>();
  const [cursor, setCursor] = useState({ group: '', page: 0 });
  const space = useStageMode() === '3d' && !review && run.job !== null;
  const pages = Math.max(1, Math.ceil(focus.ids.length / PAGE));
  const group = JSON.stringify(focus.ids);
  const page = group === cursor.group ? cursor.page : 0;
  const onPage = focus.ids.slice(page * PAGE, (page + 1) * PAGE);
  const shown = useDirector(run.job, onPage, run.rows, box, focus.following && page === 0);
  const prefix = commonPrefix(run.rows.map(row => short(row.id)));
  const done = run.status === 'Submitted';
  const open = run.comments.filter(c => !c.revised).length;
  const selected = !focus.following && focus.ids.length === 1 ? focus.ids[0] : '';
  const active = run.status === 'Running' && focus.following && focus.ids.length < run.rows.length;
  const onScreen = onPage.join('\n');
  useEffect(() => { look({ shown: onPage, section: selected }); }, [onScreen, selected]);
  useEffect(() => lookAway, []);
  useEffect(() => {
    if (review || lightbox) return;
    const key = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || (e.target as HTMLElement)?.closest('input, textarea, select, dialog')) return;
      if (e.key.toLowerCase() === 'r' && onPage.length) onReview(onPage[0]);
      if (e.key.toLowerCase() === 'f') focus.follow();
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  });
  return (
    <main className="workspace">
      <Speaker>
        <Journal onPictures={onPictures} onSection={focus.pick} />
      </Speaker>
      <section className="workspace-main" aria-label="Brain sections">
        {!review && <div className="viewer-controls">
          <Select aria-label="Sections to display" className="section-picker"
            value={focus.following ? '/follow' : selected}
            onChange={e => e.target.value === '/follow' ? focus.follow() : focus.pick(e.target.value)}>
            <option value="/follow">{active ? `Agent focus (${focus.ids.length})` : 'Agent focus'}</option>
            <option value="">All sections ({run.rows.length})</option>
            {run.rows.map((row, i) => <option key={row.id} value={row.id} title={row.id}>{i + 1} · {short(row.id).slice(prefix.length)}</option>)}
          </Select>
          {!focus.following && <button type="button" className="ghost-button resume" onClick={focus.follow} title="Follow agent (F)">Follow agent</button>}
          {pages > 1 && (
            <span className="pager">
              <button className="ghost-button" aria-label="Previous page" onClick={() => setCursor({ group, page: (page - 1 + pages) % pages })}><Icon name="back" size={15} /></button>
              <span>{page + 1} / {pages}</span>
              <button className="ghost-button" aria-label="Next page" onClick={() => setCursor({ group, page: (page + 1) % pages })}><Icon name="arrow" size={15} /></button>
            </span>
          )}
          <button className={'ghost-button review-button' + (done ? ' ready' : '')} disabled={!onPage.length} title="Review sections (R)" onClick={() => onReview(onPage[0])}>
            Review{open > 0 && <span className="badge">{open}</span>}
          </button>
          <div className="segments" role="group" aria-label="View">
            {(['2d', '3d'] as const).map(mode => {
              const on = space === (mode === '3d');
              return <button key={mode} className={'segment' + (on ? ' on' : '')} aria-pressed={on} onClick={() => setStageMode(mode)}>
                {on && <motion.span className="segment-ground" layoutId="dimension" />}
                <span className="segment-text">{mode.toUpperCase()}</span>
              </button>;
            })}
          </div>
        </div>}
        {!review && <Progress rows={run.rows} tasks={run.header.tasks} />}
        {space && run.job !== null ? (
          <SpaceStage job={run.job} rows={run.rows} strip={run.strip} shown={shown} box={box} sideRef={stageRef}
            onPick={focus.pick} focus={shown.length === run.rows.length ? [] : shown} />
        ) : (
          <motion.div className="stage" ref={stageRef} initial={justSwitched() ? STAGE_IN : false} animate={STAGE_SHOWN}
            transition={{ duration: 0.24, ease: EASE_OUT }}>
            {review ?? (run.job !== null && <Stage job={run.job} shown={shown} rows={run.rows} box={box} onPick={focus.pick} detailed />)}
            {!review && !shown.length && <p className="stage-loading" role="status">
              {!run.loaded ? 'Loading registration…' : !run.rows.length ? 'No sections in this job.' : 'Loading sections…'}
            </p>}
          </motion.div>
        )}
        {!space && !review && (
          <CuttingAxis job={run.job} rows={run.rows} axis={run.axis} strip={run.strip} focus={focus.ids}
            shown={shown} done={done} onPick={focus.pick} atlas />
        )}
      </section>
    </main>
  );
}

const STEPS = [
  { task: 'position', label: 'Placed', has: (r: Row) => typeof r.position_mm === 'number' && r.position_source !== 'initial' },
  { task: 'transform', label: 'Aligned', has: (r: Row) => Boolean(r.transform) },
  { task: 'nonlinear', label: 'Warped', has: (r: Row) => Boolean(r.deformation) },
] as const;

function Progress({ rows, tasks }: { rows: Row[]; tasks: unknown }) {
  const asked = Array.isArray(tasks) ? (tasks as string[]) : null;
  const steps = STEPS.filter(s => !asked || asked.includes(s.task));
  if (!rows.length || !steps.length) return null;
  const counts = steps.map(s => rows.filter(s.has).length);
  return (
    <section className="progress" aria-label="Registration progress">
      <ol className="progress-steps">
        {steps.map((s, i) => {
          const n = counts[i];
          return (
            <li key={s.task} className={'meter' + (n === rows.length ? ' full' : n === 0 ? ' none' : '')}>
              <span className="meter-label">{s.label}</span>
              <span className="meter-count">{n} of {rows.length}</span>
              <span className="meter-bar">
                <motion.span className="meter-fill" initial={false} animate={{ scaleX: n / rows.length }} transition={{ duration: 0.5, ease: EASE_OUT }} />
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
