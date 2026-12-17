// The Review & export tab: check the brains the agents registered and write them out. The
// rail lists the project's brains that have a job and the shown brain's sections in stack
// order; the middle shows one section deep-zoomable with its atlas borders (DeepZoom), where
// boxes and comments are kept in the job's review.json for the agent; the Export panel on
// the right writes the brain for another program. The keys: ← → (or ↑ ↓) step through the
// sections, Shift with them through the brains, B toggles the borders, N the region names,
// C draws a comment box, 0 fits the section.
import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { go, useNav } from '../data/nav';
import { look, lookAway } from '../data/looking';
import { chooseJob, short, useRun } from '../data/run';
import { naturalCompare, useProjects } from '../data/projects';
import { Export } from '../panels/export/Export';
import { Select } from '../ui/controls';
import { Icon } from '../ui/Icon';
import { DUR, EASE_OUT } from '../ui/motion';
import { commonPrefix } from '../ui/names';
import { DeepZoom } from './DeepZoom';
import './review.css';

const OPACITY = { initial: 0.85, min: 0.15 };
// What the person last reviewed and how, kept while the window is open: Run follows the
// agent from brain to brain, so coming back here returns to the brain and section left.
const kept = { job: null as number | null, section: '', borders: true, names: true, opacity: OPACITY.initial };

// Open this tab on a section of a job (the Run tab's Review): what the person asked for wins
// over the brain reviewed last.
export function openReview(job: number | null, section: string) {
  if (job !== null) Object.assign(kept, { job, section });
  go({ tab: 'review', section });
}

export function ReviewTab({ projectMode }: { projectMode: boolean }) {
  const nav = useNav();
  const job = useRun(s => s.job);
  const rows = useRun(s => s.rows);
  const loaded = useRun(s => s.loaded);
  const comments = useRun(s => s.comments);
  const handoff = useRun(s => s.jobs?.find(j => j.index === s.job)?.review ?? null);
  const project = useProjects(s => s.view?.project ?? null);
  const run = useProjects(s => s.run);
  const brains = useMemo(() => (projectMode && project && run
    ? Object.keys(project.brains).filter(b => run.brains[b]?.job != null).sort(naturalCompare)
    : []), [projectMode, project, run]);
  const brain = brains.find(b => run?.brains[b]?.job === job) ?? '';

  // Once the job named in the address is applied: the brain reviewed last, else the shown
  // job if it is a brain of this project's, else the first one.
  const jobsKnown = useRun(s => s.jobs !== null);
  const arrived = useRef(false);
  const returning = useRef<number | null>(null);
  useEffect(() => {
    if (!projectMode || !run || !brains.length || !jobsKnown || job === null) return;
    if (!arrived.current) {
      arrived.current = true;
      const back = kept.job !== null && brains.some(b => run.brains[b]?.job === kept.job) ? kept.job : null;
      if (back !== null && back !== job) {
        returning.current = back;
        chooseJob(back);
        go({ section: kept.section });
        return;
      }
    }
    if (brain || returning.current !== null) return;
    const first = run.brains[brains[0]]?.job;
    if (first != null) chooseJob(first);
  }, [projectMode, run, brains, brain, jobsKnown, job]);
  useEffect(() => {
    if (returning.current !== null && job !== returning.current) return;
    returning.current = null;
    if (brain) { kept.job = job; kept.section = nav.section; }
  }, [brain, job, nav.section]);

  const index = Math.max(0, rows.findIndex(r => r.id === nav.section));
  const row = rows[Math.min(index, rows.length - 1)];
  const [borders, setBorders] = useState(kept.borders);
  const [opacity, setOpacity] = useState(kept.opacity);
  const [names, setNames] = useState(kept.names);
  useEffect(() => { Object.assign(kept, { borders, opacity, names }); }, [borders, opacity, names]);
  const [commenting, setCommenting] = useState(false);
  const [fit, setFit] = useState(0);
  const prefix = commonPrefix(rows.map(r => short(r.id)));
  const open = comments.filter(c => !c.revised);

  const stepSection = (d: number) => {
    if (!rows.length) return;
    const next = rows[(index + d + rows.length) % rows.length];
    go({ section: next.id });
  };
  const stepBrain = (d: number) => {
    if (brains.length < 2 || !run) return;
    const at = Math.max(0, brains.indexOf(brain));
    const next = run.brains[brains[(at + d + brains.length) % brains.length]]?.job;
    if (next != null) { chooseJob(next); go({ section: '' }); }
  };

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if ((e.target as HTMLElement)?.closest('input, textarea, select, dialog')) return;
      const back = e.key === 'ArrowLeft' || e.key === 'ArrowUp';
      const on = e.key === 'ArrowRight' || e.key === 'ArrowDown';
      if (back || on) {
        e.preventDefault();
        if (e.shiftKey) stepBrain(on ? 1 : -1); else stepSection(on ? 1 : -1);
      } else if (e.key === 'b' || e.key === 'B') setBorders(v => !v);
      else if (e.key === 'n' || e.key === 'N') setNames(v => !v);
      else if (e.key === 'c' || e.key === 'C') setCommenting(v => !v);
      else if (e.key === '0') setFit(n => n + 1);
      else if (e.key === 'Escape') setCommenting(false);
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  });

  useEffect(() => { look({ brain, section: row?.id ?? '', shown: row ? [row.id] : [] }); }, [brain, row?.id]);
  useEffect(() => lookAway, []);

  if (projectMode && run && !brains.length) {
    return (
      <div className="watch-none">
        <h1 className="empty-title">Nothing to review yet</h1>
        <p className="help">A brain appears here once its agent has started registering it.</p>
        <button type="button" className="button primary" onClick={() => go({ tab: 'start', step: 'launch' })}>View prompt</button>
      </div>
    );
  }
  return (
    <div className="review-tab">
      <aside className="review-rail" aria-label="Brains and sections">
        {brains.length > 0 && (
          <Select className="rail-brain" aria-label="Brain" value={brain}
            onChange={e => { const next = run?.brains[e.target.value]?.job; if (next != null) { chooseJob(next); go({ section: '' }); } }}>
            {!brain && <option value="">Choose a brain</option>}
            {brains.map(b => <option key={b} value={b}>{b}</option>)}
          </Select>
        )}
        <SectionList job={job} rows={rows} prefix={prefix} shown={row?.id ?? ''} comments={open.map(c => c.section)} />
      </aside>
      <section className="review-main" aria-label="Section review">
        <header className="review-tools">
          <div className="review-place">
            <button type="button" className="ghost-button" onClick={() => stepSection(-1)} aria-label="Previous section" title="Previous section (←)"><Icon name="back" size={15} /></button>
            <span className="review-name" title={row?.id}>{row ? short(row.id).slice(prefix.length) || short(row.id) : 'No section'}</span>
            <button type="button" className="ghost-button" onClick={() => stepSection(1)} aria-label="Next section" title="Next section (→)"><Icon name="arrow" size={15} /></button>
            {row && <span className="review-count">{index + 1} of {rows.length}</span>}
            {typeof row?.position_mm === 'number' && <span className="review-where">{row.position_source === 'initial' ? 'Initial ' : ''}{row.position_mm.toFixed(2)} mm</span>}
          </div>
          <div className="review-toggles" role="group" aria-label="View">
            <button type="button" className="ghost-button" aria-pressed={borders} onClick={() => setBorders(v => !v)} title="Atlas borders (B)">Borders</button>
            <input type="range" className="opacity" min={OPACITY.min} max={1} step={0.05} value={opacity} disabled={!borders}
              aria-label="Border opacity" onChange={e => setOpacity(Number(e.target.value))} />
            <button type="button" className="ghost-button" aria-pressed={names} onClick={() => setNames(v => !v)} title="Region names on hover (N)">Names</button>
            <button type="button" className="ghost-button" aria-pressed={commenting} onClick={() => setCommenting(v => !v)} title="Draw a box to comment on (C, or Shift+drag)">Comment</button>
            <button type="button" className="ghost-button" onClick={() => setFit(n => n + 1)} title="Fit the section (0)">Fit</button>
          </div>
          <div className="review-handoffs">
            {open.length > 0 && <span className="review-open">{open.length === 1 ? '1 open comment' : `${open.length} open comments`}</span>}
            {handoff && open.length > 0 && <CopyLine line={handoff} />}
          </div>
        </header>
        <div className="review-stage">
          {job !== null && row ? (
            <DeepZoom job={job} id={row.id} renderKey={row.render_key} comments={comments.filter(c => c.section === row.id)}
              borders={borders} opacity={opacity} names={names} commenting={commenting} fit={fit}
              onCommented={() => setCommenting(false)} />
          ) : (
            <p className="stage-loading" role="status">{job === null ? 'Choose a brain.' : !loaded ? 'Loading registration…' : 'This brain has no sections yet.'}</p>
          )}
        </div>
        <p className="review-hint">Drag to pan, scroll or pinch to zoom. Shift+drag boxes a place to comment on; the agent reads the comment when you send it the review prompt.</p>
      </section>
      <aside className="review-export">
        <Export brain={brain} />
      </aside>
    </div>
  );
}

function SectionList({ job, rows, prefix, shown, comments }: {
  job: number | null; rows: { id: string; position_mm: number | null; position_source?: string | null; render_key?: string | null }[];
  prefix: string; shown: string; comments: string[];
}) {
  const list = useRef<HTMLOListElement>(null);
  useEffect(() => {
    list.current?.querySelector('[aria-current="true"]')?.scrollIntoView({ block: 'nearest' });
  }, [shown]);
  return (
    <ol className="rail-sections" ref={list}>
      {rows.map((r, i) => {
        const n = comments.filter(c => c === r.id).length;
        const on = r.id === shown;
        return (
          <li key={r.id}>
            <button type="button" className={'rail-section' + (on ? ' on' : '')} aria-current={on || undefined}
              title={r.id} onClick={() => go({ section: r.id })}>
              <span className="rail-n">{i + 1}</span>
              {job !== null && <img className="rail-thumb" alt="" loading="lazy" decoding="async"
                src={`jobs/${job}/render/thumb/${encodeURIComponent(r.id)}?edge=128`} />}
              <span className="rail-name">{short(r.id).slice(prefix.length) || short(r.id)}</span>
              <span className="rail-where">{typeof r.position_mm === 'number' && r.position_source !== 'initial' ? `${r.position_mm.toFixed(2)} mm` : 'Not placed'}</span>
              {n > 0 && <span className="badge" aria-label={`${n} open comments`}>{n}</span>}
            </button>
          </li>
        );
      })}
    </ol>
  );
}

// Once there are comments on sections the agent has not changed since, the line to paste into
// the agent app so it reads them; Copy swaps to Copied for a moment.
function CopyLine({ line }: { line: string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const t = window.setTimeout(() => setCopied(false), 1600);
    return () => window.clearTimeout(t);
  }, [copied]);
  return (
    <button type="button" className="ghost-button review-handoff" title={line}
      onClick={() => { void navigator.clipboard.writeText(line).then(() => setCopied(true)); }}>
      <AnimatePresence mode="wait" initial={false}>
        <motion.span key={copied ? 'copied' : 'copy'} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: DUR.quick, ease: EASE_OUT }}>
          {copied ? 'Copied' : 'Copy review prompt'}
        </motion.span>
      </AnimatePresence>
    </button>
  );
}
