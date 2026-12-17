// The Review tab's Export panel: the shown brain's registration as a file for another
// program, the formats in the groups the server lists (GET exports, the export registry's
// groups: where the person takes the registration), each format a row with its one sentence. A row's Export button asks the server to write the file under the
// job's exports/ folder (gui/forms/export.py); the row then says it is being written, and
// once it is, where it is, with Open folder and Copy path, or why nothing was written.
import { AnimatePresence, motion } from 'motion/react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useRun } from '../../data/run';
import { displayPath } from '../../data/projects';
import { DUR, EASE_OUT } from '../../ui/motion';
import './export.css';

type Format = { name: string; label: string; about: string; slow: string };
type Group = { name: string; title: string; formats: Format[] };
const POLL_MS = 700;

type State = {
  state: 'idle' | 'running' | 'done' | 'failed'; format?: string; path?: string;
  message?: string; skipped?: number; seconds?: number; started?: number;
  done?: number; total?: number;
};

async function post(resource: string, body?: object) {
  const r = await fetch(resource, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}), cache: 'no-store',
  });
  const answer = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(answer.error || 'The window lost the export. Try again.');
  return answer;
}

// The jobs exported from this window, so an export's end is news here however soon it came
// and whether or not the panel was open meanwhile.
const exported = new Set<number>();

export function Export({ brain }: { brain: string }) {
  const job = useRun(s => s.job);
  const home = useRun(s => s.home);
  const [note, setNote] = useState<State | null>(null);
  const [copied, setCopied] = useState(false);
  const timer = useRef(0);
  const currentJob = useRef<number | null>(job);
  const [groups, setGroups] = useState<Group[]>([]);
  useEffect(() => {
    fetch('exports', { cache: 'no-store' })
      .then(r => (r.ok ? r.json() : { groups: [] }))
      .then(answer => setGroups(answer.groups || []))
      .catch(() => setGroups([]));
  }, []);

  const poll = useCallback(async (index: number) => {
    clearTimeout(timer.current);
    try {
      const r = await fetch(`jobs/${index}/export`, { cache: 'no-store' });
      if (!r.ok || index !== currentJob.current) return;
      const state: State = await r.json();
      // An export finished before this window opened is not news; one seen running is.
      if (state.state === 'running') exported.add(index);
      else if (!exported.has(index)) return;
      setNote(state);
      if (state.state === 'running') timer.current = window.setTimeout(() => poll(index), POLL_MS);
    } catch {
      timer.current = window.setTimeout(() => poll(index), POLL_MS * 3);
    }
  }, []);

  // A new job: the note goes, and an export running for it is shown.
  useEffect(() => {
    currentJob.current = job;
    setNote(null);
    if (job !== null) poll(job);
    return () => clearTimeout(timer.current);
  }, [job, poll]);

  async function start(kind: string) {
    if (job === null) return;
    const index = job;
    exported.add(index);
    setCopied(false);
    setNote({ state: 'running', format: kind });
    try {
      const result = await post(`jobs/${index}/export`, { format: kind });
      if (index !== currentJob.current) return;
      setNote(result);
      poll(index);
    } catch (error) {
      if (index !== currentJob.current) return;
      setNote({ state: 'failed', format: kind, message: (error as Error).message });
    }
  }

  const running = note?.state === 'running';
  return (
    <section className="export-panel" aria-labelledby="export-title">
      <header className="export-head">
        <h2 id="export-title" className="export-title">Export</h2>
        <p className="export-lead">Writes {brain ? <b>{brain}</b> : 'this brain'}’s registration for another program.</p>
      </header>
      {groups.map(group => (
      <section key={group.name} className="export-group" aria-labelledby={`export-${group.name}`}>
      <h3 id={`export-${group.name}`} className="export-group-title">{group.title}</h3>
      <ul className="export-list">
        {group.formats.map(f => {
          const mine = note?.format === f.name ? note : null;
          return (
            <li key={f.name} className={'export-row' + (mine ? ' ' + mine.state : '')}>
              <div className="export-text">
                <span className="export-name">{f.label}</span>
                <span className="export-about">{f.about}</span>
              </div>
              <button type="button" className="button export-go" disabled={running || job === null}
                aria-label={`Export ${f.label}`} onClick={() => start(f.name)}>
                {mine?.state === 'running' ? <span className="busy-dot" aria-hidden="true" /> : 'Export'}
              </button>
              <AnimatePresence initial={false}>
                {mine && mine.state !== 'idle' && (
                  <motion.div className="export-note" role="status" key={mine.state}
                    initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }}
                    exit={{ opacity: 0, height: 0, transition: { duration: DUR.quick } }}
                    transition={{ duration: DUR.disclose, ease: EASE_OUT }}>
                    {mine.state === 'running' && <>
                      <p className="note-message">{mine.total
                        ? `Writing section ${Math.min((mine.done ?? 0) + 1, mine.total)} of ${mine.total}…`
                        : 'Writing the file…'}{f.slow ? ' ' + f.slow : ''}{elapsed(mine.started)}</p>
                      {mine.total
                        ? <span className="note-progress counted" role="progressbar" aria-valuemin={0}
                            aria-valuemax={mine.total} aria-valuenow={mine.done ?? 0}>
                            <span style={{ width: `${(100 * (mine.done ?? 0)) / mine.total}%` }} />
                          </span>
                        : <span className="note-progress" aria-hidden="true"><span /></span>}
                    </>}
                    {mine.state === 'done' && <>
                      <p className="note-path">{breakable(displayPath(mine.path || '', home))}</p>
                      <p className="note-message">
                        {mine.message} ({mine.seconds} s)
                        {!!mine.skipped && <> {mine.skipped} {mine.skipped === 1 ? 'section' : 'sections'} skipped.</>}
                      </p>
                      <div className="note-actions">
                        <button type="button" className="button" onClick={() => {
                          if (job !== null) post(`jobs/${job}/export/reveal`).catch(e => setNote({ state: 'failed', format: f.name, message: e.message }));
                        }}>Open folder</button>
                        <button type="button" className="button" onClick={() => {
                          navigator.clipboard?.writeText(mine.path || '').then(() => setCopied(true));
                        }}>
                          <span className="swap" data-on={copied || undefined}>
                            <span>Copy path</span><span aria-hidden={!copied}>Copied</span>
                          </span>
                        </button>
                      </div>
                    </>}
                    {mine.state === 'failed' && <p className="note-message failed">{mine.message}</p>}
                  </motion.div>
                )}
              </AnimatePresence>
            </li>
          );
        })}
      </ul>
      </section>
      ))}
    </section>
  );
}

// How long a running export has taken, once it is long enough to wonder about.
function elapsed(started?: number) {
  if (!started) return '';
  const seconds = Math.floor(Date.now() / 1000 - started);
  return seconds >= 3 ? ` ${seconds} s` : '';
}

// A path that may break only after a separator, never inside a name.
function breakable(path: string) {
  return path.split(/(?<=[\\/])/).map((part, i) => <span key={i}>{part}<wbr /></span>);
}
