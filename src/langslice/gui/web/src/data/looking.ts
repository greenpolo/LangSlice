// What the person is looking at, told to the server so their agent sees the same page: the
// page, the setup step, the project and job shown, the open brain, the picked section and the
// sections on screen. The components that know the brain and the sections say them with
// `look`; `Reporter` posts the whole picture (`POST view`) a moment after it changes, and the
// server keeps it in the window file the agent reads (`langslice window`).
import { useEffect, useSyncExternalStore } from 'react';
import { useNav } from './nav';
import { useProjects } from './projects';
import { useRun } from './run';

export type Looking = { brain: string; section: string; shown: string[] };

const NOTHING: Looking = { brain: '', section: '', shown: [] };
const SETTLE_MS = 400;

let state = NOTHING;
const listeners = new Set<() => void>();
const subscribe = (cb: () => void) => { listeners.add(cb); return () => { listeners.delete(cb); }; };

export function look(patch: Partial<Looking>) {
  const next = { ...state, ...patch };
  if (JSON.stringify(next) === JSON.stringify(state)) return;
  state = next;
  for (const l of listeners) l();
}

export function lookAway() { look(NOTHING); }

export function Reporter() {
  const { tab, step } = useNav();
  const project = useProjects(s => s.index);
  const job = useRun(s => s.job);
  const brainOfJob = useProjects(s => (s.run && job !== null
    ? Object.entries(s.run.brains).find(([, b]) => b.job === job)?.[0] ?? '' : ''));
  const looking = useSyncExternalStore(subscribe, () => state);
  const page = tab === 'projects' ? 'projects'
    : tab === 'start' ? 'setup' : tab === 'review' ? 'review' : project !== null ? 'run' : 'jobs';
  const report = JSON.stringify({
    page,
    step: page === 'setup' ? step : undefined,
    project: page === 'setup' || page === 'run' || page === 'review' ? project : null,
    job: page === 'run' || page === 'review' || page === 'jobs' ? job : null,
    brain: looking.brain || (page === 'run' || page === 'review' ? brainOfJob : ''),
    section: looking.section,
    shown: looking.shown,
  });
  useEffect(() => {
    const timer = window.setTimeout(() => {
      fetch('view', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: report, cache: 'no-store' })
        .catch(() => { /* the next change reports again */ });
    }, SETTLE_MS);
    return () => window.clearTimeout(timer);
  }, [report]);
  return null;
}
