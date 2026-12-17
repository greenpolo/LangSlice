import { useSyncExternalStore } from 'react';

export type Tab = 'projects' | 'start' | 'viewer' | 'review';
export const STEPS = ['images', 'registration', 'agents', 'launch'] as const;
export type Step = typeof STEPS[number];
const TABS: Tab[] = ['projects', 'start', 'viewer', 'review'];

const read = () => new URLSearchParams(location.hash.slice(1));

// Where the window is: the tab, the Setup step, and the section the Review tab shows.
let place = (() => {
  const p = read();
  const tab = TABS.includes(p.get('tab') as Tab) ? (p.get('tab') as Tab) : 'projects';
  const step = p.get('step');
  return { tab, step: STEPS.find(s => s === step) ?? STEPS[0], section: p.get('section') ?? '' };
})();
const listeners = new Set<() => void>();

export function useNav() {
  return useSyncExternalStore(cb => { listeners.add(cb); return () => { listeners.delete(cb); }; }, () => place);
}
export function go(next: Partial<typeof place>) {
  place = { ...place, ...next };
  const p = read();
  p.set('tab', place.tab);
  if (place.tab === 'start') p.set('step', place.step);
  else p.delete('step');
  if (place.tab === 'review' && place.section) p.set('section', place.section);
  else p.delete('section');
  p.delete('view');
  history.replaceState(null, '', '#' + p.toString());
  for (const l of listeners) l();
}
