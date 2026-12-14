import { useSyncExternalStore } from 'react';

export type Tab = 'projects' | 'start' | 'viewer' | 'settings';
export const STEPS = ['images', 'registration', 'agents', 'launch'] as const;
export type Step = typeof STEPS[number];
const TABS: Tab[] = ['projects', 'start', 'viewer', 'settings'];

const read = () => new URLSearchParams(location.hash.slice(1));

let place = (() => {
  const p = read();
  const tab = TABS.includes(p.get('tab') as Tab) ? (p.get('tab') as Tab) : 'projects';
  const step = p.get('step');
  return { tab, step: STEPS.find(s => s === step) ?? STEPS[0] };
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
  p.delete('view');
  history.replaceState(null, '', '#' + p.toString());
  for (const l of listeners) l();
}
