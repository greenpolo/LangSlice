import { useSyncExternalStore } from 'react';

export type Tab = 'projects' | 'start' | 'viewer' | 'settings';
export type View = 'simple' | 'extended';
export const STEPS = ['images', 'registration', 'agents', 'launch'] as const;
export type Step = typeof STEPS[number];
const TABS: Tab[] = ['projects', 'start', 'viewer', 'settings'];

const read = () => new URLSearchParams(location.hash.slice(1));
const stored = (): View => {
  try { return localStorage.getItem('langslice.detail') === 'extended' ? 'extended' : 'simple'; } catch { return 'simple'; }
};

let place = (() => {
  const p = read();
  const tab = TABS.includes(p.get('tab') as Tab) ? (p.get('tab') as Tab) : 'projects';
  const view: View = p.get('view') === 'extended' ? 'extended' : p.get('view') === 'simple' ? 'simple' : stored();
  const step = p.get('step');
  return { tab, view, step: STEPS.find(s => s === step) ?? STEPS[0] };
})();
const listeners = new Set<() => void>();

export function useNav() {
  return useSyncExternalStore(cb => { listeners.add(cb); return () => { listeners.delete(cb); }; }, () => place);
}
export function go(next: Partial<typeof place>) {
  place = { ...place, ...next };
  if (next.view) { try { localStorage.setItem('langslice.detail', next.view); } catch { /* not kept */ } }
  const p = read();
  p.set('tab', place.tab);
  if (place.tab === 'start') p.set('step', place.step);
  else p.delete('step');
  p.set('view', place.view);
  history.replaceState(null, '', '#' + p.toString());
  for (const l of listeners) l();
}
