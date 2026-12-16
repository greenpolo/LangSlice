// The operating system's own file and folder dialogs. In LangSlice's window the window's
// process opens them (pywebview's `api.pick`); in a browser the server does (`dialogs/pick`).
// Either way the answer is the paths chosen, none when the person cancelled; the next
// dialog of a kind opens where the last one chose, in the folder that held the choice.
export type PickKind = 'project-folder' | 'image-files' | 'image-folder' | 'cell-table' | 'cell-folder';
export type Picked = { paths: string[]; error: string };

const KEPT = 'langslice.pick.';

function lastPlace(kind: PickKind): string {
  try { return localStorage.getItem(KEPT + kind) || ''; } catch { return ''; }
}

function keep(kind: PickKind, paths: string[]) {
  const first = paths[0];
  if (!first) return;
  try { localStorage.setItem(KEPT + kind, first.replace(/[\\/][^\\/]*$/, '')); } catch { /* not kept */ }
}

export async function pick(kind: PickKind, start = ''): Promise<Picked> {
  const where = start || lastPlace(kind);
  const api = window.pywebview?.api;
  if (api?.pick) {
    try {
      const paths = await api.pick(kind, where);
      keep(kind, paths);
      return { paths, error: '' };
    } catch { /* the server opens it instead */ }
  }
  try {
    const r = await fetch('dialogs/pick', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ kind, start: where }), cache: 'no-store',
    });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) return { paths: [], error: String(body.error || 'The file dialog could not be opened.') };
    const paths: string[] = body.paths || [];
    keep(kind, paths);
    return { paths, error: '' };
  } catch {
    return { paths: [], error: 'LangSlice is not reachable.' };
  }
}
