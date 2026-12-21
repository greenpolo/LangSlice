import { useSyncExternalStore } from 'react';

export type Plane = 'coronal' | 'sagittal' | 'horizontal';
export type Task = 'position' | 'transform' | 'nonlinear';
export type Brain = {
  images: string[];
  atlas: string | null;
  plane: Plane | null;
  thickness_um: number | null;
  interval_um: number | null;
  pixel_size_um: number | Record<string, number> | null;
  stain: string;
  registration: string;
  notes: string;
  cells: Cells[];
};
export type Cells = {
  channel: string; marker: string; folder: string; table: string; section_column: string;
  units: 'px' | 'um'; pixel_size_um: number | null;
};
export type ExportProgram = 'quint' | 'dmc-brainmap' | 'abba' | 'qupath' | 'fiji' | 'napari';
export type Agent = { brains: string[]; model: string; effort: string };
export type Review = { model: string; effort: string; rounds: number };
export type AgentProgram = 'claude-code' | 'codex' | 'antigravity';
export type Model = { name: string; label: string; efforts: string[] };
export type Program = {
  name: AgentProgram; label: string; command: string; found: boolean; listed: boolean;
  efforts: string[]; models: Model[];
};
export type ProjectFile = {
  format: number; revision: number; name: string; atlas: string; plane: Plane;
  thickness_um: number | null; interval_um: number | null; pixel_size_um: number | null;
  tasks: Task[]; instructions: string; exports: ExportProgram[]; programs: AgentProgram[];
  review: Review | null;
  brains: Record<string, Brain>; agents: Record<string, Agent>; unsorted: string[];
};
export type Settings = Pick<ProjectFile, 'name' | 'atlas' | 'plane' | 'thickness_um' | 'interval_um' | 'pixel_size_um' | 'tasks' | 'instructions' | 'programs' | 'review'>;
export type Mark = { kind: string; name: string; at: number; images: string[] };
export type ImageRow = { path: string; section: string; exists: boolean };
export type ProjectView = {
  index: number; version: number; folder: string; error: string; marks: Mark[]; now: number; conversion?: Conversion;
  project: ProjectFile | null; problems?: string[]; unassigned?: string[];
  sections?: Record<string, ImageRow[]>; unsorted?: ImageRow[]; handoff?: string; pixels?: Record<string, Recorded>;
};
export type Recorded = { values: number[]; files: number; total: number };
export type Conversion = { active: boolean; file: string; scene: string; percent: number; done: number; left_out: string; error: string };

export function conversionLine(conversion: Conversion | undefined): { text: string; bad: boolean } | null {
  if (!conversion) return null;
  if (conversion.active) {
    if (!conversion.file) return { text: 'Reading the slides…', bad: false };
    const scene = conversion.scene ? `, ${conversion.scene}` : '';
    const done = conversion.done ? ` · ${conversion.done} section${conversion.done === 1 ? '' : 's'} done` : '';
    return { text: `Converting ${conversion.file}${scene}: ${conversion.percent}%${done}`, bad: false };
  }
  if (conversion.error) return { text: conversion.error, bad: true };
  if (conversion.left_out) return { text: `Left out: ${conversion.left_out}`, bad: true };
  return null;
}

const micrometres = (v: number) => String(Number(v.toPrecision(4)));

export function recordedLine(recorded: Recorded | undefined): string {
  if (!recorded?.total) return '';
  const { values, files, total } = recorded;
  if (!values.length) return 'Not in the files';
  const size = values.length === 1 ? micrometres(values[0]) : `${micrometres(values[0])}–${micrometres(values[values.length - 1])}`;
  return files < total ? `${size} (${files} of ${total} files)` : size;
}

export function allRecorded(pixels: Record<string, Recorded> | undefined): Recorded | undefined {
  const brains = Object.values(pixels ?? {});
  if (!brains.length) return undefined;
  return {
    values: [...new Set(brains.flatMap(b => b.values))].sort((a, b) => a - b),
    files: brains.reduce((n, b) => n + b.files, 0),
    total: brains.reduce((n, b) => n + b.total, 0),
  };
}

export const inheritedNumber = (v: number | null) => (v === null ? null : micrometres(v));
export type ProjectRow = {
  index: number; name: string; folder: string; atlas: string; brains: number; images: number;
  agents: number; state: string; changed_at: number;
};
export type Progress = { sections: number; placed: number; aligned: number; warped: number; checked: number };
export type Doing = {
  title: string; activity: string; sections: string[]; background: boolean;
  done: number | null; total: number | null; at: string | null;
};
export type BrainRun = { job: number | null; status: string; sentence: string; doing: Doing | null; changed_at: number; progress?: Progress };
export type AgentRun = { state: string; current: string | null; sentence: string; doing: Doing | null };

// What an agent is doing, in one line: its own words for the call, and how many of an
// engine's or a search's candidates are done.
export function doingLine(doing: Doing) {
  const count = doing.total ? ` · ${doing.done ?? 0} of ${doing.total}` : '';
  return doing.title + count + (doing.background ? ' (in the background)' : '');
}
export type RunView = { brains: Record<string, BrainRun>; agents: Record<string, AgentRun> };
export type Atlas = { name: string; about: string; species: string };
export type Choices = {
  atlases: Atlas[]; default_atlas: string; planes: Plane[];
  tasks: { name: Task; label: string; about: string }[];
  engines: { name: string; about: string; line: string }[];
};

export type ProjectsState = {
  list: ProjectRow[] | null;
  home: string;
  index: number | null;
  view: ProjectView | null;
  run: RunView | null;
  choices: Choices | null;
  programs: Program[] | null;
  reviewModel: string;
  synced: boolean;
  saving: number;
  failure: string;
  marked: Record<string, number>;
};

const LIST_MS = 2000, VIEW_MS = 800, RUN_MS = 1500, MARK_MS = 8000;

let state: ProjectsState = {
  list: null, home: '', index: null, view: null, run: null, choices: null, programs: null, reviewModel: '', synced: false, saving: 0, failure: '', marked: {},
};
const listeners = new Set<() => void>();
function set(patch: Partial<ProjectsState>) {
  state = { ...state, ...patch };
  for (const l of listeners) l();
}
const subscribe = (cb: () => void) => { listeners.add(cb); return () => { listeners.delete(cb); }; };

export function useProjects(): ProjectsState;
export function useProjects<T>(select: (s: ProjectsState) => T): T;
export function useProjects<T>(select?: (s: ProjectsState) => T) {
  return useSyncExternalStore(subscribe, () => (select ? select(state) : state));
}

export const markKey = (kind: string, name: string) => `${kind}\u0000${name}`;

function takeMarks(view: ProjectView) {
  const now = Date.now();
  const marked: Record<string, number> = {};
  for (const [key, until] of Object.entries(state.marked)) if (until > now) marked[key] = until;
  for (const mark of view.marks) {
    const until = now + MARK_MS - (view.now - mark.at) * 1000;
    if (until <= now) continue;
    marked[markKey(mark.kind, mark.name)] = Math.max(marked[markKey(mark.kind, mark.name)] ?? 0, until);
    for (const image of mark.images) marked[markKey('image', image)] = until;
  }
  return marked;
}

export function isMarked(marked: Record<string, number>, kind: string, name: string) {
  return (marked[markKey(kind, name)] ?? 0) > Date.now();
}

function take(view: ProjectView) {
  if (view.index !== state.index) return;
  set({ view, marked: takeMarks(view), synced: true });
}

function hashProject(): number | null {
  const p = new URLSearchParams(location.hash.slice(1));
  const n = Number(p.get('project'));
  return p.has('project') && Number.isInteger(n) && n >= 0 ? n : null;
}

export function chooseProject(index: number | null) {
  if (state.index === index) return;
  set({ index, view: null, run: null, marked: {}, failure: '', synced: false });
  const p = new URLSearchParams(location.hash.slice(1));
  if (index === null) p.delete('project');
  else p.set('project', String(index));
  history.replaceState(null, '', '#' + p.toString());
  if (index !== null) { pollView(true); pollRun(); }
}

async function getJson(url: string) {
  const r = await fetch(url, { cache: 'no-store' });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(String(body.error || r.status));
  return body;
}

async function postJson(url: string, body: unknown): Promise<{ ok: boolean; body: any }> {
  try {
    const r = await fetch(url, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), cache: 'no-store',
    });
    return { ok: r.ok, body: await r.json().catch(() => ({})) };
  } catch {
    return { ok: false, body: { error: 'LangSlice is not reachable.' } };
  }
}

let listTimer = 0;
async function pollList() {
  window.clearTimeout(listTimer);
  try {
    const answer = await getJson('projects');
    const list: ProjectRow[] = answer.projects || [];
    if (JSON.stringify(list) !== JSON.stringify(state.list) || answer.home !== state.home) set({ list, home: String(answer.home || '') });
  } catch { /* asked again */ }
  listTimer = window.setTimeout(pollList, LIST_MS);
}

let viewTimer = 0, viewBusy = false;
async function pollView(now = false) {
  window.clearTimeout(viewTimer);
  const index = state.index;
  if (index !== null && !viewBusy) {
    viewBusy = true;
    try {
      const v = now || !state.view ? '' : `?v=${state.view.version}`;
      const answer = await getJson(`projects/${index}${v}`);
      if ('folder' in answer) take(answer as ProjectView);
      else if (state.view && Object.keys(state.marked).length) set({ marked: takeMarks(state.view) });
      if (index === state.index && !state.synced) set({ synced: true });
    } catch {
      if (index === state.index && state.synced) set({ synced: false });
    } finally { viewBusy = false; }
  }
  viewTimer = window.setTimeout(() => pollView(), VIEW_MS);
}

let runTimer = 0, runGeneration = 0;
async function pollRun() {
  const generation = ++runGeneration;
  window.clearTimeout(runTimer);
  const index = state.index;
  if (index !== null) {
    try {
      const run: RunView = await getJson(`projects/${index}/run`);
      if (generation === runGeneration && index === state.index && JSON.stringify(run) !== JSON.stringify(state.run)) set({ run });
    } catch { /* asked again */ }
  }
  if (generation === runGeneration) runTimer = window.setTimeout(pollRun, RUN_MS);
}

let started = false;
export function startProjects() {
  if (started) return;
  started = true;
  const named = hashProject();
  if (named !== null) set({ index: named });
  pollList();
  pollView();
  pollRun();
  getJson('projects/choices').then(choices => set({ choices })).catch(() => {});
  getJson('projects/models').then(menu => set({ programs: menu.programs, reviewModel: menu.review_model ?? '' })).catch(() => set({ programs: [] }));
}

export type AddImages = { op: 'add'; paths: string[]; brain?: string; group?: 'folder' | 'unsorted' };

export async function previewImages(index: number, request: AddImages): Promise<Record<string, number>> {
  const { ok, body } = await postJson(`projects/${index}/edit`, { ...request, preview: true });
  if (!ok) throw new Error(body.error || 'Could not read the selected images.');
  return body.counts;
}

export type EditOp =
  | AddImages
  | { op: 'move'; images: string[]; to: string; order?: string[] }
  | { op: 'unsort'; images: string[] }
  | { op: 'order'; brain: string; images: string[] }
  | { op: 'rename'; brain: string; to: string }
  | { op: 'merge'; brains: string[]; into: string }
  | { op: 'remove'; images: string[] }
  | { op: 'assign'; brain: string; agent: string }
  | { op: 'unassign'; brain: string }
  | { op: 'agent'; agent: string; settings: Partial<Pick<Agent, 'model' | 'effort'>> }
  | { op: 'remove_agent'; agent: string }
  | { op: 'facts'; brain?: string; brains?: string[]; facts: Partial<Omit<Brain, 'images'>> }
  | { op: 'settings'; settings: Partial<Settings> };

let queue: Promise<unknown> = Promise.resolve();

export function edit(...ops: EditOp[]): Promise<string> {
  const index = state.index;
  if (index === null) return Promise.resolve('No project is open.');
  set({ saving: state.saving + 1 });
  const done = queue.then(async () => {
    for (const op of ops) {
      const { ok, body } = await postJson(`projects/${index}/edit`, op);
      if (!ok) return String(body.error || 'Couldn’t save the change. Try again.');
      take(body as ProjectView);
    }
    return '';
  });
  const result = done.then(failure => {
    if (index === state.index) set({ failure });
    return failure;
  }).finally(() => set({ saving: state.saving - 1 }));
  queue = result.catch(() => '');
  return result;
}

// What a folder the person chose can be for a project: `new` (empty), `project` (it holds
// the project `name`), `occupied` (it holds `items` files and no project) or `unreadable`
// (a project file that cannot be read, said in `error`).
export type Chosen = { folder: string; state: 'new' | 'project' | 'occupied' | 'unreadable'; name: string; items: number; error: string };

export async function chosenFolder(path: string): Promise<Chosen> {
  return getJson(`projects/folder?path=${encodeURIComponent(path)}`);
}

// Make a project in an empty folder, or open the one the folder holds (`opened`).
export async function newProject(folder: string, name: string): Promise<{ error: string; opened: boolean }> {
  const { ok, body } = await postJson('projects/new', { folder, name });
  if (!ok) return { error: String(body.error || 'Couldn’t create the project. Choose the folder again.'), opened: false };
  chooseProject(body.index);
  take(body as ProjectView);
  pollList();
  return { error: '', opened: Boolean(body.opened) };
}

export const thumbUrl = (index: number, path: string, edge: number) =>
  `projects/${index}/thumb?edge=${edge}&image=${encodeURIComponent(path)}`;

export const fileName = (path: string) => path.split(/[\\/]/).pop() || path;

export function displayPath(path: string, home: string) {
  if (home && (path === home || path.startsWith(home + '/') || path.startsWith(home + '\\'))) return '~' + path.slice(home.length);
  return path;
}

export function naturalCompare(a: string, b: string) {
  return a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' });
}
