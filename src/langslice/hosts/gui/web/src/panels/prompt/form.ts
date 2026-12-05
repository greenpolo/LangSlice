// The prompt generator's data and form. GET generator gives what the form offers and the
// form to start from (hosts/gui/forms/generator.py, hosts/gui/forms/message.py); every change of the
// form is posted to generator/message, which answers with the message, its problems and
// how each tool stands. The page holds the form and draws the answer, nothing more.
import { useEffect, useRef, useState } from 'react';

export type Task = { name: string; label: string; about: string; default: boolean };
export type Group = { name: string; label: string; task: string | null };
export type Tool = {
  name: string; group: string; label: string; disableable: boolean; needs: string[][];
  default_off: boolean; runs_in: string[];
};
export type Atlas = { name: string; about: string; species: string };
export type Integration = { name: string; label: string; words: string };
export type AgentWay = { name: string; label: string; about: string; words: string };
export type Abba = {
  atlas?: string; registered?: string[]; existing_warp?: string[];
  sections?: Record<string, string>;
};
export type Form = {
  folder: string; atlas: string; plane: string; thickness: string; interval: string;
  pixelSize: string; tasks: string[]; off: string[]; on: string[]; ordered: boolean;
  damaged: string; keep: Record<string, boolean>; notes: string;
  abba: Abba | null; keepRegistrations: boolean;
  frozen: Record<string, unknown>; integrations: string[]; cells: CellRow[]; agent: string;
};
// One channel of cell maps (the job's inputs.cells entry the server makes from it).
export type CellRow = {
  channel: string; marker: string; place: string; sectionColumn: string;
  units: 'px' | 'um' | 'other'; pixelSize: string;
};

export function cellRow(): CellRow {
  return { channel: '', marker: '', place: '', sectionColumn: '', units: 'px', pixelSize: '' };
}
export type Data = {
  tasks: Task[]; groups: Group[]; tools: Tool[]; keep: Record<string, string>; atlases: Atlas[];
  species: string[]; default_atlas: string; planes: string[];
  integrations: Integration[]; agent_ways: AgentWay[]; form: Form;
};
export type ToolStand = { present: boolean; held: boolean; on: boolean };
export type Made = {
  text: string; problems: string[]; warnings: string[];
  tools: Record<string, ToolStand>;
};

const UNREACHABLE: Made = {
  text: '', problems: ['LangSlice is not reachable: the message cannot be made.'], warnings: [],
  tools: {},
};

// The server's answer for *form*, the newest one kept while the next is on its way.
export function useMade(form: Form): Made | null {
  const [made, setMade] = useState<Made | null>(null);
  const asked = useRef(0);
  useEffect(() => {
    const n = ++asked.current;
    const stop = new AbortController();
    fetch('generator/message', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(form),
      cache: 'no-store', signal: stop.signal,
    })
      .then(r => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
      .then((answer: Made) => { if (n === asked.current) setMade(answer); })
      .catch(error => { if (!stop.signal.aborted && n === asked.current) { console.error(error); setMade(UNREACHABLE); } });
    return () => stop.abort();
  }, [form]);
  return made;
}
