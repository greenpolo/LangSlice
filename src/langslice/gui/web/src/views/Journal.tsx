import { AnimatePresence, motion } from 'motion/react';
import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { DUR, EASE_OUT } from '../ui/motion';
import { useRun, type Call, type Entry } from '../data/run';
import { short } from '../data/run';
import { Icon } from '../ui/Icon';
import type { Shown } from './RunView';

type OnPictures = (items: Shown[], start: number) => void;

type Line =
  | { kind: 'picture'; number: number; title: string }
  | { kind: 'seen'; numbers: number[] }
  | { kind: 'words'; entry: Extract<Entry, { kind: 'words' }> }
  | { kind: 'calls'; calls: Call[] }
  | { kind: 'note'; text: string; error?: boolean };

export function Journal({ onPictures, onSection }: { onPictures: OnPictures; onSection: (id: string) => void }) {
  const log = useRun(s => s.log);
  const job = useRun(s => s.job);
  const views = (numbers: number[]): Shown[] => numbers.map(n => {
    const about = log.find(e => e.kind === 'picture' && e.number === n) as { title?: string; caption?: string } | undefined;
    return { url: `jobs/${job}/picture/${n}`, title: about?.title || 'Picture', caption: about?.caption };
  });
  const seen = (numbers: number[]): Shown[] => numbers.map(n => ({ url: `jobs/${job}/seen/${n}`, title: 'A picture the agent saw' }));
  const calls = useRun(s => s.calls);
  const byKey = useMemo(() => new Map(calls.map(c => [c.key, c])), [calls]);
  const lines = useMemo(() => {
    const out: Line[] = [];
    const owned = new Set(calls.flatMap(c => c.pictures));
    for (const entry of log) {
      if (entry.kind === 'words') out.push({ kind: 'words', entry });
      else if (entry.kind === 'note') out.push({ kind: 'note', text: entry.text, error: entry.error });
      else if (entry.kind === 'seen') out.push({ kind: 'seen', numbers: entry.numbers });
      else if (entry.kind === 'picture' && !owned.has(entry.number)) {
        out.push({ kind: 'picture', number: entry.number, title: entry.title || 'View picture' });
      } else if (entry.kind === 'call') {
        const call = byKey.get(entry.key);
        if (!call) continue;
        const last = out.at(-1);
        if (last?.kind === 'calls' && last.calls[0].name === call.name && last.calls[0].failed === call.failed) last.calls.push(call);
        else out.push({ kind: 'calls', calls: [call] });
      }
    }
    return out;
  }, [log, byKey, calls]);
  const scroller = useRef<HTMLDivElement>(null);
  const [following, setFollowing] = useState(true);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && following) el.scrollTop = el.scrollHeight;
  }, [lines, following]);
  const latestWords = [...lines].reverse().find(l => l.kind === 'words');
  return (
    <section className="journal" aria-label="Activity log">
      <h2 className="journal-title">Activity log</h2>
      <div
        className="journal-scroll"
        ref={scroller}
        onScroll={e => {
          const el = e.currentTarget;
          setFollowing(el.scrollHeight - el.scrollTop - el.clientHeight < 60);
        }}
      >
        {!lines.length && <p className="journal-empty">What the agent says and does will appear here.</p>}
        <div className="journal-items">
          {lines.map((line, i) => {
            if (line.kind === 'words') {
              return (
                <motion.article
                  key={'w' + line.entry.n}
                  className={'entry ' + line.entry.words.kind + (line === latestWords ? ' latest' : '')}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: DUR.enter, ease: EASE_OUT }}
                >
                  <span className="entry-when">{timeOf(line.entry.words.at)}</span>
                  <div className="entry-body">{paragraphs(line.entry.full)}</div>
                </motion.article>
              );
            }
            if (line.kind === 'picture') {
              return <button key={'p' + line.number} className="call-pictures" onClick={() => onPictures(views([line.number]), 0)}>{line.title}</button>;
            }
            if (line.kind === 'seen') {
              return <button key={'s' + line.numbers[0]} className="call-pictures" onClick={() => onPictures(seen(line.numbers), 0)}>
                {line.numbers.length === 1 ? 'Looked at a picture' : `Looked at ${line.numbers.length} pictures`}
              </button>;
            }
            if (line.kind === 'note') return <p key={'n' + i} className={'journal-note' + (line.error ? ' error' : '')}>{line.text}</p>;
            return <CallLine key={'c' + line.calls[0].key} calls={line.calls} onPictures={numbers => onPictures(views(numbers), 0)} onSection={onSection} />;
          })}
        </div>
      </div>
      <AnimatePresence>
        {!following && (
          <motion.button
            className="journal-jump"
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 6, transition: { duration: DUR.quick } }}
            transition={{ duration: DUR.quick, ease: EASE_OUT }}
            onClick={() => setFollowing(true)}
          >
            ↓ Latest activity
          </motion.button>
        )}
      </AnimatePresence>
    </section>
  );
}

function CallLine({ calls, onPictures, onSection }: { calls: Call[]; onPictures: (numbers: number[]) => void; onSection: (id: string) => void }) {
  const [open, setOpen] = useState(false);
  const first = calls[0], many = calls.length > 1;
  const running = calls.some(c => c.running), failed = calls.some(c => c.failed);
  const pictures = calls.flatMap(c => c.pictures);
  return (
    <div className={'call' + (running ? ' running' : '') + (failed ? ' failed' : '') + (open ? ' open' : '')}>
      <button className="call-line" onClick={() => setOpen(o => !o)} aria-expanded={open}>
        <span className="call-time">{timeOf(first.at)}</span>
        <span className="call-title">{first.title}{many && <span className="call-times"> ×{calls.length}</span>}</span>
        <span className="call-state">{failed ? 'Failed' : running ? 'Running' : ''}</span>
        <Icon name={open ? 'down' : 'right'} size={14} />
      </button>
      {!many && <Targets ids={first.sections} onSection={onSection} />}
      {pictures.length > 0 && (
        <button className="call-pictures" onClick={() => onPictures(pictures)}>
          {pictures.length === 1 ? '1 picture' : `${pictures.length} pictures`}
        </button>
      )}
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            className="call-detail"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: DUR.quick, ease: EASE_OUT }}
          >
            <span className="call-name">{first.name}</span>
            {many
              ? calls.map(c => (
                <div key={c.key} className="call-sub">
                  <span className="call-time">{timeOf(c.at)}</span>
                  <Targets ids={c.sections} onSection={onSection} />
                  <Inputs call={c} />
                </div>
              ))
              : <Inputs call={first} />}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

function Targets({ ids, onSection }: { ids: string[]; onSection: (id: string) => void }) {
  if (!ids.length) return null;
  if (ids.length === 1) {
    return (
      <button className="call-targets" title={ids[0]} onClick={() => onSection(ids[0])}>
        {short(ids[0])}
      </button>
    );
  }
  return (
    <select className="call-targets" aria-label="Show section" value="" onChange={e => onSection(e.target.value)}>
      <option value="" disabled>{ids.length} sections</option>
      {ids.map(id => <option key={id} value={id}>{short(id)}</option>)}
    </select>
  );
}

function Inputs({ call }: { call: Call }) {
  const text = call.args === undefined || call.args === null ? '' : typeof call.args === 'string' ? call.args : JSON.stringify(call.args, null, 2);
  const meta = [call.step != null ? `step ${call.step}` : '', call.status || ''].filter(Boolean).join(' · ');
  return (
    <>
      {text && <pre className="call-args">{text}</pre>}
      {meta && <p className="call-meta">{meta}</p>}
    </>
  );
}

function timeOf(at?: string) {
  const t = Date.parse(at ?? '');
  return Number.isFinite(t) ? new Date(t).toLocaleTimeString([], { hourCycle: 'h23' }) : '';
}

// The agent's text as paragraphs and list lines, `code` kept; nothing read as markup.
function paragraphs(text: string) {
  return text.split(/\n\s*\n/).filter(b => b.trim()).map((block, i) => (
    <p key={i}>
      {block.split('\n').map((line, j) => (
        <span key={j}>{j > 0 && <br />}{inline(line.replace(/^#{1,6}\s+/, ''))}</span>
      ))}
    </p>
  ));
}
function inline(text: string) {
  return text.split(/(`[^`]+`|\*\*[^*]+\*\*)/).filter(Boolean).map((part, i) =>
    part.startsWith('`') && part.endsWith('`') && part.length > 2 ? <code key={i}>{part.slice(1, -1)}</code>
      : part.startsWith('**') && part.endsWith('**') && part.length > 4 ? <strong key={i}>{part.slice(2, -2)}</strong>
        : part);
}
