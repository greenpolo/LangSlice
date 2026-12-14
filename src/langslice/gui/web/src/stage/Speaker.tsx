import type { ReactNode } from 'react';
import { useRun } from '../data/run';
import { Doing } from './Doing';

export function Speaker({ children }: { children: ReactNode }) {
  const { model, status, words, calls, sentence } = useRun();
  const thinking = words?.kind === 'reasoning';
  const active = status === 'Running';
  const state = active ? 'Working' : status === 'Submitted' ? 'Done' : status || 'Waiting';
  return (
    <aside className="speaker">
      <div className="current">
        <div className="who">
          <img className="logo-mark" src="logomark.svg" alt="" />
          <h2 className="who-name" title={model}>{model || 'Agent'}</h2>
          <State word={state} status={status} />
        </div>
        {active && words && <p className={'latest-words' + (thinking ? ' thinking' : '')} title={words.text}>{words.text}</p>}
        <Doing calls={calls} />
        {sentence && <p className="status-summary">{sentence}</p>}
      </div>
      {children}
    </aside>
  );
}

function State({ word, status }: { word: string; status: string }) {
  const kind = status === 'Running' ? 'working' : status === 'Submitted' ? 'done'
    : status === 'Failed' ? 'failed' : 'idle';
  return (
    <p className={'state state-' + kind} aria-live="polite">
      <span className="state-glyph" aria-hidden="true">
        {kind === 'done' ? <svg viewBox="0 0 12 12"><path d="M2.5 6.4 5 8.8 9.6 3.6" /></svg>
            : <i />}
      </span>
      <span className="state-word">{word || 'Waiting'}</span>
    </p>
  );
}
