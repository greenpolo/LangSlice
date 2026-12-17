import { useEffect, useState } from 'react';
import { formatTime, type Estimate } from '../../data/runTime';

const effortLabel = (x: string) => x === 'xhigh' ? 'XHigh' : x[0].toUpperCase() + x.slice(1);
const THUMB = 8;

function useDraft<T>(value: T) {
  const [draft, setDraft] = useState<T>(value);
  const [held, setHeld] = useState(false);
  const key = JSON.stringify(value);
  useEffect(() => { if (!held) setDraft(value); }, [key, held]);
  return { draft, setDraft, held, setHeld };
}

function Marks({ marks, onPick, disabled }: {
  marks: { at: number; label: string; on: boolean; value: number; title?: string }[]; onPick: (value: number) => void; disabled?: boolean;
}) {
  return <div className="slider-marks" style={{ marginInline: THUMB }}>
    {marks.map(m => <button key={m.label} type="button" disabled={disabled} tabIndex={-1}
      className={'slider-mark' + (m.on ? ' on' : '') + (m.at <= 0 ? ' start' : m.at >= 1 ? ' end' : '')}
      title={m.title} style={{ left: `${m.at * 100}%` }} onClick={() => onPick(m.value)}>{m.label}</button>)}
  </div>;
}

export function EffortSlider({ label, efforts, value, disabled, onCommit }: {
  label: string; efforts: string[]; value: string; disabled: boolean; onCommit: (effort: string) => void;
}) {
  const stops = efforts.length ? efforts : ['high'];
  const fallback = Math.max(0, stops.indexOf('high'));
  const at = stops.indexOf(value);
  const { draft, setDraft, held, setHeld } = useDraft(at >= 0 ? at : fallback);
  const last = Math.max(stops.length - 1, 1);
  const set = !!value && at >= 0;
  function commit(index: number) {
    setHeld(false);
    if (stops[index] !== value) onCommit(stops[index]);
  }
  const shown = disabled ? 'Set by the model' : set || draft !== fallback ? effortLabel(stops[draft]) : 'Default';
  const labelled = stops.length <= 5 ? stops.map((_, i) => i) : [0, stops.length - 1];
  return <div className={'slider-field' + (set ? '' : ' inherited')}>
    <div className="slider-head"><span>Effort</span><output>{shown}</output></div>
    <input type="range" className="slider" min={0} max={stops.length - 1} step={1} value={draft}
      disabled={disabled} aria-label={`${label} effort`} aria-valuetext={shown}
      onChange={e => { setHeld(true); setDraft(+e.target.value); }}
      onPointerUp={() => { if (held) commit(draft); }}
      onKeyUp={() => { if (held) commit(draft); }}
      onBlur={() => { if (held) commit(draft); }} />
    <Marks disabled={disabled} onPick={i => { setDraft(i); commit(i); }}
      marks={labelled.map(i => ({ at: i / last, label: effortLabel(stops[i]), on: set && i === at, value: i }))} />
  </div>;
}

export function EstimateLine({ estimate, sections }: { estimate: Estimate; sections: number }) {
  if (!sections) return <p className="estimate">Estimated time: –</p>;
  const range = `8 in 10 past runs took ${formatTime(estimate.low)} to ${formatTime(estimate.high)}`;
  return <p className="estimate" title={estimate.rough ? 'A rough guess: no runs with this model yet.' : range}>
    Estimated time: {formatTime(estimate.minutes)}{estimate.rough ? ' (rough)' : ''}
  </p>;
}
