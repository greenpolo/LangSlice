// The window's form controls, shared by the Start page and Settings: each keeps its
// native input (the keyboard, screen readers, forms) and draws its own mark beside it.
import './controls.css';

// The drawn square of a checkbox; its tick is drawn by the stroke, so it can be traced in.
export function Tick() {
  return (
    <span className="tick" aria-hidden="true">
      <svg viewBox="0 0 12 12"><path d="M2.6 6.3 4.9 8.6 9.4 3.6" /></svg>
    </span>
  );
}

// A radio drawn as a ring with a dot.
export function Radio({ name, value, checked, disabled, onPick, label }: {
  name: string; value: string; checked: boolean; disabled?: boolean; onPick: (value: string) => void; label?: string;
}) {
  return (
    <>
      <input type="radio" className="native" name={name} value={value} checked={checked} disabled={disabled}
        aria-label={label} onChange={e => { if (e.target.checked) onPick(value); }} />
      <span className="radio" aria-hidden="true" />
    </>
  );
}

// A native select in the window's dress, with a drawn chevron.
export function Select({ className, ...props }: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <span className={'select' + (className ? ' ' + className : '')} data-disabled={props.disabled || undefined}>
      <select {...props} />
    </span>
  );
}

// A sentence whose literal parts are code: `prose('Run ', ['x'], '.')`.
export function Prose({ className, parts }: { className?: string; parts: (string | [string])[] }) {
  return <p className={className}>{parts.map((p, i) => (Array.isArray(p) ? <code key={i} className="literal">{p[0]}</code> : p))}</p>;
}
