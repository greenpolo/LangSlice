// The Setup page's form controls: each keeps its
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

// A native select in the window's dress, with a drawn chevron.
export function Select({ className, ...props }: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <span className={'select' + (className ? ' ' + className : '')} data-disabled={props.disabled || undefined}>
      <select {...props} />
    </span>
  );
}
