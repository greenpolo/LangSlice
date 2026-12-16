// A modal sheet: the native <dialog>, shown over the page, closed by Escape or a click outside.
import { useEffect, useRef, type ReactNode } from 'react';
import './dialog.css';

export function Dialog({ title, onClose, className, children }: {
  title: string; onClose: () => void; className: string; children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = ref.current!;
    node.showModal();
    return () => node.close();
  }, []);
  return (
    <dialog ref={ref} className={'sheet ' + className} aria-label={title}
      onCancel={e => { e.preventDefault(); onClose(); }}
      onMouseDown={e => {
        if (e.target !== e.currentTarget) return;
        const box = e.currentTarget.getBoundingClientRect();
        if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) onClose();
      }}>
      {children}
    </dialog>
  );
}
