import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { DUR, EASE_OUT } from './motion';

export type MenuItem = { label: string; onPick: () => void; disabled?: boolean } | 'line';

export function Menu({ label, items, children, className = '', up = false }: {
  label: string; items: MenuItem[]; children: ReactNode; className?: string; up?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => { if (!root.current?.contains(e.target as Node)) setOpen(false); };
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.stopPropagation();
      setOpen(false);
    };
    document.addEventListener('pointerdown', away, true);
    window.addEventListener('keydown', key, true);
    return () => {
      document.removeEventListener('pointerdown', away, true);
      window.removeEventListener('keydown', key, true);
    };
  }, [open]);
  return (
    <div ref={root} className={'popover ' + className} onPointerDown={e => e.stopPropagation()} onClick={e => e.stopPropagation()}>
      <button type="button" className="popover-button" aria-label={label} title={label} aria-haspopup="menu" aria-expanded={open}
        onClick={() => setOpen(o => !o)}>
        {children}
      </button>
      <AnimatePresence>
        {open && (
          <motion.div role="menu" className={'popover-list' + (up ? ' up' : '')}
            initial={{ opacity: 0, scale: 0.96, y: up ? 6 : -6 }} animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.98, transition: { duration: 0.12 } }}
            transition={{ duration: DUR.quick, ease: EASE_OUT }}>
            {items.map((item, i) => item === 'line'
              ? <hr key={`line-${i}`} />
              : <button key={item.label} type="button" role="menuitem" disabled={item.disabled}
                onClick={() => { setOpen(false); item.onPick(); }}>{item.label}</button>)}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export function ContextMenu({ x, y, items, onClose }: { x: number; y: number; items: MenuItem[]; onClose: () => void }) {
  const root = useRef<HTMLDivElement>(null);
  const [at, setAt] = useState({ x, y });
  useLayoutEffect(() => {
    const box = root.current?.getBoundingClientRect();
    if (!box) return;
    setAt({ x: Math.max(8, Math.min(x, innerWidth - box.width - 8)), y: Math.max(8, Math.min(y, innerHeight - box.height - 8)) });
  }, [x, y]);
  useEffect(() => {
    const away = (e: Event) => { if (!root.current?.contains(e.target as Node)) onClose(); };
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.stopPropagation();
      onClose();
    };
    document.addEventListener('pointerdown', away, true);
    document.addEventListener('contextmenu', away, true);
    window.addEventListener('keydown', key, true);
    window.addEventListener('blur', onClose);
    window.addEventListener('wheel', onClose, { passive: true });
    root.current?.querySelector<HTMLButtonElement>('button:not(:disabled)')?.focus();
    return () => {
      document.removeEventListener('pointerdown', away, true);
      document.removeEventListener('contextmenu', away, true);
      window.removeEventListener('keydown', key, true);
      window.removeEventListener('blur', onClose);
      window.removeEventListener('wheel', onClose);
    };
  }, [onClose]);
  return createPortal(
    <motion.div ref={root} role="menu" className="popover-list context-menu" style={{ left: at.x, top: at.y }}
      onContextMenu={e => e.preventDefault()}
      initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: DUR.quick, ease: EASE_OUT }}>
      {items.map((item, i) => item === 'line'
        ? <hr key={`line-${i}`} />
        : <button key={item.label} type="button" role="menuitem" disabled={item.disabled}
          onClick={() => { onClose(); item.onPick(); }}>{item.label}</button>)}
    </motion.div>,
    document.body,
  );
}
