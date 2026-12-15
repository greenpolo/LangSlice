import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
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
