// Pictures the agent saw, large, with their titles and captions; the arrow keys go through
// the pictures it was opened with, Esc closes it.
import { motion } from 'motion/react';
import { useEffect, useState } from 'react';
import { EASE_OUT } from '../ui/motion';
import type { Shown } from './RunView';

export function Lightbox({ items, start, onClose }: { items: Shown[]; start: number; onClose: () => void }) {
  const [i, setI] = useState(Math.max(0, Math.min(items.length - 1, start)));
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      else if (e.key === 'ArrowLeft') setI(n => (n - 1 + items.length) % items.length);
      else if (e.key === 'ArrowRight') setI(n => (n + 1) % items.length);
      else return;
      e.preventDefault();
      e.stopPropagation();
    };
    window.addEventListener('keydown', key, true);
    return () => window.removeEventListener('keydown', key, true);
  }, [items.length, onClose]);
  const item = items[i];
  if (!item) return null;
  return (
    <motion.div
      className="lightbox"
      role="dialog"
      aria-label="Picture"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.2, ease: EASE_OUT }}
      onClick={e => { if (e.target === e.currentTarget) onClose(); }}
    >
      <motion.figure className="lightbox-card" initial={{ scale: 0.97 }} animate={{ scale: 1 }} transition={{ duration: 0.24, ease: EASE_OUT }}>
        <header className="lightbox-head">
          <span>{item.title}</span>
          <span className="lightbox-count">{i + 1} of {items.length}</span>
          <button className="ghost-button" onClick={onClose} aria-label="Close">×</button>
        </header>
        <img className="lightbox-image" src={item.url} alt={item.title} />
        {item.caption && <figcaption className="lightbox-caption">{item.caption}</figcaption>}
      </motion.figure>
    </motion.div>
  );
}
