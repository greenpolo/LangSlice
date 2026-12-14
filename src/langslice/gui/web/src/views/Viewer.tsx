import { AnimatePresence } from 'motion/react';
import { useCallback, useEffect, useState } from 'react';
import { useRun } from '../data/run';
import { Workspace } from './Workspace';
import { Lightbox } from './Lightbox';
import { Review } from './Review';
import type { Focus } from './focus';

const NONE: string[] = [];

export function Viewer({ onInspect }: { onInspect?: (active: boolean) => void }) {
  const rows = useRun(s => s.rows);
  const agentFocus = useRun(s => s.focus);
  const done = useRun(s => s.status === 'Submitted');
  const [picked, setPicked] = useState<string | null>(null);
  const [review, setReview] = useState<string | null | false>(false);
  const [pictures, setPictures] = useState<{ numbers: number[]; start: number } | null>(null);
  const inspecting = review !== false || pictures !== null || picked !== null;
  useEffect(() => {
    onInspect?.(inspecting);
    return () => onInspect?.(false);
  }, [inspecting, onInspect]);
  const named = useRun(s => s.words?.pointed?.sections ?? NONE);
  const busy = useRun(s => s.calls.some(c => c.running));
  const spoken = named.filter(id => rows.some(r => r.id === id));
  const agentIds = rows.length
    ? done
      ? rows.map(r => r.id)
      : !busy && spoken.length
        ? spoken
        : !agentFocus?.length
          ? rows.map(r => r.id)
          : [...new Set(agentFocus.filter(id => rows.some(r => r.id === id)))]
    : [];
  const pick = useCallback((id: string) => {
    setPicked(id);
    setReview(current => current === false ? false : id);
  }, []);
  const follow = useCallback(() => setPicked(null), []);
  const all = rows.map(r => r.id);
  const ids = picked === null ? agentIds : picked ? [picked] : all;
  const focus: Focus = { ids: ids.length ? ids : all, following: picked === null, pick, follow };
  return (
    <div className="viewer">
      <Workspace focus={focus} lightbox={!!pictures}
        onPictures={(numbers, start) => setPictures({ numbers, start })}
        onReview={id => setReview(id)}
        review={review === false ? null : <Review key={review} start={review} onClose={() => setReview(false)} />} />
      <AnimatePresence>
        {pictures && <Lightbox numbers={pictures.numbers} start={pictures.start} onClose={() => setPictures(null)} />}
      </AnimatePresence>
    </div>
  );
}
