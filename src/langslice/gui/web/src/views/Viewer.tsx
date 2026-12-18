import { AnimatePresence } from 'motion/react';
import { useEffect, useState } from 'react';
import { Lightbox } from './Lightbox';
import { RunView, takeCarried, type Shown } from './RunView';

type Taken = Parameters<typeof RunView>[0]['taken'];

export function Viewer({ onInspect }: { onInspect?: (active: boolean) => void }) {
  const [taken, setTaken] = useState<Taken>(takeCarried);
  const [pictures, setPictures] = useState<{ items: Shown[]; start: number } | null>(null);
  const inspecting = pictures !== null || taken !== null;
  useEffect(() => {
    onInspect?.(inspecting);
    return () => onInspect?.(false);
  }, [inspecting, onInspect]);
  return (
    <div className="viewer">
      <RunView taken={taken} onTake={setTaken} onPictures={(items, start) => setPictures({ items, start })} />
      <AnimatePresence>
        {pictures && <Lightbox items={pictures.items} start={pictures.start} onClose={() => setPictures(null)} />}
      </AnimatePresence>
    </div>
  );
}
