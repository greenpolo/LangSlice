import { useEffect, useRef, useState, type MouseEvent, type PointerEvent, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

type Point = { x: number; y: number };
type Gesture = Point & { pointer: number; items: string[]; active: boolean };

export function useDrag<T>(
  unit: string,
  locate: (at: Element, point: Point) => T | null,
  commit: (items: string[], target: T) => void,
  show?: (items: string[], over: T | null) => ReactNode,
) {
  const gesture = useRef<Gesture | null>(null);
  const moved = useRef(false);
  const [over, setOver] = useState<T | null>(null);
  const [point, setPoint] = useState<Point | null>(null);

  function grab(e: PointerEvent, items: string[]) {
    if (e.button !== 0 || !e.isPrimary) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    gesture.current = { pointer: e.pointerId, x: e.clientX, y: e.clientY, items, active: false };
    moved.current = false;
  }
  function clear() {
    gesture.current = null;
    setOver(null);
    setPoint(null);
  }
  function target(p: Point) {
    const at = document.elementFromPoint(p.x, p.y);
    return at && locate(at, p);
  }
  function move(e: PointerEvent) {
    const start = gesture.current;
    if (!start || start.pointer !== e.pointerId) return;
    const p = { x: e.clientX, y: e.clientY };
    if (!start.active && Math.hypot(p.x - start.x, p.y - start.y) < 5) return;
    start.active = true;
    moved.current = true;
    setPoint(p);
    setOver(target(p));
    const pane = e.currentTarget.closest('.setup-scroll');
    if (pane) {
      const box = pane.getBoundingClientRect();
      if (p.y < box.top + 32) pane.scrollTop -= 18;
      if (p.y > box.bottom - 32) pane.scrollTop += 18;
    }
  }
  function release(e: PointerEvent) {
    const start = gesture.current;
    if (!start || start.pointer !== e.pointerId) return;
    const to = target({ x: e.clientX, y: e.clientY });
    if (start.active && to !== null) commit(start.items, to);
    clear();
  }
  useEffect(() => {
    const cancel = (e: KeyboardEvent) => { if (e.key === 'Escape') clear(); };
    window.addEventListener('keydown', cancel);
    return () => window.removeEventListener('keydown', cancel);
  }, []);
  const count = gesture.current?.items.length ?? 0;
  return {
    grab, over,
    events: {
      onPointerMove: move, onPointerUp: release, onLostPointerCapture: clear, onPointerCancel: clear,
      onClickCapture(e: MouseEvent) {
        if (e.detail && moved.current) {
          moved.current = false;
          e.stopPropagation();
        }
      },
      onPointerDownCapture() { moved.current = false; },
    },
    dragging: point !== null,
    badge: point && createPortal(show
      ? <div className="drag-ghost" style={{ left: point.x, top: point.y }}>{show(gesture.current?.items ?? [], over)}</div>
      : <span className="drag-count" style={{ left: point.x + 12, top: point.y + 12 }}>
        {count} {unit}{count === 1 ? '' : 's'}
      </span>, document.body),
  };
}
