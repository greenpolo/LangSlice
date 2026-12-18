// The stage's gestures, turned into camera moves: a drag pans and a quick release flings; a
// wheel zooms about the pointer (a mouse wheel's notches eased, a trackpad's and a pinch's
// steady stream at once); two fingers pinch; a double click or double tap zooms in two times
// about the place, with Shift out; + and - zoom about the centre.
import type { Camera } from './camera';
import type { Point } from './types';

// A press that moves less than this many pixels is a click, not a drag; a fling takes its
// speed from the last this-many milliseconds of the drag and only when released within
// flingIdleMs of the last move; two taps within doubleTapMs are a double tap. Per wheel
// pixel the zoom changes by e^(-wheel * k), k one of three rates, a notch's capped.
export const GESTURE = {
  clickPx: 4, flingWindowMs: 90, flingIdleMs: 60, doubleTapMs: 300,
  wheelNotch: 0.0028, wheelSmooth: 0.0055, wheelPinch: 0.012, wheelCap: 300, lineHeightPx: 33,
  keyStep: 1.6, doubleClick: 2,
} as const;

export type GestureHooks = {
  frame: () => void;
  pointer: (at: Point | null, mouse: boolean) => void;
  dragging: (on: boolean) => void;
};

export function attachGestures(host: HTMLElement, camera: Camera, hooks: GestureHooks): () => void {
  const pointers = new Map<number, Point>();
  let pan: { last: Point; hist: [number, number, number][] } | null = null;
  let pinch: { d: number; c: Point } | null = null;
  let down: { at: Point; type: string; moved: boolean } | null = null;
  let lastTap = 0;
  let lastType = 'mouse';
  const local = (e: { clientX: number; clientY: number }): Point => {
    const r = host.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const setDragging = (on: boolean) => {
    if (camera.dragging === on) return;
    camera.dragging = on;
    host.classList.toggle('dragging', on);
    hooks.dragging(on);
  };

  const onDown = (e: PointerEvent) => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    lastType = e.pointerType;
    host.setPointerCapture(e.pointerId);
    const at = local(e);
    pointers.set(e.pointerId, at);
    camera.stop();
    if (pointers.size === 1) {
      down = { at, type: e.pointerType, moved: false };
      pan = { last: at, hist: [[performance.now(), at.x, at.y]] };
      pinch = null;
    } else if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), c: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 } };
      pan = null;
      if (down) down.moved = true;
    }
    hooks.frame();
  };

  const onMove = (e: PointerEvent) => {
    const at = local(e);
    if (!pointers.has(e.pointerId)) { hooks.pointer(at, e.pointerType === 'mouse'); return; }
    pointers.set(e.pointerId, at);
    if (pan && pointers.size === 1) {
      if (down && !down.moved && Math.hypot(at.x - down.at.x, at.y - down.at.y) < GESTURE.clickPx) return;
      if (down) down.moved = true;
      setDragging(true);
      camera.panBy(at.x - pan.last.x, at.y - pan.last.y);
      pan.last = at;
      const now = performance.now();
      pan.hist.push([now, at.x, at.y]);
      while (pan.hist.length > 2 && now - pan.hist[0][0] > GESTURE.flingWindowMs) pan.hist.shift();
      hooks.frame();
    } else if (pinch && pointers.size >= 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y), c = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
      camera.panBy(c.x - pinch.c.x, c.y - pinch.c.y);
      camera.scaleAbout(camera.view.s * d / Math.max(1, pinch.d), c.x, c.y);
      pinch = { d, c };
      setDragging(true);
      hooks.frame();
    }
  };

  const onUp = (e: PointerEvent) => {
    if (!pointers.has(e.pointerId)) return;
    pointers.delete(e.pointerId);
    const at = local(e);
    if (pan && pointers.size === 0 && camera.dragging) {
      const h = pan.hist, now = performance.now();
      if (h.length >= 2 && now - h[h.length - 1][0] < GESTURE.flingIdleMs) {
        const a = h[0], b = h[h.length - 1], dt = Math.max(16, b[0] - a[0]);
        camera.fling((b[1] - a[1]) / dt, (b[2] - a[2]) / dt);
      }
    }
    if (pointers.size === 1 && pinch) {
      const [p] = [...pointers.values()];
      pinch = null;
      pan = { last: p, hist: [[performance.now(), p.x, p.y]] };
      return;
    }
    if (pointers.size === 0) {
      const tapped = e.type === 'pointerup' && down && !down.moved && down.type !== 'mouse';
      if (tapped) {
        const now = performance.now();
        if (now - lastTap < GESTURE.doubleTapMs) { camera.zoomAt(GESTURE.doubleClick, at.x, at.y, true); lastTap = 0; }
        else lastTap = now;
      }
      setDragging(false);
      pan = null;
      pinch = null;
      down = null;
      hooks.frame();
    }
  };

  const onLeave = (e: PointerEvent) => { if (e.pointerType === 'mouse' && !pointers.size) hooks.pointer(null, true); };

  const onDouble = (e: MouseEvent) => {
    if (lastType !== 'mouse') return;
    const at = local(e);
    camera.zoomAt(e.shiftKey ? 1 / GESTURE.doubleClick : GESTURE.doubleClick, at.x, at.y, true);
    hooks.frame();
  };

  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const at = local(e);
    let dy = e.deltaY;
    if (e.deltaMode === 1) dy *= GESTURE.lineHeightPx;
    else if (e.deltaMode === 2) dy *= camera.vh;
    if (e.ctrlKey) camera.zoomAt(Math.exp(-dy * GESTURE.wheelPinch), at.x, at.y, false);
    else {
      const notch = e.deltaMode !== 0 || (Math.abs(dy) >= 50 && Number.isInteger(dy) && e.deltaX === 0);
      const capped = Math.min(GESTURE.wheelCap, Math.max(-GESTURE.wheelCap, dy));
      camera.zoomAt(Math.exp(-capped * (notch ? GESTURE.wheelNotch : GESTURE.wheelSmooth)), at.x, at.y, notch);
    }
    hooks.frame();
  };

  const onKey = (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const zoom = e.key === '+' || e.key === '=' ? GESTURE.keyStep : e.key === '-' || e.key === '_' ? 1 / GESTURE.keyStep : 0;
    if (!zoom) return;
    e.preventDefault();
    camera.zoomAt(zoom, camera.vw / 2, camera.vh / 2, true);
    hooks.frame();
  };

  host.addEventListener('pointerdown', onDown);
  host.addEventListener('pointermove', onMove);
  host.addEventListener('pointerup', onUp);
  host.addEventListener('pointercancel', onUp);
  host.addEventListener('pointerleave', onLeave);
  host.addEventListener('dblclick', onDouble);
  host.addEventListener('wheel', onWheel, { passive: false });
  host.addEventListener('keydown', onKey);
  return () => {
    host.removeEventListener('pointerdown', onDown);
    host.removeEventListener('pointermove', onMove);
    host.removeEventListener('pointerup', onUp);
    host.removeEventListener('pointercancel', onUp);
    host.removeEventListener('pointerleave', onLeave);
    host.removeEventListener('dblclick', onDouble);
    host.removeEventListener('wheel', onWheel);
    host.removeEventListener('keydown', onKey);
  };
}
