// The border rings packed off the page's thread: given a reply's borders and unit, answers
// with the packed levels, their buffers moved rather than copied.
import { buffers, packBorders } from './rings';
import type { OutlinesReply } from './types';

type Ask = { id: number; borders: OutlinesReply['borders']; unit: number };

self.onmessage = (event: MessageEvent<Ask>) => {
  const { id, borders, unit } = event.data;
  try {
    const packed = packBorders(borders, unit);
    (self as unknown as Worker).postMessage({ id, packed }, buffers(packed));
  } catch (error) {
    (self as unknown as Worker).postMessage({ id, error: String((error as Error)?.message ?? error) });
  }
};
