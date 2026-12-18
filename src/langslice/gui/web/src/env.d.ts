declare module '*.css';

interface Window {
  pywebview?: { api?: { pick?: (kind: string, start: string) => Promise<string[]> } };
}
