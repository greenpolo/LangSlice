export function commonPrefix(labels: string[]) {
  if (labels.length < 2) return '';
  const first = labels[0];
  let prefix = '';
  for (const match of first.matchAll(/[_ .-]/g)) {
    const candidate = first.slice(0, match.index + 1);
    if (!labels.every(label => label.startsWith(candidate) && label.length > candidate.length)) break;
    prefix = candidate;
  }
  return prefix;
}
