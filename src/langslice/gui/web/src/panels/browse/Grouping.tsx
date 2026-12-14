import { useEffect, useMemo, useState } from 'react';
import { edit, previewImages, useProjects, type AddImages } from '../../data/projects';
import { Select } from '../../ui/controls';

type Grouping = 'folder' | 'name' | 'single';

export function GroupImages({ paths, back, close }: {
  paths: string[]; back: () => void; close: () => void;
}) {
  const view = useProjects(s => s.view)!;
  const brains = view.project!.brains;
  const [group, setGroup] = useState<Grouping>('folder');
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const request = useMemo<AddImages>(() => ({
    op: 'add', paths,
    ...(group === 'folder' ? { group } : {}),
    ...(group === 'single' ? { brain: name.trim() } : {}),
  }), [group, name, paths]);
  const [preview, setPreview] = useState<{ for: AddImages; version: number; counts: Record<string, number> } | null>(null);
  const unnamed = group === 'single' && !request.brain;
  useEffect(() => {
    setError('');
    if (unnamed) return;
    let cancelled = false;
    previewImages(view.index, request).then(counts => {
      if (!cancelled) setPreview({ for: request, version: view.version, counts });
    }).catch(e => { if (!cancelled) setError(e.message); });
    return () => { cancelled = true; };
  }, [view.index, view.version, request, unnamed]);

  const checked = preview?.for === request && preview.version === view.version;
  const groups = checked ? Object.entries(preview.counts) : [];
  const total = groups.reduce((sum, [, count]) => sum + count, 0);
  async function add() {
    setBusy(true);
    const failure = await edit(request);
    if (!failure) close();
    else { setError(failure); setBusy(false); }
  }

  return <>
    <header className="sheet-head">
      <h2 className="sheet-title">Group images into brains</h2>
      <div className="group-options">
        <Select autoFocus aria-label="Group images" value={group} disabled={busy}
          onChange={e => setGroup(e.target.value as Grouping)}>
          <option value="folder">One brain per folder</option>
          <option value="name">Group by filename</option>
          <option value="single">Add to one brain</option>
        </Select>
        {group === 'single' && <>
          <input className="input" list="brain-names" placeholder="New or existing brain name"
            aria-label="Brain name" value={name} disabled={busy} onChange={e => setName(e.target.value)} />
          <datalist id="brain-names">{Object.keys(brains).map(b => <option value={b} key={b} />)}</datalist>
        </>}
      </div>
      <p className="help">{group === 'name'
        ? 'Names like A_s001 and A_s002 go into brain A. Check the groups below.'
        : 'Images stay in place. LangSlice skips files already in the project.'}</p>
    </header>
    <div className="group-preview" aria-live="polite">
      {error ? <p role="alert" className="said bad">{error}</p> : unnamed ?
        <p>Enter a name or choose a brain from the list.</p> : !checked ?
        <p>Checking images…</p> : !total ?
        <p>No new images found. Check that the folders contain images you haven’t added yet.</p> :
        groups.map(([brain, count]) => <div className="group-row" key={brain}>
          <strong>{brain}</strong>
          <span>{Object.hasOwn(brains, brain) ? 'Existing brain' : 'New brain'}</span>
          <span>{count} image{count === 1 ? '' : 's'}</span>
        </div>)}
    </div>
    <footer className="sheet-foot">
      <span className="sheet-summary">{total > 0 && `${total} image${total === 1 ? '' : 's'} in ${groups.length} brain${groups.length === 1 ? '' : 's'}`}</span>
      <button type="button" className="button quiet" disabled={busy} onClick={back}>Back</button>
      <button type="button" className="button primary" disabled={!total || busy || !!error} onClick={add}>
        {busy ? 'Adding…' : 'Add images'}
      </button>
    </footer>
  </>;
}
