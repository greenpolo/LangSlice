import { go } from '../data/nav';
import { useProjects } from '../data/projects';

export function WatchNone() {
  const view = useProjects(s => s.view);
  const assigned = view?.project && Object.values(view.project.agents).some(a => a.brains.length);
  return (
    <div className="watch-none">
      <h1 className="empty-title">Registration hasn’t started</h1>
      <p className="help">{assigned
        ? 'Send the project prompt in your agent app. Progress will appear here as each brain starts.'
        : 'Add images and assign brains in Setup to prepare this run.'}</p>
      <button type="button" className="button primary" onClick={() => go({ tab: 'start', step: assigned ? 'launch' : 'images' })}>
        {assigned ? 'View prompt' : 'Open setup'}
      </button>
    </div>
  );
}
