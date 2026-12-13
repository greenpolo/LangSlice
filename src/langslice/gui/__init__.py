"""The LangSlice GUI: one local window with projects, their setup and the agent
viewer (``langslice gui``).

LangSlice serves the page on this computer (:mod:`.server`) and opens it as a
browser window without an address bar (:mod:`.window`). The project pages
edit a project's file through :mod:`langslice.job.project`; the agent viewer
watches job folders (:mod:`.watch`) and is read-only. Closing the window
never stops a run.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

LINGER_S = 5.0


def serve(
    folders: list[Path],
    *,
    projects: list[Path] | None = None,
    port: int = 0,
    window: bool = True,
    tab: str | None = None,
    say: Callable[[str], None] = print,
) -> None:
    """Serve the GUI for the job *folders*, the project folders *projects*
    and the recent jobs and projects until Ctrl-C, or until its app window
    has been closed for ``LINGER_S``; the window opens on *tab*
    (:data:`.window.TABS`; None: the page the folders call for). A port that
    cannot be served ends with one sentence (``SystemExit``); the address is
    written at once, also when the output is a file."""
    from langslice.gui.server import GuiServer, port_in_use
    from langslice.gui.watch.jobs import JobList
    from langslice.gui.watch.projects import ProjectList
    from langslice.gui.window import Opened, open_window, start_address
    from langslice.job.folder.recent import recent_file, recent_projects_file

    jobs = JobList(folders, recent=recent_file())
    listed = ProjectList(projects, recent=recent_projects_file())
    try:
        server = GuiServer(jobs, port=port, projects=listed)
    except OSError as exc:
        in_use = port_in_use(exc)
        reason = "is in use" if in_use else f"cannot be used ({exc.strerror})"
        raise SystemExit(
            f"Port {port} {reason}: choose another with --port, or leave --port out."
        ) from None
    server.start()
    address = start_address(server.url, tab, project=bool(projects), job=bool(folders))
    say(f"LangSlice GUI at {address}")
    sys.stdout.flush()
    opened = open_window(address, say=say) if window else Opened("none")
    sys.stdout.flush()
    closed_at: float | None = None
    try:
        while True:
            time.sleep(0.5)
            if opened.how != "app":
                continue
            if opened.running():
                closed_at = None
            elif closed_at is None:
                closed_at = time.monotonic()
            elif time.monotonic() - closed_at > LINGER_S:
                break
    except KeyboardInterrupt:
        pass
    finally:
        opened.close()
        server.close()
