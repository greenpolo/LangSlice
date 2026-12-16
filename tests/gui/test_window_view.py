"""The window writes what the person is looking at in a file the agent reads, and says it closed."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from langslice.cli.parser import main
from langslice.cli.project import call
from langslice.gui.forms.looking import Looking, ViewError, says
from langslice.gui.server import GuiServer
from langslice.gui.watch.jobs import JobList
from langslice.gui.watch.projects import ProjectList
from langslice.job.folder.window import WindowView, current_view, on_project, read_view
from langslice.job.project import new_project

GONE_PID = 2_000_000_000


def _lists(tmp_path: Path) -> tuple[Path, ProjectList, JobList]:
    folder = tmp_path / "Exp12"
    new_project(folder, "Exp12")
    job = tmp_path / "Exp12" / "brains" / "F38"
    job.mkdir(parents=True)
    return folder, ProjectList([folder]), JobList([job])


def test_the_window_file_says_where_the_person_is(tmp_path: Path) -> None:
    folder, projects, jobs = _lists(tmp_path)
    path = tmp_path / "window.json"
    looking = Looking(path)
    made = looking.report(
        {"page": "setup", "step": "agents", "project": 0, "brain": "F38"}, projects, jobs
    )
    written = read_view(path)
    assert written == made and written.open and written.pid == os.getpid()
    assert (written.page, written.step, written.name) == ("setup", "agents", "Exp12")
    assert on_project(written, folder)
    assert written.says == "On the Agents step of Exp12. Brain F38 is open."
    run = looking.report(
        {"page": "run", "project": 0, "job": 0, "brain": "F38", "shown": ["s001", "s002"]},
        projects,
        jobs,
    )
    assert run.job == str(tmp_path / "Exp12" / "brains" / "F38")
    assert run.says == "Watching the run of Exp12. Brain F38 is shown. On screen: s001, s002."
    elsewhere = looking.report({"page": "projects", "project": 0, "brain": "F38"}, projects, jobs)
    assert (elsewhere.project, elsewhere.brain, elsewhere.says) == ("", "", "On the Projects page.")


def test_a_report_that_changes_nothing_is_kept_as_it_was(tmp_path: Path) -> None:
    _, projects, jobs = _lists(tmp_path)
    looking = Looking(tmp_path / "window.json")
    first = looking.report({"page": "setup", "step": "images", "project": 0}, projects, jobs)
    assert (
        looking.report({"page": "setup", "step": "images", "project": 0}, projects, jobs) is first
    )
    with pytest.raises(ViewError, match="no page"):
        looking.report({"page": "desktop"}, projects, jobs)
    odd = looking.report({"page": "setup", "step": "x", "project": 9, "shown": 3}, projects, jobs)
    assert (odd.step, odd.project, odd.shown) == ("", "", [])


def test_closing_the_window_marks_the_file_closed_unless_another_wrote_it(tmp_path: Path) -> None:
    _, projects, jobs = _lists(tmp_path)
    path = tmp_path / "window.json"
    looking = Looking(path)
    looking.report({"page": "projects"}, projects, jobs)
    looking.close()
    closed = read_view(path)
    assert closed is not None and not closed.open and closed.page == "projects"
    looking.report({"page": "settings"}, projects, jobs)
    other = WindowView(open=True, pid=GONE_PID, page="projects")
    path.write_text(other.model_dump_json())
    looking.close()
    assert read_view(path) == other


def test_a_window_whose_process_is_gone_is_not_open(tmp_path: Path) -> None:
    path = tmp_path / "window.json"
    assert current_view(path) is None
    path.write_text(WindowView(open=True, pid=GONE_PID, page="projects").model_dump_json())
    gone = current_view(path)
    assert gone is not None and not gone.open
    path.write_text(WindowView(open=True, pid=os.getpid(), page="projects").model_dump_json())
    here = current_view(path)
    assert here is not None and here.open
    path.write_text("not json")
    assert current_view(path) is None


def test_the_sentence_names_the_page_the_step_and_what_is_in_front() -> None:
    assert says(WindowView(page="settings")) == "In Settings."
    assert says(WindowView(page="jobs", brain="F38", section="s043")) == (
        "Watching a job. Brain F38 is shown. Looking at s043."
    )


def test_the_page_reports_through_the_server(tmp_path: Path) -> None:
    _, projects, jobs = _lists(tmp_path)
    path = tmp_path / "window.json"
    server = GuiServer(jobs, projects=projects, looking=Looking(path))
    server.start()
    host = f"127.0.0.1:{server.port}"
    headers = {"Host": host, "Origin": f"http://{host}", "Content-Type": "application/json"}

    def post(body: object, **changed: str) -> int:
        answer = server.post(
            f"/{server.token}/view", {**headers, **changed}, json.dumps(body).encode()
        )
        return answer if isinstance(answer, int) else (answer[2] if len(answer) == 3 else 200)

    try:
        assert post({"page": "setup", "step": "launch", "project": 0}) == 200
        written = read_view(path)
        assert written is not None and written.says == "On the Review run step of Exp12."
        assert post({"page": "nowhere"}) == 400
        assert post({"page": "projects"}, Origin="http://elsewhere") == 403
    finally:
        server.close()
    closed = read_view(path)
    assert closed is not None and not closed.open


def test_the_agent_reads_the_window_with_project_show_and_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder, projects, jobs = _lists(tmp_path)
    path = tmp_path / "window.json"
    monkeypatch.setenv("LANGSLICE_WINDOW", str(path))
    shown: dict[str, Any] = call(str(folder), "show", []).to_dict()["result"]
    assert shown["window"] == {"open": False}
    Looking(path).report({"page": "setup", "step": "agents", "project": 0}, projects, jobs)
    shown = call(str(folder), "show", []).to_dict()["result"]
    assert shown["window"]["says"] == "On the Agents step of Exp12."
    assert shown["window"]["project"] == str(folder)
    assert main(["window"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["ok"] and printed["result"]["step"] == "agents"
    path.unlink()
    assert main(["window"]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == {"open": False}
