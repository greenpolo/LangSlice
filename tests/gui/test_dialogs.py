"""The window's pickers are the operating system's own dialogs, opened by the window's process
or, from a browser, by a process of the server's."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from langslice.gui import dialogs
from langslice.gui.app import Picker
from langslice.gui.dialogs import PICKS, DialogError, choose
from langslice.gui.server import GuiServer
from langslice.gui.watch.jobs import JobList
from langslice.gui.watch.projects import ProjectList


def _ran(stdout: str = "[]", stderr: str = "", code: int = 0) -> Any:
    def run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], code, stdout, stderr)

    return run


def test_a_dialog_of_files_says_which_files_in_pywebviews_words() -> None:
    images = PICKS["image-files"]
    assert images.many and not images.folder
    assert images.web_types() == (
        "Images, slides and QuPath projects (*.btf;*.czi;*.jpeg;*.jpg;*.lif;*.nd2;*.ndpi;*.png;"
        "*.qpproj;*.svs;*.tif;*.tiff;*.vsi;*.zarr)",
        "All files (*.*)",
    )
    assert PICKS["cell-table"].web_types()[0] == "Cell tables (*.csv;*.gz;*.parquet;*.tsv)"
    assert PICKS["project-folder"].folder and PICKS["project-folder"].web_types() == ()


def test_choose_gives_the_paths_the_dialog_printed(tmp_path: Path) -> None:
    chosen = [str(tmp_path / "a.tif"), str(tmp_path / "b.tif")]
    assert choose("image-files", str(tmp_path), run=_ran(json.dumps(chosen))) == chosen
    assert choose("image-files", str(tmp_path), run=_ran("[]")) == []


def test_choose_starts_the_dialog_in_a_process_of_its_own(tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, "[]", "")

    choose("project-folder", str(tmp_path), run=run)
    assert seen[0][1:] == ["-m", "langslice.gui.dialogs", "project-folder", str(tmp_path)]


def test_a_dialog_that_cannot_open_says_why() -> None:
    with pytest.raises(DialogError, match="no tkinter"):
        choose("project-folder", run=_ran(stderr="This Python has no tkinter.\n", code=2))
    with pytest.raises(DialogError, match="no answer"):
        choose("project-folder", run=_ran(stdout="not json"))
    with pytest.raises(DialogError, match="no dialog"):
        choose("everything")


def test_a_second_dialog_is_refused_while_one_is_open() -> None:
    inside = threading.Event()
    leave = threading.Event()

    def slow(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        inside.set()
        leave.wait(5)
        return subprocess.CompletedProcess([], 0, "[]", "")

    first = threading.Thread(target=lambda: choose("image-folder", run=slow))
    first.start()
    assert inside.wait(5)
    with pytest.raises(DialogError, match="already open"):
        choose("image-folder", run=_ran())
    leave.set()
    first.join(5)
    assert choose("image-folder", run=_ran()) == []


def test_the_server_opens_the_dialog_the_page_asks_for(tmp_path: Path) -> None:
    asked: list[tuple[str, str]] = []

    def picker(kind: str, start: str) -> list[str]:
        asked.append((kind, start))
        if kind == "cell-table":
            raise DialogError("No display.")
        return [str(tmp_path / "Exp12")]

    server = GuiServer(JobList([]), projects=ProjectList(), picker=picker)
    server.start()
    host = f"127.0.0.1:{server.port}"
    headers = {"Host": host, "Origin": f"http://{host}", "Content-Type": "application/json"}
    url = f"/{server.token}/dialogs/pick"

    def post(body: object, **changed: str) -> tuple[int, dict[str, Any]]:
        answer = server.post(url, {**headers, **changed}, json.dumps(body).encode())
        if isinstance(answer, int):
            return answer, {}
        return (answer[2] if len(answer) == 3 else 200), json.loads(answer[0])

    try:
        assert post({"kind": "project-folder", "start": "~"}) == (
            200,
            {"paths": [str(tmp_path / "Exp12")]},
        )
        assert asked == [("project-folder", "~")]
        assert post({"kind": "cell-table"}) == (500, {"error": "No display."})
        assert post({"kind": "desktop"})[0] == 400
        assert post({"kind": "project-folder"}, Origin="http://elsewhere")[0] == 403
        assert dialogs.PICKS["image-files"].title == "Add images"
    finally:
        server.close()


class _FakeWindow:
    def __init__(self, chosen: object) -> None:
        self.chosen = chosen
        self.asked: list[dict[str, Any]] = []

    def create_file_dialog(self, kind: int, **options: Any) -> object:
        self.asked.append({"kind": kind, **options})
        return self.chosen


def _webview(window: _FakeWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.ModuleType("webview")
    fake.__dict__.update(windows=[window], FileDialog=types.SimpleNamespace(OPEN=10, FOLDER=20))
    monkeypatch.setitem(sys.modules, "webview", fake)


def test_the_window_opens_the_systems_dialogs_through_pywebview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _FakeWindow((str(tmp_path / "a.tif"), str(tmp_path / "b.tif")))
    _webview(window, monkeypatch)
    assert Picker().pick("image-files", str(tmp_path)) == [
        str(tmp_path / "a.tif"),
        str(tmp_path / "b.tif"),
    ]
    assert window.asked == [
        {
            "kind": 10,
            "directory": str(tmp_path),
            "allow_multiple": True,
            "file_types": PICKS["image-files"].web_types(),
        }
    ]


def test_the_window_picks_a_folder_and_a_cancelled_dialog_gives_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _FakeWindow(None)
    _webview(window, monkeypatch)
    assert Picker().pick("project-folder", str(tmp_path / "missing")) == []
    assert window.asked[0]["kind"] == 20
    assert window.asked[0]["directory"] == ""
    assert window.asked[0]["allow_multiple"] is False
