"""``langslice job FOLDER COMMAND``: the three tools a command runs, and what it refuses."""

from __future__ import annotations

from pathlib import Path

import langslice
from langslice.cli.job.calls import execute
from langslice.core.refusal import RefusalCode
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS


def _job(images: Path) -> str:
    with langslice.create_job(
        images, positions=POSITIONS, pixel_size_um=PIXEL_SIZE_UM, preprocess="none"
    ) as job:
        return str(job.folder)


def test_the_commands_run_their_tools_with_their_own_flags(images: Path) -> None:
    folder = _job(images)
    status = execute(folder, "status", [])
    assert status.ok and status.result["verbs"]
    assert execute(folder, "review-comments", []).ok
    section = next(iter(POSITIONS))
    dry = execute(folder, "export-maps", ["--sections", section, "--dry-run"])
    assert dry.ok and dry.result["dry_run"]
    assert dry.call == {"sections": [section], "full_resolution": False}
    assert dry.next == [f"langslice job {folder} export-maps --sections {section}"]


def test_a_command_refuses_what_it_does_not_take(images: Path) -> None:
    folder = _job(images)
    flag = execute(folder, "export-maps", ["--nope"])
    assert flag.error is not None and flag.error["code"] == RefusalCode.BAD_ARGUMENT
    assert "--sections" in flag.error["message"]
    tool = execute(folder, "look", [])
    assert tool.error is not None and tool.error["code"] == RefusalCode.TOOL_OFF
    assert "open_job" in tool.error["message"]
    unknown = execute(folder, "ops", [])
    assert unknown.error is not None and unknown.error["code"] == RefusalCode.BAD_ARGUMENT
    assert "export-maps" in unknown.error["message"]


def test_a_job_gets_its_own_editable_copy_of_langslice_and_its_diff(images: Path) -> None:
    import subprocess

    from langslice.cli.job import environment

    folder = _job(images)
    made = execute(folder, "env", ["editable"])
    assert made.ok, made.error
    copy = Path(made.result["copy"])
    assert (copy / "__init__.py").is_file()
    python = environment.python_of(Path(folder) / "env")
    seen = subprocess.run(
        [
            str(python),
            "-c",
            "import langslice, os; print(langslice.__file__); "
            "print(os.environ.get('LANGSLICE_SERVICE'))",
        ],
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout.split()
    assert Path(seen[0]).resolve().parent == copy.resolve() and seen[1] == "off"
    note = copy / "core" / "space.py"
    note.write_text(note.read_text(encoding="utf-8") + "\nCHANGED = 1\n", encoding="utf-8")
    diff = execute(folder, "env", ["diff"])
    assert diff.ok and diff.result["files"] == ["langslice/core/space.py"]
    assert "CHANGED = 1" in Path(diff.result["patch"]).read_text(encoding="utf-8")
    root = copy.parent
    for step in (
        ["add", "--all"],
        ["-c", "user.name=a", "-c", "user.email=a@b", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", *step], cwd=root, check=True, capture_output=True)
    committed = execute(folder, "env", ["diff"])
    assert committed.ok and committed.result["files"] == ["langslice/core/space.py"]
