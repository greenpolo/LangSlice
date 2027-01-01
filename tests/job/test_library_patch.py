"""An agent's own library copy: submit writes its diff against the release to
``logs/library.patch``, found by ``LANGSLICE_LIBRARY`` or as recorded at launch for a submit
through the MCP server; no copy writes no patch and a copy that is gone never fails submit."""

from __future__ import annotations

from pathlib import Path

import pytest

import langslice
from langslice.job.library_copy import ENV_VARIABLE, make_copy, record_copy
from tests.slab_job import PIXEL_SIZE_UM

EDITS = ("+AGENT_EDIT = 1", "+X = 1", "--- /dev/null", "--- a/langslice/verbs/prompt.py")


def submit_with(
    images: Path, library: Path | None, monkeypatch: pytest.MonkeyPatch, *, recorded: bool = False
) -> str | None:
    """Submit a job on *images* whose agent's copy is in *library*, named in the environment or
    *recorded* in the job folder; the patch submit wrote."""
    with langslice.create_job(
        images, pixel_size_um=PIXEL_SIZE_UM, tasks=["position", "transform"]
    ) as job:
        if library is not None and recorded:
            record_copy(job.folder, library)
        elif library is not None:
            monkeypatch.setenv(ENV_VARIABLE, str(library))
        assert job.submit(summary="done").summary == "done"
    patch = images / "langslice" / "logs" / "library.patch"
    return patch.read_text(encoding="utf-8") if patch.exists() else None


@pytest.mark.parametrize("recorded", [False, True])
def test_submit_writes_the_diff_of_the_copy_against_the_release(
    recorded: bool, images: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_VARIABLE, raising=False)
    package = make_copy(tmp_path / "agent")
    changed = package / "core" / "refusal.py"
    changed.write_text(changed.read_text(encoding="utf-8") + "\nAGENT_EDIT = 1", encoding="utf-8")
    (package / "engines" / "agent_new.py").write_text("X = 1", encoding="utf-8")
    (package / "verbs" / "prompt.py").unlink()
    patch = submit_with(images, package.parent, monkeypatch, recorded=recorded)
    assert patch is not None and "b/langslice/core/refusal.py" in patch
    lines = patch.splitlines()
    assert set(EDITS) <= set(lines) and lines.count("\\ No newline at end of file") == 2


def test_an_untouched_copy_writes_an_empty_patch_no_copy_none_and_a_gone_one_never_fails(
    images: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_VARIABLE, raising=False)
    assert submit_with(images, None, monkeypatch) is None
    assert submit_with(images, make_copy(tmp_path / "agent").parent, monkeypatch) == ""
    submit_with(images, tmp_path / "gone", monkeypatch)
