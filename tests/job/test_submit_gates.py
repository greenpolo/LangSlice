"""``submit`` refuses a stack that is not ready, and says which sections are the trouble:
positions not written, transforms missing, deformations missing (also once a section's
placement changed)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from langslice.core.refusal import RefusalCode
from tests.registration_calls import fireants
from tests.slab_job import POSITIONS, slab_job

SECTIONS = list(POSITIONS)
FIRST, SECOND, THIRD = SECTIONS


def submit(job: Any) -> dict[str, Any]:
    return job.submit(summary="Gate check.", notes=[], interval_breaks=[])


def place(job: Any, names: list[str]) -> None:
    assert job.write([job.section(name).placed_at(POSITIONS[name]) for name in names]).ok


def give_transforms(job: Any, names: list[str]) -> None:
    assert job.write([job.section(name).adjusted(rotate_deg=1.0) for name in names]).ok


def submitted(job: Any) -> bool:
    record = json.loads((Path(job.folder) / "registration.json").read_text(encoding="utf-8"))
    return bool(record["submitted"])


def test_submit_names_the_sections_whose_positions_were_never_written() -> None:
    with slab_job(tasks=["position", "transform"]) as job:
        refused = submit(job)
        assert refused["status"] == "refused"
        assert refused["error"] == RefusalCode.GATE_REFUSED
        assert refused["missing_ids"] == SECTIONS
        assert "initial position" in refused["message"]
        place(job, [FIRST, SECOND])
        assert not submitted(job)
        again = submit(job)
        assert again["error"] == RefusalCode.GATE_REFUSED
        assert again["missing_ids"] == [THIRD]
        assert not submitted(job)


def test_submit_names_the_sections_with_no_transform_and_passes_once_all_have_one() -> None:
    with slab_job(tasks=["position", "transform"]) as job:
        place(job, SECTIONS)
        refused = submit(job)
        assert refused["error"] == RefusalCode.GATE_REFUSED
        assert refused["missing_ids"] == SECTIONS
        assert "no transform" in refused["message"]
        give_transforms(job, [FIRST, SECOND])
        again = submit(job)
        assert again["error"] == RefusalCode.GATE_REFUSED
        assert again["missing_ids"] == [THIRD]
        assert not submitted(job)
        give_transforms(job, [THIRD])
        done = submit(job)
        assert done["status"] == "ok", done
        assert submitted(job)


@pytest.mark.slow
def test_submit_names_the_sections_without_a_deformation_when_the_job_requires_one() -> None:
    with slab_job(
        tasks=["position", "transform", "nonlinear"], nonlinear={"require_deformation": True}
    ) as job:
        place(job, SECTIONS)
        give_transforms(job, SECTIONS)
        refused = submit(job)
        assert refused["error"] == RefusalCode.GATE_REFUSED
        assert [entry["id"] for entry in refused["sections"]] == SECTIONS
        assert {entry["reason"] for entry in refused["sections"]} == {"no deformation"}
        assert job.write(fireants([job.section(FIRST)])).ok
        partly = submit(job)
        assert [entry["id"] for entry in partly["sections"]] == [SECOND, THIRD]
        moved = job.section(FIRST).adjusted(shift_mm=(0.2, 0.0))
        assert job.write([moved]).ok
        refused_again = submit(job)
        assert refused_again["error"] == RefusalCode.GATE_REFUSED
        assert refused_again["sections"][0] == {"id": FIRST, "reason": "no deformation"}
        assert job.section(FIRST).deformation is None
        assert not submitted(job)


def test_submit_asks_for_no_deformation_when_the_job_does_not_require_one() -> None:
    with slab_job(tasks=["position", "transform", "nonlinear"]) as job:
        place(job, SECTIONS)
        give_transforms(job, SECTIONS)
        done = submit(job)
        assert done["status"] == "ok", done


def stack_of(numbers: list[int], positions: list[float]) -> Any:
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack

    return Stack(
        slices=[
            Section(id=f"slide_{n}.tif", index_original=i, index_corrected=i, position_mm=p)
            for i, (n, p) in enumerate(zip(numbers, positions, strict=True))
        ]
    )


def test_f0010_a_file_missing_from_the_numbering_is_a_break_whatever_its_written_spacing() -> None:
    from langslice.job.gates import unsupported_breaks

    numbers = [6, 12, 18, 30, 36, 42]
    positions = [0.0, 0.332, 0.664, 1.039, 1.371, 1.703]
    assert unsupported_breaks(stack_of(numbers, positions), [3]) is None
    even = [6, 12, 18, 24, 30, 36]
    assert unsupported_breaks(stack_of(even, positions), [3]) is not None
