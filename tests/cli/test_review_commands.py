"""The fresh-eyes review's commands: ``snapshot`` keeps a brain as it stands, ``compare`` draws
each section changed since as an unlabelled A/B pair with the key apart, and ``put-back`` puts
a section back as the snapshot held it, placement and registration both."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from langslice.cli.job.calls import execute
from langslice.cli.job.envelope import EXIT_REFUSED, Failed
from tests.slab_job import POSITIONS, moved_placement, place_affine, slab_job

SECTION, OTHER = "s0.png", "s1.png"


def test_compare_draws_only_the_changed_section_as_an_unlabelled_pair() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION, OTHER])
        taken = execute(str(job.folder), "snapshot", [])
        assert taken.ok, taken
        snapshot = taken.result["snapshot"]
        start = job.section(SECTION)
        assert job.write([start.transform_from(moved_placement(start, shift_mm=(0.3, 0.0)))]).ok
        compared = execute(str(job.folder), "compare", [snapshot])
        assert compared.ok, compared
        pairs = compared.result["pairs"]
        assert [pair["section"] for pair in pairs] == [SECTION]
        assert OTHER in compared.result["unchanged"]
        assert compared.result["key"][SECTION] in ("A", "B")
        a, b = Path(pairs[0]["A"]), Path(pairs[0]["B"])
        with Image.open(a) as first, Image.open(b) as second:
            assert first.size == second.size
            assert first.tobytes() != second.tobytes()
        judge = compared.result["judge"]
        assert str(a) in judge and str(b) in judge and SECTION in judge
        assert "snapshot" not in judge.replace(str(a), "").replace(str(b), "")


def test_put_back_returns_the_transform_and_the_position_the_snapshot_held() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        affine = job.section(SECTION).affine
        position = job.section(SECTION).position_mm
        snapshot = execute(str(job.folder), "snapshot", []).result["snapshot"]
        start = job.section(SECTION)
        assert job.write([start.transform_from(moved_placement(start, shift_mm=(0.3, 0.0)))]).ok
        assert job.write([job.section(SECTION).placed_at(position + 0.2)]).ok
        back = execute(str(job.folder), "put-back", [snapshot, SECTION])
        assert back.ok, back
        assert back.result["results"] == [{"id": SECTION, "status": "ok"}]
        assert job.section(SECTION).affine == affine
        assert abs(job.section(SECTION).position_mm - position) < 1e-9
        again = execute(str(job.folder), "compare", [snapshot])
        assert again.ok and again.result["pairs"] == []


def test_put_back_refuses_a_snapshot_that_is_not_there() -> None:
    with slab_job(positions=POSITIONS) as job:
        missing = str(Path(job.folder) / "scratch" / "review" / "none.json")
        refused = execute(str(job.folder), "put-back", [missing, SECTION])
        assert isinstance(refused, Failed) and refused.exit == EXIT_REFUSED
