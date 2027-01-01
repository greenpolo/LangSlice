"""The fresh-eyes review's commands: ``snapshot`` keeps a brain as it stands, ``compare`` draws
each section changed since as an unlabelled A/B pair with the key apart, and ``put-back`` puts
a section back as the snapshot held it, placement and registration both."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from langslice.cli.job.calls import execute
from langslice.cli.job.envelope import EXIT_REFUSED, Failed
from tests.slab_job import moved_placement, place_affine, slab_job

SECTION, OTHER = "s0.png", "s1.png"


def test_compare_draws_the_changed_section_blind_and_put_back_returns_it() -> None:
    with slab_job() as job:
        folder = str(job.folder)
        place_affine(job, [SECTION, OTHER])
        held = job.section(SECTION)
        affine, position = held.affine, held.position_mm
        taken = execute(folder, "snapshot", [])
        assert taken.ok, taken
        snapshot = taken.result["snapshot"]
        assert job.write([held.transform_from(moved_placement(held, shift_mm=(0.3, 0.0)))]).ok
        assert job.write([held.placed_at(position + 0.2)]).ok
        compared = execute(folder, "compare", [snapshot])
        assert compared.ok, compared
        (pair,) = compared.result["pairs"]
        assert pair["section"] == SECTION and OTHER in compared.result["unchanged"]
        assert compared.result["key"][SECTION] in ("A", "B")
        with Image.open(pair["A"]) as first, Image.open(pair["B"]) as second:
            assert first.size == second.size and first.tobytes() != second.tobytes()
        judge = compared.result["judge"]
        assert pair["A"] in judge and pair["B"] in judge and SECTION in judge
        assert "snapshot" not in judge.replace(pair["A"], "").replace(pair["B"], "")
        back = execute(folder, "put-back", [snapshot, SECTION])
        assert back.ok and back.result["results"] == [{"id": SECTION, "status": "ok"}], back
        assert held.affine == affine and abs(held.position_mm - position) < 1e-9
        assert execute(folder, "compare", [snapshot]).result["pairs"] == []
        missing = str(Path(folder) / "scratch" / "review" / "none.json")
        refused = execute(folder, "put-back", [missing, SECTION])
        assert isinstance(refused, Failed) and refused.exit == EXIT_REFUSED
