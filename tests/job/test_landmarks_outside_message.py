"""A landmark refused as outside the image says where the point lands, not a picture box."""

from __future__ import annotations

from langslice.core.refusal import RefusalCode
from tests.refusals import refused
from tests.slab_job import POSITIONS, place_affine, slab_job


def test_f0009_refusal_names_where_the_point_lands_and_the_bound_it_breaks() -> None:
    section = next(iter(POSITIONS))
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [section])
        picture = job.look(mode="overlay", sections=[section])["pictures"][0]["id"]
        with refused(RefusalCode.BAD_ARGUMENT) as refusal:
            job.set_landmarks(
                section=section,
                pairs=[
                    {
                        "atlas": {"picture": picture, "x": 100, "y": 100},
                        "section": {"picture": picture, "x": 2, "y": 2},
                    }
                ],
                view=False,
            )
    message = refusal.value.message
    assert "image content is" not in message
    assert "lands on the section at" in message
    assert "fractions of the section's image file" in message
    assert "x -" in message and "is below 0" in message
