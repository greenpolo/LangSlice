"""The scripting forms of ``interactive_transform`` and ``zoom``: a section's
transform moved by knobs as a proposal, and a box of a picture drawn again."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusalCode, Refused
from tests.synthetic_job import POSITIONS, synthetic_job

SECTION = "s0.png"
KNOBS = {"rotation_deg": 4.0, "translate_x_mm": 0.3, "translate_y_mm": -0.2, "scale_x": 1.05}


def test_knobs_from_the_identity_are_the_transform_the_tool_writes() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        proposed = section.adjusted(
            shift_mm=(KNOBS["translate_x_mm"], KNOBS["translate_y_mm"]),
            rotate_deg=KNOBS["rotation_deg"],
            scale=(KNOBS["scale_x"], 1.0),
            start="identity",
        )
        job.interactive_transform(sections=[{"id": SECTION, **KNOBS}], view=False)
        written = job.section(SECTION).affine
        assert written is not None and written.params is not None
        assert proposed.transform is not None and proposed.transform.params is not None
        assert np.allclose(proposed.transform.params, written.params, atol=1e-9)


def test_adjustments_chain_on_an_unwritten_proposal_and_on_the_written_transform() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        once = section.adjusted(shift_mm=(0.2, 0.0))
        twice = section.adjusted(shift_mm=(0.2, 0.0), start=once)
        both = section.adjusted(shift_mm=(0.4, 0.0))
        assert np.allclose(twice.matrix, both.matrix, atol=1e-9)
        assert job.write([once]).ok
        again = job.section(SECTION).adjusted(shift_mm=(0.2, 0.0))
        assert np.allclose(again.matrix, both.matrix, atol=1e-9)
        nothing = job.section(SECTION).adjusted()
        assert np.allclose(nothing.matrix, once.matrix, atol=1e-9)
        with pytest.raises(Refused) as refused:
            section.adjusted(start="somewhere")
        assert refused.value.code == RefusalCode.BAD_ARGUMENT


def test_a_zoom_on_a_picture_is_saved_and_numbered() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        picture = job.section(SECTION).overlay()
        zoomed = job.pictures.zoom(picture, box=[10, 10, 120, 120])
        assert zoomed.number is not None and zoomed.path is not None and zoomed.path.is_file()
        shown = job.pictures.saved(zoomed.number)
        assert shown.image.size == zoomed.image.size
        by_number = job.pictures.zoom(zoomed.number, box=[0, 0, 60, 60])
        assert by_number.number is not None and by_number.number > zoomed.number
        with pytest.raises(Refused) as refused:
            job.pictures.zoom(picture)
        assert refused.value.code == RefusalCode.BAD_ARGUMENT
