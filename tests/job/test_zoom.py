"""A box of a picture drawn again (``zoom``)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from langslice.core.refusal import RefusalCode, RefusedError
from tests.slab_job import POSITIONS, slab_job

SECTION = "s0.png"
BOX = (10, 10, 120, 120)
OTHER_BOX = (150, 100, 260, 210)


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    a = first.ravel() - first.mean()
    b = second.ravel() - second.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def test_a_zoom_draws_the_box_again_and_is_saved_and_numbered() -> None:
    with slab_job(positions=POSITIONS) as job:
        picture = job.section(SECTION).overlay()
        zoomed = job.pictures.zoom(picture, box=list(BOX))
        assert zoomed.number is not None and zoomed.path is not None and zoomed.path.is_file()
        shown = job.pictures.saved(zoomed.number)
        assert shown.image.size == zoomed.image.size
        width = zoomed.image.width
        source = Image.fromarray(np.asarray(picture.image.convert("L")))
        zoomed_grey = np.asarray(zoomed.image.convert("L").crop((0, 0, width, width)), float)
        for box, at_least, at_most in ((BOX, 0.6, 1.0), (OTHER_BOX, -1.0, 0.3)):
            crop = np.asarray(source.crop(box).resize((width, width)), float)
            assert at_least <= correlation(zoomed_grey, crop) <= at_most
        elsewhere = job.pictures.zoom(picture, box=list(OTHER_BOX))
        assert elsewhere.number is not None and elsewhere.number > zoomed.number
        by_number = job.pictures.zoom(zoomed.number, box=[0, 0, 60, 60])
        assert by_number.number is not None and by_number.number > elsewhere.number
        with pytest.raises(RefusedError) as refused:
            job.pictures.zoom(picture)
        assert refused.value.code == RefusalCode.BAD_ARGUMENT


def test_a_zoom_on_a_region_and_with_a_long_edge_is_drawn_to_size() -> None:
    with slab_job(positions=POSITIONS) as job:
        picture = job.section(SECTION).overlay()
        whole = job.pictures.zoom(picture, region="CTX")
        small = job.pictures.zoom(picture, region="CTX", long_edge=300)
        assert whole.number is not None and small.number is not None
        assert small.image.width == 300 and whole.image.width > 300
