"""One-sided regions ("CTX:left") on atlas images and labelled pictures, and
labelled pictures as pictures of their own."""

from __future__ import annotations

import numpy as np

from langslice.core.pictures.layers import labels_layer
from langslice.library.pictures import _picture_sides, region_labels
from tests.deformable_synthetic import CTX
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

SECTION = "s0.png"


def test_a_one_sided_region_paints_one_hemisphere_of_an_atlas_image() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        both = job.atlas.volume(job.atlas.add_image("both", regions={"CTX": 1.0}))
        left = job.atlas.volume(job.atlas.add_image("left", regions={"CTX:left": 1.0}))
        right = job.atlas.volume(job.atlas.add_image("right", regions={"CTX:right": 1.0}))
        assert 0 < int(left.sum()) < int(both.sum())
        assert not np.any((left > 0) & (right > 0))
        assert np.array_equal((left > 0) | (right > 0), both > 0)


def test_a_labelled_picture_is_a_new_picture_and_a_saved_one_can_be_labelled() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        shown = job.pictures.show(job.section(SECTION).overlay(resolution=300))[0]
        named = job.pictures.labelled(shown, regions=["CTX"])
        assert named.number is None and named.path is None
        again = job.pictures.show(named)[0]
        assert again.number is not None and again.number != shown.number
        assert not np.array_equal(np.asarray(again.image), np.asarray(shown.image))
        from_file = job.pictures.labelled(job.pictures.saved(shown.number), regions=["CTX"])
        assert from_file.image.size == shown.image.size


def test_a_one_sided_region_labels_its_side_of_the_picture_alone() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        picture = job.section(SECTION).overlay(resolution=300)
        atlas = job.atlas.regions("CTX").atlas
        labels = labels_layer(picture.shows.panel)

        def sides(chosen: object) -> object:
            return _picture_sides(atlas, chosen, picture)

        whole, _ = region_labels(atlas, labels, ["CTX"], None, sides_of=sides)
        left, _ = region_labels(atlas, labels, ["CTX:left"], None, sides_of=sides)
        right, _ = region_labels(atlas, labels, ["CTX:right"], None, sides_of=sides)
        assert np.any(labels == CTX)
        assert 0 < int((left > 0).sum()) < int((whole > 0).sum())
        assert not np.any((left > 0) & (right > 0))
        assert np.array_equal((left > 0) | (right > 0), whole > 0)
