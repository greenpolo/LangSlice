"""One-sided regions ("CTX:left") on atlas images and labelled pictures, and
labelled pictures as pictures of their own."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.pictures.layers import labels_layer
from langslice.library.pictures import _picture_sides, region_labels
from tests.deformable_synthetic import CTX, SyntheticAtlas
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

SECTION = "s0.png"


def midline_um(job: object) -> float:
    """The atlas's midline across its third axis in micrometres: an ``asr``
    atlas's index along that axis grows toward the animal's left, voxel ``i``'s
    centre at ``i`` times the resolution, the midline between the two halves."""
    columns = job.atlas.volume("annotation").shape[2]
    return (columns / 2.0 - 0.5) * SyntheticAtlas.resolution[2]


def test_a_one_sided_region_paints_one_hemisphere_of_an_atlas_image() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        both = job.atlas.volume(job.atlas.add_image("both", regions={"CTX": 1.0}))
        left = job.atlas.volume(job.atlas.add_image("left", regions={"CTX:left": 1.0}))
        right = job.atlas.volume(job.atlas.add_image("right", regions={"CTX:right": 1.0}))
        assert 0 < int(left.sum()) < int(both.sum())
        assert not np.any((left > 0) & (right > 0))
        assert np.array_equal((left > 0) | (right > 0), both > 0)
        left_columns = np.nonzero((left > 0).any(axis=(0, 1)))[0]
        right_columns = np.nonzero((right > 0).any(axis=(0, 1)))[0]
        assert left_columns.min() >= both.shape[2] / 2.0 - 1
        assert right_columns.max() <= both.shape[2] / 2.0
        assert left_columns.mean() > right_columns.mean()


@pytest.mark.slow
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
        painted = (
            np.abs(
                np.asarray(again.image, dtype=np.int16) - np.asarray(shown.image, dtype=np.int16)
            )
            .max(axis=-1)
            .astype(bool)
        )
        assert painted.sum() > 50
        atlas = job.atlas.regions("CTX").atlas
        labels = labels_layer(atlas, shown.frame, shown.image.size)
        assert np.mean(labels[painted] == CTX) > 0.8


@pytest.mark.slow
def test_a_one_sided_region_labels_its_side_of_the_picture_alone() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        picture = job.pictures.show(job.section(SECTION).overlay(resolution=300))[0]
        atlas = job.atlas.regions("CTX").atlas
        labels = labels_layer(atlas, picture.frame, picture.image.size)

        def sides(chosen: object) -> object:
            return _picture_sides(atlas, chosen, picture)

        whole, _ = region_labels(atlas, labels, ["CTX"], None, sides_of=sides)
        left, _ = region_labels(atlas, labels, ["CTX:left"], None, sides_of=sides)
        right, _ = region_labels(atlas, labels, ["CTX:right"], None, sides_of=sides)
        assert np.any(labels == CTX)
        assert 0 < int((left > 0).sum()) < int((whole > 0).sum())
        assert not np.any((left > 0) & (right > 0))
        assert np.array_equal((left > 0) | (right > 0), whole > 0)
        atlas_um = picture.atlas_um()
        assert atlas_um.shape[:2] == labels.shape
        across_um = midline_um(job)
        left_across = atlas_um[..., 2][left > 0]
        right_across = atlas_um[..., 2][right > 0]
        assert np.mean(left_across > across_um) > 0.98
        assert np.mean(right_across < across_um) > 0.98
