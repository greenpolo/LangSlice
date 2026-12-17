"""A section's transform moved by affine parameters as a proposal, and a box of a
picture drawn again (``zoom``)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from langslice.core.refusal import RefusalCode, RefusedError
from tests.slab_job import POSITIONS, slab_job

SECTION = "s0.png"
BOX = (10, 10, 120, 120)
OTHER_BOX = (150, 100, 260, 210)


def pixel_matrix(params: tuple[float, ...], size: tuple[int, int]) -> np.ndarray:
    """The 2x3 map in fixed image grid pixels of a stored six-number transform, whose x
    and y are fractions of the width and height."""
    a, b, tx, c, d, ty = params
    width, height = size
    return np.array([[a, b * width / height, tx * width], [c * height / width, d, ty * height]])


def parameters_matrix(
    size: tuple[int, int],
    um_per_px: float,
    *,
    shift_mm: tuple[float, float] = (0.0, 0.0),
    rotate_deg: float = 0.0,
    scale: tuple[float, float] = (1.0, 1.0),
    shear: float = 0.0,
) -> np.ndarray:
    """The 3x3 map of the affine parameters in fixed image grid pixels as the documentation reads
    them: scale (with its shear) then a counter-clockwise turn about the
    centre, then the shift in millimetres of tissue."""
    width, height = size
    angle = math.radians(rotate_deg)
    turn = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    linear = turn @ np.array([[scale[0], shear * scale[0]], [0.0, scale[1]]])
    centre = np.array([width / 2.0, height / 2.0])
    shift_px = np.array(shift_mm) * 1000.0 / um_per_px
    whole = np.eye(3)
    whole[:2, :2] = linear
    whole[:2, 2] = centre - linear @ centre + shift_px
    return whole


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    a = first.ravel() - first.mean()
    b = second.ravel() - second.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def test_affine_parameters_from_the_identity_are_the_documented_transform_and_what_is_written() -> (
    None
):
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        size, um_per_px = section.fixed_size, section.spacing_um
        parameters = {"shift_mm": (0.3, -0.2), "rotate_deg": 4.0, "scale": (1.05, 1.0)}
        proposed = section.adjusted(**parameters, initial_transform="identity")
        assert proposed.transform is not None and proposed.transform.params is not None
        expected = parameters_matrix(size, um_per_px, **parameters)
        stored = np.vstack([pixel_matrix(proposed.transform.params, size), [0.0, 0.0, 1.0]])
        assert np.allclose(stored, expected, atol=1e-6)
        centre = np.array([size[0] / 2.0, size[1] / 2.0, 1.0])
        right_of_centre = centre + [100.0, 0.0, 0.0]
        turned = stored @ right_of_centre - stored @ centre
        assert turned[1] < 0 and turned[0] > 100.0
        assert (stored @ centre)[0] - centre[0] == pytest.approx(0.3 * 1000.0 / um_per_px)
        assert (stored @ centre)[1] - centre[1] == pytest.approx(-0.2 * 1000.0 / um_per_px)
        assert job.write([proposed]).written == [SECTION]
        written = job.section(SECTION).affine
        assert written is not None and written.params is not None
        assert np.allclose(written.params, proposed.transform.params, atol=1e-9)


def test_scalar_and_pair_scales_and_a_shear_are_the_documented_transform() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        size, um_per_px = section.fixed_size, section.spacing_um
        scalar = section.adjusted(scale=1.1, initial_transform="identity")
        pair = section.adjusted(scale=(1.1, 1.1), initial_transform="identity")
        assert scalar.transform is not None and pair.transform is not None
        assert np.allclose(scalar.transform.params, pair.transform.params, atol=1e-12)
        slanted = section.adjusted(
            shear=0.1, rotate_deg=3.0, scale=(1.2, 0.9), initial_transform="identity"
        )
        assert slanted.transform is not None and slanted.transform.params is not None
        expected = parameters_matrix(size, um_per_px, shear=0.1, rotate_deg=3.0, scale=(1.2, 0.9))
        stored = np.vstack([pixel_matrix(slanted.transform.params, size), [0.0, 0.0, 1.0]])
        assert np.allclose(stored, expected, atol=1e-6)


def test_adjustments_chain_after_a_turn_on_a_proposal_and_on_the_written_transform() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        size, um_per_px = section.fixed_size, section.spacing_um
        turned = section.adjusted(rotate_deg=10.0)
        shifted = section.adjusted(shift_mm=(0.2, 0.1), initial_transform=turned)
        expected = parameters_matrix(size, um_per_px, shift_mm=(0.2, 0.1)) @ parameters_matrix(
            size, um_per_px, rotate_deg=10.0
        )
        assert shifted.transform is not None and shifted.transform.params is not None
        stored = np.vstack([pixel_matrix(shifted.transform.params, size), [0.0, 0.0, 1.0]])
        assert np.allclose(stored, expected, atol=1e-6)
        assert job.write([turned]).ok
        again = job.section(SECTION).adjusted(shift_mm=(0.2, 0.1))
        assert again.transform is not None and again.transform.params is not None
        assert np.allclose(again.transform.params, shifted.transform.params, atol=1e-9)
        nothing = job.section(SECTION).adjusted()
        assert nothing.transform is not None and turned.transform is not None
        assert np.allclose(nothing.transform.params, turned.transform.params, atol=1e-9)


def test_an_adjustment_with_a_bad_start_or_bad_numbers_is_refused() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        with pytest.raises(RefusedError) as unknown_start:
            section.adjusted(initial_transform="somewhere")
        assert unknown_start.value.code == RefusalCode.BAD_ARGUMENT
        with pytest.raises(RefusedError) as not_finite:
            section.adjusted(shift_mm=(float("nan"), 0.0))
        assert not_finite.value.code == RefusalCode.BAD_ARGUMENT
        with pytest.raises(RefusedError) as three_scales:
            section.adjusted(scale=(1.0, 1.0, 1.0))
        assert three_scales.value.code == RefusalCode.BAD_ARGUMENT
        assert job.write([section.adjusted(rotate_deg=1.0)]).ok
        placed = job.section(SECTION)
        frame = placed
        bent = placed.deformation_from(frame.native_xy(), digest=frame.digest)
        with pytest.raises(RefusedError) as warp_start:
            placed.adjusted(initial_transform=bent)
        assert warp_start.value.code == RefusalCode.BAD_ARGUMENT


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
