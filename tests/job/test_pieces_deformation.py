"""Pieces of tissue each carried by its own map, the ground between by a flow that never folds,
and a fit started from them before they are written; a warp's flags, measured over the tissue it
places and against what it builds on; and tissue a warp carries past the placement's grid, drawn
where the warp puts it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult
from tests.refusals import refused
from tests.slab_job import POSITIONS, TRUE_PLACEMENT, place_affine, slab_job

SECTION = "s1.png"


def turned(degrees: float, centre: tuple[float, float]) -> np.ndarray:
    """The 3x3 turn by *degrees* about *centre*, in grid pixels."""
    angle = np.deg2rad(degrees)
    matrix = np.eye(3)
    matrix[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    matrix[:2, 2] = np.asarray(centre) - matrix[:2, :2] @ np.asarray(centre)
    return matrix


def grid(section: Any) -> np.ndarray:
    """``(H, W, 3)``: each fixed image grid pixel's x, y and 1."""
    width, height = section.fixed_size
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    return np.stack([x, y, np.ones_like(x)], axis=-1)


def ellipses(section: Any) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Two long pieces side by side with a gap between, and their centres."""
    width, height = section.fixed_size
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    centres = [(0.3 * width, 0.5 * height), (0.72 * width, 0.5 * height)]
    left = ((x - centres[0][0]) / (0.17 * width)) ** 2 + ((y - centres[0][1]) / (0.1 * height)) ** 2
    right = ((x - centres[1][0]) / (0.12 * width)) ** 2 + (
        (y - centres[1][1]) / (0.3 * height)
    ) ** 2
    return left < 1, right < 1, centres


def codes(registration: Any) -> set[str]:
    """The codes of a deformation's flags."""
    return {flag["code"] for flag in registration.summary.get("flags", [])}


def placed(job: Any) -> tuple[Any, np.ndarray]:
    """SECTION with its true transform written, and that transform as a 3x3 matrix."""
    place_affine(job, [SECTION])
    section = job.section(SECTION)
    return section, np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]])


def test_pieces_turned_5_and_93_degrees_apart_hold_their_affines_never_fold_and_invert() -> None:
    with slab_job(positions=POSITIONS) as job:
        section, to_native = placed(job)
        left, right, centres = ellipses(section)
        moves = [
            (left, (to_native @ turned(93.0, centres[0]))[:2]),
            (right, (to_native @ turned(5.0, centres[1]))[:2]),
        ]
        registration = section.pieces_deformation(moves)
        assert registration.summary["fold_fraction"] == 0
        assert not codes(registration) & {"FOLDS", "DISPLACEMENT_OUTSIZED"}
        made = np.asarray(registration.map)
        for inside, (_, matrix) in zip((left, right), moves, strict=True):
            assert np.abs(made - grid(section) @ matrix.T)[inside].max() < 0.05
        assert job.write([registration]).ok
        fixed = grid(section)[left][::50, :2]
        native = section.transform_points(fixed, src="fixed", dst="native")
        assert np.abs(section.transform_points(native, src="native", dst="fixed") - fixed).max() < 1


@dataclass
class Handed:
    """A method that keeps the initial transform it is handed and moves nothing past it."""

    starts: list[Any] = field(default_factory=list)
    parallel_fits: int = 1

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        self.starts.append(slots["initial_transform"])
        return RegistrationResult(slots["initial_transform"], "Handed")


def test_a_fit_starts_from_pieces_not_yet_written_as_from_the_same_pieces_written() -> None:
    with slab_job(positions=POSITIONS) as job:
        section, to_native = placed(job)
        left, right, centres = ellipses(section)
        pieces = section.pieces_deformation(
            [
                (left, (to_native @ turned(12.0, centres[0]))[:2]),
                (right, (to_native @ turned(-8.0, centres[1]))[:2]),
            ]
        )
        method = Handed()
        unwritten = engines.register(section, method, initial_transform=pieces)
        assert not unwritten.failed
        made = np.asarray(unwritten[0].map)
        both = left | right
        assert np.abs(made - np.asarray(pieces.map))[both].max() < 0.05
        start = method.starts[0]
        inside = grid(section)[both][::40, :2] * section.spacing_mm
        back = start.inverse().transform_points(start.transform_points(inside))
        assert np.abs(back - inside).max() < 0.01
        assert job.write([pieces]).ok
        written = engines.register(job.section(SECTION), Handed(), initial_transform="current")
        assert np.abs(np.asarray(written[0].map) - made)[both].max() < 0.05
        other = job.section(next(name for name in POSITIONS if name != SECTION))
        with refused("a registration of"):
            other.transform(initial_transform=pieces)


def test_a_piece_carried_by_its_own_map_keeps_it_bad_moves_are_refused_and_none_is_outsized() -> (
    None
):
    with slab_job(positions=POSITIONS) as job:
        section, to_native = placed(job)
        left, right, centres = ellipses(section)
        points = grid(section)
        bent = points @ to_native[:2].T
        bent[..., 1] += 1.5 * np.sin(points[..., 0] / 15.0)
        moved = (to_native @ turned(20.0, centres[1]))[:2]
        registration = section.pieces_deformation([(left, bent), (right, moved)])
        made = np.asarray(registration.map)
        inner = np.asarray(ndimage.binary_erosion(left, iterations=3), dtype=bool)
        assert np.abs(made - bent)[inner].max() < 0.05
        assert np.abs(made - points @ moved.T)[right].max() < 0.05
        assert registration.summary["fold_fraction"] == 0
        whole = np.ones(left.shape, dtype=bool)
        for moves, why in (
            ([], "at least one"),
            ([(whole, np.eye(2))], "2x3"),
            ([(whole, np.full((2, 3), np.nan))], "finite"),
            ([(whole, np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))], "mirrors"),
            ([(np.zeros_like(whole), moved)], "no pixels"),
            ([(np.zeros_like(whole), bent), (right, moved)], "no pixels"),
            ([(left, bent), (right, section.transform_from(moved))], r"\.matrix or \.map"),
        ):
            with refused(match=why):
                section.pieces_deformation(moves)
        far = to_native @ turned(5.0, centres[0])
        far[:2, 2] += [-40.0, 0.0]
        joined = section.pieces_deformation([(left, far[:2]), (right, moved)])
        assert not codes(joined) & {"DISPLACEMENT_OUTSIZED", "FOLDS"}
        assert "DISPLACEMENT_OUTSIZED" in codes(section.deformation_from(np.asarray(joined.map)))


def test_a_fold_inside_marked_damage_is_not_flagged_and_one_outside_it_is() -> None:
    with slab_job(positions=POSITIONS) as job:
        section, to_native = placed(job)
        native = np.asarray(section.native_xy(warp="linear"))
        lost = section.plane.mask(job.atlas.regions("CTX:left"))
        cols = np.clip(np.rint(native[..., 0]).astype(int), 0, lost.shape[1] - 1)
        rows = np.clip(np.rint(native[..., 1]).astype(int), 0, lost.shape[0] - 1)
        distance = np.asarray(ndimage.distance_transform_edt(lost[rows, cols]))
        row, col = np.unravel_index(int(np.argmax(distance)), distance.shape)
        assert distance[row, col] > 10
        points = grid(section)
        disc = (points[..., 0] - col) ** 2 + (points[..., 1] - row) ** 2 < 25
        points[disc, 0] = 2 * col - points[disc, 0]
        folded = points @ to_native[:2].T
        written = job.write([section.deformation_from(folded)])
        assert set(written.rows[0]) == {"id", "status", "flagged"}
        assert written.rows[0]["flagged"].startswith("FOLDS ")
        assert written.rows[0]["flagged"].endswith("%")
        assert job.mark_damage(section, ["CTX:left"], note="lost").damaged
        assert "FOLDS" not in codes(job.section(SECTION).deformation_from(folded))


def test_a_piece_the_placement_moved_away_and_the_warp_brought_back_is_drawn() -> None:
    """A placement moved down and a warp that carries the section's top back up: the overlay's
    top matches the picture of the placement alone, not cut off where the moved placement's
    canvas ended."""
    with slab_job(positions=POSITIONS) as job:
        section, _ = placed(job)
        alone = job.look(mode="overlay", sections=[SECTION]).pictures[0].image
        moved = TRUE_PLACEMENT.copy()
        moved[1, 2] += 40.0
        assert job.write([section.transform_from(moved)]).ok
        pulled = section.native_xy(warp="linear")
        rows = pulled.shape[0]
        pulled[..., 1] -= 40.0 * np.clip(
            (0.35 * rows - np.arange(rows)[:, None]) / (0.1 * rows), 0, 1
        )
        assert job.write([section.deformation_from(pulled)]).ok
        warped = job.look(mode="overlay", sections=[SECTION]).pictures[0].image
        first, second = (np.asarray(held.convert("L"), np.float32) for held in (alone, warped))
        top = slice(0, int(0.3 * first.shape[0]))
        assert first.shape == second.shape
        assert np.abs(first[top] - second[top]).mean(axis=1).max() < 30.0
