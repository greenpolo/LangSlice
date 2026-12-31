"""Invariants of a job's state, checked against a model on drawn call orders.

Positions, transforms, deformations, the stack's cutting angles, damage marks, a write made
through a second handle on the same folder and a refused write are called on three sections in
drawn orders, with few distinct values so that states come back and writes to one section
interleave with writes to the others. A model that is a plain dictionary of what each section
holds says what both handles read after every call, which section files a call may save, and
what the folder holds when it is opened again. Proof level: model checking on drawn orders; the
orders that matter are fixed as examples.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from hypothesis import example, given, settings
from hypothesis import strategies as st

import langslice
from tests.refusals import refused
from tests.slab_job import POSITIONS, counted_saves, slab_job

SECTIONS = list(POSITIONS)
TOLD_APART = ("made", "written_at", "created_at", "updated_at", "langslice")
PLACES = {"s0.png": (0.6, 0.62), "s1.png": (1.0, 1.02), "s2.png": (1.4, 1.42)}
TURNS_DEG = (0.0, 7.0, -12.0)
ANGLES = ((0.0, 0.0), (2.0, -1.0))
BEND_PX = 1.5
TURN_TOLERANCE_DEG = 1e-6


@dataclass(frozen=True)
class Place:
    """Write the section's position ``PLACES[name][which]``."""

    name: str
    which: int


@dataclass(frozen=True)
class Elsewhere:
    """Write the section's position ``PLACES[name][which]`` through the second handle."""

    name: str
    which: int


@dataclass(frozen=True)
class Turn:
    """Write the section's in-plane transform: its identity turned ``TURNS_DEG[which]``."""

    name: str
    which: int


@dataclass(frozen=True)
class Deform:
    """Write a deformation of the section's linear map; refused before it has a transform."""

    name: str


@dataclass(frozen=True)
class Tilt:
    """Write the stack's cutting angles ``ANGLES[which]``."""

    which: int


@dataclass(frozen=True)
class Damage:
    """Mark the section damaged (``root``), or clear its mark."""

    name: str
    marked: bool


@dataclass(frozen=True)
class Refused:
    """A write of the section's position with angles that are no numbers: refused whole."""

    name: str


Step = Place | Elsewhere | Turn | Deform | Tilt | Damage | Refused
names = st.sampled_from(SECTIONS)
steps = st.one_of(
    st.builds(Place, names, st.integers(0, 1)),
    st.builds(Elsewhere, names, st.integers(0, 1)),
    st.builds(Turn, names, st.integers(0, len(TURNS_DEG) - 1)),
    st.builds(Deform, names),
    st.builds(Tilt, st.integers(0, len(ANGLES) - 1)),
    st.builds(Damage, names, st.booleans()),
    st.builds(Refused, names),
)
EXAMPLE_STEPS: list[Step] = [
    Turn("s0.png", 1),
    Place("s1.png", 1),
    Deform("s0.png"),
    Turn("s0.png", 2),
    Deform("s1.png"),
    Turn("s0.png", 1),
    Damage("s2.png", True),
    Refused("s1.png"),
    Deform("s0.png"),
    Elsewhere("s0.png", 1),
    Tilt(1),
    Place("s1.png", 0),
    Damage("s2.png", False),
    Turn("s0.png", 2),
    Tilt(1),
    Turn("s1.png", 0),
]

Held = tuple[float, float | None, bool, bool]


class Model:
    """What each section holds: its position, the turn of its transform (None without one),
    whether it holds a deformation and whether it is marked damaged; and the stack's angles."""

    def __init__(self) -> None:
        self.position = dict(POSITIONS)
        self.turn_deg: dict[str, float | None] = dict.fromkeys(SECTIONS)
        self.deformed = dict.fromkeys(SECTIONS, False)
        self.damaged = dict.fromkeys(SECTIONS, False)
        self.angles = ANGLES[0]

    def held(self) -> dict[str, Held]:
        return {
            name: (
                self.position[name],
                self.turn_deg[name],
                self.deformed[name],
                self.damaged[name],
            )
            for name in SECTIONS
        }

    def placed(self, name: str, position_mm: float) -> None:
        """A new position clears the section's deformation; the same one keeps it."""
        if position_mm != self.position[name]:
            self.deformed[name] = False
        self.position[name] = position_mm


def turned(degrees: float, size: tuple[int, int]) -> np.ndarray:
    """3x3: a turn of *degrees* about the centre of a fixed image grid of *size*."""
    width, height = size
    centre = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    angle = np.deg2rad(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    matrix = np.eye(3)
    matrix[:2, :2] = rotation
    matrix[:2, 2] = centre - rotation @ centre
    return matrix


def turn_of(section: Any) -> float | None:
    """The turn, in degrees, of the section's transform; None without one."""
    if section.affine is None:
        return None
    matrix = np.asarray(section.fixed_to_moving)
    return float(np.rad2deg(np.arctan2(matrix[1, 0], matrix[0, 0])))


def held_by(job: Any) -> dict[str, Held]:
    return {
        section.id: (
            section.position_mm,
            turn_of(section),
            section.deformation is not None,
            bool(section.damaged_regions),
        )
        for section in job.sections
    }


def agrees(found: dict[str, Held], expected: dict[str, Held]) -> bool:
    """Whether *found* is *expected*, turns to :data:`TURN_TOLERANCE_DEG`."""
    for name, (position, turn, deformed, damaged) in expected.items():
        at, found_turn, found_deformed, found_damaged = found[name]
        if (at, found_deformed, found_damaged) != (position, deformed, damaged):
            return False
        if turn is None or found_turn is None:
            if turn is not found_turn:
                return False
        elif abs(found_turn - turn) > TURN_TOLERANCE_DEG:
            return False
    return True


def without_dates(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: without_dates(item) for key, item in value.items() if key not in TOLD_APART}
    if isinstance(value, list):
        return [without_dates(item) for item in value]
    return value


def section_files(job: Any) -> dict[str, tuple[int, bytes]]:
    """Each section's state file, by section folder: when it was written and what it holds."""
    return {
        path.parent.name: (path.stat().st_mtime_ns, path.read_bytes())
        for path in sorted(Path(job.folder, "sections").glob("*/section.json"))
    }


def stored(job: Any) -> str:
    """The job's state files as they hold it, less the times they were written."""
    folder = Path(job.folder)
    paths = [folder / "stack.json", *sorted(folder.glob("sections/*/section.json"))]
    return json.dumps(
        {
            path.relative_to(folder).as_posix(): without_dates(json.loads(path.read_text("utf-8")))
            for path in paths
        },
        sort_keys=True,
    )


def derived(job: Any) -> str:
    job.export("registration")
    held = json.loads(Path(job.folder, "registration.json").read_text(encoding="utf-8"))
    return json.dumps(without_dates(held["sections"]), sort_keys=True)


def bent(section: Any) -> np.ndarray:
    held = section.native_xy(warp="linear")
    held[..., 0] += BEND_PX * np.sin(np.linspace(0.0, np.pi, held.shape[1]))[None, :]
    return held


def call(step: Step, job: Any, other: Any, model: Model) -> tuple[bool, set[str]]:
    """Make *step* on *job* (or *other*) and on *model*: whether it was taken, and the sections
    whose files it may save."""
    match step:
        case Place(name, which) | Elsewhere(name, which):
            writer = other if isinstance(step, Elsewhere) else job
            model.placed(name, PLACES[name][which])
            assert writer.write([writer.section(name).placed_at(PLACES[name][which])]).ok
            return True, {name}
        case Turn(name, which):
            section = job.section(name)
            now = np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]])
            was = model.turn_deg[name]
            identity = now if was is None else now @ np.linalg.inv(turned(was, section.fixed_size))
            matrix = identity @ turned(TURNS_DEG[which], section.fixed_size)
            model.turn_deg[name] = TURNS_DEG[which]
            model.deformed[name] = False
            assert job.write([section.transform_from(matrix[:2])]).ok
            return True, {name}
        case Deform(name):
            section = job.section(name)
            if model.turn_deg[name] is None:
                with refused(match="transform"):
                    section.deformation_from(bent(section))
                return False, set()
            model.deformed[name] = True
            assert job.write([section.deformation_from(bent(section))]).ok
            return True, {name}
        case Tilt(which):
            if ANGLES[which] != model.angles:
                model.deformed = dict.fromkeys(SECTIONS, False)
            model.angles = ANGLES[which]
            assert job.write([], angles=ANGLES[which]).details["angles"] == list(ANGLES[which])
            return True, set(SECTIONS)
        case Damage(name, marked):
            taken = marked != model.damaged[name]
            model.damaged[name] = marked
            reply = job.mark_damage(section=name, regions=["root"] if marked else [], note="")
            assert reply["status"] == "ok", reply
            return taken, {name}
        case Refused(name):
            with refused(match="angles"):
                job.write(
                    [job.section(name).placed_at(PLACES[name][0])], angles=(float("nan"), 0.0)
                )
            return False, set()


@settings(max_examples=8, deadline=None)
@given(st.lists(steps, min_size=1, max_size=10))
@example(EXAMPLE_STEPS)
def test_each_write_and_the_derived_file_follow_the_model_on_every_order(
    walk: list[Step],
) -> None:
    """Invariants: after every call both handles read what the model says (each section's
    position, in-plane turn, deformation and damage); a call that is taken saves the state once
    and leaves the files of every section it does not touch as they were, and one that is not
    taken (refused, or a mark that changes nothing) saves nothing and changes nothing; and
    ``registration.json`` is a function of the state: the same state always exports the same
    file, which states that come back check. The folder opened again holds the model's state."""
    model = Model()
    with slab_job(positions=POSITIONS) as job:
        with langslice.open_job(job.folder) as other:
            derived_of = {stored(job): derived(job)}
            assert agrees(held_by(job), model.held())
            for step in walk:
                before, files = stored(job), section_files(job)
                with counted_saves() as saves:
                    taken, touched = call(step, job, other, model)
                assert agrees(held_by(job), model.held()), step
                assert agrees(held_by(other), model.held()), step
                now, after = stored(job), section_files(job)
                assert len(saves) == (1 if taken else 0), (step, saves)
                if not taken:
                    assert now == before, step
                folders = {Path(name).stem for name in touched}
                assert {key for key in files if files[key] != after[key]} <= folders, step
                assert derived_of.setdefault(now, derived(job)) == derived(job), step
        rows = job.status()["rows"]
        with langslice.open_job(job.folder) as again:
            assert again.status()["rows"] == rows
            assert agrees(held_by(again), model.held())
