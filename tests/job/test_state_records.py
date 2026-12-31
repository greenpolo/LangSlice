from __future__ import annotations

import json
from typing import Any

import pytest

from langslice.core.stack.affine import Calibration, PhysicalAffine, StoredAffine
from langslice.core.stack.deformation import (
    DeformationRef,
    FitSummary,
    Folds,
    FoldsFlag,
    LandmarkWarp,
    Spread,
    Step,
)
from langslice.core.stack.images import ImageRef, OpeningSource
from langslice.core.stack.landmarks import (
    AtlasPoint,
    FilePoint,
    Landmarks,
    Pair,
    PairPlane,
    PicturePoint,
)
from langslice.core.stack.legacy import whole_stack
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack


def full_section() -> SectionRecord:
    plane = PairPlane(atlas="x", plane="coronal", position_mm=5, angles=(0, 0))
    drawn = Pair(
        id="L1",
        atlas=PicturePoint(picture=1, x=10, y=20.5),
        atlas_native_xy=(1, 2),
        section=PicturePoint(picture=2, x=3, y=4),
        section_fraction_xy=(0.25, 0.75),
        plane=plane,
    )
    given = drawn.model_copy(
        update={
            "id": "L2",
            "atlas": AtlasPoint(atlas_um=(1.0, 2, 3), off_plane_um=0.5),
            "section": FilePoint(file_px=(7, 8.5)),
        }
    )
    warp = LandmarkWarp(revision="r", folds=Folds(area_fraction=0.1, triangles=(("L1", "L2"),)))
    return SectionRecord(
        id="a.tif",
        index_corrected=0,
        flip=True,
        rotation_deg=90,
        damaged_regions=["CTX:left"],
        position_mm=5,
        position_source="input",
        transform=StoredAffine(
            kind="elastix",
            params=(1, 0, 0.5, 0, 1.0, 0),
            physical=PhysicalAffine(rotation_deg=0, scale_x=1.0, pivot=(0.5, 0.5)),
            calibration=Calibration(section_um_per_px=None, source="supplied"),
        ),
        deformation=DeformationRef(
            key="k",
            linear_key="l",
            steps=(Step(method="fireants_syn", settings={"smoothness_um": 60.0}),),
            records=("k",),
            landmark=warp,
            summary=FitSummary(
                displacement_mm=Spread(max=0.5, median=0.1),
                fold_fraction=0.01,
                flags=(FoldsFlag(fold_fraction=0.01),),
            ),
        ),
        landmarks=Landmarks(next_id=3, pairs=(drawn, given)),
        images={"i": ImageRef(source=OpeningSource(look="plain"), file="f", digest="d", made="m")},
        angles=(1.5, 2),
    )


def test_every_part_survives_a_round_trip() -> None:
    plain = SectionRecord(id="b.tif", index_corrected=1, position_mm=6.5)
    stack = Stack(atlas="x", plane="coronal", slices=[full_section(), plain])
    written = json.loads(json.dumps(stack.to_json()))
    assert Stack.from_json(written) == stack
    row = written["slices"][0]
    assert isinstance(row["transform"]["params"][0], int)
    assert row["deformation"]["summary"]["flags"] == [{"code": "FOLDS", "fold_fraction": 0.01}]
    assert row["images"]["i"]["source"] == {"made_by": "opening", "look": "plain"}


def test_an_old_rows_layers_are_dropped_as_it_is_read() -> None:
    written = json.loads(json.dumps(Stack(slices=[full_section()]).to_json()))
    written["slices"][0]["layers"] = [{"id": "script/1", "name": "n", "kind": "points"}]
    assert Stack.from_json(whole_stack(written, None)) == Stack(slices=[full_section()])


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("position_mm",), "5"),
        (("flip",), 1),
        (("transform", "params"), [1, True]),
        (("transform", "physical", "pivot"), [0.5]),
        (("deformation", "key"), 3),
        (("deformation", "summary", "flags"), [{"code": "FOLDS"}]),
    ],
)
def test_a_wrong_typed_value_names_its_key(path: tuple[str, ...], value: Any) -> None:
    written = json.loads(json.dumps(Stack(slices=[full_section()]).to_json()))
    holder = written["slices"][0]
    for step in path[:-1]:
        holder = holder[step]
    holder[path[-1]] = value
    with pytest.raises(ValueError, match=path[-1]):
        Stack.from_json(written)


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("transform",),
        ("deformation",),
        ("landmarks", "pairs", 0, "atlas"),
        ("landmarks", "pairs", 1, "section"),
    ],
)
def test_an_unknown_key_is_refused(path: tuple[str | int, ...]) -> None:
    written = json.loads(json.dumps(Stack(slices=[full_section()]).to_json()))
    holder: Any = written["slices"][0]
    for step in path:
        holder = holder[step]
    holder["knob_note"] = 1
    with pytest.raises(ValueError, match="knob_note"):
        Stack.from_json(written)


def test_an_older_pair_and_landmark_warp_read_as_today_s() -> None:
    old_end = {"canonical_xy": [1, 2], "registration_context": {}, "geometry": {"size": [4, 4]}}
    plane = {"atlas": "x", "plane": "coronal", "position_mm": 5, "angles": [0, 0]}
    pair = {
        "id": "L1",
        "atlas": {**old_end, "picture": 0, "pixel_xy": [1, 2], "geometry": {"atlas_um": [1, 2, 3]}},
        "atlas_native_xy": [1, 2],
        "section": {**old_end, "picture": 4, "pixel_xy": [10, 20.5]},
        "section_fraction_xy": [0.25, 0.75],
        "plane": plane,
        "stale": True,
    }
    row = {
        "id": "a.tif",
        "index_corrected": 0,
        "landmarks": {"next_id": 2, "pairs": [pair]},
        "deformation": {
            "key": "k",
            "linear_key": "l",
            "steps": [{"method": "landmark_triangulation"}],
            "records": ["k"],
            "landmark": {
                "revision": "r",
                "pairs": {"L1": "d"},
                "folds": {},
                "baseline_key": None,
                "baseline_steps": [],
            },
        },
    }
    section = Stack.from_json(whole_stack({"slices": [row]}, None)).slices[0]
    assert section.pairs[0].atlas == AtlasPoint(atlas_um=(1, 2, 3))
    assert section.pairs[0].section == PicturePoint(picture=4, x=10, y=20.5)
    assert section.pairs[0].plane == PairPlane.model_validate(plane)
    assert section.deformation is not None
    assert section.deformation.landmark == LandmarkWarp(revision="r")
