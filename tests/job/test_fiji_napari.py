"""Fiji and napari out: each section's atlas regions as an ImageJ ROI set on its image file's
pixels, and its image with its atlas label image as OME-Zarr, both on the regions of the
section's own maps."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import zarr
from PIL import Image
from roifile import ImagejRoi

from langslice.job.exports.placed import NapariFacts
from tests.slab_job import POSITIONS, slab_job


def roi_mask(roi: ImagejRoi, shape: tuple[int, int]) -> np.ndarray:
    """The pixels a ROI holds, its rings filled even-odd as ImageJ fills a composite ROI."""
    mask = np.zeros(shape, np.uint8)
    for ring in roi.coordinates(multi=True):
        filled = np.zeros(shape, np.uint8)
        cv2.fillPoly(filled, [np.round(np.asarray(ring) - 0.5).astype(np.int32)], 1)
        mask ^= filled
    return mask > 0


def napari_store(folder: Path, name: str) -> Any:
    return zarr.open_group(str(folder / f"{Path(name).stem}.ome.zarr"), mode="r")


def test_fiji_and_napari_hold_each_sections_regions_on_its_image_pixels() -> None:
    """Every placed section gets a ROI set named ``<side>: <acronym>`` whose ROIs cover their
    regions of the section's full-resolution maps, and an OME-Zarr whose image is the file's
    pixels and whose label image is, value for value, the maps' atlas ids and the side the
    ROI set gives each region."""
    with slab_job(positions=POSITIONS) as job:
        fiji = job.export("fiji")
        napari = job.export("napari")
        assert sorted(fiji.sections) == sorted(POSITIONS) == sorted(napari.sections)
        assert not fiji.skipped and not napari.skipped
        assert isinstance(napari.facts, NapariFacts) and not napari.facts.downsample
        for section in POSITIONS:
            maps = job.section_maps(section, full_resolution=True)
            shape = maps.labels.shape

            store = napari_store(Path(napari.path), section)
            image = np.asarray(store["0"])
            source = np.asarray(Image.open(Path(job.folder).parent / section))
            assert image.shape == (1, *shape)
            assert np.array_equal(image[0], source[..., 0])
            label_meta = store["labels/regions"].attrs["image-label"]
            values = np.asarray(store["labels/regions/0"])[0]
            facts = {item["label-value"]: item for item in label_meta["properties"]}
            ids = np.zeros(max(facts) + 1, np.int64)
            for value, item in facts.items():
                assert item["index"] == value
                ids[value] = item["id"]
            assert np.array_equal(ids[values], maps.labels)
            assert store.attrs["multiscales"][0]["axes"][1]["unit"] == "micrometer"

            archive = Path(fiji.path) / f"{Path(section).stem}.zip"
            with zipfile.ZipFile(archive) as held:
                entries = held.namelist()
                rois = [ImagejRoi.frombytes(held.read(entry)) for entry in entries]
            assert len(set(entries)) == len(entries)
            checked = 0
            for entry, roi in zip(entries, rois, strict=True):
                side, acronym = roi.name.split(": ")
                assert entry == f"{roi.name}.roi" and side in ("Left", "Right")
                properties = dict(
                    line.split(": ", 1) for line in roi.props.splitlines() if ": " in line
                )
                assert properties["acronym"] == acronym and properties["hemisphere"] == side
                mask = roi_mask(roi, shape)
                if mask.sum() < 400:
                    continue
                inside = values[mask]
                inside = inside[inside > 0]
                on_side = np.asarray([facts[int(v)]["hemisphere"] == side for v in inside])
                assert on_side.mean() > 0.85, (section, roi.name)
                checked += 1
            assert checked >= 3


def test_the_export_panel_groups_every_listed_format() -> None:
    """``GET exports`` lists each format with a group once, under its group's heading, adjust
    first; PyNutil names the VisuAlign file."""
    from langslice.gui.forms.export import MENU, export_menu

    groups = export_menu()
    assert [group["title"] for group in groups] == ["Adjust the registration by hand", "Analyse"]
    listed = [item["name"] for group in groups for item in group["formats"]]
    assert sorted(listed) == sorted(MENU)
    assert {"fiji", "napari", "pynutil", "maps"} <= set(listed)
    assert json.dumps(groups)
