"""Fiji and napari out: each section's atlas regions as an ImageJ ROI set on its image file's
pixels, and its image with its atlas label image as OME-Zarr, both on the regions of the
section's own maps; the window's export panel groups every format it lists."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import zarr
from PIL import Image
from roifile import ImagejRoi

from tests.slab_job import POSITIONS, slab_job


def roi_mask(roi: ImagejRoi, shape: tuple[int, int]) -> np.ndarray:
    """The pixels a ROI holds, its rings filled even-odd as ImageJ fills a composite ROI."""
    mask = np.zeros(shape, np.uint8)
    for ring in roi.coordinates(multi=True):
        filled = np.zeros(shape, np.uint8)
        cv2.fillPoly(filled, [np.round(np.asarray(ring) - 0.5).astype(np.int32)], 1)
        mask ^= filled
    return mask > 0


def test_fiji_and_napari_hold_each_sections_regions_on_its_image_pixels() -> None:
    with slab_job(positions=POSITIONS) as job:
        fiji, napari = job.export("fiji"), job.export("napari")
        assert sorted(fiji.sections) == sorted(POSITIONS) == sorted(napari.sections)
        assert not fiji.skipped and not napari.skipped
        for section in POSITIONS:
            labels = job.section_maps(section, full_resolution=True).labels
            stem = Path(section).stem
            store = zarr.open_group(str(Path(napari.path) / f"{stem}.ome.zarr"), mode="r")
            source = np.asarray(Image.open(Path(job.folder).parent / section))
            assert np.array_equal(np.asarray(store["0"]), source[None, ..., 0])
            assert store.attrs["multiscales"][0]["axes"][1]["unit"] == "micrometer"
            values = np.asarray(store["labels/regions/0"])[0]
            facts = {
                item["label-value"]: item
                for item in store["labels/regions"].attrs["image-label"]["properties"]
            }
            ids = np.zeros(max(facts) + 1, np.int64)
            for value, item in facts.items():
                assert item["index"] == value
                ids[value] = item["id"]
            assert np.array_equal(ids[values], labels)
            with zipfile.ZipFile(Path(fiji.path) / f"{stem}.zip") as held:
                entries = held.namelist()
                rois = {entry: ImagejRoi.frombytes(held.read(entry)) for entry in entries}
            assert len(rois) == len(entries)
            checked = 0
            for entry, roi in rois.items():
                side, acronym = roi.name.split(": ")
                assert entry == f"{roi.name}.roi" and side in ("Left", "Right")
                written = dict(
                    line.split(": ", 1) for line in roi.props.splitlines() if ": " in line
                )
                assert written["acronym"] == acronym and written["hemisphere"] == side
                mask = roi_mask(roi, labels.shape)
                inside = values[mask][values[mask] > 0]
                if mask.sum() >= 400:
                    on_side = [facts[int(v)]["hemisphere"] == side for v in inside]
                    assert np.mean(on_side) > 0.85, (section, roi.name)
                    checked += 1
            assert checked >= 3


def test_the_export_panel_groups_every_listed_format() -> None:
    from langslice.gui.forms.export import MENU, export_menu

    groups = export_menu()
    assert [group["title"] for group in groups] == ["Adjust the registration by hand", "Analyse"]
    listed = [item["name"] for group in groups for item in group["formats"]]
    assert sorted(listed) == sorted(MENU) and {"fiji", "napari", "pynutil", "maps"} <= set(listed)
    assert json.dumps(groups)
