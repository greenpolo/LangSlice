"""One section's image beside the atlas at several depths, all at ``--um`` micrometres a pixel
so sizes compare, saved as a picture: ``python -m langslice.examples.depth_sheet JOB SECTION
[--depths 6.1 6.3] [--image template]`` prints its path. Without ``--depths`` the planes are the
section's position and three 0.2 mm steps either side, at the section's cutting angles unless
``--pitch`` or ``--yaw`` is given."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from PIL import Image, ImageDraw

import langslice

if TYPE_CHECKING:
    from langslice.core.pictures.picture import Picture
    from langslice.verbs.handle import JobHandle

GAP_PX = 6


def grey(values: ArrayLike) -> np.ndarray:
    """*values* stretched between their 1st and 99.7th percentiles to 0..255."""
    array = np.nan_to_num(np.asarray(values, dtype=np.float64))
    low, high = np.percentile(array, [1.0, 99.7])
    return (np.clip((array - low) / max(high - low, 1e-9), 0.0, 1.0) * 255).astype(np.uint8)


def at_scale(values: ArrayLike, um_per_px: float, um: float, label: str) -> Image.Image:
    """*values* (*um_per_px* micrometres a pixel) drawn at *um* a pixel, *label* in a corner."""
    picture = Image.fromarray(grey(values))
    width = max(1, round(picture.width * um_per_px / um))
    height = max(1, round(picture.height * um_per_px / um))
    picture = picture.resize((width, height), Image.Resampling.LANCZOS).convert("RGB")
    ImageDraw.Draw(picture).text((4, 4), label, fill=(255, 64, 64))
    return picture


def depth_sheet(
    job: JobHandle,
    name: str,
    depths_mm: Sequence[float],
    *,
    angles: tuple[float, float] | None = None,
    image: str = "template",
    um: float = 20.0,
) -> Picture:
    """Section *name* beside atlas image *image* at *depths_mm* (at *angles*, the section's own
    when None) in one row; the saved picture."""
    section = job.section(name)
    plane = section.slice_plane
    pitch, yaw = (plane.pitch_deg, plane.yaw_deg) if angles is None else angles
    planes = job.atlas.planes(np.asarray(depths_mm, dtype=np.float64), pitch_deg=pitch, yaw_deg=yaw)
    sampled = np.asarray(planes.sample(image))
    atlas_um = float(np.mean(planes.px_um))
    tiles = [
        at_scale(
            section.image().array,
            section.spacing_mm * 1000.0,
            um,
            f"{section.name} {plane.position_mm:.2f}",
        )
    ]
    tiles += [
        at_scale(values, atlas_um, um, f"{depth:.2f} mm p{pitch:g} y{yaw:g}")
        for values, depth in zip(sampled, depths_mm, strict=True)
    ]
    width = sum(tile.width for tile in tiles) + GAP_PX * (len(tiles) - 1)
    sheet = Image.new("RGB", (width, max(tile.height for tile in tiles)), (60, 60, 60))
    left = 0
    for tile in tiles:
        sheet.paste(tile, (left, 0))
        left += tile.width + GAP_PX
    return job.pictures.show(sheet, caption=f"{section.name} against {image}", sections=[name])[0]


def main(argv: Sequence[str] | None = None) -> None:
    """Print the saved picture's path."""
    parser = argparse.ArgumentParser(description="A section beside the atlas at several depths.")
    parser.add_argument("job", help="the job folder")
    parser.add_argument("section", help="the section's filename")
    parser.add_argument("--depths", nargs="*", type=float, default=[])
    parser.add_argument("--pitch", type=float, default=None)
    parser.add_argument("--yaw", type=float, default=None)
    parser.add_argument("--image", default="template")
    parser.add_argument("--um", type=float, default=20.0)
    args = parser.parse_args(argv)
    job = langslice.open_job(args.job)
    plane = job.section(args.section).slice_plane
    depths = args.depths or [plane.position_mm + step * 0.2 for step in range(-3, 4)]
    pitch = plane.pitch_deg if args.pitch is None else args.pitch
    yaw = plane.yaw_deg if args.yaw is None else args.yaw
    picture = depth_sheet(
        job, args.section, depths, angles=(pitch, yaw), image=args.image, um=args.um
    )
    sys.stdout.write(f"{picture.path}\n")


if __name__ == "__main__":
    main()
