"""Files exchanged with engines and programs outside LangSlice (``ctx.exchange``).

:class:`Exchange` writes what an engine outside LangSlice registers, reads
its answer back (a transform file, a displacement field) as a map or a
proposal, and reads a registration file made elsewhere (QuickNII, VisuAlign,
DeepSlice, a LangSlice ``registration.json``). Nothing here writes the job.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.fits.deformable.geometry import warp_affine
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.library.proposal import Proposal, is_invertible, matrix_proposal
from langslice.library.section import Reach, Section

if TYPE_CHECKING:
    from langslice.job.imports.readers import RegistrationFile


class Exchange:
    """Files exchanged with engines and programs outside LangSlice: ``ctx.exchange``.

    Writes what an engine outside LangSlice registers and reads its answer
    back (a transform file, a displacement field, a QuickNII or DeepSlice
    registration file).

    Parameters
    ----------
    reach
        How the context reaches its job: the run, the records, the fit grids.
    section
        How the context gives a section by filename.
    """

    def __init__(self, reach: Reach, section: Callable[[object], Section]) -> None:
        self._reach = reach
        self._run = reach.run
        self._records = reach.records
        self._grids = reach.grids
        self._section = section

    def write_frame(
        self,
        section: object,
        folder: str | Path,
        *,
        format: str = "tif",
    ) -> dict[str, Path]:
        """Write what an engine outside LangSlice registers, into *folder*:
        on the fit grid (:attr:`FitFrame.image`'s pixels), ``section``
        (RGB), ``stain`` (the preprocessed image the native fits read,
        gray) and ``placed_template`` / ``placed_annotation`` (the atlas
        plane drawn on that grid at the section's current placement, so the
        two images already overlap where the placement puts them); on the
        native atlas grid ``template`` and ``annotation``; and
        ``frame.json`` (the sizes, the fit grid's millimetres per pixel,
        ``section_to_plane`` and ``identity_section_to_plane``,
        ``native_to_um``, the files). *format* is the images' suffix (``tif``, or
        ``nii.gz``, ``nii``, ``mha``, ``nrrd`` through SimpleITK); every
        image has spacing 1 and origin 0, so an engine's answer is in pixels
        (:meth:`map_from_itk` reads it back). Returns ``{name: path}``.
        Writes nothing in the job."""
        import json

        import cv2

        from langslice.core.maps.itk import IMAGE_FORMATS, write_image

        if format not in IMAGE_FORMATS:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"format is one of {', '.join(IMAGE_FORMATS)}; got {format!r}",
            )
        record = self._records.get(section)
        f = self._section(record.id).frame(stain=True)
        height, width = f.image.shape[:2]
        placed = np.linalg.inv(f.fit_to_native())
        target = Path(folder)
        target.mkdir(parents=True, exist_ok=True)
        stain = np.asarray(Image.fromarray(np.asarray(f.stain)).convert("L"))
        images: dict[str, np.ndarray] = {
            "section": np.asarray(f.image, dtype=np.uint8),
            "stain": stain,
            "template": np.asarray(f.atlas["template"], dtype=np.float32),
            "annotation": np.asarray(f.atlas["annotation"]).astype(np.uint32),
            "placed_template": cv2.warpAffine(
                np.asarray(f.atlas["template"], dtype=np.float32),
                placed[:2],
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderValue=0.0,
            ),
            "placed_annotation": warp_affine(
                np.asarray(f.atlas["annotation"]).astype(np.uint32),
                placed,
                (width, height),
                nearest=True,
            ),
        }
        written = {
            name: write_image(target / f"{name}.{format}", array) for name, array in images.items()
        }
        info = {
            "section": record.id,
            "fit_size": [int(width), int(height)],
            "native_size": [
                int(f.atlas["annotation"].shape[1]),
                int(f.atlas["annotation"].shape[0]),
            ],
            "fit_mm_per_px": f.fit_um_per_px / 1000.0,
            "section_to_plane": f.linear.section_to_plane.matrix.tolist(),
            "identity_section_to_plane": f.identity.section_to_plane.matrix.tolist(),
            "native_to_um": f.plane.pixel_to_um().tolist(),
            "position_mm": f.position_mm,
            "angles": list(f.angles),
            "files": {name: path.name for name, path in written.items()},
            "convention": "Pixel centres at integers, [x, y] = [column, row]; every image "
            "spacing 1, origin 0. section, stain and placed_* on the fit grid; "
            "template and annotation on the native atlas grid. "
            "Fit-grid pixel [x, y] is at [x, y] * fit_mm_per_px millimetres of the "
            "section; section_to_plane (3x3 on [x, y, 1] millimetres) takes a section "
            "point to the native atlas pixel the current placement puts it on, "
            "identity_section_to_plane the same with no in-plane transform; "
            "native_to_um a native pixel [x, y, 1] to atlas micrometres.",
        }
        frame_file = target / "frame.json"
        frame_file.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8", newline="\n")
        return {**written, "frame": frame_file}

    def map_from_itk(
        self,
        section: object,
        source: Any,
        *,
        fixed: str = "section",
        atlas: str = "placed",
        spacing: float = 1.0,
    ) -> np.ndarray:
        """An outside engine's answer as the full map
        ``section.deformation_from`` takes
        (``(H, W, 2)`` native atlas pixels of every fit-grid pixel centre).

        *source*: a displacement-field image file (``.nii.gz``, ``.mha``,
        ``.nrrd``...), a transform file (``.mat``, ``.txt``, ``.tfm``,
        ``.h5``: ANTs' and ITK's), a ``SimpleITK`` transform or vector image,
        or a float array ``(H, W, 2)`` of displacements ``(dx, dy)`` in
        fit-grid pixels. Read in ITK's convention: it maps each FIXED image
        point to the MOVING point it corresponds to. *fixed* says which image
        was fixed: ``section`` (the section's ``stain`` or ``section`` of
        :meth:`write_frame`) or ``atlas`` (then the map is inverted, on the
        fit grid). *atlas* says which atlas image the engine used:
        ``placed`` (``placed_template``, on the fit grid) or ``native``
        (``template``; with *fixed* ``section`` only). *spacing* is the
        images' spacing per pixel when they were not :meth:`write_frame`'s."""
        from langslice.core.maps.itk import inverted, mapped_points

        _check_images(fixed, atlas)
        if fixed == "atlas" and atlas == "native":
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "a field with the atlas fixed is read on the fit grid: "
                "register against placed_template (atlas='placed')",
            )
        record = self._records.get(section)
        width, height = self._grids.of(record).image.size
        try:
            points = mapped_points(source, (width, height), spacing=float(spacing))
            if fixed == "atlas":
                points = inverted(points)
        except (ValueError, RuntimeError) as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{record.id}: {exc}") from exc
        if atlas == "native":
            return points
        placed = self._grids.placed(record)
        to_native = placed.placement.pixels_to_plane(placed.mm_per_px)
        return np.stack(
            [
                to_native[0, 0] * points[..., 0]
                + to_native[0, 1] * points[..., 1]
                + to_native[0, 2],
                to_native[1, 0] * points[..., 0]
                + to_native[1, 1] * points[..., 1]
                + to_native[1, 2],
            ],
            axis=-1,
        )

    def transform_from_itk(
        self,
        section: object,
        source: Any,
        *,
        fixed: str = "section",
        atlas: str = "placed",
        spacing: float = 1.0,
        note: str = "",
    ) -> Proposal:
        """An outside engine's affine (a transform file such as ANTs'
        ``0GenericAffine.mat``, or a ``SimpleITK`` transform; *fixed*,
        *atlas* and *spacing* as :meth:`map_from_itk`, either way round) as
        a proposal, like ``section.transform_from``.
        ``BAD_ARGUMENT`` for a transform that is not affine."""
        from langslice.core.maps.itk import linear_matrix

        _check_images(fixed, atlas)
        record = self._records.get(section)
        size = self._grids.of(record).image.size
        try:
            matrix = linear_matrix(source, (int(size[0]), int(size[1])), spacing=float(spacing))
        except (ValueError, RuntimeError) as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{record.id}: {exc}") from exc
        if fixed == "atlas":
            if not is_invertible(matrix):
                raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{record.id}: the map is degenerate")
            matrix = np.linalg.inv(matrix)
        if atlas == "placed":
            placed = self._grids.placed(record)
            matrix = placed.placement.pixels_to_plane(placed.mm_per_px) @ matrix
        return matrix_proposal(self._reach, record, matrix[:2], note=note)

    def read_registration(
        self,
        path: str | Path | RegistrationFile,
        *,
        sections: Sequence[str] = (),
        at: Mapping[object, Mapping[str, Any]] | None = None,
        registered_on: str = "file",
    ) -> dict[str, Any]:
        """A linear registration file made elsewhere (QuickNII or VisuAlign
        JSON/XML, DeepSlice CSV/JSON/XML, a LangSlice ``registration.json``, or a
        ``RegistrationFile`` already in memory) as placements for this job's
        sections. Nothing is written. Returns
        ``{"placements": [...], "refused": {id: reason}, "missing": [id],
        "unmatched": [file names]}``; a placement is ``{"id", "position_mm",
        "pitch_deg", "yaw_deg", "rotation_deg", "flip", "params",
        "pixel_size_um", "pixel_size_source", "out_of_plane_um",
        "in_plane"}``.

        Each section is read in its CURRENT orientation (quarter turn and flip
        as the agent set them), so ``rotation_deg`` and ``flip`` are the
        section's own and ``params`` (six normalized numbers ``[a, b, tx, c, d,
        ty]``) are for the oriented render: make a proposal of them with
        ``section.transform_from(params=...)`` once the section holds the
        placement they were read at. ``in_plane`` reads them
        as rotation, scales and shear on that render
        (:func:`~langslice.core.geometry.affine.decompose_affine`). *at*
        ``{section: {"position_mm", "angles": (pitch, yaw)}}`` reads the file's
        map on a plane of your choosing (the section's final position and
        angles, e.g. a stack's propagated angle): ``params`` are then the
        file's map projected onto that plane and ``out_of_plane_um`` is how far
        the map lies off it; without *at* the file's own plane is used and
        ``out_of_plane_um`` is about 0. ``params`` is None, with the reason in
        ``params_note``, when the job has no pixel size for the section (the
        six numbers are relative to a pixel size, so they mean nothing to a job
        that would calibrate otherwise).

        *registered_on* is the image the file's entries were made on:
        ``"file"`` (default) the image file as stored, ``"oriented"`` the
        section as its orientation turns and flips it, which is what a method
        sees when a script hands it ``ctx.section(...).raster``; the six numbers
        are for the oriented render either way."""
        from langslice.job.imports.placements import import_placements
        from langslice.job.imports.readers import RegistrationFile

        self._records.fresh()
        state = self._run.state
        names = [self._records.get(ref).id for ref in sections] or [r.id for r in state.slices]
        planes: dict[str, tuple[float, float, float]] = {}
        for ref, plane in (at or {}).items():
            name = self._records.get(ref).id
            record = state.by_id(name)
            assert record is not None
            position = plane.get("position_mm", record.position_mm)
            angles = plane.get("angles") or (record.pitch_deg, record.yaw_deg)
            planes[name] = (float(position), float(angles[0]), float(angles[1]))
        result = import_placements(
            path if isinstance(path, RegistrationFile) else Path(path),
            self._run.workspace,
            section_ids=names,
            orientations={r.id: (r.rotation_deg, r.flip) for r in state.slices},
            planes=planes,
            registered_on=registered_on,
        )
        rows = []
        for p in result.placements:
            calibrated = p.pixel_size_source != "imported"
            rows.append(
                {
                    "id": p.section_id,
                    "position_mm": round(float(p.placement.plane.position_mm), 4),
                    "pitch_deg": round(float(p.placement.plane.pitch_deg), 3),
                    "yaw_deg": round(float(p.placement.plane.yaw_deg), 3),
                    "rotation_deg": int(p.placement.rotation_deg),
                    "flip": bool(p.placement.flip),
                    "params": [float(v) for v in p.placement.params] if calibrated else None,
                    **(
                        {}
                        if calibrated
                        else {
                            "params_note": "the job has no pixel size for this section; the file's "
                            "numbers imply one, which this job would not use"
                        }
                    ),
                    "pixel_size_um": float(p.pixel_size_um),
                    "pixel_size_source": p.pixel_size_source,
                    "out_of_plane_um": round(float(p.placement.out_of_plane_um), 3),
                    "in_plane": {
                        k: (round(float(v), 5) if isinstance(v, float) else v)
                        for k, v in p.placement.in_plane().items()
                    },
                }
            )
        return {
            "placements": rows,
            "refused": dict(result.refused),
            "missing": list(result.missing),
            "unmatched": list(result.unmatched),
        }


def _check_images(fixed: str, atlas: str) -> None:
    """Refuse a *fixed* that is not ``section`` or ``atlas``, or an *atlas*
    that is not ``placed`` or ``native``."""
    if fixed not in ("section", "atlas") or atlas not in ("placed", "native"):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "fixed is 'section' or 'atlas'; atlas is 'placed' or 'native'",
        )
