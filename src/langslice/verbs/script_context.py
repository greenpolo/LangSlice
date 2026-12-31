"""A script's ``job.context``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langslice.job.caller import SCRIPT_CALLER
from langslice.job.context import ToolContext

if TYPE_CHECKING:
    from langslice.job.run import Run


class ScriptContext(ToolContext):
    """A script's ``job.context``, one per job handle.

    Its writes are recorded as ``script`` (a transform's ``kind``, a
    deformation's ``method`` and engine, the record's provenance ``script``:
    ``call``, ``note``, ``meta``, ``argv0``) and logged as one
    ``script_write`` line each in ``logs/events.jsonl``; each outermost write
    holds the lock (``with job.writing():`` holds it across several);
    each read picks up what another writer saved first. A script may write
    every property of a section.
    ``pictures.show`` saves a picture of the script's (a registration's overlay,
    a sheet of candidates) as a numbered picture of the job, tool ``script``;
    nothing of the registration is written by it. Every picture is a
    :class:`~langslice.job.picture.Picture`.

    ``job.atlas``, ``job.section("<file>")``, ``job.pictures`` and ``job.write``
    are on the handle and here alike (``help(job)`` indexes them). The parts here
    hold the rest: ``c.exchange`` (an outside engine's files, registration files)
    and ``c.writes`` (a made image, a layer, damage marks).

    How (``c = job.context``; the worked example in ``LIBRARY.md``):

    - ``s = job.section("<file>")``: ``s.image()`` its ``preprocessed`` image on the
      fixed image grid (what the native fits read by default; ``s.image("<name>")`` another
      section image), ``job.atlas.reslice(s.slice_plane, "template")`` /
      ``"annotation"`` the atlas plane on its native grid, ``s.fixed_to_moving`` 2x3
      fixed image grid px -> native atlas px (the current placement), ``s.native_xy()`` the
      whole map, ``s.digest`` the section as read.
    - A result is a registration the section makes, not written:
      ``s = job.section("<file>")``; an affine ``p = s.transform_from(M,
      note="...", digest=d)``, M the 2x3 map fixed image grid px -> native px; a
      deformation ``p = s.deformation_from(xy, note="...", digest=d)``,
      xy a float (H, W, 2) array giving each fixed image grid pixel's native atlas
      (x, y) under the whole map; a position ``p = s.placed_at(mm)``.
      ``digest=d`` (``d = s.digest`` taken before computing) says which read of the
      section it was computed from.
    - ``job.write([p, ...])`` writes registrations as one write and answers one
      row each: a section changed since its registration's digest is that row's
      ``STALE_INPUT``, nothing written for it. ``job.write([...],
      angles=(pitch_deg, yaw_deg))`` sets the stack's cutting angles.
    - Look before writing: ``job.pictures.show(p.picture())[0].path``; at a
      candidate plane ``p.at(position_mm=mm, angles=(pitch, yaw)).picture()``;
      several candidates in one picture: ``job.pictures.show(job.pictures.sheet(
      [picture, ...], labels=[...]))``; the written result:
      ``job.look(mode="overlay", sections=["<file>"])``.
    - An outside engine: ``c.exchange.write_frame("<file>", "scratch/frame")`` writes
      its inputs, ``c.exchange.map_from_itk`` / ``c.exchange.transform_from_itk`` read its
      answer (an ITK/ANTs field or transform file).
    - Points, on a ``job.section("<file>")``: ``to_atlas_um``, ``from_atlas_um``,
      ``region_at``;
      atlas planes anywhere, one or many at once (sample ids, images or regions on
      them, on the CPU or a GPU; areas per plane): ``job.atlas.planes``; regions by
      name: ``job.atlas.regions``; the whole volume: ``job.atlas.volume``.
    - A registration with settings of your own:
      ``langslice.register(s, langslice.ElastixAffineRegistration(...), ...)``, each
      stage also a call of its own (``s.image``, ``job.atlas.reslice``,
      ``method.register``, ``s.registration_from``).
    - An image of your own for the fits and pictures: ``c.writes.add_image("<file>",
      "<name>", image, note="...")``, *image* an ``Image`` of the section's
      (``s.image()`` or ``s.raster(...)`` with its array changed, grey levels 0..255),
      or an array ``(H, W)`` in the image file's orientation, computed from
      ``job.section("<file>").raster("red", oriented=False).array[..., 0]`` (never
      from an oriented ``raster()``'s array, which is turned as the section is),
      uint8 or 0-1 floats; then ``fixed="<name>"`` in ``register`` or
      ``section_image="<name>"`` in the other engines.
    - Marks of your own on the pictures: ``c.writes.add_layer`` (a
      :class:`langslice.core.pictures.section_layers.Layer`), drawn by ``job.look(...,
      layers=[name])``.
    """

    def __init__(self, run: Run) -> None:
        super().__init__(run, f"{SCRIPT_CALLER}-0")
