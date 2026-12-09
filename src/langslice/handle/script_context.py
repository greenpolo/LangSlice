"""A script's ``job.context``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langslice.core.plugins import SCRIPT_CALLER
from langslice.library.caller import Caller
from langslice.library.context import ToolContext

if TYPE_CHECKING:
    from langslice.tools.run import Run


class ScriptContext(ToolContext):
    """A script's ``job.context``: the tool plugin context
    (``docs/developers/plugins.md``) for a script, one per job handle.

    Its writes are recorded as ``script`` (a transform's ``kind``, a
    deformation's ``method`` and engine, the record's provenance ``script``:
    ``call``, ``note``, ``meta``, ``argv0``) and logged as one
    ``script_write`` line each in ``logs/events.jsonl``; each outermost write
    is one undo step (``with job.writing():`` makes several one);
    each read picks up what another writer saved first; ``work_dir`` and
    ``start_work`` are refused (``TOOL_OFF``). A script may write
    every property the job does not freeze: the job's ``disabled`` list
    switches tools off and does not gate a script's writes.
    ``pictures.show`` saves a picture of the script's (a proposal's overlay,
    a sheet of candidates) as a numbered picture of the job, tool ``script``;
    nothing of the registration is written by it. Every picture, a reply's
    (``reply.pictures``) and one drawn here, is a
    :class:`~langslice.library.picture.Picture`.

    The job's things are on the handle and here alike (``help(job)`` indexes
    them): ``job.atlas`` (planes, regions, volumes), ``job.section("<file>")``
    (its facts, images, fit frame, points, and the proposals made for it),
    ``job.pictures`` and ``job.write``. The parts here hold the rest:
    ``c.exchange`` (an outside engine's files, registration files) and
    ``c.writes`` (a made image, a layer, damage marks).

    How (``c = job.context``; ``docs/developers/library.md``, "Your own method", has a
    worked example):

    - ``f = job.section("<file>").frame(stain=True)``: ``f.image`` the section on
      the fit grid (H, W, 3), ``f.stain`` its ``preprocessed`` image (what the
      native fits read by default; ``image="<name>"`` gives another section image
      as ``f.section_image``), ``f.atlas["template"]`` / ``["annotation"]`` the
      atlas plane on its native grid, ``f.placed_atlas_to_section`` 3x3 native
      atlas px -> fit-grid px (the current placement).
    - A result is a proposal the section makes, not written:
      ``s = job.section("<file>")``; an affine ``p = s.transform_from(M,
      note="...", digest=f.digest)``, M the 2x3 map fit-grid px -> native px; a
      deformation ``p = s.deformation_from(xy, note="...", digest=f.digest)``,
      xy a float (H, W, 2) array giving each fit-grid pixel's native atlas
      (x, y) under the whole map; a position ``p = s.placed_at(mm)``.
      ``digest=f.digest`` says which frame it was computed from.
    - ``job.write([p, ...])`` writes proposals as one undo step and answers one
      row each: a section changed since its proposal's digest is that row's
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
    - The native engines with settings of your own, as proposals:
      ``langslice.engines.elastix(s, ...)``, ``langslice.engines.fireants(s, ...)``.
    - An image of your own for the fits and pictures: ``c.writes.add_image("<file>",
      "<name>", array, note="...")``, array ``(H, W)`` in the image file's
      orientation, computed from ``job.section("<file>").raster("red",
      oriented=False).array[..., 0]`` or ``job.section("<file>").raster(
      raw=True, oriented=False).array`` (never from an oriented ``raster()``,
      which is turned as the section is), uint8 or 0-1 floats; then
      ``section_image="<name>"`` in any fit.
    - Marks of your own on the pictures: ``c.writes.add_layer`` (a
      :class:`langslice.plugin_api.Layer`), drawn by ``job.look(...,
      layers=[name])``.
    """

    def __init__(self, run: Run) -> None:
        super().__init__(run, Caller.script(), f"{SCRIPT_CALLER}-0")
