"""Tool plugins, the core's part: the data types.

A tool plugin adds tools to a job's toolbox at run time
(``docs/developers/plugins.md``). This module holds what every layer must
know about one: the declaration of a tool (:class:`ToolSpec`), what its
handler returns (:class:`ToolResult`), the layer a tool leaves on a section
(:class:`Layer`) and the one error a tool raises (:class:`ToolError`). The
checks a declaration must pass and the registry of loaded plugins are the
job's; nothing here imports a module by name.

The public import path of the types is ``langslice.plugin_api``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from langslice.core.refusal import RefusalCode, Refused
from langslice.core.tool_kinds import Group, Kind

PLUGIN_API_VERSION = 2

NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
SCRIPT_CALLER = "script"

LAYER_KINDS: tuple[str, ...] = ("points", "lines", "labels", "scalar", "picture")
KIND_FRAMES: dict[str, tuple[str, ...]] = {
    "points": ("section_px", "atlas_um"),
    "lines": ("section_px", "atlas_um"),
    "labels": ("section_px", "oriented"),
    "scalar": ("section_px", "oriented"),
    "picture": ("none",),
}

MAX_LAYER_NAME = 48


class ToolError(Refused):
    """Raised by a plugin handler to refuse a call: nothing is written for it.

    The plugin's name for :class:`~langslice.core.refusal.Refused`: ``code``
    is the machine-readable reason (a ``RefusalCode`` member, or a code of
    the plugin's own), ``message`` says what was attempted, what was found
    and what to do, and ``details`` are plain facts; the reply is
    ``{"status": "error", "error": code, "message": ..., **details}``, as a
    native refusal's.
    """

    def __init__(self, code: str, message: str = "", **details: Any) -> None:
        super().__init__(str(code), str(message), **details)


class PluginError(ValueError):
    """A plugin that cannot be loaded or a tool declaration that fails the
    checks: the message is one line saying why."""


@dataclass(frozen=True, eq=False)
class ToolSpec:
    """One tool a plugin adds (``docs/developers/plugins.md``).

    ``stub`` is a function whose signature is the tool's arguments; the
    tool's description is ``description`` when given (a string, or a function
    of the run's ``ToolsOn``, which names a tool only where the job has it on),
    else the stub's docstring, written like the native tools' declarations;
    ``handler`` is called as ``handler(ctx,
    **arguments)`` with a :class:`langslice.plugins.ToolContext` and
    returns a :class:`ToolResult`. A ``write`` tool writes section properties
    only through the context, and only those named in ``writes``.
    """

    name: str
    stub: Callable[..., Any]
    handler: Callable[..., ToolResult]
    kind: Kind
    group: Group
    task: str | None = None
    writes: tuple[str, ...] = ()
    long: bool = False
    limits: Mapping[str, int] = field(default_factory=dict)
    needs: tuple[tuple[str, ...], ...] = ()
    version: str = ""
    api_version: int = PLUGIN_API_VERSION
    meta: Mapping[str, Any] = field(default_factory=dict)
    atlases: tuple[str, ...] = ()
    planes: tuple[str, ...] = ()
    description: str | Callable[[Any], str] = ""


@dataclass
class ToolResult:
    """What a handler returns: the reply (JSON values) and its pictures
    (``Picture`` objects as the context draws them, PIL images or arrays of
    the handler's own, and lines of text between them)."""

    reply: dict[str, Any] = field(default_factory=dict)
    pictures: list[Any] = field(default_factory=list)


@dataclass(frozen=True)
class Layer:
    """Something a tool leaves on a section that the agent and the user can
    see: points, lines, a label or scalar raster, or a finished picture.

    Build one with :meth:`points`, :meth:`lines`, :meth:`labels`,
    :meth:`scalar` or :meth:`picture`. ``frame`` says what the coordinates
    are: ``section_px`` (pixels of the section's image file, ``[x, y]``,
    pixel centres at integers, ``(0, 0)`` the centre of the first pixel; a
    raster covers the whole file whatever its size; a raster computed on a
    ``section_image`` array is in frame ``oriented``, which ``ctx.writes.add_layer``
    turns back to the file's orientation) or ``atlas_um``
    (``[x, y, z]`` in BrainGlobe atlas micrometres, the atlas's axis order).
    """

    kind: str
    frame: str
    name: str = ""
    xy: np.ndarray | None = None
    tags: tuple[str, ...] = ()
    values: tuple[float, ...] = ()
    paths: tuple[tuple[np.ndarray, bool], ...] = ()
    raster: np.ndarray | None = None
    level: float = 0.5
    image: Any = None

    @classmethod
    def points(
        cls,
        points: Any,
        *,
        labels: Sequence[str] = (),
        values: Sequence[float] = (),
        frame: str = "section_px",
        name: str = "",
    ) -> Layer:
        array = np.asarray(points, dtype=np.float64)
        layer = cls(
            "points",
            frame,
            name=name,
            xy=array,
            tags=tuple(str(item) for item in labels),
            values=tuple(float(item) for item in values),
        )
        layer.check()
        return layer

    @classmethod
    def lines(
        cls,
        lines: Sequence[Any],
        *,
        closed: bool | Sequence[bool] = False,
        labels: Sequence[str] = (),
        frame: str = "section_px",
        name: str = "",
    ) -> Layer:
        flags = (
            list(closed)
            if isinstance(closed, Sequence) and not isinstance(closed, (str, bytes))
            else [bool(closed)] * len(lines)
        )
        made = tuple(
            (np.asarray(line, dtype=np.float64), bool(flag))
            for line, flag in zip(lines, flags, strict=True)
        )
        layer = cls("lines", frame, name=name, paths=made, tags=tuple(str(item) for item in labels))
        layer.check()
        return layer

    @classmethod
    def labels(cls, raster: Any, *, frame: str, name: str = "") -> Layer:
        layer = cls("labels", frame, name=name, raster=np.asarray(raster))
        layer.check()
        return layer

    @classmethod
    def scalar(cls, raster: Any, *, frame: str, level: float = 0.5, name: str = "") -> Layer:
        layer = cls(
            "scalar",
            frame,
            name=name,
            raster=np.asarray(raster, dtype=np.float32),
            level=float(level),
        )
        layer.check()
        return layer

    @classmethod
    def picture(cls, image: Any, *, name: str = "") -> Layer:
        layer = cls("picture", "none", name=name, image=image)
        layer.check()
        return layer

    def check(self) -> None:
        """``ToolError`` ``BAD_ARGUMENT`` naming what is wrong."""
        if self.kind not in LAYER_KINDS:
            raise ToolError(
                RefusalCode.BAD_ARGUMENT,
                f"a layer's kind is one of {', '.join(LAYER_KINDS)}; got {self.kind!r}",
            )
        if self.frame not in KIND_FRAMES[self.kind]:
            raise ToolError(
                RefusalCode.BAD_ARGUMENT,
                f"a {self.kind} layer's frame is "
                f"{' or '.join(KIND_FRAMES[self.kind])}; got {self.frame!r}",
            )
        if len(self.name) > MAX_LAYER_NAME:
            raise ToolError(
                RefusalCode.BAD_ARGUMENT, f"a layer's name is at most {MAX_LAYER_NAME} characters"
            )
        width = 2 if self.frame == "section_px" else 3
        if self.kind == "points":
            if self.xy is None or self.xy.ndim != 2 or self.xy.shape[1] != width:
                raise ToolError(
                    RefusalCode.BAD_ARGUMENT, f"points in {self.frame} are an (N, {width}) array"
                )
            if not np.isfinite(self.xy).all():
                raise ToolError(RefusalCode.BAD_ARGUMENT, "points must be finite")
            if self.tags and len(self.tags) != len(self.xy):
                raise ToolError(RefusalCode.BAD_ARGUMENT, "points take one label each, or none")
            if self.values and len(self.values) != len(self.xy):
                raise ToolError(RefusalCode.BAD_ARGUMENT, "points take one value each, or none")
        elif self.kind == "lines":
            for coordinates, _closed in self.paths:
                if (
                    coordinates.ndim != 2
                    or coordinates.shape[1] != width
                    or len(coordinates) < 2
                    or not np.isfinite(coordinates).all()
                ):
                    raise ToolError(
                        RefusalCode.BAD_ARGUMENT,
                        f"each line in {self.frame} is a finite "
                        f"(M, {width}) array with at least two points",
                    )
            if self.tags and len(self.tags) != len(self.paths):
                raise ToolError(RefusalCode.BAD_ARGUMENT, "lines take one label each, or none")
        elif self.kind in ("labels", "scalar"):
            raster = self.raster
            if raster is None or raster.ndim != 2 or raster.size == 0:
                raise ToolError(RefusalCode.BAD_ARGUMENT, f"a {self.kind} layer is a 2-D raster")
            if self.kind == "labels" and not np.issubdtype(raster.dtype, np.integer):
                raise ToolError(RefusalCode.BAD_ARGUMENT, "a labels raster holds integers")
            if self.kind == "labels" and raster.size and int(raster.min()) < 0:
                raise ToolError(RefusalCode.BAD_ARGUMENT, "label ids are not negative")
        elif self.image is None:
            raise ToolError(RefusalCode.BAD_ARGUMENT, "a picture layer holds an image")
