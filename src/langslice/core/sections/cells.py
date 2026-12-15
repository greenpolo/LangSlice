"""Cell maps: the cells a host segmented on each section, by channel.

A host may hand LangSlice the cells it found on the sections
(``inputs.cells``): one entry per channel, each a set of files (centroid
tables or label masks) with the channel's name, an optional marker text
("TH: dopamine neurons") and how the files' coordinates map onto the section
image's pixels. :func:`cell_channels` checks that shape once, where the job's
settings enter; :func:`section_cells` reads one channel's cells of one
section as points in the section FILE's pixels (``x`` the column, ``y`` the
row, pixel centres at integers, before any quarter turn or flip).

A channel is drawn only when an image is made from it: ``make_image``'s
``cells`` recipe blends the channels' densities (:func:`cell_plane`,
:func:`density_plane`: a Gaussian of the recipe's kernel around each cell on
the working copy's grid, scaled to 8 bits) into a made section image the agent
names, which every reader of section images (pictures, the fits) then reads
as it reads a stain.

Files are read in these shapes:

- a table (``.csv``, ``.tsv``, ``.csv.gz``, ``.tsv.gz``, ``.parquet``) with one row per
  cell.
  Its coordinate columns are ``columns`` when given, else the first pair
  present of :data:`COORDINATE_COLUMNS`: ``x``/``y``, Xenium's
  ``x_centroid``/``y_centroid`` and MERSCOPE's ``center_x``/``center_y``
  (both micrometres), ``px_x``/``px_y``. A table for the whole stack names
  each row's section in ``section_column``; ``sections`` maps each section
  image to its value there.
- a label mask (``.tif``, ``.tiff``, ``.png``, ``.npy``): an integer image,
  0 the background, one label per cell; each label's centroid is one cell.

Coordinates map to the section file's pixels in three steps: ``transform``
(a 3x3 or 2x3 affine, or a file holding one such as MERSCOPE's
``micron_to_mosaic_pixel.csv``) takes the file's coordinates to the pixels of
the image they were measured on; with ``units`` ``um`` and no transform they
are divided by the section file's micrometres per pixel; then pixels of an
image of ``pixel_size_um`` are scaled to the section file's (a mask whose size
differs from the section file's, with no pixel size given, is scaled by the
ratio of the widths).

:func:`fitting_channels` says which channels a section's current registration
was fitted with, so an export that assigns those same cells to atlas regions
can say the assignment is circular: each image a fit read is traced through its
recipe to the channels it was made from (:func:`image_channels`).
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from langslice.core.geometry.image import Image

if TYPE_CHECKING:
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

Units = Literal["px", "um"]

CHANNEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,25}$")
TABLE_SUFFIXES = (".csv", ".tsv", ".csv.gz", ".tsv.gz", ".parquet")
MASK_SUFFIXES = (".tif", ".tiff", ".png", ".npy")
COORDINATE_COLUMNS: tuple[tuple[str, str, Units], ...] = (
    ("x", "y", "px"),
    ("x_centroid", "y_centroid", "um"),
    ("center_x", "center_y", "um"),
    ("px_x", "px_y", "px"),
)
ENTRY_KEYS = (
    "channel",
    "marker",
    "files",
    "folder",
    "table",
    "section_column",
    "sections",
    "columns",
    "units",
    "pixel_size_um",
    "transform",
)
NAME_SEPARATORS = re.compile(r"[_\-. ]+")


@dataclass(frozen=True)
class CellDensity:
    """How a channel's cells become a density image.

    Each cell adds a Gaussian of standard deviation ``blur_um`` (or, on a
    section with no pixel size, ``blur_working_px`` working pixels) at its
    own place (:func:`cell_density`); the sum is divided by its
    ``top_percentile`` over the pixels that hold any density and written as 8
    bits. The default kernel is STalign's own: ``rasterize`` at its default
    ``blur`` 1 on its 30 um tutorial grid draws a Gaussian of standard
    deviation 2 x 1 x 30 = 60 um, so an image made from cells at the defaults
    is the image STalign fits.
    """

    blur_um: float = 60.0
    blur_working_px: float = 2.0
    top_percentile: float = 99.9
    floor: float = 1e-6


DENSITY = CellDensity()


@dataclass(frozen=True)
class CellChannel:
    """One channel of cells, as ``inputs.cells`` names it.

    Parameters
    ----------
    name
        The channel's name, as an image made from cells names it.
    marker
        What the channel marks, in the host's words; None when not given.
    files
        Section filename -> its file, for files named one by one.
    folder
        A folder of files, each matched to a section by name.
    table
        One table holding the cells of every section.
    section_column
        The table's column that names each row's section.
    sections
        Section filename -> its value in ``section_column``; a section
        missing here is matched by its filename's stem.
    columns
        The coordinate columns ``(x, y)``; None: the first pair of
        :data:`COORDINATE_COLUMNS` the table has.
    units
        ``px`` or ``um``; None: the coordinate columns' own.
    pixel_size_um
        Micrometres per pixel of the image the coordinates were measured on;
        None: the section file's own pixels.
    transform
        A 3x3 affine (rows of ``[x, y, 1]``) or a file holding one; None.
    """

    name: str
    marker: str | None = None
    files: Mapping[str, str] = field(default_factory=dict[str, str])
    folder: str | None = None
    table: str | None = None
    section_column: str | None = None
    sections: Mapping[str, str] = field(default_factory=dict[str, str])
    columns: tuple[str, str] | None = None
    units: Units | None = None
    pixel_size_um: float | None = None
    transform: Matrix | str | None = None

    def words(self) -> str:
        """The channel as a reply names it: its name and marker."""
        return f"{self.name} ({self.marker})" if self.marker else self.name


@dataclass(frozen=True)
class SectionCells:
    """One channel's cells on one section.

    Parameters
    ----------
    channel
        The channel.
    section_id
        The section's filename.
    files
        The files read, as given.
    xy_px
        ``(N, 2)`` float64, ``(x, y)`` in the section file's pixels.
    rows
        ``(N,)`` int64, each cell's row in its table (a mask's label).
    """

    channel: CellChannel
    section_id: str
    files: tuple[str, ...]
    xy_px: np.ndarray
    rows: np.ndarray

    @property
    def count(self) -> int:
        """How many cells the section holds."""
        return len(self.xy_px)


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} is a non-empty string")
    return value.strip()


def _mapping(value: object, where: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} maps section filenames to strings")
    held = cast("Mapping[object, object]", value)
    return {str(key): _text(item, f"{where}[{key!r}]") for key, item in held.items()}


Matrix = tuple[tuple[float, float, float], ...]


def _matrix(value: object, where: str) -> Matrix | str | None:
    if value is None or isinstance(value, str):
        return value
    return _rows(value, where)


def _rows(value: object, where: str) -> Matrix:
    try:
        rows = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{where} is a 2x3 or 3x3 matrix, or a file holding one") from None
    if rows.shape == (2, 3):
        rows = np.vstack([rows, [0.0, 0.0, 1.0]])
    if rows.shape != (3, 3) or not np.all(np.isfinite(rows)):
        raise ValueError(f"{where} is a 2x3 or 3x3 matrix, or a file holding one")
    return tuple((float(row[0]), float(row[1]), float(row[2])) for row in rows)


def _channel(value: object, index: int) -> CellChannel:
    where = f"inputs.cells[{index}]"
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} is an object with at least channel and its files")
    entry = cast("Mapping[str, object]", value)
    strange = sorted(str(key) for key in entry if key not in ENTRY_KEYS)
    if strange:
        raise ValueError(f"{where} has unknown key(s) {strange}; its keys: {list(ENTRY_KEYS)}")
    name = _text(entry.get("channel"), f"{where}.channel")
    if not CHANNEL_PATTERN.match(name):
        raise ValueError(
            f"{where}.channel {name!r} is 1-26 letters, digits, '_' or '-', starting with a "
            "letter or digit"
        )
    files = _mapping(entry.get("files"), f"{where}.files")
    folder = entry.get("folder")
    table = entry.get("table")
    given = [key for key, held in (("files", files), ("folder", folder), ("table", table)) if held]
    if len(given) != 1:
        raise ValueError(f"{where} names its cells by one of files, folder or table")
    section_column = entry.get("section_column")
    if section_column is not None and table is None:
        raise ValueError(f"{where}.section_column applies to a table")
    columns = entry.get("columns")
    pair: tuple[str, str] | None = None
    if columns is not None:
        listed = cast("Sequence[object]", columns) if isinstance(columns, list | tuple) else ()
        if len(listed) != 2:
            raise ValueError(f"{where}.columns is [x column, y column]")
        pair = (_text(listed[0], f"{where}.columns"), _text(listed[1], f"{where}.columns"))
    units = entry.get("units")
    if units not in (None, "px", "um"):
        raise ValueError(f'{where}.units is "px" or "um"')
    pixel = entry.get("pixel_size_um")
    pixel_um: float | None = None
    if pixel is not None:
        if isinstance(pixel, bool) or not isinstance(pixel, int | float):
            raise ValueError(f"{where}.pixel_size_um is a number of micrometres")
        pixel_um = float(pixel)
        if not math.isfinite(pixel_um) or pixel_um <= 0:
            raise ValueError(f"{where}.pixel_size_um is above 0")
    marker = entry.get("marker")
    return CellChannel(
        name=name,
        marker=None if marker is None else _text(marker, f"{where}.marker"),
        files=files,
        folder=None if folder is None else _text(folder, f"{where}.folder"),
        table=None if table is None else _text(table, f"{where}.table"),
        section_column=None
        if section_column is None
        else _text(section_column, f"{where}.section_column"),
        sections=_mapping(entry.get("sections"), f"{where}.sections"),
        columns=pair,
        units=cast("Units | None", units),
        pixel_size_um=pixel_um,
        transform=_matrix(entry.get("transform"), f"{where}.transform"),
    )


def cell_channels(value: object) -> tuple[CellChannel, ...]:
    """Read ``inputs.cells``: a list of channel entries (see the module text).

    Parameters
    ----------
    value
        ``inputs.cells`` as given; None or empty: no cells.

    Returns
    -------
    tuple of CellChannel
        The channels, in the order given.

    Raises
    ------
    ValueError
        For an entry of the wrong shape or two channels of one name.
    """
    if value is None or value == []:
        return ()
    if not isinstance(value, list):
        raise ValueError("inputs.cells is a list of channels, each {channel, files|folder|table}")
    entries = cast("list[object]", value)
    channels = tuple(_channel(entry, index) for index, entry in enumerate(entries))
    names = [channel.name for channel in channels]
    doubled = sorted({name for name in names if names.count(name) > 1})
    if doubled:
        raise ValueError(f"inputs.cells names channel(s) {doubled} twice")
    return channels


def _stem(name: str) -> str:
    lowered = Path(name).name
    for suffix in (*TABLE_SUFFIXES, *MASK_SUFFIXES, ".ome.tif", ".ome.tiff", ".jpg", ".jpeg"):
        if lowered.lower().endswith(suffix):
            return lowered[: -len(suffix)]
    return Path(lowered).stem


def _tokens(name: str) -> list[str]:
    return [token for token in NAME_SEPARATORS.split(_stem(name).lower()) if token]


def _shared(a: list[str], b: list[str]) -> int:
    count = 0
    for left, right in zip(a, b, strict=False):
        if left != right:
            break
        count += 1
    return count


def match_files(files: Sequence[str], section_ids: Sequence[str]) -> dict[str, str]:
    """Each section's file among *files*, matched by name.

    A file belongs to the section whose name shares the longest run of leading
    words with it (words split at ``_``, ``-``, ``.`` and spaces, extensions
    left off), when that run holds every word of the section's name, or all but
    its last (``s01_dapi.tif`` and ``s01_cells.csv``), and no other section
    shares as many.

    Parameters
    ----------
    files
        The candidate files' names.
    section_ids
        The sections' filenames.

    Returns
    -------
    dict
        Section filename -> file name, for the sections matched.

    Raises
    ------
    ValueError
        When two files match one section.
    """
    matched: dict[str, str] = {}
    for name in files:
        words = _tokens(name)
        scores = {sid: _shared(words, _tokens(sid)) for sid in section_ids}
        best = max(scores.values(), default=0)
        if best == 0:
            continue
        winners = [sid for sid, score in scores.items() if score == best]
        sid = winners[0]
        if len(winners) > 1 or best < max(1, len(_tokens(sid)) - 1):
            continue
        if sid in matched:
            raise ValueError(f"{sid} matches two cell files: {matched[sid]} and {name}")
        matched[sid] = name
    return matched


def _resolve(folder: str, path: str) -> Path:
    given = Path(path).expanduser()
    return given if given.is_absolute() else Path(folder) / given


def _read_table(path: Path) -> Any:
    import pandas as pd

    name = path.name.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    separator = "\t" if name.endswith((".tsv", ".tsv.gz")) else ","
    return pd.read_csv(path, sep=separator)


def _table(ws: Workspace, path: Path) -> Any:
    stamp = path.stat()
    key = (str(path), stamp.st_mtime_ns, stamp.st_size)
    held = ws.cell_cache.get(key)
    if held is None:
        held = _read_table(path)
        ws.cell_cache.clear()
        ws.cell_cache[key] = held
    return held


def _columns(channel: CellChannel, present: Sequence[str]) -> tuple[str, str, Units]:
    if channel.columns is not None:
        missing = [name for name in channel.columns if name not in present]
        if missing:
            raise ValueError(f"the table has no column(s) {missing}")
        return channel.columns[0], channel.columns[1], channel.units or "px"
    for x, y, units in COORDINATE_COLUMNS:
        if x in present and y in present:
            return x, y, channel.units or units
    pairs = ", ".join(f"{x}/{y}" for x, y, _units in COORDINATE_COLUMNS)
    raise ValueError(f"the table has none of the coordinate columns {pairs}; name them in columns")


def _read_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        return np.asarray(tifffile.imread(path))
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image)


def mask_centroids(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each label's centroid in a label mask: ``((N, 2) x, y; (N,) label)``."""
    from scipy import ndimage

    plane = np.squeeze(np.asarray(labels))
    if plane.ndim != 2 or not np.issubdtype(plane.dtype, np.integer):
        raise ValueError("a label mask is a 2-D integer image")
    ids = np.unique(plane)
    ids = ids[ids != 0]
    if ids.size == 0:
        return np.zeros((0, 2)), np.zeros(0, dtype=np.int64)
    centres = np.asarray(ndimage.center_of_mass(np.ones_like(plane), plane, ids), np.float64)
    return centres[:, ::-1].copy(), ids.astype(np.int64)


def _transform(channel: CellChannel, folder: str) -> np.ndarray | None:
    given = channel.transform
    if given is None:
        return None
    if isinstance(given, str):
        path = _resolve(folder, given)
        with path.open(encoding="utf-8") as handle:
            sample = handle.read(4096)
            handle.seek(0)
            dialect = csv.Sniffer().sniff(sample, delimiters=", \t")
            rows = [[float(v) for v in row if v.strip()] for row in csv.reader(handle, dialect)]
        return np.asarray(_rows([row for row in rows if row], str(path)), np.float64)
    return np.asarray(given, np.float64)


def _section_file_um(ws: Workspace, section_id: str) -> float | None:
    return ws.calibration(section_id)[0]


def _to_file_px(
    ws: Workspace,
    channel: CellChannel,
    section_id: str,
    xy: np.ndarray,
    units: Units,
    measured_width: int | None,
) -> np.ndarray:
    """*xy* in the channel's coordinates -> the section file's pixels."""
    points = np.asarray(xy, np.float64)
    matrix = _transform(channel, ws.image_folder)
    section_um = _section_file_um(ws, section_id)
    if matrix is not None:
        points = points @ matrix[:2, :2].T + matrix[:2, 2]
    elif units == "um":
        if section_um is None:
            raise ValueError(
                f"channel {channel.name}'s cells are in micrometres and {section_id} has no "
                "pixel size; give inputs.pixel_size_um or a transform"
            )
        return points / section_um
    if channel.pixel_size_um is not None:
        if section_um is None:
            raise ValueError(
                f"channel {channel.name} names its pixel size and {section_id} has none; give "
                "inputs.pixel_size_um"
            )
        return points * (channel.pixel_size_um / section_um)
    if measured_width is not None:
        image, factor = ws.working_source(section_id)
        file_width = image.size[0] * factor
        return points * (file_width / measured_width)
    return points


def channel_files(
    ws: Workspace, channel: CellChannel, section_ids: Sequence[str]
) -> dict[str, Path]:
    """Each section's file of *channel* (a table for the stack maps every section to it)."""
    folder = ws.image_folder
    if channel.files:
        return {sid: _resolve(folder, path) for sid, path in channel.files.items()}
    if channel.table is not None:
        path = _resolve(folder, channel.table)
        return {sid: path for sid in section_ids}
    where = _resolve(folder, channel.folder or ".")
    names = sorted(
        entry.name
        for entry in where.iterdir()
        if entry.is_file() and entry.name.lower().endswith((*TABLE_SUFFIXES, *MASK_SUFFIXES))
    )
    return {sid: where / name for sid, name in match_files(names, section_ids).items()}


def _section_rows(channel: CellChannel, table: Any, section_id: str) -> Any:
    column = channel.section_column
    if channel.table is None or column is None:
        return table
    if column not in table.columns:
        raise ValueError(f"the table has no column {column!r}")
    wanted = channel.sections.get(section_id)
    values = table[column].astype(str)
    if wanted is not None:
        return table[values == wanted]
    stems = sorted(set(values))
    matched = match_files(stems, [section_id])
    if section_id not in matched:
        return table.iloc[0:0]
    return table[values == matched[section_id]]


def section_cells(
    ws: Workspace, channel: CellChannel, section_id: str, section_ids: Sequence[str]
) -> SectionCells | None:
    """*channel*'s cells on one section, in the section file's pixels.

    Parameters
    ----------
    ws
        The job's workspace (the image folder, pixel sizes, working copies).
    channel
        The channel.
    section_id
        The section's filename.
    section_ids
        Every section's filename, to match files by name.

    Returns
    -------
    SectionCells or None
        None when the channel has no file for the section.

    Raises
    ------
    ValueError, OSError
        For a file that cannot be read or does not fit its description.
    """
    path = channel_files(ws, channel, section_ids).get(section_id)
    if path is None:
        return None
    name = path.name.lower()
    if name.endswith(MASK_SUFFIXES) and not name.endswith(TABLE_SUFFIXES):
        labels = _read_mask(path)
        xy, ids = mask_centroids(labels)
        width = int(np.squeeze(labels).shape[1])
        points = _to_file_px(ws, channel, section_id, xy, channel.units or "px", width)
        return SectionCells(channel, section_id, (str(path),), points, ids)
    table = _section_rows(channel, _table(ws, path), section_id)
    x, y, units = _columns(channel, list(table.columns))
    xy = np.stack([table[x].to_numpy(np.float64), table[y].to_numpy(np.float64)], axis=-1).reshape(
        -1, 2
    )
    keep = np.all(np.isfinite(xy), axis=1)
    rows = np.asarray(table.index.to_numpy(), dtype=np.int64)[keep]
    points = _to_file_px(ws, channel, section_id, xy[keep], units, None)
    return SectionCells(channel, section_id, (str(path),), points, rows)


def density_plane(
    cells: SectionCells,
    working_size: tuple[int, int],
    file_px_per_working_px: float,
    file_um_per_px: float | None,
    kernel_um: float = DENSITY.blur_um,
    density: CellDensity = DENSITY,
) -> np.ndarray:
    """The cells' density on the working copy's grid: ``(H, W)`` uint8.

    Parameters
    ----------
    cells
        The section's cells, in its file's pixels.
    working_size
        The working copy's ``(width, height)``.
    file_px_per_working_px
        The working copy's scale.
    file_um_per_px
        The section file's micrometres per pixel; None when unknown.
    kernel_um
        The Gaussian's standard deviation around each cell, micrometres.
    density
        The scaling, and the kernel of a section with no pixel size
        (:class:`CellDensity`).

    Returns
    -------
    numpy.ndarray
        The density image.
    """
    width, height = working_size
    at = (cells.xy_px + 0.5) / file_px_per_working_px - 0.5
    sigma = density.blur_working_px
    if file_um_per_px is not None:
        sigma = kernel_um / (file_um_per_px * file_px_per_working_px)
    grid = Image.grid((height, width), np.eye(3))
    blurred = cell_density(at, grid, max(float(sigma), 0.5))
    held = blurred[blurred > density.floor]
    if held.size == 0:
        return np.zeros((height, width), np.uint8)
    top = float(np.percentile(held, density.top_percentile))
    return np.clip(blurred / max(top, density.floor) * 255.0, 0, 255).astype(np.uint8)


def cell_density(points: np.ndarray, grid: Image, sd: float) -> np.ndarray:
    """The density of cells at *points* ``(n, 2)`` (physical ``(x, y)``) on
    the axis-aligned 2-D *grid*, ``(H, W)`` float64: each cell adds a Gaussian
    of standard deviation *sd* (the grid's units) over the pixels within
    ``2 sd`` of the pixel nearest it (the window clipped to the grid),
    scaled to sum 1 there, row and column apart, as STalign's ``rasterize``
    draws a cell (Clifton et al. 2023). Cells off the grid's reach add
    nothing."""
    from scipy import sparse

    linear = grid.affine[:2, :2]
    if grid.dimension != 2 or grid.physical_dimension != 2 or linear[0, 1] or linear[1, 0]:
        raise ValueError("a cell density is drawn on an axis-aligned 2-D grid")
    held = np.asarray(points, np.float64).reshape(-1, 2)
    held = held[np.all(np.isfinite(held), axis=1)]
    height, width = grid.shape
    factors = []
    for axis, count in ((1, height), (0, width)):
        step = float(linear[axis, axis])
        origin = float(grid.affine[axis, 2])
        reach = math.ceil(2.0 * sd / abs(step))
        at = (held[:, axis] - origin) / step
        centre = np.round(at).astype(np.int64)
        offsets = np.arange(-reach, reach + 1)
        index = centre[:, None] + offsets[None, :]
        inside = (index >= 0) & (index < count)
        kernel = np.where(
            inside, np.exp(-(((index - at[:, None]) * step) ** 2) / (2.0 * sd**2)), 0.0
        )
        total = kernel.sum(1, keepdims=True)
        kernel = np.divide(kernel, total, out=np.zeros_like(kernel), where=total > 0)
        cells = np.repeat(np.arange(len(held)), len(offsets))
        factors.append(
            sparse.csr_matrix(
                (kernel.ravel(), (cells, np.clip(index, 0, count - 1).ravel())),
                shape=(len(held), count),
            )
        )
    rows, cols = factors
    return np.asarray((rows.T @ cols).toarray(), np.float64)


def channel_named(ws: Workspace, name: str) -> CellChannel:
    """The job's cell channel *name*; ``ValueError`` naming the channels for another."""
    for channel in ws.settings.cell_channels:
        if channel.name == name:
            return channel
    named = ", ".join(channel.name for channel in ws.settings.cell_channels) or "none"
    raise ValueError(f"the job has no cell channel {name!r}; its cell channels: {named}")


def cell_plane(
    ws: Workspace, name: str, section_id: str, section_ids: Sequence[str], kernel_um: float
) -> np.ndarray:
    """Cell channel *name*'s density on one section, at the working copy's size (uint8),
    a source of an image made from cells. ``ValueError`` when the channel has no file for
    the section: name the sections that have one."""
    channel = channel_named(ws, name)
    cells = section_cells(ws, channel, section_id, section_ids)
    if cells is None:
        raise ValueError(
            f"cell channel {name!r} has no file for {section_id}; make the image for the "
            "sections that have one"
        )
    image, factor = ws.working_source(section_id)
    return density_plane(cells, image.size, factor, _section_file_um(ws, section_id), kernel_um)


def section_ids_of(state: Stack) -> list[str]:
    """Every section's filename."""
    return [section.id for section in state.slices]


def _string_values(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        held = cast("Mapping[object, object]", value)
        return [text for item in held.values() for text in _string_values(item)]
    if isinstance(value, list | tuple):
        listed = cast("Sequence[object]", value)
        return [text for item in listed for text in _string_values(item)]
    return []


def image_channels(section: Section, name: str, seen: frozenset[str] = frozenset()) -> set[str]:
    """The cell channels section image *name* of *section* was made from: those its
    recipe's ``cells`` weights above zero, and those of every made image its recipe
    blends, in turn."""
    entry = section.images.get(name)
    if entry is None or name in seen:
        return set()
    recipe = entry.source.get("recipe")
    if not isinstance(recipe, Mapping):
        return set()
    held = cast("Mapping[str, object]", recipe)
    found: set[str] = set()
    cells = held.get("cells")
    if isinstance(cells, Mapping):
        weights = cast("Mapping[str, float]", cells)
        found |= {str(channel) for channel, value in weights.items() if value > 0}
    blended = held.get("weights")
    if isinstance(blended, Mapping):
        weights = cast("Mapping[str, float]", blended)
        for source, value in weights.items():
            if value > 0:
                found |= image_channels(section, str(source), seen | {name})
    return found


def fitting_channels(section: Section, channels: Sequence[CellChannel]) -> list[str]:
    """The cell channels a fit of the section's current registration read.

    The section's in-plane transform (``fit_images``) and every step of its
    applied deformation (its settings) record the section images their fits
    read; each of those images is traced to the cell channels it was made from
    (:func:`image_channels`).
    """
    held: list[str] = []
    if section.transform is not None:
        held += _string_values(section.transform.model_dump(mode="json"))
    if section.deformation is not None:
        held += _string_values(section.deformation.model_dump(mode="json"))
    found: set[str] = set()
    for name in dict.fromkeys(held):
        found |= image_channels(section, name)
    return [channel.name for channel in channels if channel.name in found]


__all__ = [
    "COORDINATE_COLUMNS",
    "DENSITY",
    "cell_density",
    "CellChannel",
    "CellDensity",
    "SectionCells",
    "cell_channels",
    "cell_plane",
    "channel_files",
    "channel_named",
    "density_plane",
    "fitting_channels",
    "image_channels",
    "mask_centroids",
    "match_files",
    "section_cells",
    "section_ids_of",
]
