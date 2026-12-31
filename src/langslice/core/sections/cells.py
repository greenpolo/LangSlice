"""Cell maps: the cells a host segmented on each section, by channel."""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StringConstraints,
    Tag,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from langslice.core.geometry.image import Image

if TYPE_CHECKING:
    import pandas as pd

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
NAME_SEPARATORS = re.compile(r"[_\-. ]+")


@dataclass(frozen=True)
class CellDensity:
    """Each cell adds a Gaussian of SD ``blur_um`` (``blur_working_px`` working pixels with no
    pixel size; STalign's own kernel is 60 um); the sum over its ``top_percentile`` of the pixels
    above ``floor`` is 255."""

    blur_um: float = 60.0
    blur_working_px: float = 2.0
    top_percentile: float = 99.9
    floor: float = 1e-6


DENSITY = CellDensity()
Matrix = tuple[tuple[float, float, float], ...]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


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


class _Cells(BaseModel):
    """A cell channel: ``channel`` names it, ``marker`` says what it marks; ``columns`` are its
    ``(x, y)`` columns (None: the first of :data:`COORDINATE_COLUMNS` there), in ``units`` (None:
    the columns' own) on an image of ``pixel_size_um`` (None: the section file's); ``transform``
    a 3x3 affine of ``[x, y, 1]`` rows, or a file holding one."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    name: Text = Field(alias="channel")
    marker: Text | None = None
    columns: tuple[Text, Text] | None = None
    units: Units | None = None
    pixel_size_um: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    transform: Matrix | Text | None = None

    @model_validator(mode="before")
    @classmethod
    def _given(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        given: dict[object, object] = dict(value)
        return {key: held for key, held in given.items() if held is not None and held != {}}

    @field_validator("name")
    @classmethod
    def _named(cls, name: str) -> str:
        if not CHANNEL_PATTERN.match(name):
            raise ValueError("is 1-26 letters, digits, '_' or '-', starting with a letter or digit")
        return name

    @field_validator("transform", mode="before")
    @classmethod
    def _matrix(cls, value: object) -> object:
        return value if value is None or isinstance(value, str) else _rows(value, "transform")

    def words(self) -> str:
        """The channel as a reply names it: its name and marker."""
        return f"{self.name} ({self.marker})" if self.marker else self.name


class FilesCells(_Cells):
    """Cells from one file per section: ``files`` maps a section filename to its file."""

    files: dict[str, Text]


class FolderCells(_Cells):
    """Cells from the files of ``folder``, matched to sections by name."""

    folder: Text


class TableCells(_Cells):
    """Cells from one table: ``section_column`` names each row's section, ``sections`` maps a
    section filename to its value there (else matched by the filename's stem); without
    ``section_column`` every row is every section's."""

    table: Text
    section_column: Text | None = None
    sections: dict[str, Text] = Field(default_factory=dict[str, Text])


CellChannel = FilesCells | FolderCells | TableCells


def _source(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    entry: dict[object, object] = dict(value)
    given = [key for key in ("files", "folder", "table") if entry.get(key)]
    return given[0] if len(given) == 1 else None


_CHANNELS: TypeAdapter[list[CellChannel]] = TypeAdapter(
    list[
        Annotated[
            Annotated[FilesCells, Tag("files")]
            | Annotated[FolderCells, Tag("folder")]
            | Annotated[TableCells, Tag("table")],
            Discriminator(
                _source,
                custom_error_type="cells_source",
                custom_error_message="names its cells by one of files, folder or table",
            ),
        ]
    ]
)


def cell_channels(value: object) -> tuple[CellChannel, ...]:
    """Read ``inputs.cells`` (empty: no cells); ``ValueError`` for a bad or repeated channel."""
    try:
        channels = tuple(_CHANNELS.validate_python([] if value is None else value))
    except ValidationError as exc:
        problem = exc.errors()[0]
        loc = problem["loc"]
        place = "".join([f"[{part}]" for part in loc[:1]] + [f".{part}" for part in loc[2:]])
        raise ValueError(f"inputs.cells{place}: {problem['msg']}") from None
    names = [channel.name for channel in channels]
    doubled = sorted({name for name in names if names.count(name) > 1})
    if doubled:
        raise ValueError(f"inputs.cells names channel(s) {doubled} twice")
    return channels


@dataclass(frozen=True)
class SectionCells:
    """One channel's cells on one section: ``xy_px`` ``(N, 2)`` in the section file's pixels,
    ``rows`` ``(N,)`` each cell's row in its table (a mask's label)."""

    channel: CellChannel
    section_id: str
    files: tuple[str, ...]
    xy_px: np.ndarray
    rows: np.ndarray

    @property
    def count(self) -> int:
        """How many cells the section holds."""
        return len(self.xy_px)


def _tokens(name: str) -> list[str]:
    base = Path(name).name
    endings = (*TABLE_SUFFIXES, *MASK_SUFFIXES, ".ome.tif", ".ome.tiff", ".jpg", ".jpeg")
    found = next((end for end in endings if base.lower().endswith(end)), None)
    stem = base[: -len(found)] if found else Path(base).stem
    return [token for token in NAME_SEPARATORS.split(stem.lower()) if token]


def _shared(a: list[str], b: list[str]) -> int:
    count = 0
    for left, right in zip(a, b, strict=False):
        if left != right:
            break
        count += 1
    return count


def match_files(files: Sequence[str], section_ids: Sequence[str]) -> dict[str, str]:
    """Each section's file of *files*: the one sharing the most leading words with it, and all
    but at most one of the section's own."""
    matched: dict[str, str] = {}
    for name in files:
        words = _tokens(name)
        scores = {sid: _shared(words, _tokens(sid)) for sid in section_ids}
        best = max(scores.values(), default=0)
        winners = [sid for sid, score in scores.items() if score == best]
        if best == 0 or len(winners) > 1 or best < max(1, len(_tokens(winners[0])) - 1):
            continue
        if winners[0] in matched:
            raise ValueError(
                f"{winners[0]} matches two cell files: {matched[winners[0]]} and {name}"
            )
        matched[winners[0]] = name
    return matched


def _resolve(folder: str, path: str) -> Path:
    given = Path(path).expanduser()
    return given if given.is_absolute() else Path(folder) / given


def _table(ws: Workspace, path: Path) -> pd.DataFrame:
    import pandas as pd

    stamp = path.stat()
    key = (str(path), stamp.st_mtime_ns, stamp.st_size)
    held = ws.cell_cache.get(key)
    if held is None:
        name = path.name.lower()
        if name.endswith(".parquet"):
            held = pd.read_parquet(path)
        else:
            held = pd.read_csv(path, sep="\t" if name.endswith((".tsv", ".tsv.gz")) else ",")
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
    from PIL import Image as Picture

    with Picture.open(path) as image:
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
    if given is None or not isinstance(given, str):
        return None if given is None else np.asarray(given, np.float64)
    path = _resolve(folder, given)
    with path.open(encoding="utf-8") as handle:
        dialect = csv.Sniffer().sniff(handle.read(4096), delimiters=", \t")
        handle.seek(0)
        rows = [[float(v) for v in row if v.strip()] for row in csv.reader(handle, dialect)]
    return np.asarray(_rows([row for row in rows if row], str(path)), np.float64)


def _to_file_px(
    ws: Workspace,
    channel: CellChannel,
    section_id: str,
    xy: np.ndarray,
    units: Units,
    mask_width: int | None,
) -> np.ndarray:
    """*xy* in the channel's coordinates (on a label mask *mask_width* wide) as the section
    file's pixels."""
    points = np.asarray(xy, np.float64)
    matrix = _transform(channel, ws.image_folder)
    section_um = ws.calibration(section_id)[0]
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
    if mask_width is not None:
        size, factor = ws.working_size(section_id)
        return points * (size[0] * factor / mask_width)
    return points


def channel_files(
    ws: Workspace, channel: CellChannel, section_ids: Sequence[str]
) -> dict[str, Path]:
    """Each section's file of *channel* (a table for the stack maps every section to it)."""
    folder = ws.image_folder
    match channel:
        case FilesCells(files=files):
            return {sid: _resolve(folder, path) for sid, path in files.items()}
        case TableCells(table=table):
            return dict.fromkeys(section_ids, _resolve(folder, table))
        case FolderCells(folder=named):
            where = _resolve(folder, named)
    names = sorted(
        entry.name
        for entry in where.iterdir()
        if entry.is_file() and entry.name.lower().endswith((*TABLE_SUFFIXES, *MASK_SUFFIXES))
    )
    return {sid: where / name for sid, name in match_files(names, section_ids).items()}


def _section_rows(channel: CellChannel, table: pd.DataFrame, section_id: str) -> pd.DataFrame:
    if not isinstance(channel, TableCells) or channel.section_column is None:
        return table
    column = channel.section_column
    if column not in table.columns:
        raise ValueError(f"the table has no column {column!r}")
    values = table[column].astype(str)
    wanted = channel.sections.get(section_id)
    if wanted is None:
        wanted = match_files(sorted(set(values)), [section_id]).get(section_id)
    return table.iloc[0:0] if wanted is None else table.loc[values == wanted]


def section_cells(
    ws: Workspace, channel: CellChannel, section_id: str, section_ids: Sequence[str]
) -> SectionCells | None:
    """*channel*'s cells on one section in the section file's pixels (*section_ids* every
    section's filename, to match files by name); None when it has no file for the section,
    ``ValueError`` or ``OSError`` for a file that does not read as described."""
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
    columns = [table[x].to_numpy(np.float64), table[y].to_numpy(np.float64)]
    xy = np.stack(columns, -1).reshape(-1, 2)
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
) -> np.ndarray:
    """The cells' density on the working copy's grid: ``(H, W)`` uint8."""
    width, height = working_size
    at = (cells.xy_px + 0.5) / file_px_per_working_px - 0.5
    sigma = DENSITY.blur_working_px
    if file_um_per_px is not None:
        sigma = kernel_um / (file_um_per_px * file_px_per_working_px)
    blurred = cell_density(at, Image.grid((height, width), np.eye(3)), max(float(sigma), 0.5))
    held = blurred[blurred > DENSITY.floor]
    if held.size == 0:
        return np.zeros((height, width), np.uint8)
    top = float(np.percentile(held, DENSITY.top_percentile))
    return np.clip(blurred / max(top, DENSITY.floor) * 255.0, 0, 255).astype(np.uint8)


def cell_density(points: np.ndarray, grid: Image, sd: float) -> np.ndarray:
    """``(H, W)`` density of cells at *points* ``(n, 2)`` on a 2-D *grid*, as in STalign."""
    from scipy import sparse

    linear = grid.affine[:2, :2]
    if grid.dimension != 2 or grid.physical_dimension != 2 or linear[0, 1] or linear[1, 0]:
        raise ValueError("a cell density is drawn on an axis-aligned 2-D grid")
    held = np.asarray(points, np.float64).reshape(-1, 2)
    held = held[np.all(np.isfinite(held), axis=1)]
    height, width = grid.shape
    factors: list[sparse.csr_matrix] = []
    for axis, count in ((1, height), (0, width)):
        step = float(linear[axis, axis])
        at = (held[:, axis] - float(grid.affine[axis, 2])) / step
        reach = math.ceil(2.0 * sd / abs(step))
        offsets = np.arange(-reach, reach + 1)
        index = np.round(at).astype(np.int64)[:, None] + offsets[None, :]
        inside = (index >= 0) & (index < count)
        kernel = np.where(
            inside, np.exp(-(((index - at[:, None]) * step) ** 2) / (2.0 * sd**2)), 0.0
        )
        total = kernel.sum(1, keepdims=True)
        kernel = np.divide(kernel, total, out=np.zeros_like(kernel), where=total > 0)
        cells = np.repeat(np.arange(len(held)), len(offsets))
        where = (cells, np.clip(index, 0, count - 1).ravel())
        factors.append(sparse.csr_matrix((kernel.ravel(), where), shape=(len(held), count)))
    rows, cols = factors
    return np.asarray((rows.T @ cols).toarray(), np.float64)


def cell_plane(
    ws: Workspace, name: str, section_id: str, section_ids: Sequence[str], kernel_um: float
) -> np.ndarray:
    """Cell channel *name*'s density on one section, uint8 at the working copy's size;
    ``ValueError`` for a channel the job lacks or one with no file for the section."""
    found = [channel for channel in ws.settings.cell_channels if channel.name == name]
    if not found:
        named = ", ".join(channel.name for channel in ws.settings.cell_channels) or "none"
        raise ValueError(f"the job has no cell channel {name!r}; its cell channels: {named}")
    cells = section_cells(ws, found[0], section_id, section_ids)
    if cells is None:
        raise ValueError(
            f"cell channel {name!r} has no file for {section_id}; draw it on a section that has one"
        )
    size, factor = ws.working_size(section_id)
    return density_plane(cells, size, factor, ws.calibration(section_id)[0], kernel_um)
