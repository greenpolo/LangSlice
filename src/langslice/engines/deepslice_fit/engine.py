"""One DeepSlice run in LangSlice's process, through the ``deepslice`` package, on the images the
call wrote."""

from __future__ import annotations

import contextlib
import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.deepslice_fit.weights import fetch
from langslice.runtime.slots import gpu_turn

BUCKET = "https://data-proxy.ebrains.eu/api/v1/buckets/deepslice/weights"
WEIGHTS = (
    (
        "xception_weights_tf_dim_ordering_tf_kernels.h5",
        "c5bf1c05b020c4177164039b854c3ef92b16b73384734647c1f0ad5cf79f6975",
    ),
    ("Allen_Mixed_Best.h5", "da34a5bca0245314a68daff30c1446758c0851b21370ef9797d5288018b08717"),
    (
        "Synthetic_data_final.hdf5",
        "b85b7325158d117b2ac7559495c0b50dfcf3545aa29281a345f9ef1e33542e42",
    ),
)
"""DeepSlice's mouse weight files (the ImageNet Xception, the primary and the secondary network)
and their SHA-256s, as DeepSlice's metadata names them."""
DOWNLOAD_TIMEOUT_S = 600
SPECIES = "mouse"
ANCHORING = ("ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz")


@dataclass(frozen=True)
class Anchored:
    """One section's QuickNII anchoring after DeepSlice's whole pipeline.

    ``nr`` is its number in the final table (the cutting index with an
    order), ``width`` and ``height`` its image's size in pixels, and
    ``anchoring`` nine numbers.
    """

    id: str
    nr: int
    width: int
    height: int
    anchoring: tuple[float, ...]


def fetched_weights() -> None:
    """Put DeepSlice's weight files in the package's own weights folder, where ``DSModel`` reads
    them, each fetched once and checked by its SHA-256 (``ENGINE_UNAVAILABLE`` if that fails).

    DeepSlice's own download writes whatever the server answers and never checks it, so a broken
    download would stay in its folder as a weight file.
    """
    folder = _weights_folder()
    try:
        for name, digest in WEIGHTS:
            fetch(f"{BUCKET}/{name}", digest, folder / name, timeout_s=DOWNLOAD_TIMEOUT_S)
    except (OSError, ValueError) as error:
        raise RefusedError(
            RefusalCode.ENGINE_UNAVAILABLE,
            f"DeepSlice cannot run here: its weights could not be fetched into {folder} "
            f"({error}). Use another method, or ask the user to install it.",
        ) from error


def _weights_folder() -> Path:
    """The folder DeepSlice reads its weights from: ``weights`` in its package's metadata."""
    from DeepSlice.metadata import metadata_loader

    _, metadata = cast("tuple[object, str]", metadata_loader.load_config())
    return Path(metadata) / "weights"


def image_name(index: int, number: int | None) -> str:
    """The file name of the image written for the *index*-th section of a call: with an order, its
    cutting index *number* as DeepSlice reads it (``_s<number>``). DeepSlice finds a bad section
    by a pattern in exactly one file name; :func:`bad_pattern` is that pattern."""
    return f"{bad_pattern(index)}s{number}.png" if number else f"{bad_pattern(index)}.png"


def bad_pattern(index: int) -> str:
    """The pattern that names the *index*-th section's image and no other."""
    return f"image{index:05d}_"


def run_deepslice(
    images: Sequence[tuple[str, Path]],
    *,
    numbered: bool,
    bad_sections: Sequence[str],
    interval_um: float | None,
    ensemble: bool,
) -> list[Anchored]:
    """Run DeepSlice on *images* (section id and file, named by :func:`image_name`), in this
    process, on the GPU when torch sees one.

    *numbered* says the names carry the cutting index, so DeepSlice orders by it and spaces the
    sections along it; *bad_sections* are left out of the angle vote and spacing fit;
    *interval_um* is DeepSlice's signed ``section_thickness`` (None: its own estimate). Returns
    each section's final anchoring, in DeepSlice's final order; ``FIT_FAILED`` for a failure of
    DeepSlice or torch.
    """
    from DeepSlice import DSModel
    from DeepSlice.neural_network.neural_network import get_device

    sections = {path.name: section for section, path in images}
    named = set(bad_sections)
    bad = [bad_pattern(index) for index, (section, _) in enumerate(images) if section in named]
    with contextlib.redirect_stdout(io.StringIO()), gpu_turn(get_device()):
        try:
            model = DSModel(SPECIES)
            model.predict(
                image_list=[str(path) for _, path in images],
                ensemble=ensemble,
                section_numbers=numbered,
            )
            if bad:
                model.set_bad_sections(bad_sections=bad)
            model.propagate_angles()
            if numbered and interval_um is not None:
                model.enforce_index_spacing(section_thickness=float(interval_um))
            elif numbered:
                model.enforce_index_spacing()
        except ENGINE_FAILURES as error:
            raise RefusedError(
                RefusalCode.FIT_FAILED, f"DeepSlice: {type(error).__name__}: {error}"
            ) from error
    table = cast("pd.DataFrame", model.predictions)
    numbers = table["nr"].tolist() if numbered else list(range(1, len(table) + 1))
    return [
        Anchored(
            id=sections[str(row["Filenames"])],
            nr=int(number),
            width=int(row["width"]),
            height=int(row["height"]),
            anchoring=tuple(float(row[key]) for key in ANCHORING),
        )
        for number, row in zip(numbers, table.to_dict("records"), strict=True)
    ]
