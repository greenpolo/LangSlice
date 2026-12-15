"""One DeepSlice run in LangSlice's process, on the images the call wrote."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.deepslice_fit import alignment, network
from langslice.engines.deepslice_fit.network import Weights

RUN_LOCK = threading.Lock()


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


def fetched_weights(cache_folder: Path) -> Weights:
    """DeepSlice's weight files, fetched on first use (``ENGINE_UNAVAILABLE`` if that fails)."""
    try:
        return network.fetch_weights(cache_folder)
    except (OSError, ValueError) as error:
        raise RefusedError(
            RefusalCode.ENGINE_UNAVAILABLE,
            f"DeepSlice cannot run here: its weights could not be fetched "
            f"into {cache_folder.expanduser()} ({error}). Use another method, or ask the user "
            "to install it.",
        ) from error


def run_deepslice(
    images: Sequence[tuple[str, Path]],
    weights: Weights,
    *,
    order: Sequence[str],
    bad_sections: Sequence[str],
    interval_um: float | None,
    ensemble: bool,
) -> list[Anchored]:
    """Run DeepSlice on *images* (section id and file), in this process.

    *order* is the cutting order, anterior to posterior, listing every image once, or empty for no
    index step; *bad_sections* are left out of the angle vote and spacing fit; *interval_um* is
    DeepSlice's signed ``section_thickness`` (None: its own estimate; given only with *order*).
    Returns each section's final anchoring, in DeepSlice's final order; ``FIT_FAILED`` for a
    failure of DeepSlice or TensorFlow.
    """
    with RUN_LOCK, contextlib.redirect_stdout(io.StringIO()):
        try:
            return _pipeline(images, weights, order, bad_sections, interval_um, ensemble)
        except _failures() as error:
            raise RefusedError(
                RefusalCode.FIT_FAILED, f"DeepSlice: {type(error).__name__}: {error}"
            ) from error
        finally:
            if "tf_keras" in sys.modules:
                fresh_keras_session()


def _failures() -> tuple[type[Exception], ...]:
    """The failures a DeepSlice run raises: the engines' own and TensorFlow's ``OpError``."""
    try:
        hidden_gpus()
        import tensorflow as tf

        op_error = cast("type[Exception]", tf.errors.OpError)
    except ENGINE_FAILURES:
        return ENGINE_FAILURES
    return (*ENGINE_FAILURES, op_error)


def _pipeline(
    images: Sequence[tuple[str, Path]],
    weights: Weights,
    order: Sequence[str],
    bad_sections: Sequence[str],
    interval_um: float | None,
    ensemble: bool,
) -> list[Anchored]:
    """Run DeepSlice's steps in its own pipeline's order (module text)."""
    hidden_gpus()
    fresh_keras_session()
    prediction = network.predict([path for _, path in images], weights, ensemble=ensemble)

    ids = [section for section, _ in images]
    rank = {section: index + 1 for index, section in enumerate(order)}
    numbers = np.array([rank.get(section, 0) for section in ids], np.int64)
    keys = numbers if order else prediction.anchorings[:, 1]
    rows = cast("list[int]", np.argsort(keys, kind="stable").tolist())
    named = set(bad_sections)
    bad = np.array([ids[row] in named for row in rows], np.bool_)
    numbers = numbers[rows]

    anchorings = alignment.propagated(prediction.anchorings[rows], bad)
    if order:
        anchorings = alignment.spaced(anchorings, numbers, bad, thickness_um=interval_um)
    else:
        numbers = np.arange(1, len(rows) + 1)
    return [
        Anchored(
            id=ids[row],
            nr=int(numbers[place]),
            width=prediction.widths[row],
            height=prediction.heights[row],
            anchoring=tuple(cast("list[float]", anchorings[place].tolist())),
        )
        for place, row in enumerate(rows)
    ]


def fresh_keras_session() -> None:
    """Clear Keras's global session, so the next model is built anew.

    DeepSlice loads weights by layer name, and Keras renames the layers of a model rebuilt in the
    same session, so a second model would answer otherwise than the first and raise nothing.
    """
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    from tf_keras.backend import clear_session

    clear_session()


def hidden_gpus() -> None:
    """Import TensorFlow with every GPU hidden from it."""
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    with contextlib.suppress(RuntimeError):
        tf.config.set_visible_devices([], "GPU")
