"""One DeepSlice run in LangSlice's process, on the images the call wrote.

DeepSlice 1.2.8's inference is vendored beside this module (``network.py``,
``alignment.py``; MIT, ``LICENSE``). TensorFlow and ``tf_keras`` are
dependencies of LangSlice, imported when a run starts, never when LangSlice
loads. TensorFlow runs on the CPU (:func:`hidden_gpus`), with
``TF_USE_LEGACY_KERAS=1`` and ``TF_CPP_MIN_LOG_LEVEL=2``, each set unless the
environment sets them. One run at a time in a process (``RUN_LOCK``), in a
fresh Keras session (:func:`fresh_keras_session`).

The run, in the order of DeepSlice's own pipeline: each image's anchoring
(``DSModel.predict``), the table sorted by cutting index when an order is
given and by predicted depth otherwise, the angle vote over the good sections
applied to every section (``propagate_angles``), and with an order the
spacing along it (``enforce_index_spacing``). ``interval_um`` is DeepSlice's
``section_thickness`` in micrometres, signed: positive when the predicted
depth (QuickNII y) grows with the index; None lets DeepSlice estimate it.
"""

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
from langslice.engines._deepslice import alignment, network
from langslice.engines._deepslice.network import Weights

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
    """Return DeepSlice's weight files, fetching them on first use.

    Raises
    ------
    RefusedError
        ``ENGINE_UNAVAILABLE`` when a file cannot be fetched or is not
        DeepSlice's.
    """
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

    *order* is the cutting order, anterior to posterior, listing every image
    once, or empty for no index step; *bad_sections* are left out of the
    angle vote and spacing fit; *interval_um* is DeepSlice's signed
    ``section_thickness`` (None: its own estimate; given only with *order*).
    Returns each section's final anchoring, in DeepSlice's final order.

    Raises
    ------
    RefusedError
        ``FIT_FAILED`` for a failure of DeepSlice or TensorFlow.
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
    """Name what a DeepSlice run raises: the engines' failures and TensorFlow's own errors
    (``tensorflow.errors.OpError``, an ``Exception`` of no other family)."""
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

    Keras keeps every model built in a process in one session and names a
    rebuilt model's layers apart from the earlier ones; DeepSlice loads its
    weights by layer name, so a second model in a process, built without
    this, answers otherwise than the first (by up to 32 atlas voxels on a
    test stack) and raises nothing.
    """
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    from tf_keras.backend import clear_session

    clear_session()


def hidden_gpus() -> None:
    """Import TensorFlow with every GPU hidden from it.

    TensorFlow takes a GPU's whole memory when it sees one, which the fits
    on torch in the same process need; DeepSlice runs on the CPU. Once
    TensorFlow has set up its devices they cannot change: then they were
    set by an earlier run, which hid them.
    """
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    with contextlib.suppress(RuntimeError):
        tf.config.set_visible_devices([], "GPU")
