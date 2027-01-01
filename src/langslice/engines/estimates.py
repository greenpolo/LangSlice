"""What a ``register`` call will cost here, said before it runs: a short trial of the method on
its first section, kept in ``~/.cache/langslice/estimates.json`` for like calls."""

from __future__ import annotations

import contextvars
import dataclasses
import hashlib
import math
import os
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

from langslice.core.refusal import RefusedError
from langslice.runtime import executor
from langslice.runtime.executor import Peak
from langslice.runtime.files import replace_file
from langslice.runtime.machine import GIB, free_memory_gib

SWITCH_VARIABLE = "LANGSLICE_ESTIMATES"
ITERATION_KEYS = ("iterations", "MaximumNumberOfIterations")


@dataclass(frozen=True)
class EstimateRules:
    """A trial: a warm-up, then *first_fraction* of the iterations doubling until two lengths
    differ by *least_difference_s* or reach *most_fraction*, then the call's fits side by side
    within *most_side_s*. Past *longest_s* a call is warned of; a kept trial serves calls within
    *pixel_ratio* and *iteration_ratio*, the newest *keep* kept."""

    first_fraction: float = 0.005
    most_fraction: float = 0.32
    least_difference_s: float = 0.5
    most_side_s: float = 30.0
    longest_s: float = 3600.0
    pixel_ratio: float = 1.5
    iteration_ratio: float = 2.0
    keep: int = 200


RULES = EstimateRules()


def switched_on() -> bool:
    """Whether ``register`` estimates each call (``LANGSLICE_ESTIMATES=off`` stops it)."""
    return os.environ.get(SWITCH_VARIABLE, "on").strip().lower() not in ("off", "0", "false")


def duration(seconds: float) -> str:
    """*seconds* in the unit a person reads it in."""
    if seconds < 90:
        return f"{seconds:.0f} s" if seconds >= 10 else f"{seconds:.1f} s"
    return f"{seconds / 60:.0f} min" if seconds < 90 * 60 else f"{seconds / 3600:.1f} h"


@dataclass(frozen=True)
class FitEstimate:
    """A call's cost: *fit_s* one fit alone, *call_s* the call, the memory a fit adds."""

    engine: str
    fits: int
    side: int
    fit_s: float
    call_s: float
    ram_gib: float
    gpu_gib: float
    free_ram_gib: float | None
    source: Literal["a trial", "an earlier trial"]

    def said(self) -> str:
        """The line a call says before it runs, with its warnings."""
        each = f"{duration(self.fit_s)} a fit"
        each = f"{self.side} at once, {each} alone" if self.side > 1 else each
        gpu = f" and {self.gpu_gib:.1f} GB of GPU memory" if self.gpu_gib else ""
        free = "" if self.free_ram_gib is None else f", {self.free_ram_gib:.0f} GB free"
        line = (
            f"[{self.engine}] {self.fits} fit{'' if self.fits == 1 else 's'}: about "
            f"{duration(self.call_s)} ({each}); a fit adds at most {self.ram_gib:.1f} GB of RAM"
            f"{gpu}{free} (from {self.source})"
        )
        if self.call_s > RULES.longest_s:
            line += (
                f". That is more than {duration(RULES.longest_s)}: fewer sections, fewer "
                "iterations or a faster method take less"
            )
        if self.free_ram_gib is not None and self.ram_gib > self.free_ram_gib:
            line += (
                ". One fit needs more RAM than the computer has free: a smaller fixed image or a "
                "lighter method needs less"
            )
        return line

    def facts(self) -> dict[str, JsonValue]:
        """The estimate's numbers, for the job's ``work_start`` event."""
        return {
            "estimate_s": round(self.call_s, 1),
            "estimate_fit_s": round(self.fit_s, 2),
            "estimate_side": self.side,
            "estimate_ram_gib": round(self.ram_gib, 2),
            "estimate_gpu_gib": round(self.gpu_gib, 2),
        }


class _Trial(BaseModel):
    """A kept trial: a fit's fixed cost, its iterations' share and their *slowdown* side by side."""

    model_config = ConfigDict(frozen=True)

    key: str
    pixels: int
    iterations: int
    side: int
    fixed_s: float
    iterations_s: float
    slowdown: float
    ram_bytes: int
    gpu_bytes: int
    at: float


_KEPT = TypeAdapter(list[_Trial])
_ITERATIONS: TypeAdapter[int | tuple[int, ...]] = TypeAdapter(int | tuple[int, ...])


def _counts(method: object) -> tuple[int, ...]:
    """A dataclass method's iterations a level; () without them or with them in its settings."""
    if not dataclasses.is_dataclass(method) or isinstance(method, type):
        return ()
    given: object = getattr(method, "parameters", None) or getattr(method, "options", None)
    if isinstance(given, Mapping) and any(key in given for key in ITERATION_KEYS):
        return ()
    try:
        value = _ITERATIONS.validate_python(getattr(method, "iterations", None), strict=True)
    except ValidationError:
        return ()
    counts = (value,) if isinstance(value, int) else value
    return counts if sum(counts) else ()


def _shortened(method: object, fraction: float) -> object:
    """*method* with each level's iterations cut to *fraction*, at least one."""
    if not dataclasses.is_dataclass(method) or isinstance(method, type):
        return method
    value: object = getattr(method, "iterations", None)
    cut = [max(1, round(count * fraction)) for count in _counts(method)]
    return dataclasses.replace(
        method, iterations=tuple(cut) if isinstance(value, tuple) else cut[0]
    )


def _store() -> Path:
    return Path.home() / ".cache" / "langslice" / "estimates.json"


def _read() -> list[_Trial]:
    try:
        return _KEPT.validate_json(_store().read_bytes())
    except (OSError, ValidationError):
        return []


def _keep(trial: _Trial) -> None:
    """Keep *trial* with the newest others; a store that cannot be written stays as it is."""
    path = _store()
    newest = sorted([*_read(), trial], key=lambda one: one.at, reverse=True)[: RULES.keep]
    written = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        written.write_bytes(_KEPT.dump_json(newest))
        replace_file(written, path)
    except OSError:
        return


def _together(run: Callable[[Any], object], short: object, side: int) -> float:
    """The seconds *side* runs of ``run(short)`` take side by side on threads."""
    begun = time.perf_counter()
    with ThreadPoolExecutor(side, thread_name_prefix="trial") as pool:
        futures = [pool.submit(contextvars.copy_context().run, run, short) for _ in range(side)]
    for future in futures:
        future.result()
    return time.perf_counter() - begun


def _line(fractions: list[float], times: list[float]) -> tuple[float, float]:
    """The least-squares line through *times* over *fractions*: its seconds at none, and its
    seconds a whole run adds; a line that falls is flat at the mean."""
    mean_f, mean_t = sum(fractions) / len(fractions), sum(times) / len(times)
    spread = sum((f - mean_f) ** 2 for f in fractions)
    rise = sum((f - mean_f) * (t - mean_t) for f, t in zip(fractions, times, strict=True))
    slope = rise / spread if spread > 0 else 0.0
    return (max(0.0, mean_t - mean_f * slope), slope) if slope > 0 else (mean_t, 0.0)


def _trial(method: object, run: Callable[[Any], object], pixels: int, side: int) -> _Trial:
    """Run :data:`RULES`' trial of *method* with ``run(short)``."""
    full = sum(_counts(method))
    warm_up = _shortened(method, 0.0)
    run(warm_up)
    fractions: list[float] = []
    times: list[float] = []
    cuts: list[object] = []
    peak = Peak()
    fraction = RULES.first_fraction
    while True:
        short = _shortened(method, fraction)
        done = sum(_counts(short)) / full
        if not fractions or done > fractions[-1]:
            begun = time.perf_counter()
            with executor.measured() as peaks:
                run(short)
            times.append(time.perf_counter() - begun)
            fractions.append(done)
            cuts.append(short)
            added = sum(peaks, Peak())
            peak = Peak(max(peak.ram_bytes, added.ram_bytes), max(peak.gpu_bytes, added.gpu_bytes))
            apart = len(times) > 1 and times[-1] - times[-2] >= RULES.least_difference_s
            if apart or fraction >= RULES.most_fraction:
                break
        elif fraction >= 1:
            break
        fraction *= 2
    fixed_s, iterations_s = _line(fractions, times)
    within = [i for i, alone in enumerate(times) if alone * side <= RULES.most_side_s]
    slowdown = 1.0 if side == 1 else float(side)
    if side > 1 and within:
        _together(run, warm_up, side)
        alone = times[within[-1]]
        beside = _together(run, cuts[within[-1]], side)
        share = alone - fixed_s
        slowed = (beside - fixed_s) / share if share > 0.05 * alone else beside / alone
        slowdown = min(float(side), max(1.0, beside / alone, slowed))
    return _Trial(
        key="",
        pixels=pixels,
        iterations=full,
        side=side,
        fixed_s=fixed_s,
        iterations_s=iterations_s,
        slowdown=slowdown,
        ram_bytes=peak.ram_bytes,
        gpu_bytes=peak.gpu_bytes,
        at=time.time(),
    )


def estimate(
    engine: str,
    method: object,
    run: Callable[[Any], object],
    *,
    pixels: int,
    fits: int,
    at_once: int,
    on_gpu: bool,
) -> FitEstimate | None:
    """The cost of *fits* fits of *method* on fixed images of *pixels*, *at_once* side by side,
    from a kept trial or one run now with ``run(short)`` (a fit of the first section); None for
    a method with no iterations to cut, or a trial refused. A trial serves only calls whose fits
    run where its did (*on_gpu*): a CPU fit of the same settings takes ten times a GPU's."""
    from langslice import __version__

    full = sum(_counts(method))
    if not full or pixels <= 0:
        return None
    kind = type(method)
    where = "gpu" if on_gpu else "cpu"
    text = (
        f"{__version__}|{where}|{kind.__module__}.{kind.__qualname__}|{_shortened(method, 0.0)!r}"
    )
    key = hashlib.sha256(text.encode()).hexdigest()[:24]
    near = [
        one
        for one in _read()
        if one.key == key
        and abs(math.log(pixels / one.pixels)) <= math.log(RULES.pixel_ratio)
        and abs(math.log(full / one.iterations)) <= math.log(RULES.iteration_ratio)
    ]
    kept = min(near, key=lambda one: abs(math.log(pixels / one.pixels)), default=None)
    side = max(1, min(at_once, fits))
    if kept is None:
        try:
            kept = _trial(method, run, pixels, side).model_copy(update={"key": key})
        except RefusedError:
            return None
        _keep(kept)
    size = pixels / kept.pixels
    share = kept.iterations_s * full / kept.iterations
    slowdown = float(side)
    if kept.side > 1:
        slowdown = 1.0 + (kept.slowdown - 1.0) * (side - 1) / (kept.side - 1)
    turn_s = (kept.fixed_s * (1.0 if share > 0 else slowdown) + share * slowdown) * size
    return FitEstimate(
        engine=engine,
        fits=fits,
        side=side,
        fit_s=(kept.fixed_s + share) * size,
        call_s=math.ceil(fits / side) * turn_s,
        ram_gib=kept.ram_bytes * size / GIB,
        gpu_gib=kept.gpu_bytes * size / GIB,
        free_ram_gib=free_memory_gib(),
        source="an earlier trial" if near else "a trial",
    )
