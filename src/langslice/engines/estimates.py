"""How long a fit call will take on this computer and how much memory a fit adds, known before
the call starts.

A trial runs the method on the call's first candidate twice, with its iterations cut to two short
lengths, and times both: the difference is the iterations' share, the rest is the part every fit
pays once (reading the images, building the pyramid, starting the GPU). A fit's time is that
fixed part plus the iterations' share scaled to all of them. The trial also measures the memory a
fit adds: the process's RAM and PyTorch's GPU memory, wherever the fit runs. Each trial is kept
on this computer, so a later call of the same method and settings on images of about the same
size starts at once.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.runtime import executor
from langslice.runtime.files import replace_file
from langslice.runtime.machine import GIB, free_memory_gib
from langslice.runtime.peaks import Peak

ITERATION_KEYS = ("iterations", "MaximumNumberOfIterations")
SWITCH_VARIABLE = "LANGSLICE_ESTIMATES"


@dataclass(frozen=True)
class EstimateRules:
    """How a call is estimated and when it is stopped before it starts.

    A trial runs the method once at *warm_up_fraction* of its iterations (one a level), so what
    only a first call pays (loading code and models, starting the GPU) stays out of the times.
    It then runs at *first_fraction* and on at twice the last (as many times as it takes to run
    more iterations than the last), timed, until the last two lengths differ by
    *least_difference_s* (the iterations' share stands out of the timing's noise), one reaches
    *most_fraction*, or the last shows that a whole fit takes under *short_fit_s* (a length's
    time over its fraction is the most a fit can take).

    A call whose estimate passes *longest_s*, or one of whose fits would need more RAM than the
    computer has free, is refused before any fit runs, unless it runs inside
    :func:`allow_long_fits`. A kept trial serves a later call whose fixed image has at most
    *pixel_ratio* times more or fewer pixels, its time and memory scaled by the pixels. The
    newest *keep* trials and calls are kept on this computer.
    """

    warm_up_fraction: float = 0.0
    first_fraction: float = 0.005
    most_fraction: float = 0.32
    least_difference_s: float = 1.0
    short_fit_s: float = 60.0
    longest_s: float = 3600.0
    pixel_ratio: float = 1.5
    keep: int = 200


RULES = EstimateRules()


def switched_on() -> bool:
    """Whether :func:`~langslice.engines.register` estimates each call before it runs
    (``LANGSLICE_ESTIMATES=off`` stops it; :func:`~langslice.engines.estimate` still does)."""
    return os.environ.get(SWITCH_VARIABLE, "on").strip().lower() not in ("off", "0", "false")


_ALLOWED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "langslice_long_fits", default=False
)


@contextlib.contextmanager
def allow_long_fits() -> Generator[None, None, None]:
    """Inside the block, a fit call whose estimate passes :data:`RULES`' limits runs anyway."""
    token = _ALLOWED.set(True)
    try:
        yield
    finally:
        _ALLOWED.reset(token)


@dataclass(frozen=True)
class FitEstimate:
    """What a fit call will cost on this computer.

    *fit_s* is one fit, *fastest_s* the call with *at_once* fits side by side as fast as one
    alone, *total_s* the call with one fit after another (its most). *ram_gib* and *gpu_gib* are
    what one fit adds at most (None when no trial measured them); *free_ram_gib* what the
    computer had free (None when it does not say). *source* says where the time came from:
    ``a trial`` run for this call, ``an earlier trial`` or ``earlier fits`` of the same method
    and settings on this computer.
    """

    engine: str
    fits: int
    at_once: int
    fit_s: float
    ram_gib: float | None
    gpu_gib: float | None
    free_ram_gib: float | None
    source: str

    @property
    def side_by_side(self) -> int:
        """The fits that run together."""
        return max(1, min(self.at_once, self.fits))

    @property
    def fastest_s(self) -> float:
        return math.ceil(self.fits / self.side_by_side) * self.fit_s

    @property
    def total_s(self) -> float:
        return self.fits * self.fit_s

    def words(self) -> str:
        """The estimate as one line."""
        fits = f"{self.fits} fit{'' if self.fits == 1 else 's'}"
        if self.side_by_side > 1:
            took = (
                f"{duration(self.fastest_s)} to {duration(self.total_s)} "
                f"({self.side_by_side} at once, {duration(self.fit_s)} a fit)"
            )
        else:
            took = f"{duration(self.total_s)} ({duration(self.fit_s)} a fit)"
        if self.ram_gib is None:
            memory = "memory not measured"
        else:
            memory = f"a fit adds at most {self.ram_gib:.1f} GB of RAM"
            if self.gpu_gib:
                memory += f" and {self.gpu_gib:.1f} GB of GPU memory"
        free = "" if self.free_ram_gib is None else f", {self.free_ram_gib:.0f} GB free"
        return f"[{self.engine}] {fits}: about {took}; {memory}{free} (from {self.source})"

    def facts(self) -> dict[str, Any]:
        """The estimate's numbers, for a refusal and the job's events."""
        return {
            "estimate_s": round(self.fastest_s, 1),
            "estimate_most_s": round(self.total_s, 1),
            "estimate_fit_s": round(self.fit_s, 2),
            "estimate_ram_gib": None if self.ram_gib is None else round(self.ram_gib, 2),
            "estimate_gpu_gib": None if self.gpu_gib is None else round(self.gpu_gib, 2),
        }


def duration(seconds: float) -> str:
    """*seconds* in the unit a person reads it in."""
    if seconds < 90:
        return f"{seconds:.0f} s" if seconds >= 10 else f"{seconds:.1f} s"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _scaled(value: Any, fraction: float) -> Any:
    """An iteration count, or a sequence of them, cut to *fraction*, at least one each."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return max(1, round(value * fraction))
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, int) for v in value):
        return type(value)(max(1, round(v * fraction)) for v in value)
    if isinstance(value, str) and value.strip().isdigit():
        return str(max(1, round(int(value) * fraction)))
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, str) for v in value):
        return type(value)(_scaled(v, fraction) for v in value)
    return value


def _iterations(method: Any) -> int:
    """The iterations *method* runs in all, by its ``iterations`` field (0 without one)."""
    value = getattr(method, "iterations", None)
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, int) for v in value):
        return sum(value)
    return 0


def _settings(given: Mapping[str, Any], fraction: float) -> dict[str, Any]:
    return {
        key: _scaled(value, fraction) if key in ITERATION_KEYS else value
        for key, value in given.items()
    }


def shortened(method: Any, fraction: float) -> Any | None:
    """A copy of *method* with its iterations cut to *fraction* (at least one at each level), the
    ``iterations`` given in its ``options`` or ``parameters`` too; None when it is not a
    dataclass with an ``iterations`` field."""
    if not dataclasses.is_dataclass(method) or isinstance(method, type) or not _iterations(method):
        return None
    names = {field.name for field in dataclasses.fields(method)}
    changes: dict[str, Any] = {"iterations": _scaled(getattr(method, "iterations", None), fraction)}
    for name in ("options", "parameters"):
        given = getattr(method, name, None) if name in names else None
        if isinstance(given, Mapping):
            changes[name] = _settings(given, fraction)
    return dataclasses.replace(method, **changes)


def _without_iterations(method: Any) -> str:
    """*method*'s settings but its iterations, as text (a field its repr leaves out stays out)."""
    if not dataclasses.is_dataclass(method) or isinstance(method, type):
        return repr(method)
    held = {}
    for field in dataclasses.fields(method):
        if field.name == "iterations" or not field.repr:
            continue
        value = getattr(method, field.name)
        if isinstance(value, Mapping):
            value = {k: v for k, v in value.items() if k not in ITERATION_KEYS}
        held[field.name] = repr(value)
    return repr(sorted(held.items()))


def _key(method: Any) -> str:
    from langslice import __version__

    kind = f"{type(method).__module__}.{type(method).__qualname__}"
    text = f"{__version__}|{kind}|{_without_iterations(method)}"
    return hashlib.sha256(text.encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Planned:
    """A call to estimate: *engine* names it, *key* is its method and settings but the
    iterations, *iterations* the method's in all (0 without an ``iterations`` field), *pixels*
    the first candidate's fixed image, *fits* the candidates and *at_once* the fits side by
    side."""

    engine: str
    key: str
    iterations: int
    pixels: int
    fits: int
    at_once: int


def planned(engine: str, method: Any, *, pixels: int, fits: int, at_once: int) -> Planned:
    """The :class:`Planned` call of *fits* fits of *method* on fixed images of *pixels*."""
    return Planned(engine, _key(method), _iterations(method), pixels, fits, at_once)


@dataclass(frozen=True)
class _Fit:
    """A fit's cost as this computer keeps it: *fixed_s* paid once a fit, *iterations_s* its
    iterations' share at *iterations*, *peak* the memory it added (None when not measured), on a
    fixed image of *pixels*. *observed* is a call's real fits timed, early stops and fits side
    by side included, rather than a trial."""

    fixed_s: float
    iterations_s: float
    iterations: int
    peak: Peak | None
    pixels: int
    observed: bool

    def entry(self) -> dict[str, Any]:
        return {
            "fixed_s": self.fixed_s,
            "iterations_s": self.iterations_s,
            "iterations": self.iterations,
            "ram_bytes": None if self.peak is None else self.peak.ram_bytes,
            "gpu_bytes": None if self.peak is None else self.peak.gpu_bytes,
            "pixels": self.pixels,
            "observed": self.observed,
            "at": time.time(),
        }

    @classmethod
    def read(cls, entry: Mapping[str, Any]) -> _Fit | None:
        try:
            ram, gpu = entry.get("ram_bytes"), entry.get("gpu_bytes")
            return cls(
                float(entry["fixed_s"]),
                float(entry["iterations_s"]),
                int(entry["iterations"]),
                None if ram is None or gpu is None else Peak(int(ram), int(gpu)),
                int(entry["pixels"]),
                bool(entry["observed"]),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def spread(self, pixels: int) -> float:
        """How far *pixels* is from this fit's, as the log of their ratio."""
        if self.pixels <= 0 or pixels <= 0:
            return math.inf
        return abs(math.log(pixels / self.pixels))

    def seconds(self, plan: Planned) -> float:
        """This fit's time scaled to *plan*'s pixels and iterations."""
        ratio = plan.iterations / self.iterations if plan.iterations and self.iterations else 1.0
        return (self.fixed_s + self.iterations_s * ratio) * plan.pixels / self.pixels

    def memory(self, plan: Planned) -> Peak | None:
        if self.peak is None:
            return None
        ratio = plan.pixels / self.pixels
        return Peak(round(self.peak.ram_bytes * ratio), round(self.peak.gpu_bytes * ratio))


def split_trials(fractions: Sequence[float], times: Sequence[float]) -> tuple[float, float]:
    """A fit's fixed part and its iterations' share at full length: the least-squares line
    through trials that ran *fractions* of its iterations in *times*. Where the line does not
    rise, the iterations are too quick to tell from the fixed part, and a fit takes about what
    the trials took."""
    count = len(fractions)
    mean_f, mean_t = sum(fractions) / count, sum(times) / count
    spread = sum((f - mean_f) ** 2 for f in fractions)
    rise = sum((f - mean_f) * (t - mean_t) for f, t in zip(fractions, times, strict=True))
    per_fraction = rise / spread if spread > 0 else 0.0
    if per_fraction <= 0:
        return mean_t, 0.0
    return max(0.0, mean_t - mean_f * per_fraction), per_fraction


def trial(run: Callable[[Any], object], method: Any, pixels: int) -> _Fit | None:
    """Run ``run(short)`` with *method* cut to :data:`RULES`' trial lengths and measure a fit at
    full length; None when *method* has no iterations to cut."""
    full = _iterations(method)
    warm_up = shortened(method, RULES.warm_up_fraction)
    if not full or warm_up is None:
        return None
    run(warm_up)
    fractions: list[float] = []
    times: list[float] = []
    peak = Peak()
    fraction = RULES.first_fraction
    while True:
        short = shortened(method, fraction)
        if short is None:
            return None
        if fractions and _iterations(short) / full <= fractions[-1]:
            if fraction >= 1:
                break
            fraction *= 2
            continue
        begun = time.perf_counter()
        with executor.measured() as peaks:
            run(short)
        times.append(time.perf_counter() - begun)
        fractions.append(_iterations(short) / full)
        added = sum(peaks, Peak())
        peak = Peak(max(peak.ram_bytes, added.ram_bytes), max(peak.gpu_bytes, added.gpu_bytes))
        apart = len(times) > 1 and times[-1] - times[-2] >= RULES.least_difference_s
        short_fit = len(times) > 1 and times[-1] / fractions[-1] < RULES.short_fit_s
        if apart or short_fit or fraction >= RULES.most_fraction:
            break
        fraction *= 2
    fixed_s, iterations_s = split_trials(fractions, times)
    return _Fit(fixed_s, iterations_s, full, peak, pixels, observed=False)


def _store() -> Path:
    return Path.home() / ".cache" / "langslice" / "estimates.json"


def _read(path: Path) -> dict[str, list[dict[str, Any]]]:
    try:
        held = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return held if isinstance(held, dict) else {}


def _nearest(fits: Sequence[_Fit], pixels: int) -> _Fit | None:
    near = [fit for fit in fits if fit.spread(pixels) <= math.log(RULES.pixel_ratio)]
    return min(near, key=lambda fit: (fit.spread(pixels), -fit.pixels), default=None)


def _kept(plan: Planned) -> tuple[_Fit | None, _Fit | None]:
    """The kept trial and the kept real fits of *plan*'s method nearest its pixels (real fits
    only at its iterations); None where none is kept."""
    held = [fit for entry in _read(_store()).get(plan.key, []) if (fit := _Fit.read(entry))]
    tried = _nearest([fit for fit in held if not fit.observed], plan.pixels)
    seen = [fit for fit in held if fit.observed and fit.iterations == plan.iterations]
    return tried, _nearest(seen, plan.pixels)


def _keep(key: str, fit: _Fit) -> None:
    """Keep *fit* for later calls; a store that cannot be written is left as it is."""
    path = _store()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock", timeout=5):
            held = _read(path)
            held.setdefault(key, []).append(fit.entry())
            flat = [(name, entry) for name, kept in held.items() for entry in kept]
            flat.sort(key=lambda one: float(one[1].get("at", 0.0)), reverse=True)
            kept_now: dict[str, list[dict[str, Any]]] = {}
            for name, entry in flat[: RULES.keep]:
                kept_now.setdefault(name, []).append(entry)
            written = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            written.write_text(json.dumps(kept_now), encoding="utf-8")
            replace_file(written, path)
    except (OSError, Timeout):
        return


def estimated(
    plan: Planned, method: Any, run: Callable[[Any], object], *, fresh: bool = False
) -> FitEstimate | None:
    """The estimate of *plan*: its time from the call's earlier real fits on this computer, else
    from a trial, kept or run now with ``run(short)`` (and kept); its memory from the trial. None
    when *method* has no iterations to cut and nothing of it is kept. *fresh* runs a trial and
    leaves the kept fits out."""
    tried, seen = (None, None) if fresh else _kept(plan)
    source = "earlier fits" if seen is not None else "an earlier trial"
    if fresh or (tried is None and seen is None):
        tried, seen, source = trial(run, method, plan.pixels), None, "a trial"
        if tried is not None:
            _keep(plan.key, tried)
    timed = seen or tried
    if timed is None:
        return None
    peak = None if tried is None else tried.memory(plan)
    return FitEstimate(
        engine=plan.engine,
        fits=plan.fits,
        at_once=plan.at_once,
        fit_s=timed.seconds(plan),
        ram_gib=None if peak is None else peak.ram_bytes / GIB,
        gpu_gib=None if peak is None else peak.gpu_bytes / GIB,
        free_ram_gib=free_memory_gib(),
        source=source,
    )


def observe(plan: Planned, seconds_per_fit: float) -> None:
    """Keep a call's real fits, *seconds_per_fit* each (fits side by side counted as one), for
    later calls of the same method, settings and iterations."""
    if seconds_per_fit > 0 and plan.pixels > 0:
        _keep(plan.key, _Fit(seconds_per_fit, 0.0, plan.iterations, None, plan.pixels, True))


def checked(estimate: FitEstimate) -> None:
    """Refuse the call before it starts when *estimate* passes :data:`RULES`' limits, unless
    inside :func:`allow_long_fits`."""
    if _ALLOWED.get():
        return
    go_ahead = "or run the call inside `with langslice.engines.allow_long_fits():` to go ahead"
    if estimate.fastest_s > RULES.longest_s:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{estimate.words()}. That is more than {duration(RULES.longest_s)}: fit fewer "
            "sections or candidates, or fewer iterations, or a faster method, " + go_ahead,
            status="refused",
            **estimate.facts(),
        )
    free = estimate.free_ram_gib
    if free is not None and estimate.ram_gib is not None and estimate.ram_gib > free:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{estimate.words()}. One fit needs more RAM than the computer has free: fit a "
            "smaller fixed image or a lighter method, " + go_ahead,
            status="refused",
            **estimate.facts(),
        )
