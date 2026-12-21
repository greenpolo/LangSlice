"""How long a fit call will take on this computer and how much memory a fit adds, known before
the call starts.

A trial runs the method on the call's first candidate with its iterations cut to a few short
lengths and times each: the line through those times parts what every fit pays once (reading the
images, building the pyramid) from the iterations' share, scaled to all of them. It then runs as
many short fits side by side as the call will, to measure how much they slow each other (fits
sharing one GPU do), and it measures the memory a fit adds, wherever the fit runs. Trials, and
each call's real fits, are kept on this computer, so a later call of the same method and settings
on images of about the same size is estimated at once, from its real fits where there are any.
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
from concurrent.futures import ThreadPoolExecutor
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
    *least_difference_s* (the iterations' share stands out of the timing's noise) or one reaches
    *most_fraction*. Last, when the call runs fits together, the warm-up and then the longest
    length whose run alone times that many stays within *most_side_s* run that many times side
    by side; where none does, the fits are taken to run one after another. What that adds over
    the one alone is laid on the iterations' share, the fixed part taken as overlapping, which
    errs long: a fit's start runs mostly on the CPU while others iterate on the GPU.

    A call whose estimate passes *longest_s*, or one of whose fits would need more RAM than the
    computer has free, is refused before any fit runs, unless it runs inside
    :func:`allow_long_fits`. A kept trial serves a later call whose fixed image has at most
    *pixel_ratio* times more or fewer pixels and whose method runs at most *iteration_ratio*
    times more or fewer iterations, its time scaled by both and its memory by the pixels. Those
    of the method with the same settings serve first; where there are none, those of the same
    method with other settings do (most settings change a fit's time far less than its size and
    iterations, and a trial costs about what a short call does). The newest *keep* trials and
    calls are kept on this computer.
    """

    warm_up_fraction: float = 0.0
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

    *fits* fits run *side* at a time; *fit_s* is one fit alone and *call_s* the whole call, the
    slowdown of fits side by side counted. *ram_gib* and *gpu_gib* are what one fit adds at most
    (None when no trial measured them); *free_ram_gib* what the computer had free (None when it
    does not say). *source* says where the time came from: ``a trial`` run for this call, ``an
    earlier trial`` or ``earlier fits`` of the same method and settings on this computer.
    """

    engine: str
    fits: int
    side: int
    fit_s: float
    call_s: float
    ram_gib: float | None
    gpu_gib: float | None
    free_ram_gib: float | None
    source: str

    def words(self) -> str:
        """The estimate as one line."""
        fits = f"{self.fits} fit{'' if self.fits == 1 else 's'}"
        alone = f"{duration(self.fit_s)} a fit alone"
        took = (
            f"{duration(self.call_s)} ({self.side} at once, {alone})"
            if self.side > 1
            else (f"{duration(self.call_s)} ({duration(self.fit_s)} a fit)")
        )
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
            "estimate_s": round(self.call_s, 1),
            "estimate_fit_s": round(self.fit_s, 2),
            "estimate_side": self.side,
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


def _keys(method: Any) -> tuple[str, str]:
    """*method*'s kind (with LangSlice's version) and its settings but the iterations, hashed."""
    from langslice import __version__

    kind = f"{__version__}|{type(method).__module__}.{type(method).__qualname__}"
    settings = _without_iterations(method)
    return _hashed(kind), _hashed(f"{kind}|{settings}")


def _hashed(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Planned:
    """A call to estimate: *engine* names it, *kind* is its method's class, *key* the method and
    its settings but the iterations, *iterations* the method's in all (0 without an
    ``iterations`` field), *pixels* the first candidate's fixed image, *fits* the candidates and
    *at_once* the fits side by side."""

    engine: str
    kind: str
    key: str
    iterations: int
    pixels: int
    fits: int
    at_once: int

    @property
    def side(self) -> int:
        """The fits that run together."""
        return max(1, min(self.at_once, self.fits))

    @property
    def rounds(self) -> int:
        """The turns of *side* fits the call takes."""
        return math.ceil(self.fits / self.side)


def planned(engine: str, method: Any, *, pixels: int, fits: int, at_once: int) -> Planned:
    """The :class:`Planned` call of *fits* fits of *method* on fixed images of *pixels*."""
    kind, key = _keys(method)
    return Planned(engine, kind, key, _iterations(method), pixels, fits, at_once)


@dataclass(frozen=True)
class _Fit:
    """A fit's cost as this computer keeps it, on a fixed image of *pixels*, *side* fits at a
    time.

    From a trial (*observed* false): *fixed_s* paid once a fit, *iterations_s* its iterations'
    share at *iterations*, *slowdown* how much longer that share took with *side* fits side by
    side than alone, and *peak* the memory a fit added. From a call's real fits (*observed*):
    *fixed_s* is the time of one turn of *side* fits, early stops and the slowdown included; no
    memory.
    """

    fixed_s: float
    iterations_s: float
    iterations: int
    peak: Peak | None
    pixels: int
    observed: bool
    side: int = 1
    slowdown: float = 1.0
    settings: str = ""

    def entry(self) -> dict[str, Any]:
        return {
            "fixed_s": self.fixed_s,
            "iterations_s": self.iterations_s,
            "iterations": self.iterations,
            "ram_bytes": None if self.peak is None else self.peak.ram_bytes,
            "gpu_bytes": None if self.peak is None else self.peak.gpu_bytes,
            "pixels": self.pixels,
            "observed": self.observed,
            "side": self.side,
            "slowdown": self.slowdown,
            "settings": self.settings,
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
                int(entry["side"]),
                float(entry["slowdown"]),
                str(entry["settings"]),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def spread(self, pixels: int) -> float:
        """How far *pixels* is from this fit's, as the log of their ratio."""
        if self.pixels <= 0 or pixels <= 0:
            return math.inf
        return abs(math.log(pixels / self.pixels))

    def seconds(self, plan: Planned) -> float:
        """This fit's time (one turn's, for real fits) scaled to *plan*'s pixels and iterations."""
        ratio = plan.iterations / self.iterations if plan.iterations and self.iterations else 1.0
        return (self.fixed_s + self.iterations_s * ratio) * plan.pixels / self.pixels

    def turn_seconds(self, plan: Planned) -> float:
        """The time of one turn of *plan*'s fits side by side: a fit's fixed part, and its
        iterations' share slowed by running beside the others."""
        ratio = plan.iterations / self.iterations if plan.iterations and self.iterations else 1.0
        slowdown = self.slowdown_at(plan.side)
        if self.iterations_s <= 0:
            return self.fixed_s * slowdown * plan.pixels / self.pixels
        return (self.fixed_s + self.iterations_s * ratio * slowdown) * plan.pixels / self.pixels

    def slowdown_at(self, side: int) -> float:
        """How much longer the iterations' share takes with *side* fits side by side than alone:
        the measured slowdown drawn out in a line from one fit to this trial's *side*; *side*
        itself (no gain from running together) when the trial ran one fit only."""
        if side <= 1:
            return 1.0
        if self.side <= 1:
            return float(side)
        return 1.0 + (self.slowdown - 1.0) * (side - 1) / (self.side - 1)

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


def trial(run: Callable[[Any], object], method: Any, pixels: int, side: int = 1) -> _Fit | None:
    """Run ``run(short)`` with *method* cut to :data:`RULES`' trial lengths and measure a fit at
    full length, and the slowdown of *side* fits side by side; None when *method* has no
    iterations to cut."""
    full = _iterations(method)
    warm_up = shortened(method, RULES.warm_up_fraction)
    if not full or warm_up is None:
        return None
    run(warm_up)
    fractions: list[float] = []
    times: list[float] = []
    cuts: list[Any] = []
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
        cuts.append(short)
        added = sum(peaks, Peak())
        peak = Peak(max(peak.ram_bytes, added.ram_bytes), max(peak.gpu_bytes, added.gpu_bytes))
        apart = len(times) > 1 and times[-1] - times[-2] >= RULES.least_difference_s
        if apart or fraction >= RULES.most_fraction:
            break
        fraction *= 2
    fixed_s, iterations_s = split_trials(fractions, times)
    slowdown = 1.0
    within = [i for i, alone in enumerate(times) if alone * side <= RULES.most_side_s]
    if side > 1 and not within:
        slowdown = float(side)
    elif side > 1:
        beside = _side_by_side(run, warm_up, cuts[within[-1]], side)
        slowdown = slowed_share(times[within[-1]], beside, fixed_s, side)
    return _Fit(fixed_s, iterations_s, full, peak, pixels, False, side, slowdown)


def slowed_share(alone_s: float, beside_s: float, fixed_s: float, side: int) -> float:
    """How much longer a fit's iterations' share took with *side* fits side by side
    (*beside_s*) than alone (*alone_s*), the fixed part *fixed_s* taken as running beside the
    others at no cost; at least the slowdown of the whole fit, at most *side* (the fits one after
    another)."""
    if alone_s <= 0:
        return 1.0
    whole = beside_s / alone_s
    share = alone_s - fixed_s
    slowed = (beside_s - fixed_s) / share if share > 0.05 * alone_s else whole
    return min(float(side), max(1.0, whole, slowed))


def _side_by_side(run: Callable[[Any], object], warm_up: Any, short: Any, side: int) -> float:
    """The seconds *side* runs of ``run(short)`` take on threads side by side, as a call's fits
    run. *side* runs of ``run(warm_up)`` go first, not timed, to start what fits side by side
    need only once (an Elastix worker process for each)."""
    _together(run, warm_up, side)
    begun = time.perf_counter()
    _together(run, short, side)
    return time.perf_counter() - begun


def _together(run: Callable[[Any], object], short: Any, side: int) -> None:
    with ThreadPoolExecutor(side, thread_name_prefix="trial") as pool:
        futures = [pool.submit(contextvars.copy_context().run, run, short) for _ in range(side)]
    for future in futures:
        future.result()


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


def _kept(plan: Planned) -> tuple[_Fit | None, _Fit | None, bool]:
    """The kept trial and the kept real fits of *plan*'s method nearest its pixels: a trial at
    iterations within :data:`RULES`' ratio of its, real fits only at its iterations and as many
    side by side; None where none is kept. Those with *plan*'s settings come first; the flag says
    whether both come from other settings."""
    held = [fit for entry in _read(_store()).get(plan.kind, []) if (fit := _Fit.read(entry))]
    reach = math.log(RULES.iteration_ratio)
    tried = [
        fit
        for fit in held
        if not fit.observed
        and (
            fit.iterations == plan.iterations
            or (fit.iterations > 0 < plan.iterations)
            and abs(math.log(plan.iterations / fit.iterations)) <= reach
        )
    ]
    seen = [
        fit
        for fit in held
        if fit.observed and fit.iterations == plan.iterations and fit.side == plan.side
    ]
    same_tried = _nearest([fit for fit in tried if fit.settings == plan.key], plan.pixels)
    same_seen = _nearest([fit for fit in seen if fit.settings == plan.key], plan.pixels)
    if same_tried is not None or same_seen is not None:
        return same_tried, same_seen, False
    return _nearest(tried, plan.pixels), _nearest(seen, plan.pixels), True


def _keep(plan: Planned, fit: _Fit) -> None:
    """Keep *fit* for later calls; a store that cannot be written is left as it is."""
    path = _store()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock", timeout=5):
            held = _read(path)
            held.setdefault(plan.kind, []).append(fit.entry())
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
    tried, seen, other = (None, None, False) if fresh else _kept(plan)
    source = "earlier fits" if seen is not None else "an earlier trial"
    if other:
        source += " with other settings"
    if fresh or (tried is None and seen is None):
        tried, seen, source = trial(run, method, plan.pixels, plan.side), None, "a trial"
        if tried is not None:
            tried = dataclasses.replace(tried, settings=plan.key)
            _keep(plan, tried)
    if seen is not None:
        call_s = plan.rounds * seen.seconds(plan)
        fit_s = tried.seconds(plan) if tried is not None else seen.seconds(plan)
    elif tried is not None:
        fit_s = tried.seconds(plan)
        call_s = plan.rounds * tried.turn_seconds(plan)
    else:
        return None
    peak = None if tried is None else tried.memory(plan)
    return FitEstimate(
        engine=plan.engine,
        fits=plan.fits,
        side=plan.side,
        fit_s=fit_s,
        call_s=call_s,
        ram_gib=None if peak is None else peak.ram_bytes / GIB,
        gpu_gib=None if peak is None else peak.gpu_bytes / GIB,
        free_ram_gib=free_memory_gib(),
        source=source,
    )


def observe(plan: Planned, call_s: float) -> None:
    """Keep a call's real fits, the whole call *call_s* seconds, as the time of one turn of its
    fits side by side, for later calls of the same method, settings, iterations and fits side
    by side."""
    if call_s > 0 and plan.pixels > 0:
        turn_s = call_s / plan.rounds
        _keep(
            plan,
            _Fit(turn_s, 0.0, plan.iterations, None, plan.pixels, True, plan.side, 1.0, plan.key),
        )


def checked(estimate: FitEstimate) -> None:
    """Refuse the call before it starts when *estimate* passes :data:`RULES`' limits, unless
    inside :func:`allow_long_fits`."""
    if _ALLOWED.get():
        return
    go_ahead = "or run the call inside `with langslice.engines.allow_long_fits():` to go ahead"
    if estimate.call_s > RULES.longest_s:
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
