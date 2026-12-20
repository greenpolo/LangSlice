"""A fit call is estimated before it runs: a trial of the method cut short gives the time of a
fit and the memory it adds, kept for later calls; a call's real fits refine it, and both serve
the method's other settings until those have their own; a call estimated past the limit is
refused before any fit runs, unless the caller allows it. These fits take under a second, so
the trial is told to stop once its lengths differ by a tenth of a second, not half of one."""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult, after_initial
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import estimates
from langslice.runtime import executor
from tests.slab_job import POSITIONS, slab_job

SECTIONS = list(POSITIONS)


@dataclass(frozen=True)
class Timed:
    """A method that takes *fixed_s* plus *step_s* an iteration, and records each fit's
    iterations."""

    iterations: tuple[int, ...] = (40, 20)
    fixed_s: float = 0.05
    step_s: float = 0.002
    runs: list[int] = field(default_factory=list, hash=False, compare=False, repr=False)

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        self.runs.append(sum(self.iterations))
        time.sleep(self.fixed_s + self.step_s * sum(self.iterations))
        step = AffineTransform.identity(2)
        return RegistrationResult(after_initial(slots["initial_transform"], step), "Timed")

    @property
    def true_s(self) -> float:
        return self.fixed_s + self.step_s * sum(self.iterations)


def test_a_method_is_cut_short_at_every_level_and_its_settings_keep_their_iterations() -> None:
    method = engines.FireantsSyNRegistration(iterations=(100, 70, 50, 25))
    tenth, least = estimates.shortened(method, 0.1), estimates.shortened(method, 0.0)
    assert tenth is not None and tenth.iterations == (10, 7, 5, 2)
    assert least is not None and least.iterations == (1, 1, 1, 1)
    elastix = engines.ElastixAffineRegistration(parameters={"MaximumNumberOfIterations": "800"})
    cut = estimates.shortened(elastix, 0.05)
    assert cut is not None and cut.iterations == 25
    assert cut.parameters == {"MaximumNumberOfIterations": "40"}
    assert estimates.shortened(object(), 0.1) is None


def test_the_trials_line_parts_what_a_fit_pays_once_from_its_iterations() -> None:
    fixed_s, share_s = estimates.split_trials([0.01, 0.02, 0.04], [1.1, 1.2, 1.4])
    assert fixed_s == pytest.approx(1.0) and share_s == pytest.approx(10.0)
    assert estimates.split_trials([0.01, 0.02], [1.2, 1.1]) == (pytest.approx(1.15), 0.0)


def test_an_estimate_comes_from_a_trial_then_from_the_kept_trial_then_from_real_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(estimates.SWITCH_VARIABLE, "on")
    patient = dataclasses.replace(estimates.RULES, least_difference_s=0.1)
    monkeypatch.setattr(estimates, "RULES", patient)
    method = Timed(iterations=(400, 200), step_s=0.001)
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in SECTIONS]
        first = engines.estimate(sections, method, at_once=1)
        assert first is not None and first.source == "a trial" and first.fits == len(SECTIONS)
        assert first.fit_s == pytest.approx(method.true_s, rel=0.35)
        assert all(run < sum(method.iterations) for run in method.runs)
        assert first.ram_gib is not None and first.ram_gib < 1.0
        again = engines.estimate(sections, method, at_once=1)
        assert again is not None and again.source == "an earlier trial"
        made = engines.register(sections, method, at_once=1)
        assert len(made) == len(SECTIONS) and not made.failed
        events = (sections[0].reach.run.job.layout.logs_dir / "events.jsonl").read_text(
            encoding="utf-8"
        )
        started = [
            line for line in map(json.loads, events.splitlines()) if line["kind"] == "work_start"
        ]
        assert started[-1]["estimate_fit_s"] > 0
        seen = engines.estimate(sections, method, at_once=1)
        assert seen is not None and seen.source == "earlier fits"
        assert seen.fit_s == pytest.approx(method.true_s, rel=0.25)
        longer = engines.estimate(sections, dataclasses.replace(method, iterations=(800, 400)))
        assert longer is not None and longer.source == "an earlier trial"
        other = engines.estimate(sections, dataclasses.replace(method, fixed_s=0.06), at_once=1)
        assert other is not None and other.source == "earlier fits with other settings"


def test_a_call_estimated_past_the_limit_is_refused_before_any_fit_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(estimates.SWITCH_VARIABLE, "on")
    patient = dataclasses.replace(estimates.RULES, least_difference_s=0.1)
    monkeypatch.setattr(estimates, "RULES", dataclasses.replace(patient, longest_s=0.5))
    method = Timed(iterations=(100, 50), step_s=0.002)
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in SECTIONS]
        with pytest.raises(RefusedError) as refused:
            engines.register(sections, method, at_once=1)
        assert refused.value.code == RefusalCode.BAD_ARGUMENT
        assert "allow_long_fits" in str(refused.value)
        assert all(run < sum(method.iterations) for run in method.runs)
        with engines.allow_long_fits():
            made = engines.register(sections, method, at_once=1)
        assert len(made) == len(SECTIONS)


@dataclass(frozen=True)
class OneAtATime(Timed):
    """A :class:`Timed` method whose fits wait for each other, as fits sharing a busy GPU do."""

    lock: Any = field(default_factory=threading.Lock, hash=False, compare=False, repr=False)

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        with self.lock:
            return super().register(fixed, moving, **slots)


def test_fits_side_by_side_that_slow_each_other_are_estimated_one_after_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(estimates.SWITCH_VARIABLE, "on")
    patient = dataclasses.replace(estimates.RULES, least_difference_s=0.1)
    monkeypatch.setattr(estimates, "RULES", patient)
    method = OneAtATime(iterations=(400, 200), step_s=0.001)
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in SECTIONS]
        together = engines.estimate(sections, method, at_once=len(SECTIONS))
        assert together is not None and together.side == len(SECTIONS)
        assert together.call_s == pytest.approx(len(SECTIONS) * method.true_s, rel=0.35)
        engines.register(sections, method, at_once=len(SECTIONS))
        alone = engines.estimate(sections[0], method)
        assert alone is not None and alone.source == "an earlier trial"
        assert alone.call_s == pytest.approx(method.true_s, rel=0.35)


def test_a_method_without_iterations_is_estimated_from_its_earlier_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(estimates.SWITCH_VARIABLE, "on")

    @dataclass(frozen=True)
    class Plain:
        def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
            step = AffineTransform.identity(2)
            return RegistrationResult(after_initial(slots["initial_transform"], step), "Plain")

    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTIONS[0])
        assert engines.estimate(section, Plain()) is None
        engines.register(section, Plain())
        seen = engines.estimate(section, Plain())
        assert seen is not None and seen.source == "earlier fits" and seen.ram_gib is None


def test_a_task_s_memory_is_measured_where_it_runs() -> None:
    with executor.measured() as peaks:
        executor.run(_hold_memory, 200)
    assert sum(peak.ram_bytes for peak in peaks) >= 150 * 2**20


def _hold_memory(mib: int) -> int:
    held = np.ones(mib * 2**20, np.uint8)
    time.sleep(0.1)
    return int(held[0])
