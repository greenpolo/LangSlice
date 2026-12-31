"""A fit call is estimated before it runs from a trial of the method cut short, kept for later
calls of the same settings; a call estimated past the limit is warned of before any fit runs, and
runs. These fits take under a second, so the trial stops once its lengths differ by a tenth."""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult, after_initial
from langslice.core.geometry.transforms import AffineTransform
from langslice.engines import estimates
from tests.slab_job import POSITIONS, slab_job

SECTIONS = list(POSITIONS)


@dataclass(frozen=True)
class Timed:
    """A method taking *fixed_s* plus *step_s* an iteration; *runs* records each fit's length."""

    iterations: tuple[int, ...] = (40, 20)
    fixed_s: float = 0.05
    step_s: float = 0.002
    runs: list[int] = field(default_factory=list, hash=False, compare=False, repr=False)
    parallel_fits: int = field(default=1, compare=False, repr=False)

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        self.runs.append(sum(self.iterations))
        time.sleep(self.fixed_s + self.step_s * sum(self.iterations))
        step = AffineTransform.identity(2)
        return RegistrationResult(after_initial(slots["initial_transform"], step), "Timed")


@pytest.fixture
def patient(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(estimates.SWITCH_VARIABLE, "on")
    monkeypatch.setattr(
        estimates, "RULES", dataclasses.replace(estimates.RULES, least_difference_s=0.1)
    )


def _said(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return [line for line in capsys.readouterr().err.splitlines() if "(from " in line]


@pytest.mark.usefixtures("patient")
def test_an_estimate_comes_from_a_trial_then_from_the_kept_trial(
    capsys: pytest.CaptureFixture[str],
) -> None:
    method = Timed(iterations=(400, 200), step_s=0.001)
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in SECTIONS]
        made = engines.register(sections, method)
        assert len(made) == len(SECTIONS) and not made.failed
        assert any(run < sum(method.iterations) for run in method.runs)
        first = _said(capsys)
        assert len(first) == 1 and first[0].endswith("(from a trial)")
        events = (Path(job.folder) / "logs" / "events.jsonl").read_text(encoding="utf-8")
        started = [
            one for one in map(json.loads, events.splitlines()) if one["kind"] == "work_start"
        ]
        true_s = method.fixed_s + method.step_s * sum(method.iterations)
        assert started[-1]["estimate_fit_s"] == pytest.approx(true_s, rel=0.35)
        assert started[-1]["estimate_ram_gib"] < 1.0
        engines.register(sections, dataclasses.replace(method, iterations=(800, 400)))
        assert _said(capsys)[0].endswith("(from an earlier trial)")


@pytest.mark.usefixtures("patient")
def test_a_call_estimated_past_the_limit_is_warned_of_before_any_fit_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(estimates, "RULES", dataclasses.replace(estimates.RULES, longest_s=0.5))
    with slab_job(positions=POSITIONS) as job:
        made = engines.register(
            [job.section(name) for name in SECTIONS], Timed(iterations=(100, 50))
        )
        assert len(made) == len(SECTIONS) and not made.failed
        said = capsys.readouterr().err.splitlines()
        warned = [line for line in said if "That is more than" in line]
        assert len(warned) == 1 and warned[0].startswith("[Timed]")
        first_fit = next(i for i, line in enumerate(said) if f"/{len(SECTIONS)} " in line)
        assert said.index(warned[0]) < first_fit


@pytest.mark.usefixtures("patient")
def test_a_method_without_iterations_runs_unestimated(capsys: pytest.CaptureFixture[str]) -> None:
    @dataclass(frozen=True)
    class Plain:
        parallel_fits: int = 1

        def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
            step = AffineTransform.identity(2)
            return RegistrationResult(after_initial(slots["initial_transform"], step), "Plain")

    with slab_job(positions=POSITIONS) as job:
        assert not engines.register(job.section(SECTIONS[0]), Plain()).failed
        assert not _said(capsys)
