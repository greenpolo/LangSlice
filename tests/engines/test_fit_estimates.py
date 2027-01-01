"""A fit call is estimated before it runs from a trial of the method cut short, kept for later
calls of the same settings; a call estimated past the limit is warned of before any fit runs,
and runs; a method without iterations runs unestimated. These fits take under a second, so the
trial stops once its lengths differ by a tenth."""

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


@dataclass(frozen=True)
class Timed:
    """A method taking *fixed_s* plus *step_s* an iteration; *runs* records each fit's length,
    and with no *iterations* it takes no time."""

    iterations: tuple[int, ...] = (400, 200)
    fixed_s: float = 0.05
    step_s: float = 0.001
    runs: list[int] = field(default_factory=list, hash=False, compare=False, repr=False)
    parallel_fits: int = field(default=1, compare=False, repr=False)

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        self.runs.append(sum(self.iterations))
        time.sleep(self.fixed_s + self.step_s * sum(self.iterations))
        step = AffineTransform.identity(2)
        return RegistrationResult(after_initial(slots["initial_transform"], step), "Timed")


@dataclass(frozen=True)
class Plain:
    """A method without iterations."""

    parallel_fits: int = 1

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        step = AffineTransform.identity(2)
        return RegistrationResult(after_initial(slots["initial_transform"], step), "Plain")


def test_a_call_is_estimated_from_a_trial_kept_for_later_and_warned_of_past_the_limit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(estimates.SWITCH_VARIABLE, "on")
    rules = dataclasses.replace(estimates.RULES, least_difference_s=0.1, longest_s=1.5)
    monkeypatch.setattr(estimates, "RULES", rules)
    method = Timed()
    with slab_job(positions=POSITIONS) as job:
        sections = job.sections
        made = engines.register(sections, method)
        assert len(made) == len(POSITIONS) and not made.failed
        assert any(run < sum(method.iterations) for run in method.runs)
        said = capsys.readouterr().err.splitlines()
        (estimated,) = [line for line in said if "(from " in line]
        assert estimated.startswith("[Timed]") and "(from a trial). That is more than" in estimated
        assert said.index(estimated) < next(i for i, line in enumerate(said) if "/3 " in line)
        events = (Path(job.folder) / "logs" / "events.jsonl").read_text(encoding="utf-8")
        logged = [json.loads(line) for line in events.splitlines()]
        started = [line for line in logged if line["kind"] == "work_start"]
        true_s = method.fixed_s + method.step_s * sum(method.iterations)
        assert started[-1]["estimate_fit_s"] == pytest.approx(true_s, rel=0.35)
        assert started[-1]["estimate_ram_gib"] < 1.0
        engines.register(sections[0], dataclasses.replace(method, iterations=(600, 300)))
        assert "(from an earlier trial)" in capsys.readouterr().err
        assert not engines.register(sections[0], Plain()).failed
        assert "(from " not in capsys.readouterr().err


def test_a_trial_serves_only_calls_whose_fits_run_where_its_did(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A trial on the CPU is not the estimate of the same settings on a GPU, nor the reverse."""
    from langslice.engines import registration

    monkeypatch.setenv(estimates.SWITCH_VARIABLE, "on")
    rules = dataclasses.replace(estimates.RULES, least_difference_s=0.1)
    monkeypatch.setattr(estimates, "RULES", rules)
    method = Timed(iterations=(300, 150))
    with slab_job(positions=POSITIONS) as job:
        section = job.sections[0]
        for on_gpu, said in (
            (False, "(from a trial)"),
            (True, "(from a trial)"),
            (False, "(from an earlier trial)"),
        ):
            monkeypatch.setattr(registration, "fits_on_gpu", lambda *_, gpu=on_gpu: gpu)
            engines.register(section, method)
            assert said in capsys.readouterr().err
