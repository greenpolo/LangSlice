"""The engine service (``langslice.runtime.executor``): one queue per machine, fair
across callers, its models kept warm, and the engines' fits run through it
with the answers they give in the caller's own process."""

from __future__ import annotations

import json
import logging
import os
import pickle
import signal
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import langslice
from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult, after_initial
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.refusal import RefusedError
from langslice.engines.registration import parallel_fits
from langslice.engines.spomialign_fit.api import _check_matching as check_matching
from langslice.runtime import executor, machine, slots
from langslice.runtime.processes import build, child_environment, start_detached
from tests.registration_calls import fireants
from tests.slab_job import POSITIONS, fit_affine, slab_job


def test_the_queue_is_fair_a_kept_model_loads_once_and_a_refusal_crosses_whole() -> None:
    queue = executor.FairQueue()
    for caller, task in ((1, "a1"), (1, "a2"), (1, "a3"), (2, "b1"), (3, "c1")):
        queue.put(caller, task)
    assert [queue.take(timeout=0) for _ in range(6)] == ["a1", "b1", "c1", "a2", "a3", None]
    loads: list[object] = []

    def load() -> object:
        loads.append(object())
        return loads[-1]

    assert executor.kept(("test", 1), load) is executor.kept(("test", 1), load) is loads[0]
    assert executor.let_go_idle(now=1e12) >= 1
    executor.kept(("test", 1), load)
    assert len(loads) == 2
    refusal = RefusedError("failed here", ids=["s0.png"], status="refused")
    back = pickle.loads(pickle.dumps(refusal))
    assert (back.message, back.status, back.facts) == ("failed here", "refused", refusal.facts)


@pytest.fixture
def running_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The service switched on, its files in a folder of this test; stopped after."""
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "on")
    monkeypatch.setenv(executor.FOLDER_VARIABLE, str(tmp_path / "service"))
    yield tmp_path / "service"
    for address in (tmp_path / "service").glob("address-*.json"):
        os.kill(int(json.loads(address.read_text(encoding="utf-8"))["pid"]), signal.SIGTERM)


COUNTING = """
import pathlib, sys
import langslice
from langslice.engines.registration import parallel_fits

print(parallel_fits(), "torch" in sys.modules, pathlib.Path(langslice.__file__).resolve())
"""


def test_a_task_runs_in_the_service_which_says_what_it_fits_on_without_torch_here(
    running_service: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    there = executor.run(os.getpid)
    assert there != os.getpid() and executor.run(os.getpid) == there
    with pytest.raises(RefusedError, match="initial_transform"):
        executor.run(check_matching, "none", None, 1)
    assert (running_service / f"address-{build()}.json").exists()
    with slots.turn("cpu", 1):
        assert executor.run(slots.held, cost=executor.Cost(cpu=0)) == {"cpu"}
    gpu = executor.service_gpu()
    assert gpu is not None and gpu.slots == executor.run(slots.gpu_slots)
    assert gpu.seen == (executor.run(machine.first_gpu)[0] is not None)
    assert parallel_fits() == (gpu.slots if gpu.seen else 1)
    assert parallel_fits("cuda:0") == gpu.slots and parallel_fits("cpu") == 1
    root = Path(executor.__file__).resolve().parents[2]
    first = "elsewhere" if root.name == "site-packages" else str(root)
    assert (
        child_environment({"PYTHONPATH": "elsewhere"})["PYTHONPATH"].split(os.pathsep)[0] == first
    )
    counted = subprocess.run(
        [sys.executable, "-c", COUNTING], capture_output=True, text=True, env=child_environment()
    )
    assert counted.returncode == 0, counted.stdout + counted.stderr
    ours = str(Path(langslice.__file__).resolve())
    assert counted.stdout.split() == [str(parallel_fits()), "False", ours]
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "off")
    assert executor.service_gpu() is None


@dataclass(frozen=True)
class Served:
    """A method that runs its step through the engine service, holding a caller's callable."""

    loss: Callable[[], None]
    parallel_fits: int = 1

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        step = executor.run(Served.step, self, cost=executor.Cost(cpu=0))
        return RegistrationResult(after_initial(slots["initial_transform"], step), "Served")

    def step(self) -> AffineTransform:
        self.loss()
        return AffineTransform.identity(2)


def test_a_task_the_service_cannot_take_runs_here(
    running_service: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[int] = []
    script = types.ModuleType("only_in_this_process")
    vars(script)["called"] = called
    exec("def loss():\n    called.append(1)\n", vars(script))
    monkeypatch.setitem(sys.modules, script.__name__, script)
    with slab_job(positions=POSITIONS) as job:
        for loss in (lambda: called.append(1), vars(script)["loss"]):
            made = engines.register([job.section(name) for name in POSITIONS], Served(loss))
            assert len(made) == len(POSITIONS) and not made.failed, made.failed
    assert len(called) == 2 * len(POSITIONS)
    assert (running_service / f"address-{build()}.json").exists()


@pytest.mark.slow
def test_the_engines_answer_the_same_through_the_service(
    running_service: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section(next(iter(POSITIONS)))
        bent = fireants(section)
        assert (running_service / f"address-{build()}.json").exists()
        assert np.abs(bent[0].map - section.native_xy()).max() > 0.5
        monkeypatch.setenv(executor.SWITCH_VARIABLE, "off")
        assert np.allclose(bent[0].map, fireants(section)[0].map, atol=1e-3)


def test_a_second_open_reads_the_brain_scale_from_the_disk_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langslice.core.atlas import brain_size
    from langslice.core.atlas.disk_cache import ENV

    monkeypatch.setenv(ENV, str(tmp_path / "cache"))
    atlas = types.SimpleNamespace(
        atlas_name="fake_atlas", metadata={"version": "1.0"}, resolution=(100.0,) * 3
    )
    atlas.shape, atlas.annotation = (4, 4, 4), None
    measured: list[object] = []

    def volume(*given: object) -> float:
        measured.append(given)
        return brain_size.REFERENCE_VOLUME_MM3

    monkeypatch.setattr(brain_size, "annotated_volume_mm3", volume)
    first = brain_size.brain_scale(atlas)
    monkeypatch.setattr(brain_size, "_scales", {})
    assert brain_size.brain_scale(atlas) == first == 1.0 and len(measured) == 1


def test_a_service_that_ends_at_start_is_reported_with_its_log_and_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "on")
    monkeypatch.setenv(executor.FOLDER_VARIABLE, str(tmp_path / "service"))
    monkeypatch.setattr(executor, "_FAILED_AT", [])
    starts: list[int] = []

    def failing_start() -> subprocess.Popen[bytes]:
        starts.append(1)
        script = "import sys; print('No module named langslice.gone'); sys.exit(3)"
        return start_detached([sys.executable, "-c", script], tmp_path / "service" / "service.log")

    monkeypatch.setattr(executor, "_start", failing_start)
    with caplog.at_level(logging.WARNING, logger=executor.__name__):
        assert executor.run(os.getpid) == executor.run(os.getpid) == os.getpid()
    assert len(starts) == 1
    assert "exit code 3" in caplog.text and "No module named langslice.gone" in caplog.text
