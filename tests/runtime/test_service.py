"""The engine service (``langslice.runtime.executor``): one per machine however many callers
reach it, a refusal crossing whole, a task it cannot take run here, the engines answering as
they do here, a fresh service after a task loses CUDA, one that ends at start reported and not
retried, and used by a process whose library copy is the release's but not by an edited one."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pytest

import langslice
from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult, after_initial
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.refusal import RefusedError
from langslice.engines.registration import parallel_fits
from langslice.job.library_copy import make_copy
from langslice.runtime import executor, machine, slots
from langslice.runtime.processes import LIBRARY_VARIABLE, build, child_environment, start_detached
from tests.registration_calls import fireants
from tests.slab_job import POSITIONS, fit_affine, slab_job

IMPORTS = """
import pathlib, sys
import langslice
from langslice.engines.registration import parallel_fits
from langslice.runtime.processes import build

print(parallel_fits(), "torch" in sys.modules, pathlib.Path(langslice.__file__).resolve(), build())
"""


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The service switched on, its files in a folder of this test; killed after."""
    folder = tmp_path / "service"
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "on")
    monkeypatch.setenv(executor.FOLDER_VARIABLE, str(folder))
    monkeypatch.setattr(executor, "_FAILED_AT", [])
    yield folder
    for address in folder.glob("address-*.json"):
        with contextlib.suppress(psutil.NoSuchProcess):
            psutil.Process(json.loads(address.read_text(encoding="utf-8"))["pid"]).kill()


def printed(environment: dict[str, str]) -> list[str]:
    """What a process of *environment* says of its fits, torch, its LangSlice and its build."""
    run = [sys.executable, "-c", IMPORTS]
    done = subprocess.run(run, capture_output=True, text=True, env=environment, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout.split()


def service_pid(folder: Path) -> int:
    (address,) = folder.glob(f"address-{build()}.json")
    return int(json.loads(address.read_text(encoding="utf-8"))["pid"])


def test_thirty_callers_run_in_one_service_which_says_what_it_fits_on_without_torch_here(
    service: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with ThreadPoolExecutor(30) as pool:
        found = set(pool.map(lambda _: executor.run(os.getpid), range(30)))
    assert found == {service_pid(service)} and os.getpid() not in found
    with pytest.raises(RefusedError, match="sections is a Section or a list of them"):
        executor.run(functools.partial(engines.spomialign, []))
    with slots.turn("cpu", 1):
        assert executor.run(slots.held, cost=executor.Cost(cpu=0)) == {"cpu"}
    gpu = executor.service_gpu()
    assert gpu is not None and gpu.slots == executor.run(slots.gpu_slots)
    assert gpu.seen == (executor.run(machine.first_gpu)[0] is not None)
    assert parallel_fits() == (gpu.slots if gpu.seen else 1)
    assert parallel_fits("cuda:0") == gpu.slots and parallel_fits("cpu") == 1
    root = Path(executor.__file__).resolve().parents[2]
    first = "elsewhere" if root.name == "site-packages" else str(root)
    paths = child_environment({"PYTHONPATH": "elsewhere"})["PYTHONPATH"].split(os.pathsep)
    assert paths[0] == first
    ours = str(Path(langslice.__file__).resolve())
    assert printed(child_environment()) == [str(parallel_fits()), "False", ours, build()]
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "off")
    assert executor.service_gpu() is None


@dataclass(frozen=True)
class Served:
    """A method whose step runs through the engine service, calling a callable of the script's."""

    loss: Callable[[], None]
    parallel_fits: int = 1

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        step = executor.run(self.step, cost=executor.Cost(cpu=0))
        return RegistrationResult(after_initial(slots["initial_transform"], step), "Served")

    def step(self) -> AffineTransform:
        self.loss()
        return AffineTransform.identity(2)


def test_a_task_the_service_cannot_take_runs_here(
    service: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step holding a lambda, or a function of a module only this process has."""
    called: list[int] = []
    script = types.ModuleType("only_in_this_process")
    monkeypatch.setitem(sys.modules, script.__name__, script)

    def loss() -> None:
        called.append(1)

    loss.__module__, loss.__qualname__ = script.__name__, "loss"
    vars(script)["loss"] = loss
    with slab_job(positions=POSITIONS) as job:
        for held in (lambda: called.append(1), loss):
            assert not engines.register(job.sections, Served(held)).failed
    assert len(called) == 2 * len(POSITIONS) and service_pid(service) != os.getpid()


@pytest.mark.slow
def test_the_engines_answer_the_same_through_the_service(
    service: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section(next(iter(POSITIONS)))
        bent = fireants(section)
        assert service_pid(service) != os.getpid()
        assert np.abs(bent[0].map - section.native_xy()).max() > 0.5
        monkeypatch.setenv(executor.SWITCH_VARIABLE, "off")
        assert np.allclose(bent[0].map, fireants(section)[0].map, atol=1e-3)


def test_a_service_that_ends_at_start_is_reported_with_its_log_and_not_retried(
    service: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    starts: list[int] = []

    def failing_start() -> subprocess.Popen[bytes]:
        starts.append(1)
        script = "import sys; print('No module named langslice.gone'); sys.exit(3)"
        return start_detached([sys.executable, "-c", script], service / "service.log")

    monkeypatch.setattr(executor, "_start", failing_start)
    with caplog.at_level(logging.WARNING, logger=executor.__name__):
        assert executor.run(os.getpid) == executor.run(os.getpid) == os.getpid()
    assert len(starts) == 1
    assert "exit code 3" in caplog.text and "No module named langslice.gone" in caplog.text


def test_the_service_ends_after_a_lost_gpu_and_the_next_task_starts_a_new_one(
    service: Path,
) -> None:
    accelerator = type("AcceleratorError", (RuntimeError,), {})
    assert executor.gpu_context_lost(accelerator("an illegal memory access"))
    assert not executor.gpu_context_lost(RuntimeError("CUDA error: out of memory"))
    first = executor.run(os.getpid)
    lost = "raise RuntimeError('CUDA error: an illegal instruction was encountered')"
    with pytest.raises(RuntimeError, match="illegal instruction"):
        executor.run(functools.partial(exec, lost))
    with contextlib.suppress(psutil.NoSuchProcess, psutil.TimeoutExpired):
        psutil.Process(first).wait(timeout=30)
    assert not psutil.pid_exists(first) or psutil.Process(first).status() == psutil.STATUS_ZOMBIE
    assert executor.run(os.getpid) not in (first, os.getpid())


def test_a_copy_like_the_release_uses_the_service_and_an_edited_one_runs_here(
    service: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = make_copy(tmp_path / "agent")
    assert printed(child_environment({LIBRARY_VARIABLE: str(copy.parent)}))[-1] == build()
    monkeypatch.setenv(LIBRARY_VARIABLE, str(copy.parent))
    assert executor.run(os.getpid) == service_pid(service) != os.getpid()
    edited = copy / "engines" / "fireants.py"
    edited.write_text(f"{edited.read_text(encoding='utf-8')}\nEDITED = True\n", encoding="utf-8")
    assert executor.run(os.getpid) == os.getpid()
    assert executor.service_gpu() is None
