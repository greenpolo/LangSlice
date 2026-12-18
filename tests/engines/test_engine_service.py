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
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.devices import parallel_fits
from langslice.engines.emlddmm_fit.settings import check_iterations
from langslice.runtime import executor, machine, slots
from langslice.runtime.processes import build, child_environment, start_detached
from tests.slab_job import POSITIONS, fit_affine, slab_job


def test_the_queue_takes_each_callers_line_in_turn() -> None:
    queue = executor.FairQueue()
    for task in ("a1", "a2", "a3"):
        queue.put(1, task)
    queue.put(2, "b1")
    queue.put(3, "c1")
    taken = [queue.take(timeout=0) for _ in range(5)]
    assert taken == ["a1", "b1", "c1", "a2", "a3"]
    assert queue.take(timeout=0) is None


def test_a_kept_model_loads_once_and_goes_when_idle() -> None:
    loads: list[int] = []

    def load() -> object:
        loads.append(1)
        return object()

    first = executor.kept(("test", 1), load)
    assert executor.kept(("test", 1), load) is first and len(loads) == 1
    assert executor.let_go_idle(now=1e12) >= 1
    executor.kept(("test", 1), load)
    assert len(loads) == 2


def test_a_refusal_crosses_processes_whole() -> None:
    refusal = RefusedError(RefusalCode.BUSY, "busy here", ids=["s0.png"], status="refused")
    back = pickle.loads(pickle.dumps(refusal))
    assert (back.code, back.message, back.status) == (refusal.code, "busy here", "refused")
    assert back.facts == refusal.facts


@pytest.fixture
def running_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The service switched on, its files in a folder of this test; stopped after."""
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "on")
    monkeypatch.setenv(executor.FOLDER_VARIABLE, str(tmp_path / "service"))
    yield tmp_path / "service"
    for address in (tmp_path / "service").glob("address-*.json"):
        pid = int(json.loads(address.read_text(encoding="utf-8"))["pid"])
        os.kill(pid, signal.SIGTERM)


def test_a_task_runs_in_the_service_and_its_refusal_is_raised_here(
    running_service: Path,
) -> None:
    there = executor.run(os.getpid)
    assert there != os.getpid()
    assert executor.run(os.getpid) == there
    with pytest.raises(RefusedError) as raised:
        executor.run(check_iterations, 1)
    assert raised.value.code == RefusalCode.BAD_ARGUMENT
    assert "iterations" in raised.value.message
    assert (running_service / f"address-{build()}.json").exists()
    with slots.turn("cpu", 1):
        assert executor.run(slots.held, cost=executor.Cost(cpu=0)) == {"cpu"}


def test_the_service_says_what_it_fits_on(running_service: Path) -> None:
    there = executor.service_gpu()
    assert there is not None
    assert there.slots == executor.run(slots.gpu_slots)
    assert there.seen == (executor.run(machine.first_gpu)[0] is not None)
    assert parallel_fits() == (there.slots if there.seen else 1)
    assert parallel_fits("cuda:0") == there.slots
    assert parallel_fits("cpu") == 1


def test_a_process_that_fits_here_asks_no_service(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "off")
    assert executor.service_gpu() is None


COUNTING = """
import sys
from langslice.engines.devices import parallel_fits

print(parallel_fits(), "torch" in sys.modules)
"""


def test_counting_the_fits_loads_no_torch_where_the_service_fits(running_service: Path) -> None:
    counted = subprocess.run(
        [sys.executable, "-c", COUNTING], capture_output=True, text=True, timeout=300
    )
    assert counted.returncode == 0, counted.stdout + counted.stderr
    count, loaded = counted.stdout.split()
    assert loaded == "False"
    assert int(count) == parallel_fits()


@dataclass(frozen=True)
class Served:
    """A method that runs its step through the engine service, holding a callable of the
    caller's."""

    loss: Callable[[], None]

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        step = executor.run(_step, self, cost=executor.Cost(cpu=0))
        return RegistrationResult(after_initial(slots["initial_transform"], step), "Served")


def _step(method: Served) -> AffineTransform:
    method.loss()
    return AffineTransform.identity(2)


def _script_module(monkeypatch: pytest.MonkeyPatch, called: list[int]) -> Callable[[], None]:
    """A function of a module only this process has, as a script's ``__main__`` is."""
    module = types.ModuleType("only_in_this_process")
    exec("def loss():\n    called.append(1)\n", module.__dict__)
    module.__dict__["called"] = called
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module.__dict__["loss"]


def test_a_task_the_service_cannot_take_runs_here(
    running_service: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[int] = []
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in POSITIONS]
        for loss in (lambda: called.append(1), _script_module(monkeypatch, called)):
            made = engines.register(sections, Served(loss))
            assert len(made) == len(POSITIONS) and not made.failed, made.failed
    assert len(called) == 2 * len(POSITIONS)
    assert (running_service / f"address-{build()}.json").exists()


@pytest.mark.slow
def test_the_engines_answer_the_same_through_the_service(
    running_service: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        held = [job.section(name) for name in POSITIONS]
        served = engines.emlddmm(held, slot_um=50.0, iterations=4)
        bent = engines.stalign(held[0], iterations=20)
        assert (running_service / f"address-{build()}.json").exists()
        assert np.abs(bent[0].map - held[0].native_xy()).max() > 0.5
        monkeypatch.setenv(executor.SWITCH_VARIABLE, "off")
        here = engines.emlddmm(held, slot_um=50.0, iterations=4)
        bent_here = engines.stalign(held[0], iterations=20)
    assert [p.id for p in served] == [p.id for p in here]
    for a, b in zip(served, here, strict=True):
        assert np.allclose(a.map, b.map, atol=1e-3)
    assert np.allclose(bent[0].map, bent_here[0].map, atol=1e-3)


def test_a_second_open_reads_the_brain_scale_from_the_disk_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langslice.core.atlas import brain_size
    from langslice.core.atlas.disk_cache import ENV

    monkeypatch.setenv(ENV, str(tmp_path / "cache"))

    class Atlas:
        atlas_name = "fake_atlas"
        metadata = {"version": "1.0"}
        resolution = (100.0, 100.0, 100.0)
        shape = (4, 4, 4)
        annotation = None

    measured: list[int] = []

    def volume(_annotation: object, _resolution: object) -> float:
        measured.append(1)
        return brain_size.REFERENCE_VOLUME_MM3

    monkeypatch.setattr(brain_size, "annotated_volume_mm3", volume)
    first = brain_size.brain_scale(Atlas())
    monkeypatch.setattr(brain_size, "_scales", {})
    assert brain_size.brain_scale(Atlas()) == first == 1.0
    assert measured == [1]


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
        assert executor.run(os.getpid) == os.getpid()
        assert executor.run(os.getpid) == os.getpid()
    assert len(starts) == 1
    assert "exit code 3" in caplog.text
    assert "No module named langslice.gone" in caplog.text


def test_a_started_process_imports_the_callers_langslice() -> None:
    root = str(Path(executor.__file__).resolve().parents[2])
    environment = child_environment({"PYTHONPATH": "elsewhere"})
    first = "elsewhere" if Path(root).name == "site-packages" else root
    assert environment["PYTHONPATH"].split(os.pathsep)[0] == first
    found = subprocess.run(
        [
            sys.executable,
            "-c",
            "import langslice, pathlib; print(pathlib.Path(langslice.__file__).resolve())",
        ],
        capture_output=True,
        text=True,
        env=child_environment(),
        check=True,
    )
    assert Path(found.stdout.strip()) == Path(langslice.__file__).resolve()
