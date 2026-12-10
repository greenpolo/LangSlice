"""The engine service (``langslice.runtime.service``): one queue per machine, fair
across callers, its models kept warm, and the engines' fits run through it
with the answers they give in the caller's own process."""

from __future__ import annotations

import json
import os
import pickle
import signal
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from langslice import engines
from langslice.core.refusal import RefusalCode, Refused
from langslice.engines._emlddmm.settings import check_iterations
from langslice.runtime import service
from tests.synthetic_job import POSITIONS, synthetic_job


def test_the_queue_takes_each_callers_line_in_turn() -> None:
    queue = service.FairQueue()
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

    first = service.kept(("test", 1), load)
    assert service.kept(("test", 1), load) is first and len(loads) == 1
    assert service.let_go_idle(now=1e12) >= 1
    service.kept(("test", 1), load)
    assert len(loads) == 2


def test_a_refusal_crosses_processes_whole() -> None:
    refusal = Refused(RefusalCode.FROZEN, "frozen here", ids=["s0.png"], status="refused")
    back = pickle.loads(pickle.dumps(refusal))
    assert (back.code, back.message, back.status) == (refusal.code, "frozen here", "refused")
    assert back.facts == refusal.facts


@pytest.fixture
def running_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The service switched on, its files in a folder of this test; stopped after."""
    monkeypatch.setenv(service.SWITCH_VARIABLE, "on")
    monkeypatch.setenv(service.FOLDER_VARIABLE, str(tmp_path / "service"))
    yield tmp_path / "service"
    for address in (tmp_path / "service").glob("address-*.json"):
        pid = int(json.loads(address.read_text(encoding="utf-8"))["pid"])
        os.kill(pid, signal.SIGTERM)


def test_a_task_runs_in_the_service_and_its_refusal_is_raised_here(
    running_service: Path,
) -> None:
    there = service.run(os.getpid)
    assert there != os.getpid()
    assert service.run(os.getpid) == there
    with pytest.raises(Refused) as raised:
        service.run(check_iterations, 1)
    assert raised.value.code == RefusalCode.BAD_ARGUMENT
    assert "iterations" in raised.value.message
    assert (running_service / f"address-{service.build()}.json").exists()


def test_the_engines_answer_the_same_through_the_service(
    running_service: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=list(POSITIONS))["status"] == "ok"
        held = [job.section(name) for name in POSITIONS]
        served = engines.emlddmm(held, slot_um=50.0, iterations=4)
        bent = engines.stalign(held[0], iterations=20)
        monkeypatch.setenv(service.SWITCH_VARIABLE, "off")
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

    measured: list[int] = []

    def volume(_atlas: object) -> float:
        measured.append(1)
        return brain_size.REFERENCE_VOLUME_MM3

    monkeypatch.setattr(brain_size, "brain_volume_mm3", volume)
    first = brain_size.brain_scale(Atlas())
    monkeypatch.setattr(brain_size, "_scales", {})
    assert brain_size.brain_scale(Atlas()) == first == 1.0
    assert measured == [1]
