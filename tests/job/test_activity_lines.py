"""An engine call in a script tells the window what it runs: its start over
its sections, each section it finishes and its end, as lines of the brain's
event log, without changing what the call returns."""

from __future__ import annotations

import json

import pytest

from langslice import engines
from tests.slab_job import POSITIONS, slab_job


@pytest.mark.slow
def test_an_engine_call_logs_its_start_each_section_and_its_end() -> None:
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in POSITIONS]
        made = engines.register(sections, engines.ElastixAffineRegistration())
        log = job.section(next(iter(POSITIONS))).reach.run.job.layout.logs_dir / "events.jsonl"
        lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    work = [line for line in lines if str(line.get("kind", "")).startswith("work_")]
    starts = [line for line in work if line["kind"] == "work_start"]
    assert len(starts) == 1 and starts[0]["engine"] == "ElastixAffineRegistration"
    assert starts[0]["sections"] == list(POSITIONS) and starts[0]["total"] == len(POSITIONS)
    call = starts[0]["call"]
    steps = [line for line in work if line["kind"] == "work_step" and line["call"] == call]
    assert sorted(line["done"] for line in steps) == list(range(1, len(POSITIONS) + 1))
    ends = [line for line in work if line["kind"] == "work_end" and line["call"] == call]
    assert len(ends) == 1 and ends[0]["failed"] == len(made.failed)
