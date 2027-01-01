"""Each connector's ``register-brain`` skill is its one source filled in
(``packaging/connector_skills.py``): a file edited by hand, or a source edited without rewriting
the files, fails here. Each skill launches the registering agent."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONNECTORS = ROOT / "connectors"


def test_every_host_skill_is_its_source_filled_in() -> None:
    spec = importlib.util.spec_from_file_location(
        "connector_skills", ROOT / "packaging" / "connector_skills.py"
    )
    assert spec is not None and spec.loader is not None
    skills = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(skills)
    assert set(skills.HOSTS) == {path.name for path in CONNECTORS.iterdir() if path.is_dir()}
    stale = [
        host
        for host in skills.HOSTS
        if skills.skill_path(host).read_text(encoding="utf-8") != skills.render(host)
    ]
    assert not stale, (
        f"{stale} differ from their source: run `python packaging/connector_skills.py`"
    )
    for host in skills.HOSTS:
        text = skills.skill_path(host).read_text(encoding="utf-8")
        launching = text.split("## 2. Launch the agents")[1].split("\n## ")[0]
        assert "`register`" in launching or "`langslice:register`" in launching, host
