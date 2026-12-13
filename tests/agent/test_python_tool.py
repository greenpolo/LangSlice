"""The built-in agent's python tool: a script's exit, output and pictures."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from langslice.agent.scripts import SCRIPT_TOOL, python_tool, run_script
from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.job.folder.layout import JobLayout

DRAWS_A_PICTURE = """
import json
from pathlib import Path
from PIL import Image

folder = Path("views/000007_script")
folder.mkdir(parents=True)
Image.new("RGB", (32, 16), "white").save(folder / "view.jpg")
line = {"seq": 7, "name": folder.name, "tool": "script", "call": 1,
        "path": "views/000007_script", "caption": "my sheet"}
with open("views.jsonl", "a", encoding="utf-8") as index:
    index.write(json.dumps(line) + "\\n")
print("drew one")
"""


def test_a_script_runs_in_the_job_folder_and_its_output_and_exit_come_back(
    tmp_path: Path,
) -> None:
    layout = JobLayout(tmp_path)
    tool = python_tool(layout)
    assert tool.__name__ == SCRIPT_TOOL
    reply = tool("import os, sys\nprint(os.getcwd())\nsys.exit(3)")
    assert reply["exit"] == 3
    assert Path(reply["output"].strip()) == tmp_path
    assert reply["script"].replace("\\", "/") == "scripts/agent_001.py"
    second = run_script(layout, "print('again')")
    assert second["script"].replace("\\", "/") == "scripts/agent_002.py"
    assert (tmp_path / "logs" / "scripts" / "agent_002.log").read_text().strip() == "again"


def test_a_script_past_its_time_is_stopped(tmp_path: Path) -> None:
    reply = run_script(JobLayout(tmp_path), "import time\ntime.sleep(30)", timeout_s=1)
    assert "stopped" in reply
    assert reply["exit"] != 0


def test_the_pictures_a_script_saves_come_back_as_images(tmp_path: Path) -> None:
    earlier = {"seq": 3, "name": "x", "tool": "look", "call": 1, "path": "views/x"}
    (tmp_path / "views.jsonl").write_text(json.dumps(earlier) + "\n", encoding="utf-8")
    reply = run_script(JobLayout(tmp_path), DRAWS_A_PICTURE)
    assert reply["exit"] == 0, reply["output"]
    assert reply["pictures"] == [7]
    caption, picture = reply[TOOL_MEDIA_PARTS_KEY]
    assert caption == "picture 7: my sheet"
    assert isinstance(picture, Image.Image)
    assert picture.size == (32, 16)


WRITES_A_POSITION = """
import sys
sys.path.insert(0, {repo!r})
import langslice
from tests.synthetic_job import synthetic_atlas

with langslice.open_job({folder!r}, atlas_loader=synthetic_atlas) as job:
    written = job.write([job.section("s1.png").placed_at(0.12)])
    print("ok" if written.ok else written)
"""


def test_a_script_writes_into_the_job_the_agent_holds() -> None:
    from tests.synthetic_job import POSITIONS, synthetic_job

    repo = str(Path(__file__).resolve().parents[2])
    with synthetic_job(positions=POSITIONS) as job:
        folder = str(job.folder)
        reply = run_script(
            JobLayout(Path(folder)), WRITES_A_POSITION.format(repo=repo, folder=folder)
        )
        assert reply["exit"] == 0, reply["output"]
        assert reply["output"].strip().endswith("ok"), reply["output"]
        assert abs(job.section("s1.png").position_mm - 0.12) < 1e-6
