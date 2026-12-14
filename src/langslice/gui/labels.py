"""Short plain-language names of the tools and the tasks, for people.

The LangSlice window's viewer names a tool call by its tool's label
(``watch/jobs.py``), and the Start page's "What to do" cards show the tasks'
labels and descriptions (``forms/projects.py``). They are never model-facing: only the
window imports this table (``tests/tools/test_gui_labels.py``). A tool added
to :data:`langslice.job.settings.tool_table.TOOLS` needs a row here, and the
same test refuses a table that names one the tool table does not have, so a
renamed or removed tool cannot linger.
"""

from __future__ import annotations

TOOL_LABELS: dict[str, str] = {
    "look": "See sections and the atlas",
    "zoom": "Enlarge part of a picture",
    "make_image": "Make clearer versions of a section (contrast, channel mixes)",
    "status": "Read the progress table",
    "machine": "Check what the computer is busy with",
    "review_comments": "Read the comments you left in the LangSlice window",
    "mark_damage": "Mark brain regions a section has lost",
    "set_landmarks": "Pin matching points on a section and the atlas",
    "landmark_triangulation": "Warp a section by its pinned points",
    "submit": "Finish the run",
    "export_maps": "Write the per-section coordinate maps",
}

TASK_LABELS: dict[str, str] = {
    "position": "Positioning",
    "transform": "Rigid registration",
    "nonlinear": "Deformable registration",
}

TASK_ABOUT: dict[str, str] = {
    "position": "Put the sections in order and find where each one sits in the atlas.",
    "transform": "Turn, move and scale each section onto its atlas plane.",
    "nonlinear": "Bend the atlas onto each aligned section, region by region.",
}


def label(name: str) -> str:
    """The label of a tool name; the name itself for one the table does not
    have (a tool of another LangSlice)."""
    return TOOL_LABELS.get(name, name)
