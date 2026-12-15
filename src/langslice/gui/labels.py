"""Short plain-language names of the tools and the tasks, for people.

The LangSlice window's viewer names a tool call by its tool's label
(``watch/jobs.py``), and the Setup page's registration cards show the tasks'
labels and descriptions (``forms/projects.py``). They are never model-facing: only the
window imports this table (``tests/verbs/test_gui_labels.py``). A tool added
to :data:`langslice.job.settings.tool_table.TOOLS` needs a row here, and the
same test refuses a table that names one the tool table does not have, so a
renamed or removed tool cannot linger.
"""

from __future__ import annotations

TOOL_LABELS: dict[str, str] = {
    "look": "Compare sections with the atlas",
    "zoom": "Zoom in on a section",
    "make_image": "Adjust contrast or mix image channels",
    "status": "Check registration progress",
    "machine": "Check system resources",
    "review_comments": "Read review comments",
    "mark_damage": "Mark damaged or missing tissue",
    "set_landmarks": "Match landmarks to the atlas",
    "landmark_triangulation": "Warp a section using landmarks",
    "submit": "Finish the run",
    "export_maps": "Export coordinate maps",
}

TASK_LABELS: dict[str, str] = {
    "position": "Positioning",
    "transform": "In-plane alignment",
    "nonlinear": "Deformable registration",
}

TASK_ABOUT: dict[str, str] = {
    "position": "Order the sections and locate each cutting plane in the atlas.",
    "transform": "Rotate, shift and scale each section to match its atlas plane.",
    "nonlinear": "Adjust atlas boundaries to follow local differences in tissue shape.",
}


def label(name: str) -> str:
    """The label of a tool name; the name itself for one the table does not
    have (a tool of another LangSlice)."""
    return TOOL_LABELS.get(name, name)
