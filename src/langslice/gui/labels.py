"""Short plain-language names of the tools, the tasks and the Setup steps, for people."""

from __future__ import annotations

TOOL_LABELS: dict[str, str] = {
    "look": "Compare sections with the atlas",
    "status": "Check registration progress",
    "machine": "Check system resources",
    "review_comments": "Read review comments",
    "mark_damage": "Mark damaged or missing tissue",
    "set_landmarks": "Match landmarks to the atlas",
    "landmark_triangulation": "Warp a section using landmarks",
    "submit": "Finish the run",
    "export_maps": "Export coordinate maps",
}

OLD_TOOL_LABELS: dict[str, str] = {
    "make_image": "Adjust contrast or mix image channels",
    "zoom": "Zoom in on a section",
}
"""Names of tools a run no longer has, for the calls of older runs' logs."""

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


STEP_LABELS: dict[str, str] = {
    "images": "Brains & images",
    "registration": "Registration",
    "agents": "Agents",
    "launch": "Review run",
}


def label(name: str) -> str:
    """The label of a tool name; the name itself for one neither table has."""
    return TOOL_LABELS.get(name) or OLD_TOOL_LABELS.get(name, name)
