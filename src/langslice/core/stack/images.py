"""A section's references to its files: made images and layers.

Each names a file under the job folder by its path relative to it. The
files are never deleted, so undoing the write that made one only hides
its reference.
"""

from __future__ import annotations

from langslice.core.stack.part import Object, Part


class ImageRef(Part):
    """Hold a made section image (:mod:`langslice.core.sections.images`).

    Parameters
    ----------
    source
        How it was made: ``{"recipe": ...}``, ``{"script": note}`` or
        ``{"opening": ...}``.
    file
        The image file, relative to the job folder.
    digest
        The digest of its pixels.
    made
        When it was made, as ISO 8601 text.
    """

    source: Object
    file: str
    digest: str
    made: str


class LayerRef(Part):
    """Hold a layer a tool plugin left on a section.

    Parameters
    ----------
    id
        ``<tool>/<number>``, unique in the job.
    name
        The layer's name; a newer layer of the same name replaces it.
    kind
        ``points``, ``lines``, ``labels``, ``scalar`` or ``picture``.
    frame
        The frame its coordinates are in.
    file
        The layer file, relative to the job folder.
    tool
        The plugin tool that made it.
    call
        The call that made it.
    created
        When it was made, as ISO 8601 text.
    """

    id: str
    name: str
    kind: str
    frame: str
    file: str
    tool: str
    call: str
    created: str
