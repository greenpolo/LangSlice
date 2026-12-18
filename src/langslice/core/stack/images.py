"""A section's references to its files: made images and layers.

Each names a file under the job folder by its path relative to it. The
files are never deleted.
"""

from __future__ import annotations

from langslice.core.stack.part import Object, Part


class ImageRef(Part):
    """Hold a made section image.

    *source* is how it was made: ``{"recipe": ...}``, ``{"script": note}`` or
    ``{"opening": ...}``; *file* the image file; *digest* the digest of its
    pixels; *made* when, as ISO 8601 text.
    """

    source: Object
    file: str
    digest: str
    made: str


class LayerRef(Part):
    """Hold a layer a script left on a section.

    *id* is ``<tool>/<number>``, unique in the job; *name* is replaced by a
    newer layer of the same name; *kind* is ``points``, ``lines``, ``labels``,
    ``scalar`` or ``picture``; *frame* is the frame its coordinates are in;
    *file* is the layer file relative to the job folder; *tool*, *call* and
    *created* say who made it (``script``), the call that did and when (ISO
    8601 text).
    """

    id: str
    name: str
    kind: str
    frame: str
    file: str
    tool: str
    call: str
    created: str
