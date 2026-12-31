"""A section's references to its made image files.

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
