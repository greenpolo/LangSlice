"""The library's reply shape."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from langslice.core.jsonable import Json, to_jsonable
from langslice.library.picture import Picture, reply_pictures

if TYPE_CHECKING:
    from langslice.job.job import Job


class Reply(dict[str, Any]):
    """A verb's reply: a plain dict of JSON values (``json.dumps(reply)``
    works) with the reply's pictures, in the order a model receives them, on
    :attr:`pictures`, which is not a key: each a saved
    :class:`~langslice.library.picture.Picture` (``image``, ``number``,
    ``path``, ``caption``). The key ``reply["pictures"]`` is the tool's own
    list of them (``id`` is the picture's ``number``), each entry with the
    ``path`` of its file."""

    pictures: list[Picture]

    def __init__(
        self, body: Mapping[str, Any] | None = None, pictures: Sequence[Picture] = ()
    ) -> None:
        super().__init__(body or {})
        self.pictures = list(pictures)


def library_reply(job: Job, reply: Any) -> Reply:
    """A tool's reply for a script: the pictures out of it (as
    :class:`~langslice.library.picture.Picture` objects on
    :attr:`Reply.pictures`, their files named in the reply's ``pictures``
    entries; their lines of text under ``media_texts``), the status rows
    uniform (:func:`langslice.core.stack.status.with_uniform_rows`),
    everything else JSON values
    (:func:`~langslice.core.jsonable.to_jsonable`); a picture that could
    not be saved is a line under ``warnings``."""
    from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
    from langslice.core.stack.status import with_uniform_rows

    body = dict(reply) if isinstance(reply, Mapping) else {"result": reply}
    media = body.pop(TOOL_MEDIA_PARTS_KEY, None)
    media = media if isinstance(media, list) else []
    texts = [item for item in media if isinstance(item, str)]
    if texts:
        body["media_texts"] = texts
    uniform = cast("Mapping[str, Json]", with_uniform_rows(body))
    out: dict[str, Any] = {**to_jsonable(uniform)}
    listed = out.get("pictures")
    entries: list[Any] = listed if isinstance(listed, list) else []
    pictures = reply_pictures(job, entries, [item for item in media if not isinstance(item, str)])
    unsaved: list[str] = []
    for entry, picture in zip(entries, pictures, strict=False):
        if picture.path is None:
            continue
        if isinstance(entry, dict):
            entry["path"] = str(picture.path)
        if not picture.path.exists():
            unsaved.append(f"picture not saved: {picture.path}")
    if unsaved:
        out["warnings"] = unsaved
    return Reply(out, pictures)
