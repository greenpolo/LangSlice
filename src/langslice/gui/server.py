"""The GUI's loopback server: the page, the job list, snapshots and pictures.

One ``ThreadingHTTPServer`` on 127.0.0.1, every path under a random token (``/<token>/``), the
``Host`` header checked against the port (a page on another site cannot reach it through a
rebound name), a strict Content-Security-Policy and ``no-store``."""

from __future__ import annotations

import errno
import json
import re
import secrets
import sys
import threading
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, unquote, urlsplit

from langslice.gui.dialogs import PICKS, DialogError, choose
from langslice.gui.forms.export import ExportError, Exports, export_menu, reveal
from langslice.gui.forms.looking import Looking, ViewError
from langslice.gui.forms.models import model_menu
from langslice.gui.forms.projects import EditError, choices, edit, preview_add
from langslice.gui.pictures.files import FileThumbs, ThumbError, edge_of
from langslice.gui.pictures.parts import Part
from langslice.gui.pictures.render import (
    CUTOUT_TYPE,
    DEFAULT_EDGE_PX,
    JobRenderer,
    RenderBusy,
    RenderError,
    RenderPool,
    UnknownSection,
    edge_px,
)
from langslice.gui.pictures.tiles import NoTile, TileLayer
from langslice.gui.watch.comments import CommentRow, CommentWatch
from langslice.gui.watch.jobs import JobList, JobWatcher
from langslice.gui.watch.pointing import first_paragraph, pointed
from langslice.gui.watch.projects import ProjectList, chosen_folder
from langslice.job.converting import has_slides
from langslice.job.exports.abba import MAX_POINTS
from langslice.job.folder.layout import JobLayout
from langslice.job.review import ReviewError, add_comment, remove_comment

STATIC = Path(__file__).with_name("static")
STATIC_NAME = re.compile(r"[a-z0-9][a-z0-9.-]*\.(html|css|js|woff2|svg|txt|ico)")
STATIC_TYPES = {
    "html": "text/html; charset=utf-8",
    "css": "text/css",
    "js": "text/javascript",
    "woff2": "font/woff2",
    "svg": "image/svg+xml",
    "txt": "text/plain; charset=utf-8",
    "ico": "image/x-icon",
}
MAX_BODY = 16 * 1024
MAX_PROJECT_EDIT = 2 * 1024 * 1024
WORDS = frozenset({"agent", "reasoning"})
_SNAPSHOT = re.compile(r"jobs/(\d+)/snapshot")
_COMMENTS = re.compile(r"jobs/(\d+)/comments")
NO_SECTIONS = "This job has no sections to comment on yet."
NOT_SAVED = "The comment could not be saved in the job folder."
PARTS_ONLY = "A section's overlay is served in parts: part= tissue, borders, marks or regions."
_PICTURE = re.compile(r"jobs/(\d+)/picture/(\d+)")
_STRIP = re.compile(r"jobs/(\d+)/strip")
_SPACE = re.compile(r"jobs/(\d+)/space")
_SHELL = re.compile(r"jobs/(\d+)/shell")
_RENDER = re.compile(r"jobs/(\d+)/render/(overlay|thumb|cutout)/([^/]+)")
_ATLAS = re.compile(r"jobs/(\d+)/render/atlas/(\d+)")
_EXPORT = re.compile(r"jobs/(\d+)/export(/reveal)?")
_TILED = re.compile(r"jobs/(\d+)/tiles/([^/]+)")
_TILE = re.compile(r"jobs/(\d+)/tiles/([^/]+)/(\d+)/(\d+)_(\d+)\.(jpg|webp)")
_REGION = re.compile(r"jobs/(\d+)/tiles/([^/]+)/region")
TILE_TYPES = {TileLayer.PIXELS: "image/jpeg", TileLayer.BORDERS: CUTOUT_TYPE}
_PROJECT = re.compile(r"projects/(\d+)(/run|/thumb)?")
_PROJECT_EDIT = re.compile(r"projects/(\d+)/edit")
PROJECT_POSTS = frozenset({"projects/new"})
WINDOW_POSTS = frozenset({"dialogs/pick", "view"})
THUMB_EDGE = 200
Answer = int | tuple[bytes, str] | tuple[bytes, str, int]
Picker = Callable[[str, str], list[str]]
_Route = Callable[[JobWatcher, re.Match[str], dict[str, list[str]]], Answer]
HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
}


def _int(query: dict[str, list[str]], key: str, default: int) -> int:
    return int(query.get(key, [str(default)])[0])


def _exports(exports: Exports | None) -> Exports:
    """Return the Export menu's exports, a new one for None."""
    return Exports() if exports is None else exports


def port_in_use(exc: OSError) -> bool:
    """Whether a server failed to bind because the port is taken (Windows says forbidden, not in
    use)."""
    if sys.platform == "win32":
        return exc.winerror in (errno.WSAEADDRINUSE, errno.WSAEACCES)
    return exc.errno == errno.EADDRINUSE


class GuiServer:
    """The server of one ``langslice gui`` process; *renders* draws the viewer's pictures."""

    def __init__(
        self,
        jobs: JobList,
        *,
        port: int = 0,
        renders: RenderPool | None = None,
        exports: Exports | None = None,
        projects: ProjectList | None = None,
        looking: Looking | None = None,
        picker: Picker | None = None,
    ) -> None:
        self.jobs = jobs
        self.projects = projects if projects is not None else ProjectList()
        self.looking = looking if looking is not None else Looking()
        self.picker = picker if picker is not None else choose
        self.thumbs = FileThumbs()
        self.exports = _exports(exports)
        self.renders = renders if renders is not None else RenderPool()
        self.token = secrets.token_urlsafe(24)
        self._comments: dict[Path, CommentWatch] = {}
        self._comments_lock = threading.Lock()
        self._routes: tuple[tuple[re.Pattern[str], _Route], ...] = (
            (_SNAPSHOT, self._snapshot),
            (_PICTURE, self._picture),
            (_STRIP, self._strip),
            (_SPACE, self._space),
            (_SHELL, self._shell),
            (_RENDER, self._render),
            (_ATLAS, self._atlas),
            (_EXPORT, self._export_state),
            (_TILE, self._tile),
            (_REGION, self._region),
            (_TILED, self._tiled),
        )
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _refuse(self) -> None:
                self.send_error(405)

            do_PUT = do_DELETE = do_PATCH = _refuse

            def do_HEAD(self) -> None:
                self.send_error(405)

            def do_POST(self) -> None:
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = -1
                resource = self.path.removeprefix(f"/{owner.token}/")
                limit = MAX_PROJECT_EDIT if _PROJECT_EDIT.fullmatch(resource) else MAX_BODY
                body = self.rfile.read(length) if 0 <= length <= limit else None
                self._send(owner.post(self.path, self.headers, body))

            def do_GET(self) -> None:
                self._send(owner.answer(self.path, self.headers.get("Host", "")))

            def _send(self, answer: Answer) -> None:
                if isinstance(answer, int):
                    self.send_error(answer)
                    return
                body, mime, code = answer if len(answer) == 3 else (answer[0], answer[1], 200)
                self.send_response(code)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                for key, value in HEADERS.items():
                    self.send_header(key, value)
                self.end_headers()
                try:
                    self.wfile.write(body)
                except ConnectionError:
                    pass

        self.http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.http.daemon_threads = True
        self.port = int(self.http.server_port)
        self.url = f"http://127.0.0.1:{self.port}/{self.token}/"
        self.thread: threading.Thread | None = None

    def answer(self, raw_path: str, host: str) -> Answer:
        """Answer a GET: ``(body, mime[, code])``, or an HTTP error code."""
        parsed = urlsplit(raw_path)
        prefix = f"/{self.token}/"
        if host != f"127.0.0.1:{self.port}" or not parsed.path.startswith(prefix):
            return 404
        resource = parsed.path[len(prefix) :]
        try:
            query = parse_qs(parsed.query)
            if resource == "" or (STATIC_NAME.fullmatch(resource) and resource != "index.html"):
                name = resource or "index.html"
                kind = STATIC_TYPES[name.rsplit(".", 1)[1]]
                return (STATIC / name).read_bytes(), kind
            if resource == "jobs":
                return self._json({"jobs": self.jobs.listing(), "home": str(Path.home())})
            if resource == "exports":
                return self._json({"groups": export_menu()})
            if resource == "projects":
                listed = self.projects.listing(self.jobs)
                return self._json({"projects": listed, "home": str(Path.home())})
            if resource == "projects/choices":
                return self._json(choices())
            if resource == "projects/models":
                return self._json(model_menu())
            if resource == "projects/folder":
                return self._folder(query)
            project = _PROJECT.fullmatch(resource)
            if project is not None:
                return self._project(int(project[1]), project[2] or "", query)
            return self._job_route(resource, query)
        except (ValueError, TypeError):
            return 400
        except OSError:
            return 404

    def _folder(self, query: dict[str, list[str]]) -> Answer:
        """What a folder the person chose can be for a project; 400 for a path that is not a
        folder."""
        try:
            return self._json(asdict(chosen_folder(query.get("path", [""])[0])))
        except OSError as exc:
            return self._error(exc, 400)

    def _project(self, index: int, part: str, query: dict[str, list[str]]) -> Answer:
        """Answer ``projects/<n>``, its ``/run`` or a ``/thumb``; 404 for an unknown one."""
        watch = self.projects.get(index)
        if watch is None:
            return 404
        if part == "/run":
            run = self.projects.run(index, self.jobs)
            return 404 if run is None else self._json(run)
        if part == "/thumb":
            image = query.get("image", [""])[0]
            held = watch.read()
            listed = held is not None and (
                image in held.unsorted or any(image in b.images for b in held.brains.values())
            )
            if not listed:
                return 404
            edge = edge_of(_int(query, "edge", THUMB_EDGE))
            try:
                return self.thumbs.jpeg(image, edge), "image/jpeg"
            except ThumbError as exc:
                return self._error(exc, 409)
        view = watch.view()
        if str(view["version"]) == query.get("v", [""])[0]:
            return self._json({"version": view["version"]})
        return self._json({**view, "index": index})

    def _project_post(self, resource: str, request: object) -> Answer:
        """Make or open a project, or edit one; the project as it now stands (``opened`` when a
        new project was a folder that held one already), or ``{"error"}`` with 400."""
        fields = cast("dict[str, object]", request) if isinstance(request, dict) else {}
        opened = False
        try:
            if resource == "projects/new":
                index, opened = self.projects.new(
                    str(fields.get("folder") or ""), str(fields.get("name") or "")
                )
            else:
                match = _PROJECT_EDIT.fullmatch(resource)
                index = int(match[1]) if match is not None else -1
                watch = self.projects.get(index)
                if watch is None:
                    return 404
                if fields.get("op") == "add" and fields.get("preview") is True:
                    project = watch.read()
                    if project is None:
                        return 404
                    return self._json({"counts": preview_add(project, fields)})
                paths = fields.get("paths")
                if fields.get("op") == "add" and isinstance(paths, list) and has_slides(paths):
                    watch.convert(
                        [str(path) for path in paths],
                        lambda images: edit({**fields, "paths": images}),
                    )
                else:
                    watch.write(edit(request))
        except (EditError, OSError, ValueError) as exc:
            return (*self._json({"error": str(exc)}), 400)
        watch = self.projects.get(index)
        if watch is None:
            return 404
        return self._json({**watch.view(), "index": index, "opened": opened})

    def _pick(self, request: object) -> Answer:
        """Open the system's file dialog the page asked for; the paths chosen (none when it was
        cancelled), or ``{"error"}`` with 400 for a dialog LangSlice has not got and 500 for one
        that could not be opened."""
        fields = cast("dict[str, object]", request) if isinstance(request, dict) else {}
        kind = str(fields.get("kind") or "")
        if kind not in PICKS:
            return (*self._json({"error": f"There is no dialog {kind!r}."}), 400)
        try:
            return self._json({"paths": self.picker(kind, str(fields.get("start") or ""))})
        except DialogError as exc:
            return (*self._json({"error": str(exc)}), 500)

    def _view(self, request: object) -> Answer:
        """Keep what the page shows in the window file, for the agent to read."""
        try:
            self.looking.report(request, self.projects, self.jobs)
        except ViewError as exc:
            return (*self._json({"error": str(exc)}), 400)
        return self._json({"kept": True})

    def _job_route(self, resource: str, query: dict[str, list[str]]) -> Answer:
        """Answer a ``jobs/<n>/...`` route."""
        for pattern, route in self._routes:
            match = pattern.fullmatch(resource)
            if match is None:
                continue
            watcher = self.jobs.get(int(match[1]))
            if watcher is None:
                return 404
            return route(watcher, match, query)
        return 404

    def _snapshot(
        self, watcher: JobWatcher, _match: re.Match[str], query: dict[str, list[str]]
    ) -> Answer:
        data = watcher.snapshot(
            since=_int(query, "since", 0),
            generation=_int(query, "gen", 0),
            state_version=_int(query, "sv", -1),
        )
        rows = self._comment_rows(watcher)
        data["comments"] = [asdict(row) for row in rows]
        self._point(watcher, data["items"])
        return self._json(data)

    def _point(self, watcher: JobWatcher, items: list[dict[str, Any]]) -> None:
        """Add to each of the agent's words what they point at (:func:`.watch.pointing.pointed`)."""
        words = [i for i in items if i.get("kind") in WORDS and "pointed" not in i]
        if not words:
            return
        stack = watcher.current_stack()
        ids = [section.id for section in stack.in_order()] if stack is not None else []
        atlas = self._renderer(watcher).opened_atlas()
        for item in words:
            found = pointed(first_paragraph(str(item.get("text") or "")), ids, atlas)
            item["pointed"] = asdict(found)

    def _picture(
        self, watcher: JobWatcher, match: re.Match[str], _query: dict[str, list[str]]
    ) -> Answer:
        path = watcher.picture(int(match[2]))
        if path is None:
            return 404
        return path.read_bytes(), "image/jpeg"

    def _strip(
        self, watcher: JobWatcher, _match: re.Match[str], _query: dict[str, list[str]]
    ) -> Answer:
        try:
            return self._json(asdict(self._renderer(watcher).strip()))
        except RenderError as exc:
            return self._error(exc, 409)

    def _space(
        self, watcher: JobWatcher, _match: re.Match[str], _query: dict[str, list[str]]
    ) -> Answer:
        try:
            return self._json(asdict(self._renderer(watcher).space()))
        except RenderError as exc:
            return self._error(exc, 409)

    def _shell(
        self, watcher: JobWatcher, _match: re.Match[str], _query: dict[str, list[str]]
    ) -> Answer:
        try:
            return self._json(asdict(self._renderer(watcher).shell()))
        except RenderError as exc:
            return self._error(exc, 409)

    def _render(
        self, watcher: JobWatcher, match: re.Match[str], query: dict[str, list[str]]
    ) -> Answer:
        """Draw a section's overlay part, thumbnail or cut-out, named by its filename."""
        renderer = self._renderer(watcher)
        section = unquote(match[3])
        edge = edge_px(_int(query, "edge", DEFAULT_EDGE_PX))
        if match[2] == "thumb":
            return self._drawn(partial(renderer.thumb, section, edge))
        if match[2] == "cutout":
            paper = query.get("style", [""])[0] == "paper"
            return self._drawn(partial(renderer.cutout, section, edge, paper=paper), CUTOUT_TYPE)
        asked = query.get("part", [""])[0]
        if asked not in set(Part):
            return self._error(RenderError(PARTS_ONLY), 409)
        draw = partial(
            renderer.part,
            section,
            edge,
            part=Part(asked),
            image=query.get("image", [""])[0],
            regions=tuple(r for r in query.get("regions", [""])[0].split(",") if r),
        )
        return self._drawn(draw, CUTOUT_TYPE)

    def _atlas(
        self, watcher: JobWatcher, match: re.Match[str], query: dict[str, list[str]]
    ) -> Answer:
        renderer = self._renderer(watcher)
        edge = edge_px(_int(query, "edge", DEFAULT_EDGE_PX))
        return self._drawn(partial(renderer.atlas_thumb, int(match[2]), edge))

    def _tiled(
        self, watcher: JobWatcher, match: re.Match[str], _query: dict[str, list[str]]
    ) -> Answer:
        """A section's deep-zoom pyramid for the Review tab."""
        renderer = self._renderer(watcher)
        section = unquote(match[2])
        return self._drawn_json(partial(renderer.tiled, section))

    def _tile(
        self, watcher: JobWatcher, match: re.Match[str], _query: dict[str, list[str]]
    ) -> Answer:
        """One tile of a section's pyramid: its pixels (``.jpg``) or its borders (``.webp``)."""
        renderer = self._renderer(watcher)
        layer = TileLayer(match[6])
        draw = partial(
            renderer.tile, unquote(match[2]), int(match[3]), int(match[4]), int(match[5]), layer
        )
        return self._drawn(draw, TILE_TYPES[layer])

    def _region(
        self, watcher: JobWatcher, match: re.Match[str], query: dict[str, list[str]]
    ) -> Answer:
        """The atlas structure at ``x``, ``y`` (fractions of a section's overlay), ``{}`` off it."""
        renderer = self._renderer(watcher)
        x, y = float(query.get("x", [""])[0]), float(query.get("y", [""])[0])
        found = partial(renderer.region, unquote(match[2]), x, y)
        return self._drawn_json(lambda: asdict(region) if (region := found()) else {})

    def _drawn_json(self, made: Callable[[], object]) -> Answer:
        """Answer with what *made* returns as JSON, or why it could not be made."""
        try:
            value = made()
        except (UnknownSection, NoTile):
            return 404
        except RenderError as exc:
            return self._error(exc, 409)
        except RenderBusy as exc:
            return self._error(exc, 503)
        return self._json(
            asdict(value) if is_dataclass(value) and not isinstance(value, type) else value
        )

    def _export_state(
        self, watcher: JobWatcher, match: re.Match[str], _query: dict[str, list[str]]
    ) -> Answer:
        if match[2]:
            return 405
        return self._json(asdict(self.exports.state(watcher.folder)))

    def _export_post(self, resource: str, request: object) -> Answer:
        """Start a listed job's export, or open the folder its last export wrote."""
        match = _EXPORT.fullmatch(resource)
        watcher = None if match is None else self.jobs.get(int(match[1]))
        if match is None or watcher is None:
            return 404
        try:
            if match[2]:
                reveal(watcher.folder, self.exports.state(watcher.folder).path)
                return self._json({"opened": True})
            fields = cast("dict[str, object]", request)
            kind = fields.get("format") if isinstance(request, dict) else None
            count = fields.get("landmarks") if isinstance(request, dict) else None
            landmarks = count if isinstance(count, int) else MAX_POINTS
            started = self.exports.start(watcher.folder, str(kind), landmarks=landmarks)
            return self._json(asdict(started))
        except (ExportError, OSError) as exc:
            return (*self._json({"error": str(exc)}), 400)

    def _renderer(self, watcher: JobWatcher) -> JobRenderer:
        return self.renders.renderer(watcher.folder, watcher.current_stack)

    def _drawn(self, draw: Callable[[], bytes], kind: str = "image/jpeg") -> Answer:
        """Answer with a drawn picture of content type *kind*, or why there is none."""
        try:
            return draw(), kind
        except (UnknownSection, NoTile):
            return 404
        except RenderError as exc:
            return self._error(exc, 409)
        except RenderBusy as exc:
            return self._error(exc, 503)

    def _error(self, error: Exception, code: int) -> Answer:
        body, mime = self._json({"error": str(error)})
        return body, mime, code

    def post(
        self, raw_path: str, headers: Any, body: bytes | None
    ) -> int | tuple[bytes, str] | tuple[bytes, str, int]:
        """A POST to an Export, review comment, project, dialog or view resource.

        It needs the token, ``Host``, an ``Origin`` of this server and a JSON body of at most
        :data:`MAX_BODY` bytes (:data:`MAX_PROJECT_EDIT` for project edits); other paths are GET
        only."""
        parsed = urlsplit(raw_path)
        prefix = f"/{self.token}/"
        origin = f"http://127.0.0.1:{self.port}"
        if headers.get("Host", "") != f"127.0.0.1:{self.port}" or not parsed.path.startswith(
            prefix
        ):
            return 404
        resource = parsed.path[len(prefix) :]
        comments = _COMMENTS.fullmatch(resource)
        project = resource in PROJECT_POSTS or _PROJECT_EDIT.fullmatch(resource) is not None
        if (
            resource not in WINDOW_POSTS
            and comments is None
            and not project
            and _EXPORT.fullmatch(resource) is None
        ):
            return 405
        if (
            headers.get("Origin") != origin
            or headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"
        ):
            return 403
        if not (headers.get("Content-Type") or "").startswith("application/json"):
            return 415
        if body is None:
            return 413
        try:
            request = json.loads(body.decode("utf-8") or "null")
        except (UnicodeDecodeError, ValueError):
            return 400
        if project:
            return self._project_post(resource, cast("object", request))
        if resource == "dialogs/pick":
            return self._pick(cast("object", request))
        if resource == "view":
            return self._view(cast("object", request))
        if comments is not None:
            index = int(comments.group(1))
            return self._comment(index, cast("object", request))
        return self._export_post(resource, cast("object", request))

    def _comment(
        self, index: int, request: object
    ) -> int | tuple[bytes, str] | tuple[bytes, str, int]:
        """Keep or remove a review comment of job *index*."""
        watcher = self.jobs.get(index)
        if watcher is None:
            return 404
        if not isinstance(request, dict):
            return 400
        fields = cast("dict[str, object]", request)
        layout = JobLayout(watcher.folder)
        stack = watcher.current_stack()
        try:
            if "remove" in fields:
                remove_comment(layout, str(fields["remove"]))
            elif stack is None:
                raise ReviewError(NO_SECTIONS)
            else:
                section = str(fields.get("section") or "")
                add_comment(layout, stack, section, fields.get("box"), fields.get("text"))
        except ReviewError as exc:
            return (*self._json({"error": str(exc)}), 400)
        except OSError:
            return (*self._json({"error": NOT_SAVED}), 500)
        rows = self._comment_rows(watcher)
        return self._json({"comments": [asdict(row) for row in rows]})

    def _comment_rows(self, watcher: JobWatcher) -> list[CommentRow]:
        """Return a job's review comments as the page gets them."""
        with self._comments_lock:
            watch = self._comments.setdefault(watcher.folder, CommentWatch(watcher.folder))
            return watch.rows(watcher.current_stack(), watcher.state_version)

    @staticmethod
    def _json(value: Any) -> tuple[bytes, str]:
        return json.dumps(value, default=str).encode(), "application/json"

    def start(self) -> None:
        self.thread = threading.Thread(
            target=lambda: self.http.serve_forever(poll_interval=0.1),
            daemon=True,
            name="langslice-gui",
        )
        self.thread.start()

    def close(self) -> None:
        self.looking.close()
        self.http.shutdown()
        self.http.server_close()
        self.renders.close()
        if self.thread is not None:
            self.thread.join(timeout=2)
