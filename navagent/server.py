"""The local web app: static files, the scene library and streaming planning.

Standard library only. The server keeps no planning state: the browser sends the
session back with every request, so several tabs never interfere.
"""
from __future__ import annotations

import json
import select
import shutil
import socket
import sys
import threading
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from . import __version__
from .agent import plan
from .agent.session import write_json
from .config import PROVIDERS, Settings, home_dir
from .errors import Cancelled, MalformedInputError
from .feasibility import analyze
from .planning import best_order
from .scene import Scene, parse_scene, scene_index, slug

PACKAGE = Path(__file__).resolve().parent
WEB = PACKAGE / "web"
SAMPLE_SCENES = PACKAGE / "scenes"
FIRST_SAMPLES = {"city-block", "river-bridge", "warehouse"}  # in every library from before samples were recorded
CONTENT_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
MAX_BODY = 4_000_000
MAX_OBSTACLES = 200
MAX_PLANS = 2  # planning is CPU-bound
# what the activity feed shows; the rest of the run log stays on the server
STREAMED_EVENTS = {
    "llm_response", "llm_retry", "constraint_change", "feasibility", "attempt", "validation", "tool_retry", "tool_failure",
}


class ApiError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


class SceneLibrary:
    """A folder of scene files. A new library starts with the sample scenes."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = Path(folder) if folder else home_dir() / "scenes"
        new = not self.folder.exists()
        self.folder.mkdir(parents=True, exist_ok=True)
        if folder is None:
            self._add_samples(new)

    def _add_samples(self, new: bool) -> None:
        """Copy the samples this library was never given, so that a deleted sample stays deleted."""
        record = self.folder / ".samples"
        try:
            given = set(record.read_text(encoding="utf-8").split())
        except OSError:
            given = set() if new else FIRST_SAMPLES
        samples = {p.stem: p for p in SAMPLE_SCENES.glob("*.json")}
        taken = {slug(name) for name in scene_index(self.folder)}
        for name in samples.keys() - given - taken:
            if not (self.folder / f"{name}.json").exists():
                shutil.copy(samples[name], self.folder)
        if not samples.keys() <= given or not record.exists():
            record.write_text("\n".join(sorted(given | samples.keys())) + "\n", encoding="utf-8")

    def list(self) -> list[dict]:
        out = []
        for path in scene_index(self.folder).values():
            try:
                out.append(self._entry(parse_scene(json.loads(path.read_text(encoding="utf-8")), path)))
            except (OSError, ValueError, MalformedInputError):
                continue  # a broken file must not hide the others
        return sorted(out, key=lambda s: s["scene"]["id"].lower())

    def save(self, scene: Scene, replaces: str | None = None) -> dict:
        name = slug(scene.id)
        if not name:
            raise ApiError(HTTPStatus.BAD_REQUEST, "The scene name needs at least one letter or digit.")
        old = self._path(replaces) if replaces else None
        path = self._path(name) or self.folder / f"{name}.json"
        if path.exists() and path != old:
            raise ApiError(HTTPStatus.CONFLICT, f"A scene called '{scene.id}' already exists.")
        write_json(path, scene_json(scene))
        if old and old != path:
            old.unlink(missing_ok=True)
        return self._entry(scene)

    def delete(self, key: str) -> None:
        path = self._path(key)
        if path is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "That scene does not exist.")
        path.unlink()

    def _path(self, key: str) -> Path | None:
        """Files are only ever found by listing the folder, never by building a path from input."""
        return next((p for name, p in scene_index(self.folder).items() if slug(name) == key), None)

    @staticmethod
    def _entry(scene: Scene) -> dict:
        return {"key": slug(scene.id), "scene": scene_json(scene)}


def scene_json(scene: Scene) -> dict:
    return {"id": scene.id, **scene.constraints.to_json()}


def read_scene(data: Any) -> Scene:
    try:
        scene = parse_scene(data, Path("scene"))
    except MalformedInputError as exc:
        raise ApiError(HTTPStatus.BAD_REQUEST, str(exc)) from None
    if len(scene.constraints.obstacles) > MAX_OBSTACLES:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"A scene can have at most {MAX_OBSTACLES} obstacles.")
    return scene


class App(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"  # on Windows it would allow two servers on one port

    def __init__(self, address: tuple[str, int], library: SceneLibrary, settings: Settings) -> None:
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, Handler)
        self.library = library
        self.settings = settings
        self.slots = threading.BoundedSemaphore(MAX_PLANS)
        self.local_only = address[0] in LOOPBACK

    @property
    def url(self) -> str:
        host = self.server_address[0]
        return f"http://{f'[{host}]' if ':' in host else host}:{self.server_address[1]}/"

    def status(self) -> dict:
        return app_status(self.settings)


def app_status(settings: Settings) -> dict:
    labels = {"builtin": "Built-in planner", "openai": "OpenAI-compatible", "ollama": "Ollama"}
    return {
        "version": __version__,
        "provider": settings.provider,
        "max_attempts": settings.max_attempts,
        "providers": [
            {"id": p, "label": labels[p], "model": settings.model_name(p), "setup": settings.setup_hint(p)}
            for p in PROVIDERS
        ],
    }


def stop_order(scene: Scene) -> dict:
    """The best order for the stops of a scene, and how much shorter it is than the one it has."""
    found = best_order(scene.constraints)
    return {"order": [s.id for s in found.stops], "saved_m": None if found.saved_m is None else round(found.saved_m, 1)}


class Handler(BaseHTTPRequestHandler):
    server: App
    protocol_version = "HTTP/1.1"
    server_version = "NavAgent"
    sys_version = ""

    # ------------------------------------------------------------- routing

    def do_GET(self) -> None:
        self._dispatch({"/api/status": self._status, "/api/scenes": self._scenes}, self._static)

    do_HEAD = do_GET

    def do_POST(self) -> None:
        self._dispatch({"/api/plan": self._plan, "/api/check": self._check, "/api/order": self._order, "/api/scenes": self._save_scene})

    def do_DELETE(self) -> None:
        key = self._path().removeprefix("/api/scenes/")
        self._dispatch({f"/api/scenes/{key}": lambda: self._delete_scene(key)})

    def _path(self) -> str:
        return unquote(urlsplit(self.path).path)

    def _dispatch(self, routes: dict, fallback=None) -> None:
        try:
            self._guard()
            handler = routes.get(self._path(), fallback)
            if handler is None:
                raise ApiError(HTTPStatus.NOT_FOUND, "Not found.")
            handler()
        except ApiError as exc:
            self.close_connection = True  # the request body may not have been read
            self._json({"error": str(exc)}, exc.status)
        except ConnectionError:
            self.close_connection = True
        except OSError as exc:
            self.close_connection = True
            self._json({"error": f"The scene library could not be updated: {exc.strerror or exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _guard(self) -> None:
        """Keep other web sites from reaching the local app through the user's browser."""
        host = self.headers.get("Host", "")
        name = urlsplit(f"//{host}").hostname or ""
        if self.server.local_only and name not in LOOPBACK:
            raise ApiError(HTTPStatus.FORBIDDEN, "Open NavAgent through its local address.")
        origin = self.headers.get("Origin")
        if self.command not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != host:
            raise ApiError(HTTPStatus.FORBIDDEN, "Requests from other sites are not allowed.")

    # ---------------------------------------------------------------- input

    def _body(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise ApiError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send JSON.")
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise ApiError(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required.") from None
        if not 0 <= size <= MAX_BODY:
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "The request is too large.")
        try:
            data = json.loads(self.rfile.read(size))
        except ValueError:
            raise ApiError(HTTPStatus.BAD_REQUEST, "The request is not valid JSON.") from None
        if not isinstance(data, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "The request must be a JSON object.")
        return data

    # ------------------------------------------------------------- handlers

    def _status(self) -> None:
        self._json(self.server.status())

    def _scenes(self) -> None:
        self._json({"scenes": self.server.library.list()})

    def _save_scene(self) -> None:
        body = self._body()
        replaces = body.get("replaces")
        self._json(self.server.library.save(read_scene(body.get("scene")), replaces if isinstance(replaces, str) else None))

    def _delete_scene(self, key: str) -> None:
        self.server.library.delete(key)
        self._json({"deleted": key})

    def _check(self) -> None:
        self._json(analyze(read_scene(self._body().get("scene")).constraints).to_json())

    def _order(self) -> None:
        self._json(stop_order(read_scene(self._body().get("scene"))))

    def _plan(self) -> None:
        """Stream progress events and then the outcome, one JSON object per line."""
        body = self._body()
        scene = read_scene(body.get("scene"))
        session = body.get("session")
        if isinstance(session, dict):  # the scene on screen wins over the one in the session
            session = {**session, "scene_id": scene.id, "constraints": scene.constraints.to_json()}
        settings = self.server.settings
        provider = body.get("provider") or settings.provider
        if provider not in PROVIDERS:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"Unknown provider '{provider}'.")
        settings = replace(settings, provider=provider)
        if not self.server.slots.acquire(blocking=False):
            raise ApiError(HTTPStatus.TOO_MANY_REQUESTS, "Other requests are still being planned. Try again in a moment.")
        gone = threading.Event()

        def emit(payload: dict) -> None:
            try:
                self.wfile.write(json.dumps(payload, default=str).encode() + b"\n")
                self.wfile.flush()
            except OSError:
                gone.set()

        def on_event(event: dict) -> None:
            if event["event"] in STREAMED_EVENTS:
                emit({"type": "event", **event})

        try:
            self.close_connection = True
            self._headers(HTTPStatus.OK, "application/x-ndjson")
            outcome = plan(body.get("request"), scene, session=session or None, scene_dir=self.server.library.folder,
                           settings=settings, on_event=on_event, should_stop=lambda: gone.is_set() or self._hung_up())
            emit({"type": "result", "result": outcome.result, "session": outcome.session})
        except Cancelled:
            pass
        finally:
            self.server.slots.release()

    def _hung_up(self) -> bool:
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _static(self) -> None:
        name = self._path().lstrip("/") or "index.html"
        path = WEB / name
        if "/" in name or "\\" in name or path.suffix not in CONTENT_TYPES or not path.is_file():
            raise ApiError(HTTPStatus.NOT_FOUND, "Not found.")
        self._send(path.read_bytes(), CONTENT_TYPES[path.suffix])

    # --------------------------------------------------------------- output

    def _json(self, data: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(json.dumps(data).encode(), "application/json", status)

    def _send(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        try:
            self._headers(status, content_type, len(body))
            if self.command != "HEAD":
                self.wfile.write(body)
        except ConnectionError:
            self.close_connection = True

    def _headers(self, status: HTTPStatus, content_type: str, length: int | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature of the base class
        pass


def create_app(host: str = "127.0.0.1", port: int = 8765, *, scenes: Path | None = None, settings: Settings | None = None,
               tries: int = 1) -> App:
    """Bind the app, moving on to the next port when one is taken."""
    from .config import load_settings

    library = SceneLibrary(scenes)
    settings = settings or load_settings()
    for attempt in range(tries):
        try:
            return App((host, port + attempt if port else 0), library, settings)
        except OSError:
            if attempt == tries - 1:
                raise
    raise AssertionError("unreachable")
