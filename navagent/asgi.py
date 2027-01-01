"""FastAPI entry point for hosted NavAgent deployments."""
import asyncio
import json
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from http import HTTPStatus
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .agent import plan
from .config import PROVIDERS, load_settings
from .errors import Cancelled
from .feasibility import analyze
from .server import (MAX_BODY, MAX_PLANS, STREAMED_EVENTS, WEB, ApiError, SceneLibrary,
                     app_status, read_scene, stop_order)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.library = SceneLibrary()
    app.state.settings = load_settings()
    app.state.slots = threading.BoundedSemaphore(MAX_PLANS)
    yield


app = FastAPI(title="NavAgent", lifespan=lifespan)


@app.middleware("http")
async def guard(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != request.headers.get("host"):
        return JSONResponse({"error": "Requests from other sites are not allowed."}, status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.url.path not in ("/docs", "/redoc", "/docs/oauth2-redirect"):
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'"
    return response


@app.exception_handler(ApiError)
async def api_error(request: Request, exc: ApiError):
    return JSONResponse({"error": str(exc)}, status_code=exc.status)


async def json_body(request: Request) -> dict:
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise ApiError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send JSON.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BODY:
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "The request is too large.")
        data.extend(chunk)
    try:
        body = json.loads(data)
    except ValueError:
        raise ApiError(HTTPStatus.BAD_REQUEST, "The request is not valid JSON.") from None
    if not isinstance(body, dict):
        raise ApiError(HTTPStatus.BAD_REQUEST, "The request must be a JSON object.")
    return body


@app.get("/api/status")
def status():
    return app_status(app.state.settings)


@app.get("/api/scenes")
def scenes():
    return {"scenes": app.state.library.list()}


@app.post("/api/scenes")
def save(body: dict = Depends(json_body)):
    key = body.get("replaces")
    return app.state.library.save(read_scene(body.get("scene")), key if isinstance(key, str) else None)


@app.delete("/api/scenes/{key}")
def delete(key: str):
    app.state.library.delete(key)
    return {"deleted": key}


@app.post("/api/check")
def check(body: dict = Depends(json_body)):
    return analyze(read_scene(body.get("scene")).constraints).to_json()


@app.post("/api/order")
def order(body: dict = Depends(json_body)):
    return stop_order(read_scene(body.get("scene")))


@app.post("/api/plan")
async def stream_plan(body: dict = Depends(json_body)):
    scene = read_scene(body.get("scene"))
    session = body.get("session")
    if isinstance(session, dict):
        session = {**session, "scene_id": scene.id, "constraints": scene.constraints.to_json()}
    provider = body.get("provider") or app.state.settings.provider
    if provider not in PROVIDERS:
        raise ApiError(HTTPStatus.BAD_REQUEST, "Unknown provider.")
    settings = replace(app.state.settings, provider=provider)
    if not app.state.slots.acquire(blocking=False):
        raise ApiError(HTTPStatus.TOO_MANY_REQUESTS, "Other requests are still being planned.")
    loop = asyncio.get_running_loop()
    messages = asyncio.Queue()
    cancelled = threading.Event()

    def emit(message):
        loop.call_soon_threadsafe(messages.put_nowait, message)

    def on_event(event):
        if event["event"] in STREAMED_EVENTS:
            emit({"type": "event", **event})

    def run():
        try:
            outcome = plan(body.get("request"), scene, session=session or None, scene_dir=app.state.library.folder,
                           settings=settings, on_event=on_event, should_stop=cancelled.is_set)
            emit({"type": "result", "result": outcome.result, "session": outcome.session})
        except Cancelled:
            pass
        finally:
            app.state.slots.release()
            emit(None)

    async def lines():
        try:
            while (message := await messages.get()) is not None:
                yield json.dumps(message, default=str) + "\n"
        finally:
            cancelled.set()

    threading.Thread(target=run, daemon=True).start()
    return StreamingResponse(lines(), media_type="application/x-ndjson")


app.mount("/", StaticFiles(directory=WEB, html=True), name="ui")
