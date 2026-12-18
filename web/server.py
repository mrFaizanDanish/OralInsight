"""Oral Insight web server: the API and the page. Start it with:  python server.py [--open] [--port 8000]

The server keeps nothing about a user. The page holds the case and sends along what each call needs;
photos are handled in memory only and are never written to disk.
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
import time
import urllib.request
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartParser

import engine

log = logging.getLogger("oral_insight")
STATIC = Path(__file__).resolve().parent / "static"
MAX_PHOTO = 20 * 1024 * 1024
MAX_BODY = MAX_PHOTO + 1024 * 1024          # the photo plus the form around it
TOO_LARGE = "This photo is larger than 20 MB. Please use a smaller copy."
# Uploads above this size would be put in a temporary file; keep every accepted photo in memory instead.
MultiPartParser.spool_max_size = MAX_BODY + 1


@asynccontextmanager
async def lifespan(_):
    engine.load_models()
    log.info("models loaded on %s", engine.DEVICE)
    yield


# The interactive API pages of FastAPI load scripts from the internet, so they are switched off.
app = FastAPI(title="Oral Insight", lifespan=lifespan, docs_url=None, redoc_url=None)


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


class BodyLimit:
    """Refuse a request body above MAX_BODY without keeping it, whatever length it claims to have."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.inner(scope, receive, send)
        parts, size, more = [], 0, True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk, more = message.get("body", b""), message.get("more_body", False)
            size += len(chunk)
            if size <= MAX_BODY:
                parts.append(chunk)
            else:                     # read to the end, so that the browser receives the answer, but keep nothing
                parts.clear()
                if size > 20 * MAX_BODY:
                    break
        if size > MAX_BODY:
            return await error(413, TOO_LARGE)(scope, receive, send)
        body, sent = b"".join(parts), False
        parts.clear()

        async def replay():
            nonlocal body, sent
            if sent:
                return await receive()
            sent, whole = True, body
            body = b""
            return {"type": "http.request", "body": whole, "more_body": False}

        await self.inner(scope, replay, send)


app.add_middleware(BodyLimit)


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache" if request.method == "GET" else "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    # nothing may be loaded from another site: the app works offline
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'"
    return response


# ------------------------------------------------------------------ errors: always a short message, never a traceback
@app.exception_handler(engine.PhotoError)
async def photo_error(_, exc):
    return error(415, str(exc))


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    return error(422, readable(exc, photo=request.url.path in ("/api/analyse", "/api/report")))


@app.exception_handler(StarletteHTTPException)
async def http_error(_, exc):
    return error(exc.status_code, str(exc.detail))


@app.exception_handler(Exception)
async def unexpected(_, exc):
    log.error("unexpected error", exc_info=exc)
    return error(500, "Something went wrong. Please try again.")


def readable(exc, photo=False) -> str:
    problems = exc.errors()
    if photo and any("photo" in problem["loc"] for problem in problems):
        return "No photo was received. Please choose a JPG or PNG."
    for problem in problems:
        if problem["type"] == "value_error":
            return str(problem["ctx"]["error"])
    return "The request is not complete or not valid."


# ------------------------------------------------------------------ what the page sends
LEVELS = ("High", "Moderate", "Low")


def check_values(values: dict, fields) -> dict:
    options = engine.field_options()
    for field in fields:
        if values.get(field) is None:
            raise ValueError(f"A value is missing: {engine.label(field)}.")
        if values[field] not in options[field]:
            raise ValueError(f"This is not a valid value for {engine.label(field)}.")
    return {field: values[field] for field in fields}


class PhotoFindings(BaseModel):
    findings: dict[str, str | None]

    @field_validator("findings")
    @classmethod
    def complete(cls, values):
        return check_values(values, [f for f in engine.INPUT_ORDER if f not in engine.MANUAL_FIELDS])


class PlanRequest(BaseModel):
    inputs: dict[str, str | None]               # the 12 values
    edited: list[str] = []                      # automatic findings the dentist changed
    estimated: list[str] = []                   # exam entries still at the value guessed from the photo
    confidence: dict[str, str] = {}             # level of each automatic finding

    @field_validator("inputs")
    @classmethod
    def complete(cls, values):
        return check_values(values, engine.INPUT_ORDER)

    @field_validator("confidence")
    @classmethod
    def known(cls, values):
        if any(f not in engine.FIELDS or level not in LEVELS for f, level in values.items()):
            raise ValueError("The confidence levels are not valid.")
        return values


class Alternative(BaseModel):
    plan: str


class Plan(BaseModel):
    plan: str
    material: str = ""
    reasons: list[str] = []
    alternatives: list[Alternative] = []
    confidence: str = ""
    confidence_reasons: list[str] = []
    notes: list[str] = []


class Box(BaseModel):
    fdi: int = Field(ge=11, le=48)
    box: list[float] = Field(min_length=4, max_length=4)

    @field_validator("box")
    @classmethod
    def ordered(cls, box):
        if not all(abs(value) < 1e6 for value in box) or box[2] < box[0] or box[3] < box[1]:
            raise ValueError("A tooth box is not valid.")
        return box


class ReportRequest(BaseModel):
    inputs: dict[str, str | None]
    plan: Plan
    fdi: int | None = None
    teeth: list[Box] = Field([], max_length=64)
    gaps: list[Box] = Field([], max_length=64)

    @field_validator("inputs")
    @classmethod
    def complete(cls, values):
        return check_values(values, engine.INPUT_ORDER)


def photo_bytes(photo: UploadFile) -> bytes:
    data = photo.file.read()
    if len(data) > MAX_PHOTO:
        raise HTTPException(413, TOO_LARGE)
    return data


# ------------------------------------------------------------------ API
# Plain functions: FastAPI runs each call in its own thread, so one analysis does not block another user.
@app.get("/api/health")
def health():
    return {"status": "ok", "device": engine.DEVICE}


@app.post("/api/analyse")
def analyse(photo: UploadFile = File(...)):
    return engine.analyse(photo_bytes(photo))


@app.post("/api/estimate")
def estimate(request: PhotoFindings):
    return engine.estimate_exam(request.findings)


@app.post("/api/plan")
def plan(request: PlanRequest):
    return engine.create_plan(request.inputs, request.confidence, request.edited, request.estimated)


@app.post("/api/report")
def report(photo: UploadFile = File(...), data: str = Form(...)):
    try:
        wanted = ReportRequest.model_validate(json.loads(data))
    except ValidationError as exc:
        raise HTTPException(422, readable(exc)) from None
    except ValueError:
        raise HTTPException(422, "The request is not complete or not valid.") from None
    page = engine.make_report(
        photo_bytes(photo), wanted.inputs, wanted.plan.model_dump(), wanted.fdi,
        [tooth.model_dump() for tooth in wanted.teeth], [gap.model_dump() for gap in wanted.gaps],
    )
    return HTMLResponse(page, headers={
        "Content-Disposition": 'attachment; filename="oral_insight_treatment_plan.html"'})


# ------------------------------------------------------------------ page
@app.get("/", include_in_schema=False)
def page():
    return FileResponse(STATIC / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC / "logo.png")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def is_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as answer:
            return json.load(answer).get("status") == "ok"
    except (OSError, ValueError, AttributeError):
        return False


def open_when_ready(port: int):
    for _ in range(600):          # loading the models takes a few seconds, up to a minute on a slow computer
        if is_running(port):
            webbrowser.open(f"http://localhost:{port}")
            return
        time.sleep(0.5)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Oral Insight web server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 (default) keeps the app on this computer")
    parser.add_argument("--open", action="store_true", help="open the page in the browser once the models are loaded")
    options = parser.parse_args()
    if is_running(options.port):
        print(f"Oral Insight is already running on http://localhost:{options.port}")
        if options.open:
            webbrowser.open(f"http://localhost:{options.port}")
        return
    if options.open:
        threading.Thread(target=open_when_ready, args=(options.port,), daemon=True).start()
    print(f"Starting Oral Insight on http://localhost:{options.port} (press Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host=options.host, port=options.port, log_level="info")


if __name__ == "__main__":
    main()
