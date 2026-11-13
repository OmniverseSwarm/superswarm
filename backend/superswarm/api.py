"""HTTP API for the frontend. One FastAPI app, one APIController that owns every run."""

import io
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pypdf import PdfReader

from . import llm
from .controller import APIController

MAX_FILE_BYTES = 25 * 1024 * 1024
TEXT_TYPES = {".md", ".txt", ".csv", ".json"}
ALLOWED_TYPES = TEXT_TYPES | {".pdf"}


def extract_text(name, data):
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise HTTPException(400, f"{name}: unsupported file type")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(400, f"{name}: larger than 25 MB")
    if suffix == ".pdf":
        try:
            return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
        except Exception as exc:
            raise HTTPException(400, f"{name}: unreadable PDF") from exc
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(400, f"{name}: not UTF-8 text") from exc


def in_thread(fn, *args):
    """Runs go in daemon threads, not BackgroundTasks, so stopping the server never waits on one."""
    threading.Thread(target=fn, args=args, daemon=True).start()


def create_app(controller: APIController | None = None, launch=in_thread) -> FastAPI:
    controller = controller or APIController()
    app = FastAPI(title="SuperSwarm")
    app.state.controller = controller

    @app.get("/api/projects")
    def list_projects():
        return controller.list()

    @app.get("/api/projects/{run_id}")
    def get_project(run_id: str):
        run = controller.get(run_id)
        if run is None:
            raise HTTPException(404, "project not found")
        return run

    @app.post("/api/projects", status_code=202)
    async def create_project(
        goal: str = Form(...),
        files: list[UploadFile] = File(...),
    ):
        if not controller.ready():
            raise HTTPException(503, f"no model configured: set {', '.join(llm.missing())} in backend/.env")
        goal = goal.strip()
        if not goal:
            raise HTTPException(400, "goal is required")
        sections, meta, has_text = [], [], False
        for upload in files:
            data = await upload.read()
            text = extract_text(upload.filename or "file", data)
            has_text = has_text or bool(text.strip())
            sections.append(f"# {upload.filename}\n\n{text}")
            meta.append({"name": upload.filename, "size": len(data)})
        if not has_text:
            raise HTTPException(400, "files contain no text")

        documents = "\n\n".join(sections)
        run = dict(controller.create(goal, meta))  # snapshot: the run thread mutates the stored one
        launch(controller.execute, run["id"], goal, documents)
        return run

    return app


app = create_app()
