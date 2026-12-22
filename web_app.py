"""VirtualVet in the browser: a chat page that takes questions and pig photos.

Run:   python web_app.py                 then open http://127.0.0.1:7860
       python web_app.py --host 0.0.0.0  to let phones on the same Wi-Fi open http://<this Mac's IP>:7860
                                         (anyone on that network can use it: there is no password)

Needs the same things as vet_agent.py: Ollama running, .env with the keys, and the built index.
"""

import argparse
import base64
import binascii
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import kb
from vet_agent import Case, VetAgent

HERE = Path(__file__).resolve().parent
PAGE = HERE / "web" / "index.html"
MAX_PHOTOS = 4
MAX_PHOTO_BYTES = 8 * 1024 * 1024      # per photo, after the browser has shrunk it
MAX_QUESTION_CHARS = 4000
CASE_IDLE_HOURS = 6                    # forget a conversation after this long without messages

agent: VetAgent | None = None
cases: dict[str, tuple[Case, float]] = {}
cases_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    print("Starting VirtualVet (connecting to the knowledge base)...")
    agent = VetAgent()
    print("Ready.")
    yield
    agent.close()


app = FastAPI(title="VirtualVet", lifespan=lifespan, docs_url=None, redoc_url=None)


class AskRequest(BaseModel):
    case_id: str = Field(default="", max_length=64)
    question: str = Field(default="", max_length=MAX_QUESTION_CHARS)
    photos: list[str] = Field(default_factory=list, max_length=MAX_PHOTOS)   # data URLs or base64
    language: Literal["auto", "en", "rw"] = "auto"                          # answer language


class NewCaseRequest(BaseModel):
    case_id: str = Field(default="", max_length=64)


def get_case(case_id: str) -> tuple[str, Case]:
    now = time.time()
    with cases_lock:
        for old_id in [k for k, (_, seen) in cases.items() if now - seen > CASE_IDLE_HOURS * 3600]:
            del cases[old_id]
        if case_id not in cases:
            case_id = uuid.uuid4().hex
            cases[case_id] = (Case(), now)
        case = cases[case_id][0]
        cases[case_id] = (case, now)
        return case_id, case


def decode_photo(data: str) -> bytes:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(400, "A photo could not be read.")
    if len(raw) > MAX_PHOTO_BYTES:
        raise HTTPException(413, "A photo is too large.")
    return raw


def figure_url(image_path: str) -> str:
    return "/figures/" + image_path if image_path else ""


@app.get("/")
def page():
    return FileResponse(PAGE, media_type="text/html")


@app.post("/api/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question and not req.photos:
        raise HTTPException(400, "Type a question or add a photo.")
    case_id, case = get_case(req.case_id)
    with tempfile.TemporaryDirectory(prefix="virtualvet-") as tmp:
        paths = []
        for n, data in enumerate(req.photos):
            path = Path(tmp) / f"photo_{n}.jpg"
            path.write_bytes(decode_photo(data))
            paths.append(path)
        try:
            answer = agent.ask(question, paths, case=case, language=req.language)
        except Exception as e:
            raise HTTPException(500, f"Sorry, the answer failed: {e}")
    return {
        "case_id": case_id,
        "text": answer.text,
        "warnings": answer.warnings,
        "model": answer.model,
        "language": answer.language,
        "sources": [{"n": s["n"], "title": s.get("title") or s.get("source"), "file": s.get("source"),
                     "page": s.get("page"), "kind": s.get("chunk_type"), "caption": s.get("caption") or "",
                     "image": figure_url(s.get("image_path") or "")} for s in answer.sources],
        "similar_pictures": [{"title": r.get("title") or r.get("source"), "page": r.get("page"),
                              "caption": r.get("caption") or " ".join((r.get("text") or "").split())[:120],
                              "image": figure_url(r.get("image_path") or "")}
                             for r in answer.similar_pictures if r.get("image_path")],
    }


@app.post("/api/new")
def new_case(req: NewCaseRequest):
    with cases_lock:
        cases.pop(req.case_id, None)
    return {"case_id": get_case("")[0]}


@app.get("/figures/{image_path:path}")
def figure(image_path: str):
    """Serve a figure picture from output/ (pictures only, nothing outside that folder)."""
    root = kb.output_dir().resolve()
    path = (root / image_path).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in (".png", ".jpg", ".jpeg") or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the VirtualVet web page.")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other devices on your network")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    print(f"Open http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
