"""SUKOON web server: the JSON API and the built React app.  Run: python -m app.server

It listens on this computer only, at http://127.0.0.1:8471 (set PORT to change it).
Student text is analysed in memory and is never written to disk or logged.
Set SUKOON_COUNSELLOR_CODE to require a code for student trends.
"""
import hmac
import os
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sukoon import trends
from sukoon.evaluate import read_jsonl
from sukoon.pipeline import Analyser
from sukoon.safety import HELPLINES, MESSAGE, SUPPORT

ROOT = Path(__file__).resolve().parent.parent
LOCK = threading.Lock()         # one text at a time: the model needs about 1.5 GB


@lru_cache(maxsize=1)
def _load():
    return Analyser()


def analyse(text):
    with LOCK:
        return _load()(text)


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=lambda: analyse("ready"), daemon=True).start()      # load the model while the page opens
    yield


app = FastAPI(title="SUKOON", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class Post(BaseModel):
    text: str = Field(min_length=1, max_length=3000)


@app.post("/api/analyse")
def api_analyse(post: Post):
    res = analyse(post.text)
    concern = any(f["concern"] for f in res["frames"])
    return {**res, "engine": _load().engine,
            "message": MESSAGE[res["lang"]] if res["high_risk"] else SUPPORT[res["lang"]] if concern else None,
            "helplines": [{"name": n, "number": p, "hours": h} for n, p, h in HELPLINES]}      # always: the filter misses messages


@app.post("/api/checkins", status_code=201)
def api_checkin(post: Post):
    """Analyse the text again on the server and keep only the anonymous record."""
    rec = trends.record(analyse(post.text))
    if not rec["concerns"]:
        raise HTTPException(422, "This text has nothing to count.")
    trends.save(rec)
    return {"counted": rec}


@lru_cache(maxsize=1)
def demo_records():
    """Public dataset sentences with rule-made labels, to show the dashboard before any student has used the app."""
    return read_jsonl(ROOT / "data/processed/demo_records.jsonl")


@app.get("/api/trends")
def api_trends(source: Literal["checkins", "demo"] = "checkins", lang: Annotated[list[Literal["en", "ru", "ur"]], Query()] = ["en", "ru", "ur"],
               x_counsellor_code: Annotated[str, Header()] = ""):
    if source == "demo":
        return trends.summary(demo_records(), lang)
    code = os.environ.get("SUKOON_COUNSELLOR_CODE")
    if code and not hmac.compare_digest(code.encode(), x_counsellor_code.encode()):
        raise HTTPException(401, "Enter the counsellor code to see student trends.")
    return trends.summary(trends.load(), lang)


if (ROOT / "web/dist").exists():
    app.mount("/", StaticFiles(directory=ROOT / "web/dist", html=True))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8471)), log_level="warning")
