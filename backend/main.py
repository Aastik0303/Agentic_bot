import base64
import io
import math
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Header, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import data_analysis as da
from agents import (
    CodeAgent,
    DataAnalystAgent,
    DeepResearcherAgent,
    DocumentRAGAgent,
    GeneralChatbotAgent,
    YouTubeRAGAgent,
)
from orchestrator import route


ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"

AGENTS_META = {
    "auto": {"name": "Auto Route", "desc": "LangGraph Orchestrator", "color": "#38bdf8"},
    "general": {"name": "General Chatbot", "desc": "Gemini/Groq fallback", "color": "#38bdf8"},
    "code": {"name": "Code Agent", "desc": "Groq Llama 3.3", "color": "#818cf8"},
    "document": {"name": "Document RAG", "desc": "HuggingFace + FAISS", "color": "#34d399"},
    "youtube": {"name": "YouTube RAG", "desc": "Transcript + RAG", "color": "#f472b6"},
    "researcher": {"name": "Deep Researcher", "desc": "Web + synthesis", "color": "#fbbf24"},
}


class ChatRequest(BaseModel):
    message: str
    agent: str = "auto"


class YouTubeRequest(BaseModel):
    url: str


class PlotRequest(BaseModel):
    plot_type: str
    x_col: str | None = None
    y_col: str | None = None
    hue_col: str | None = None
    title: str | None = None


class DataChatRequest(BaseModel):
    message: str


@dataclass
class AppSession:
    agents: dict[str, Any] = field(default_factory=lambda: {
        "general": GeneralChatbotAgent(),
        "code": CodeAgent(),
        "document": DocumentRAGAgent(),
        "youtube": YouTubeRAGAgent(),
        "researcher": DeepResearcherAgent(),
    })
    data_analyst: DataAnalystAgent = field(default_factory=DataAnalystAgent)
    chat_history: list[dict[str, Any]] = field(default_factory=list)
    data_chat: list[dict[str, Any]] = field(default_factory=list)
    data_df: pd.DataFrame | None = None
    data_eda: dict[str, Any] | None = None
    last_agent: str | None = None


sessions: dict[str, AppSession] = {}
sessions_lock = Lock()

app = FastAPI(title="NeuralNexus API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _session(response: Response, session_id: str | None) -> tuple[str, AppSession]:
    sid = session_id or str(uuid.uuid4())
    with sessions_lock:
        state = sessions.setdefault(sid, AppSession())
    response.headers["X-Session-Id"] = sid
    return sid, state


def _file_buffer(filename: str, payload: bytes) -> io.BytesIO:
    buf = io.BytesIO(payload)
    buf.name = filename
    return buf


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, tuple):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    return value


def _frame_records(df: pd.DataFrame, limit: int = 50) -> list[dict[str, Any]]:
    return _clean(df.head(limit).replace({np.nan: None}).to_dict(orient="records"))


def _data_payload(state: AppSession) -> dict[str, Any]:
    df = state.data_df
    eda = state.data_eda
    if df is None or eda is None:
        return {"loaded": False}

    corr = eda.get("corr")
    return {
        "loaded": True,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": df.columns.tolist(),
        "num_cols": eda["num_cols"],
        "cat_cols": eda["cat_cols"],
        "nulls": _clean(eda["nulls"]),
        "dtypes": _clean(eda["dtypes"]),
        "duplicates": int(eda["duplicates"]),
        "memory": eda["memory"],
        "corr": None if corr is None else {
            "columns": corr.columns.tolist(),
            "values": _clean(corr.replace({np.nan: None}).values.tolist()),
        },
        "preview": _frame_records(df),
    }


def _image_data_url(payload: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(payload).decode("ascii")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/agents")
def agents() -> dict[str, Any]:
    return {"agents": AGENTS_META}


@app.post("/api/chat")
def chat(
    request: ChatRequest,
    response: Response,
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message is required.")
    if request.agent not in AGENTS_META:
        raise HTTPException(status_code=400, detail="Unknown agent.")

    sid, state = _session(response, x_session_id)
    history = [{"role": m["role"], "content": m["content"]} for m in state.chat_history]
    override = None if request.agent == "auto" else request.agent
    agent_key = route(message, override)
    agent = state.agents[agent_key]

    try:
        answer = "".join(agent.stream(message, history))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    state.chat_history.append({"role": "user", "content": message})
    state.chat_history.append({"role": "assistant", "content": answer, "agent": agent_key})
    state.last_agent = agent_key
    return {
        "session_id": sid,
        "message": {"role": "assistant", "content": answer, "agent": agent_key},
        "agent": AGENTS_META[agent_key],
    }


@app.post("/api/chat/reset")
def reset_chat(response: Response, x_session_id: str | None = Header(default=None)) -> dict[str, str]:
    _, state = _session(response, x_session_id)
    state.chat_history.clear()
    state.last_agent = None
    return {"status": "cleared"}


@app.post("/api/documents")
async def ingest_document(
    response: Response,
    file: UploadFile = File(...),
    x_session_id: str | None = Header(default=None),
) -> dict[str, str]:
    _, state = _session(response, x_session_id)
    payload = await file.read()
    try:
        result = state.agents["document"].ingest(_file_buffer(file.filename or "document", payload))
        return {"message": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/youtube")
def ingest_youtube(
    request: YouTubeRequest,
    response: Response,
    x_session_id: str | None = Header(default=None),
) -> dict[str, str]:
    _, state = _session(response, x_session_id)
    if not request.url.strip():
        raise HTTPException(status_code=400, detail="YouTube URL is required.")
    try:
        return {"message": state.agents["youtube"].ingest(request.url.strip())}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/data/upload")
async def upload_data(
    response: Response,
    file: UploadFile = File(...),
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    _, state = _session(response, x_session_id)
    payload = await file.read()
    try:
        state.data_df = da.load_df(_file_buffer(file.filename or "data.csv", payload))
        state.data_eda = da.get_eda(state.data_df)
        state.data_chat.clear()
        return _data_payload(state)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/data")
def get_data(response: Response, x_session_id: str | None = Header(default=None)) -> dict[str, Any]:
    _, state = _session(response, x_session_id)
    return _data_payload(state)


@app.post("/api/data/plot")
def plot_data(
    request: PlotRequest,
    response: Response,
    x_session_id: str | None = Header(default=None),
) -> dict[str, str]:
    _, state = _session(response, x_session_id)
    if state.data_df is None:
        raise HTTPException(status_code=400, detail="Upload a dataset first.")
    try:
        img = da.make_plot(
            state.data_df,
            request.plot_type,
            x_col=request.x_col,
            y_col=request.y_col,
            hue_col=request.hue_col,
            title=request.title,
        )
        return {"image": _image_data_url(img)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/data/chat")
def data_chat(
    request: DataChatRequest,
    response: Response,
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    _, state = _session(response, x_session_id)
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message is required.")
    if state.data_df is None or state.data_eda is None:
        raise HTTPException(status_code=400, detail="Upload a dataset first.")

    history = [
        {"role": m["role"], "content": m["content"] if m.get("type") != "plot" else "[chart]"}
        for m in state.data_chat
    ]
    state.data_chat.append({"role": "user", "content": message, "type": "text"})
    replies: list[dict[str, str]] = []
    text = ""

    try:
        for chunk in state.data_analyst.stream_with_data(message, history, state.data_df, state.data_eda):
            if isinstance(chunk, dict) and chunk.get("tool") == "plot":
                img = da.make_plot(
                    state.data_df,
                    plot_type=chunk.get("type", "histogram"),
                    x_col=chunk.get("x"),
                    y_col=chunk.get("y"),
                    hue_col=chunk.get("hue"),
                    title=chunk.get("title"),
                )
                image = _image_data_url(img)
                item = {"role": "assistant", "type": "plot", "content": image}
                state.data_chat.append(item)
                replies.append(item)
            else:
                text += str(chunk)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if text:
        item = {"role": "assistant", "type": "text", "content": text}
        state.data_chat.append(item)
        replies.append(item)

    return {"messages": replies}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND / "index.html")


if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
