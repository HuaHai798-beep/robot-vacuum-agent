"""Local HTTP entry point for the robot vacuum Agent."""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, Protocol
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, StringConstraints

from utils.config_handler import chroma_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    thread_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


class ChatResponse(BaseModel):
    thread_id: str
    answer: str


class ChatAgent(Protocol):
    def execute_stream(self, query: str, *, user_id: str, thread_id: str,
                       trace: dict) -> Iterator[str]: ...
    def close(self) -> None: ...


def build_agent(memory_dir: Path) -> ChatAgent:
    from agent.react_agent import ReactAgent

    return ReactAgent(memory_dir=memory_dir)


@asynccontextmanager
async def lifespan(app: FastAPI):
    user_id = os.getenv("AGENT_USER_ID", "1001").strip()
    if not 1 <= len(user_id) <= 128:
        raise ValueError("AGENT_USER_ID 须为 1 至 128 个字符")
    memory_dir = Path(os.getenv("AGENT_API_MEMORY_DIR") or get_abs_path(".agent_memory/api"))
    agent = build_agent(memory_dir)
    app.state.agent = agent
    app.state.user_id = user_id
    try:
        yield
    finally:
        agent.close()


app = FastAPI(title="扫地机器人客服 Agent", lifespan=lifespan)


@app.middleware("http")
async def log_request(request: Request, call_next):
    request_id = uuid4().hex
    request.state.request_id = request_id
    start = perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    route = getattr(request.scope.get("route"), "path", "-")
    logger.info("[api] request_id=%s method=%s route=%s status=%s latency_ms=%.1f",
                request_id, request.method, route, response.status_code,
                (perf_counter() - start) * 1000)
    return response


def _chunk_count() -> int | None:
    """Count indexed chunks without loading embeddings (read-only SQLite query)."""
    try:
        db = Path(get_abs_path(chroma_conf["persist_directory"])) / "chroma.sqlite3"
        if not db.exists():
            return 0
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=5)
        try:
            row = con.execute(
                "select count(*) from embedding_metadata where key='chroma:document'"
            ).fetchone()
            return int(row[0]) if row else 0
        finally:
            con.close()
    except Exception:
        logger.warning("[api]无法读取向量库块数", exc_info=True)
        return None


@app.get("/health")
def health() -> dict[str, object]:
    chunks = _chunk_count()
    return {"status": "ok" if chunks else "degraded", "chunks": chunks}


@app.post("/chat", response_model=ChatResponse, responses={503: {"description": "Agent 暂不可用"}})
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    trace: dict = {}
    try:
        answer = "".join(request.app.state.agent.execute_stream(
            payload.message, user_id=request.app.state.user_id,
            thread_id=payload.thread_id, trace=trace,
        )).strip()
    except Exception as exc:
        logger.error("[api] request_id=%s error=%s",
                     request.state.request_id, type(exc).__name__)
        raise HTTPException(status_code=503, detail="客服暂不可用，请稍后重试。") from exc
    if not answer or trace.get("failed"):
        raise HTTPException(status_code=503, detail="客服暂不可用，请稍后重试。")
    return ChatResponse(thread_id=payload.thread_id, answer=answer)
