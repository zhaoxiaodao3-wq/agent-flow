"""FastAPI 服务层：把图包装成网页能调用的接口。

启动：
    uvicorn app.api.main:app --reload
    打开 http://127.0.0.1:8000

接口一览：
    GET    /api/health                    健康检查
    GET    /api/models                    可选模型
    GET    /api/sessions                  会话列表
    POST   /api/sessions                  新建会话
    DELETE /api/sessions/{id}             删除会话
    GET    /api/sessions/{id}/messages    历史消息
    POST   /api/chat                      普通问答
    POST   /api/chat/stream               SSE 流式

这一层只做“协议”：解析请求、校验、拼 config、把图的事件翻译成 SSE。
业务逻辑一行都不写在这里——否则脚本和测试就没法复用了。
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from app.config import get_settings
from app.graphs.assistant_graph import build_assistant_graph
from app.models_catalog import list_models, resolve_model_id
from app.store.sessions import SessionStore, make_title
from app.api.documents import router as documents_router
from app.rag import context as rag_context

logger = logging.getLogger("app.api")
settings = get_settings()
WEB_DIR = Path(__file__).resolve().parents[2] / "web"


def _config(session_id: str, model_id: str) -> dict[str, Any]:
    """LangGraph 的运行时配置：thread_id 决定记忆，model 决定用哪个模型。"""
    return {
        "configurable": {"thread_id": session_id, "model": model_id},
        "recursion_limit": 12,  # 防止工具循环失控
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时建一次，全局复用：图、检查点连接、会话库。

    注意：checkpointer 必须和进程同生命周期。每个请求新建一个，
    上一个请求的记忆就丢了。
    """
    Path(settings.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_path) as saver:
        app.state.graph = build_assistant_graph(checkpointer=saver)
        app.state.sessions = SessionStore(settings.app_db_path)
        logger.info("服务启动 model=%s", settings.describe())
        yield
    logger.info("服务关闭")


app = FastAPI(title="LangPilot API", version="0.3.0", lifespan=lifespan)
app.include_router(documents_router, prefix="/api/documents", tags=["documents"])


# ---------------------------------------------------------------------------
# 请求 / 响应模型
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=128)


class NewSessionRequest(BaseModel):
    model: str | None = None


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    model: str
    steps: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    elapsed_ms: int | None = None


# ---------------------------------------------------------------------------
# 依赖
# ---------------------------------------------------------------------------
def get_graph():
    graph = getattr(app.state, "graph", None)
    if graph is None:
        raise HTTPException(status_code=503, detail="服务尚未初始化，请检查启动日志")
    return graph


def get_sessions() -> SessionStore:
    store = getattr(app.state, "sessions", None)
    if store is None:
        raise HTTPException(status_code=503, detail="服务尚未初始化，请检查启动日志")
    return store


def _ensure_session(store: SessionStore, session_id: str | None, model: str | None) -> tuple[str, str]:
    """拿到一个可用的 (session_id, model)。没传 session_id 就新建一个。"""
    chosen_model = resolve_model_id(model)

    if session_id:
        existing = store.get(session_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        return existing.id, chosen_model

    created = store.create(model=chosen_model)
    return created.id, chosen_model


def _serialize(messages: list[Any]) -> list[dict[str, Any]]:
    """把 LangChain 的消息对象翻译成前端好渲染的结构。"""
    output: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            output.append({"role": "user", "content": str(message.content)})
        elif isinstance(message, AIMessage):
            tools = [call["name"] for call in (message.tool_calls or [])]
            if str(message.content).strip() or tools:
                output.append({"role": "assistant", "content": str(message.content), "tools": tools})
        elif isinstance(message, ToolMessage):
            continue  # 工具返回值属于内部过程，不展示给用户
    return output


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _jsonable(value: Any) -> Any:
    """把工具参数/返回值转成能安全序列化的结构。"""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except Exception:
        return str(value)


def _preview(value: Any, limit: int = 140) -> str:
    """工具结果预览：压平空白、截断，避免把整篇文档塞进前端。"""
    text = value
    if hasattr(value, "content"):
        text = value.content
    return " ".join(str(text).split())[:limit]


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict[str, Any]:
    from app.rag.store import get_knowledge_base

    return {
        "status": "ok",
        "model": settings.describe(),
        "mock_mode": settings.is_mock,
        "models": [option.id for option in list_models()],
        "knowledge_chunks": get_knowledge_base().count,
    }


@app.get("/api/models")
def models() -> list[dict[str, Any]]:
    return [
        {"id": option.id, "label": option.label, "mock": option.mock}
        for option in list_models()
    ]


@app.get("/api/sessions")
def sessions(limit: int = 50) -> list[dict[str, Any]]:
    return [session.to_dict() for session in get_sessions().list(limit=min(limit, 200))]


@app.post("/api/sessions", status_code=201)
def create_session(req: NewSessionRequest) -> dict[str, Any]:
    session = get_sessions().create(model=resolve_model_id(req.model))
    return session.to_dict()


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, Any]:
    if not get_sessions().delete(session_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"deleted": session_id}


@app.get("/api/sessions/{session_id}/messages")
async def session_messages(session_id: str) -> list[dict[str, Any]]:
    store = get_sessions()
    if store.get(session_id) is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    # 检查点是异步实现（AsyncSqliteSaver），必须用 aget_state
    snapshot = await get_graph().aget_state({"configurable": {"thread_id": session_id}})
    messages = snapshot.values.get("messages", []) if snapshot.values else []
    return _serialize(messages)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    """非流式：一次性返回完整回答，适合脚本、评测和批处理。"""
    store = get_sessions()
    session_id, model_id = _ensure_session(store, req.session_id, req.model)

    rag_context.start_collector()
    started = time.perf_counter()
    result = await get_graph().ainvoke(
        {"messages": [HumanMessage(req.message)]}, _config(session_id, model_id)
    )
    elapsed = int((time.perf_counter() - started) * 1000)
    store.touch(session_id, title=make_title(req.message), model=model_id)

    steps: list[dict[str, Any]] = []
    for message in result["messages"]:
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            steps.append({"type": "tool_call", "tools": [call["name"] for call in calls]})
        elif isinstance(message, ToolMessage):
            steps.append({"type": "tool_result", "content": str(message.content)[:200]})

    return ChatResponse(
        answer=str(result["messages"][-1].content),
        session_id=session_id,
        model=model_id,
        steps=steps,
        sources=rag_context.current(),
        elapsed_ms=elapsed,
    )


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """流式：逐 token 推送，首字延迟从秒级降到几百毫秒。"""
    store = get_sessions()
    session_id, model_id = _ensure_session(store, req.session_id, req.model)
    graph = get_graph()
    config = _config(session_id, model_id)
    store.touch(session_id, title=make_title(req.message), model=model_id)

    async def event_generator() -> AsyncIterator[str]:
        started = time.perf_counter()
        first_token_ms: int | None = None
        usage_total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        running: dict[str, float] = {}

        def elapsed_ms() -> int:
            return int((time.perf_counter() - started) * 1000)

        yield _sse("start", {"session_id": session_id, "model": model_id, "at": time.time()})
        rag_context.start_collector()

        try:
            # astream_events 会给出每个 Runable 的细粒度事件（工具开始/结束、模型流式输出……），
            # 这是做「执行轨迹」最省事的方式——不用自己埋点。
            async for event in graph.astream_events(
                {"messages": [HumanMessage(req.message)]}, config, version="v2"
            ):
                kind = event.get("event")
                metadata = event.get("metadata") or {}
                run_id = str(event.get("run_id", ""))

                if kind == "on_tool_start":
                    running[run_id] = time.perf_counter()
                    yield _sse(
                        "step",
                        {
                            "id": run_id,
                            "kind": "tool",
                            "name": event.get("name", ""),
                            "args": _jsonable(event.get("data", {}).get("input", {})),
                            "status": "running",
                        },
                    )

                elif kind == "on_tool_end":
                    started_at = running.pop(run_id, None)
                    text = _preview(event.get("data", {}).get("output"))
                    yield _sse(
                        "step",
                        {
                            "id": run_id,
                            "kind": "tool",
                            "name": event.get("name", ""),
                            "status": "error" if text.startswith("Error") else "ok",
                            "duration_ms": int((time.perf_counter() - started_at) * 1000) if started_at else None,
                            "preview": text,
                        },
                    )

                elif kind == "on_tool_error":
                    running.pop(run_id, None)
                    yield _sse(
                        "step",
                        {
                            "id": run_id,
                            "kind": "tool",
                            "name": event.get("name", ""),
                            "status": "error",
                            "preview": _preview(event.get("data", {}).get("error")),
                        },
                    )

                elif kind == "on_chat_model_stream":
                    # 只转发 agent 节点的正文；工具节点输出的是检索原文，不该当答案
                    if metadata.get("langgraph_node") != "agent":
                        continue
                    chunk = event.get("data", {}).get("chunk")
                    text = getattr(chunk, "content", "")
                    if not text:
                        continue
                    if first_token_ms is None:
                        first_token_ms = elapsed_ms()
                    yield _sse("token", {"text": text})

                elif kind == "on_chat_model_end":
                    output = event.get("data", {}).get("output")
                    meta = getattr(output, "usage_metadata", None)
                    if meta:
                        for key in usage_total:
                            usage_total[key] += int(meta.get(key) or 0)

            sources = rag_context.current()
            if sources:
                yield _sse("sources", {"items": sources})

            total = elapsed_ms()
            yield _sse(
                "metrics",
                {
                    "ttft_ms": first_token_ms,
                    "total_ms": total,
                    "usage": usage_total if any(usage_total.values()) else None,
                },
            )
            yield _sse("done", {"total_ms": total})
        except Exception as exc:  # 流已开始，只能把错误也放进流里
            logger.exception("chat stream failed")
            yield _sse("error", {"message": str(exc)})
        finally:
            store.touch(session_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
