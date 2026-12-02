"""一次请求内的「引用收集器」。

为什么用 ContextVar 而不是把 sources 塞进 State？
- State 是图的记忆，会被 checkpointer 持久化；引用是一次性展示数据，存进去会越积越多；
- ContextVar 是请求级作用域，请求结束自动丢弃，天然隔离并发。

实现上刻意用「可变列表 + append」：
即使工具被丢到线程池里执行，拿到的也是同一个列表对象，append 依然可见。
"""

from __future__ import annotations

from contextvars import ContextVar

from app.rag.retriever import Hit

_sources: ContextVar[list[dict] | None] = ContextVar("rag_sources", default=None)


def start_collector() -> None:
    """请求开始时调用，开一个空篮子。"""
    _sources.set([])


def record(hits: list[Hit]) -> None:
    """检索工具调用后把命中写进篮子（去重、按得分排序）。"""
    basket = _sources.get()
    if basket is None:
        return

    for hit in hits:
        if any(item["source"] == hit.source and item["chunk_index"] == hit.chunk_index for item in basket):
            continue
        basket.append(
            {
                "source": hit.source,
                "chunk_index": hit.chunk_index,
                "score": hit.display_score,
                "preview": " ".join(hit.document.page_content.split())[:90],
            }
        )


def current() -> list[dict]:
    """取走当前请求收集到的引用（按分数从高到低）。"""
    basket = list(_sources.get() or [])
    basket.sort(key=lambda item: item["score"], reverse=True)
    return basket
