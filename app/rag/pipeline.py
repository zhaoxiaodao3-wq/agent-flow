"""RAG 主流程：检索 → 拼上下文 → 生成 → 带引用返回。

经典两步架构：
    Retrieval（检索）  →  Generation（生成）
先“查资料”，再“看着资料回答”。所以 RAG 的质量瓶颈通常在检索，不在模型。

v0.3 起检索走 `HybridRetriever`：向量 + BM25 + RRF 融合，
返回的每条引用都带相似度分数，前端可以据此提示“这条可能不相关”。
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from app.config import get_settings
from app.llm import build_chat_model
from app.prompts import RAG_SYSTEM, RAG_USER_TEMPLATE
from app.rag.retriever import Hit, get_retriever


def format_context(docs: list[Document]) -> str:
    """把检索结果编号，供模型引用、供用户核对。"""
    if not docs:
        return "（无）"

    blocks: list[str] = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "未知来源")
        chunk_index = doc.metadata.get("chunk_index", "?")
        blocks.append(f"[{i}] 来源：{source} #块{chunk_index}\n{doc.page_content}")
    return "\n\n".join(blocks)


def build_rag_chain(model: Any | None = None) -> Runnable:
    """LCEL 写法：prompt | model | parser，三步流水线。"""
    # 字符串里的 {context} / {question} 会被识别成模板变量
    prompt = ChatPromptTemplate.from_messages(
        [("system", RAG_SYSTEM), ("human", RAG_USER_TEMPLATE)]
    )
    return prompt | (model or build_chat_model()) | StrOutputParser()


def retrieve(question: str, k: int | None = None, mode: str = "hybrid") -> list[Hit]:
    """单独暴露检索：调参、评测、排错时都只调它。"""
    settings = get_settings()
    return get_retriever().search(question, k=k or settings.retrieval_k, mode=mode)  # type: ignore[arg-type]


def hit_to_source(index: int, hit: Hit) -> dict[str, Any]:
    """统一的引用结构：前端、接口、评测共用同一份字段名。"""
    return {
        "index": index,
        "source": hit.source,
        "chunk_index": hit.chunk_index,
        "score": hit.display_score,
        "preview": " ".join(hit.document.page_content.split())[:90],
    }


def answer(question: str, k: int | None = None, model: Any | None = None) -> dict[str, Any]:
    """一次完整的 RAG 问答。返回答案 + 引用列表，便于前端展示“出处”。"""
    hits = retrieve(question, k=k)
    if not hits:
        return {
            "answer": "知识库里还没有内容。先运行 `python -m scripts.ingest` 建立索引，或往 data/docs 里放几篇笔记。",
            "sources": [],
        }

    docs = [hit.document for hit in hits]
    text = build_rag_chain(model).invoke(
        {"context": format_context(docs), "question": question}
    )

    return {
        "answer": text,
        "sources": [hit_to_source(i, hit) for i, hit in enumerate(hits, start=1)],
    }


if __name__ == "__main__":
    result = answer("LangGraph 里的 checkpointer 是干什么的？")
    print(result["answer"])
    print("\n引用：")
    for s in result["sources"]:
        print(f"  [{s['index']}] {s['source']} #块{s['chunk_index']}  score={s['score']:.3f}")
        print(f"       {s['preview']}")
