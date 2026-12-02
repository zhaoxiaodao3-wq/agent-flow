"""向量库：存 Document，按语义相似度检索。

这里用 langchain-core 自带的 InMemoryVectorStore —— 零依赖、适合学习。
真实项目可以换成（接口基本一致，都是 VectorStore）：
- Chroma     本地文件，最快上手，适合个人项目
- pgvector   PostgreSQL 扩展，和业务库放一起，适合上线
- Qdrant/Milvus  大规模、需要过滤和分布式时

索引持久化策略：把切好的 chunk 存成 JSON，启动时重新 embedding。
（换成真实 embedding 后可以改为直接存向量，避免重复调用付费接口。）
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from app.config import get_settings
from app.rag.embeddings import get_embeddings
from app.rag.loader import load_documents
from app.rag.splitter import split_documents


class KnowledgeBase:
    def __init__(self, embeddings: Embeddings | None = None, index_path: str | None = None) -> None:
        self.settings = get_settings()
        self.embeddings = embeddings or get_embeddings()
        self.index_path = Path(index_path or self.settings.index_path)
        self._store = InMemoryVectorStore(embedding=self.embeddings)
        self._count = 0

    # ---------------- 写 ----------------
    def rebuild(self, docs_dir: str | Path | None = None) -> int:
        """全量重建索引：加载 -> 切分 -> 向量化 -> 入库。"""
        docs = load_documents(docs_dir or self.settings.docs_dir)
        chunks = split_documents(docs)
        self._store = InMemoryVectorStore(embedding=self.embeddings)
        if chunks:
            self._store.add_documents(chunks)
        self._count = len(chunks)
        self.save(chunks)
        return self._count

    def save(self, chunks: list[Document]) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {"page_content": c.page_content, "metadata": c.metadata} for c in chunks
        ]
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 读 ----------------
    def load(self) -> bool:
        """从 JSON 恢复索引，成功返回 True。"""
        if not self.index_path.exists():
            return False
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        chunks = [Document(page_content=item["page_content"], metadata=item["metadata"]) for item in payload]
        self._store = InMemoryVectorStore(embedding=self.embeddings)
        if chunks:
            self._store.add_documents(chunks)
        self._count = len(chunks)
        return True

    def search(self, query: str, k: int | None = None) -> list[Document]:
        if self._count == 0:
            return []
        return self._store.similarity_search(query, k=k or self.settings.retrieval_k)

    def search_with_score(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        """带相似度分数的检索。分数是余弦相似度，越大越像（0~1）。"""
        if self._count == 0:
            return []
        return self._store.similarity_search_with_score(query, k=k or self.settings.retrieval_k)

    @property
    def count(self) -> int:
        return self._count

    def all_documents(self) -> list[Document]:
        """取出全部 chunk（BM25 这类关键词检索需要全量语料）。"""
        return [
            Document(page_content=item["text"], metadata=item["metadata"])
            for item in self._store.store.values()
        ]


@lru_cache
def get_knowledge_base() -> KnowledgeBase:
    """进程级单例：第一次调用时自动加载已有索引，没有就现场建一个。"""
    kb = KnowledgeBase()
    if not kb.load():
        kb.rebuild()
    return kb


def reset_knowledge_base() -> None:
    """改了文档/换了 embedding 后调用它清缓存（测试也会用）。"""
    get_knowledge_base.cache_clear()
