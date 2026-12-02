"""检索层：把「向量检索」和「关键词检索」合成一路。

为什么需要这一层？
- 向量检索懂语义，但对专有名词、型号、API 名不敏感；
- BM25 懂字面命中，但不懂同义词；
- 两路各自取 Top-N，再用 RRF 按排名融合，比任何单路都稳。

工业界的检索链路通常是：
    query → [向量召回 K1] + [BM25 召回 K2] → RRF 融合 → rerank → 取 Top-K
本文件实现了前三步；rerank 留了接口（真实项目接 bge-reranker）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from langchain_core.documents import Document

from app.rag.bm25 import BM25
from app.rag.store import KnowledgeBase, get_knowledge_base

SearchMode = Literal["hybrid", "vector", "keyword"]


@dataclass
class Hit:
    """一条检索结果。

    score      用于排序的分数（混合检索时是 RRF 融合分，数值很小，只比大小）
    similarity 向量余弦相似度（0~1），能直接给人看；关键词命中时为 None
    """

    document: Document
    score: float
    rank: int = 0
    similarity: float | None = None

    @property
    def key(self) -> str:
        return f"{self.document.metadata.get('source')}#{self.document.metadata.get('chunk_index')}"

    @property
    def source(self) -> str:
        return str(self.document.metadata.get("source", "unknown"))

    @property
    def chunk_index(self) -> int:
        return int(self.document.metadata.get("chunk_index", 0))

    @property
    def display_score(self) -> float:
        """给人看的分数：优先用可解释的余弦相似度。"""
        return round(self.similarity if self.similarity is not None else self.score, 4)


def _fuse_rrf(ranked_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion：score = Σ 1/(k + rank)。

    用排名而不是原始分数，是因为向量相似度（0~1）和 BM25 分数（0~20+）
    量纲完全不同，直接相加没有意义。
    """
    scores: dict[str, float] = {}
    lookup: dict[str, Hit] = {}

    for ranked in ranked_lists:
        for position, hit in enumerate(ranked, start=1):
            scores[hit.key] = scores.get(hit.key, 0.0) + 1.0 / (k + position)
            if hit.key not in lookup or hit.similarity is not None:
                lookup[hit.key] = hit

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [
        Hit(lookup[key].document, score=round(value, 6), similarity=lookup[key].similarity)
        for key, value in ordered
    ]


class HybridRetriever:
    def __init__(self, kb: KnowledgeBase | None = None, rrf_k: int = 60) -> None:
        self.kb = kb or get_knowledge_base()
        self.rrf_k = rrf_k
        self._bm25: BM25 | None = None
        self._bm25_size = -1

    # ---------------- 单路 ----------------
    def vector_search(self, query: str, k: int = 6) -> list[Hit]:
        pairs = self.kb.search_with_score(query, k=k)
        return [
            Hit(document=doc, score=round(float(score), 6), rank=i, similarity=round(float(score), 6))
            for i, (doc, score) in enumerate(pairs, start=1)
        ]

    def keyword_search(self, query: str, k: int = 6) -> list[Hit]:
        bm25 = self._get_bm25()
        if bm25 is None:
            return []
        return [
            Hit(document=doc, score=round(float(score), 6), rank=i)
            for i, (doc, score) in enumerate(bm25.search(query, k=k), start=1)
        ]

    def _get_bm25(self) -> BM25 | None:
        """BM25 需要对全量语料建索引，语料变化时（块数变了）自动重建。"""
        docs = self.kb.all_documents()
        if not docs:
            return None
        if self._bm25 is None or self._bm25_size != len(docs):
            self._bm25 = BM25(docs)
            self._bm25_size = len(docs)
        return self._bm25

    # ---------------- 融合 ----------------
    def search(self, query: str, k: int = 4, mode: SearchMode = "hybrid") -> list[Hit]:
        if mode == "vector":
            return self.vector_search(query, k=k)
        if mode == "keyword":
            return self.keyword_search(query, k=k)

        # 两路各多召回一些，融合后再截断——给 RRF 留出“纠错”的空间
        candidates = [self.vector_search(query, k=k * 2), self.keyword_search(query, k=k * 2)]
        return _fuse_rrf(candidates, k=self.rrf_k)[:k]


def get_retriever() -> HybridRetriever:
    """每次新建（很轻），但共享同一个 KnowledgeBase 单例。"""
    return HybridRetriever()


__all__ = ["Hit", "HybridRetriever", "get_retriever", "SearchMode"]
