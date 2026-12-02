"""BM25：最经典的关键词检索算法（Elasticsearch 的默认打分基础）。

为什么向量检索之外还要它？
- 向量擅长“语义相近”，但对**专有名词、编号、API 名**经常失灵；
- BM25 擅长“精确命中”，但不懂同义词。
两者互补，这就是“混合检索（hybrid search）”的由来。

本文件 60 行，没有依赖，可以直接拿去理解公式。
"""

from __future__ import annotations

import math
from collections import Counter

from langchain_core.documents import Document

from app.rag.embeddings import tokenize


class BM25:
    """标准 BM25（Okapi），参数 k1 控制词频饱和，b 控制文档长度惩罚。"""

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(d.page_content) for d in docs]
        self.lengths = [len(t) for t in self.tokens]
        self.avg_len = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0

        # 每个词出现在多少篇文档里（document frequency）
        self.df: Counter[str] = Counter()
        for tokens in self.tokens:
            self.df.update(set(tokens))

        self.n = len(docs)

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        # +1 平滑：避免高频词 idf 变负数
        return math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)

    def score(self, query: str, index: int) -> float:
        tokens = self.tokens[index]
        if not tokens:
            return 0.0
        tf = Counter(tokens)
        norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / (self.avg_len or 1))
        total = 0.0
        for term in tokenize(query):
            if term not in tf:
                continue
            total += self._idf(term) * (tf[term] * (self.k1 + 1)) / (tf[term] + norm)
        return total

    def search(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        scored = [(self.docs[i], self.score(query, i)) for i in range(self.n)]
        scored = [item for item in scored if item[1] > 0]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]], k: int = 60
) -> list[Document]:
    """RRF：把多路检索结果按“排名”融合，不需要分数可比。

    score(d) = Σ 1 / (k + rank_i(d))
    好处：向量分数和 BM25 分数量纲完全不同，直接相加没有意义，用排名就绕开了这个问题。
    """
    scores: dict[str, float] = {}
    lookup: dict[str, Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = f"{doc.metadata.get('source')}#{doc.metadata.get('chunk_index')}"
            # 同一段内容可能来自不同检索器，用内容哈希兜底
            key = key if key != "None#None" else str(hash(doc.page_content))
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            lookup[key] = doc

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [lookup[key] for key, _ in ordered]
