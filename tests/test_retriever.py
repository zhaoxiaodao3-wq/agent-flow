"""检索层单测：融合逻辑 + 评测集上的实际效果。

注意：这里断言的是「当前这套离线 embedding 下」的合理下限，不是一个绝对标准。
换成真实 embedding 模型后，指标通常会更高，可以把这个门槛往上调。
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from app.rag.retriever import Hit, HybridRetriever, _fuse_rrf

ROOT = Path(__file__).resolve().parents[1]


def _doc(source: str, chunk: int, text: str = "") -> Document:
    return Document(page_content=text or source, metadata={"source": source, "chunk_index": chunk})


def test_hit_properties():
    hit = Hit(_doc("a.md", 3), score=0.42, similarity=0.87)
    assert hit.key == "a.md#3"
    assert hit.source == "a.md"
    assert hit.chunk_index == 3
    assert hit.display_score == 0.87


def test_display_score_falls_back_to_score():
    hit = Hit(_doc("a.md", 0), score=2.5)
    assert hit.display_score == 2.5


def test_rrf_prefers_doc_ranked_in_both_lists():
    a, b, c = _doc("a.md", 0), _doc("b.md", 0), _doc("c.md", 0)
    fused = _fuse_rrf([[Hit(a, 0.9), Hit(b, 0.8)], [Hit(b, 5.0), Hit(c, 4.0)]])
    assert fused[0].document.metadata["source"] == "b.md"


def test_rrf_keeps_vector_similarity_for_display():
    a = _doc("a.md", 0)
    fused = _fuse_rrf([[Hit(a, 0.3, similarity=0.71)], []])
    assert fused[0].similarity == 0.71


def test_retriever_returns_requested_number_of_hits():
    retriever = HybridRetriever()
    for mode in ("vector", "keyword", "hybrid"):
        hits = retriever.search("checkpointer 有什么用", k=4, mode=mode)
        assert 0 < len(hits) <= 4
        assert all(hit.document.page_content for hit in hits)


def test_hybrid_recall_on_eval_set():
    """核心回归：在这份评测集上，混合检索的 Recall@4 不能低于向量单路。"""
    from scripts.eval_retrieval import evaluate, load_cases

    cases = load_cases(ROOT / "data" / "eval" / "questions.json")
    retriever = HybridRetriever()

    vector = evaluate(retriever, cases, k=4, mode="vector")
    hybrid = evaluate(retriever, cases, k=4, mode="hybrid")

    assert hybrid["recall"] >= 0.9, f"混合检索召回过低：{hybrid}"
    assert hybrid["recall"] >= vector["recall"] - 0.02, (
        f"混合检索反而比纯向量差：hybrid={hybrid['recall']:.2f} vector={vector['recall']:.2f}"
    )
