"""RAG 层单测：切分、检索、融合。

关键思路：用 tmp_path 造一个**独立的小语料**，不依赖项目里 data/docs 的内容，
这样以后改文档也不会把测试改挂。
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from app.rag.bm25 import BM25, reciprocal_rank_fusion
from app.rag.embeddings import HashingEmbeddings, tokenize
from app.rag.loader import load_documents
from app.rag.pipeline import format_context
from app.rag.splitter import split_documents
from app.rag.store import KnowledgeBase


def test_tokenize_splits_chinese_into_bigrams():
    tokens = tokenize("知识库检索")
    assert "知识" in tokens
    assert "识库" in tokens
    assert "langchain" in tokenize("LangChain 入门")


def test_embedding_is_normalized_and_deterministic():
    emb = HashingEmbeddings(dim=64)
    v1 = emb.embed_query("向量数据库")
    v2 = emb.embed_query("向量数据库")
    assert v1 == v2
    assert len(v1) == 64
    assert abs(sum(x * x for x in v1) ** 0.5 - 1.0) < 1e-6


def test_loader_and_splitter(tmp_path: Path):
    (tmp_path / "a.md").write_text("# 标题\n\n" + "这是一段中文内容。" * 50, encoding="utf-8")
    docs = load_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "a.md"

    chunks = split_documents(docs, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "a.md" for c in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_knowledge_base_search_finds_relevant_chunk(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "graph.md").write_text(
        "# LangGraph\n\ncheckpointer 用来保存状态快照，支持多轮对话和断点续跑。", encoding="utf-8"
    )
    (docs_dir / "cook.md").write_text("# 红烧肉\n\n五花肉切块，加冰糖小火慢炖四十分钟。", encoding="utf-8")

    kb = KnowledgeBase(index_path=str(tmp_path / "index.json"))
    count = kb.rebuild(docs_dir)
    assert count >= 2

    hits = kb.search("checkpointer 有什么用", k=2)
    assert hits
    assert "graph.md" in hits[0].metadata["source"]


def test_format_context_numbers_sources():
    docs = [
        Document(page_content="第一段", metadata={"source": "a.md", "chunk_index": 0}),
        Document(page_content="第二段", metadata={"source": "b.md", "chunk_index": 3}),
    ]
    text = format_context(docs)
    assert "[1] 来源：a.md #块0" in text
    assert "[2] 来源：b.md #块3" in text


def test_bm25_prefers_exact_keyword():
    docs = [
        Document(page_content="checkpointer 保存状态", metadata={"source": "a.md", "chunk_index": 0}),
        Document(page_content="红烧肉要小火慢炖", metadata={"source": "b.md", "chunk_index": 0}),
        Document(page_content="无关的一些内容", metadata={"source": "c.md", "chunk_index": 0}),
    ]
    results = BM25(docs).search("checkpointer", k=2)
    assert results
    assert results[0][0].metadata["source"] == "a.md"


def test_rrf_merges_two_rankings():
    a = Document(page_content="A", metadata={"source": "a.md", "chunk_index": 0})
    b = Document(page_content="B", metadata={"source": "b.md", "chunk_index": 0})
    c = Document(page_content="C", metadata={"source": "c.md", "chunk_index": 0})

    fused = reciprocal_rank_fusion([[a, b], [b, c]])
    assert fused[0] is b  # 两路都排第一，融合后必然第一
    assert {d.metadata["source"] for d in fused} == {"a.md", "b.md", "c.md"}
