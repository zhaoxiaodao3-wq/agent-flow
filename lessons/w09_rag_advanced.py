"""第 8 周：让检索更准 —— 混合检索 + 融合 + 重排。

运行：
    python -m lessons.w09_rag_advanced

单靠向量检索的通病：
- 专有名词、API 名、编号经常搜不到（“checkpointer” 这种词向量表示很弱）；
- 换个说法就召回失败；
- Top-4 里混进不相关的块，把上下文污染了。

本课四个手段，按性价比排序：
1. 混合检索（向量 + BM25）  —— 立刻见效，几乎零成本
2. RRF 融合                  —— 解决“两路分数不可比”
3. 重排（rerank）            —— 用更贵的模型给小候选集重新排序
4. 查询改写                  —— 让用户的一句话变成多个检索式（思路见文末）
"""

from __future__ import annotations

from app.config import get_settings
from app.llm import banner
from app.rag.bm25 import BM25, reciprocal_rank_fusion
from app.rag.embeddings import tokenize
from app.rag.store import get_knowledge_base

banner("第 8 周 · 混合检索与重排")
settings = get_settings()

kb = get_knowledge_base()
# 取出全部 chunk 给 BM25 用（真实项目直接查 Elasticsearch 的倒排索引，不会全量加载）
all_chunks = kb.all_documents()
bm25 = BM25(all_chunks)
print(f"\n语料：{len(all_chunks)} 块")


def show(title: str, docs: list) -> None:
    print(f"\n  {title}")
    for i, doc in enumerate(docs[:3], 1):
        src = doc.metadata.get("source", "?")
        idx = doc.metadata.get("chunk_index", "?")
        print(f"    {i}. {src}#{idx}  {doc.page_content[:46].replace(chr(10), ' ')}...")


QUERIES = [
    "checkpointer 有什么用",          # 英文术语：BM25 更强
    "RAG 效果不好怎么办",              # 口语化：向量更强
    "工具的描述怎么写才不容易出错",      # 长句：两边各有胜负
]

for query in QUERIES:
    print("\n" + "=" * 66)
    print(f"问题：{query}")

    # ---- 路线 1：纯向量 ----
    vector_hits = kb.search(query, k=6)
    show("向量检索 Top3", vector_hits)

    # ---- 路线 2：纯 BM25 ----
    bm25_hits = [doc for doc, _ in bm25.search(query, k=6)]
    show("BM25 关键词 Top3", bm25_hits)

    # ---- 路线 3：RRF 融合 ----
    fused = reciprocal_rank_fusion([vector_hits, bm25_hits])
    show("RRF 融合 Top3", fused)

    # ---- 路线 4：重排 ----
    # 真实项目这里调用 bge-reranker / Cohere Rerank 这类 cross-encoder：
    # 它把 (query, doc) 一起送进模型打分，比向量内积准得多，但慢且贵，
    # 所以只用在小候选集（通常 20~50 条）上做最后一道排序。
    def overlap_score(doc, query=query) -> float:
        q_tokens = set(tokenize(query))
        d_tokens = set(tokenize(doc.page_content))
        if not q_tokens:
            return 0.0
        hit = len(q_tokens & d_tokens)
        return hit / len(q_tokens)

    reranked = sorted(fused[:10], key=overlap_score, reverse=True)
    show("规则重排 Top3（模拟 cross-encoder）", reranked)

print(
    "\n" + "=" * 66
    + "\n怎么判断“检索变好了”？\n"
    "  - 造 20 条带标准答案的问题（每条标好应该命中哪个文件/哪块）；\n"
    "  - 算 Recall@4、MRR，对比改动前后的数字，而不是靠感觉；\n"
    "  - 这套东西第 11 周会用 pytest 固化下来，防止越改越差。\n"
    "\n查询改写（Query Rewriting）思路：\n"
    "  用户问“这东西有啥用” -> LLM 改写成 3 个明确检索式 -> 各自检索 -> RRF 融合。\n"
    "  代价是多一次 LLM 调用（约 200ms + 一点钱），对召回提升明显，但会拉高延迟。\n"
    "\n下一步：把检索能力装进 Agent，让它自己决定要不要查 -> lessons/w10_rag_agent.py"
)
