"""检索评测：用一组带标准答案的问题，量化「检索到底行不行」。

用法：
    python -m scripts.eval_retrieval            # 默认对比三种检索
    python -m scripts.eval_retrieval --k 4      # 指定 K
    python -m scripts.eval_retrieval --mode hybrid --verbose

指标：
    Recall@K  正确文档出现在前 K 条里的比例（最重要）
    MRR       正确结果排名的倒数均值，越接近 1 越好

为什么要做这件事？
    没有数字，你永远不知道「换 embedding / 改切分 / 调 k」是变好还是变坏。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.rag.retriever import HybridRetriever, Hit

EVAL_PATH = Path("data/eval/questions.json")


def load_cases(path: Path = EVAL_PATH) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["questions"]


def evaluate(retriever: HybridRetriever, cases: list[dict], k: int, mode: str) -> dict:
    hits = 0
    reciprocal_ranks: list[float] = []
    misses: list[dict] = []

    for case in cases:
        expected = set(case["expect"])
        results: list[Hit] = retriever.search(case["q"], k=k, mode=mode)  # type: ignore[arg-type]
        sources = [hit.source for hit in results]

        rank = next((i for i, src in enumerate(sources, start=1) if src in expected), None)
        if rank:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
            misses.append({"q": case["q"], "expect": sorted(expected), "got": sources})

    total = len(cases) or 1
    return {
        "mode": mode,
        "recall": hits / total,
        "mrr": sum(reciprocal_ranks) / total,
        "misses": misses,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--mode", default="all", choices=["all", "vector", "keyword", "hybrid"])
    parser.add_argument("--verbose", action="store_true", help="打印未命中的案例")
    args = parser.parse_args()

    cases = load_cases()
    retriever = HybridRetriever()
    modes = ["vector", "keyword", "hybrid"] if args.mode == "all" else [args.mode]

    print("=" * 60)
    print(f"评测集：{len(cases)} 条 · 语料：{retriever.kb.count} 块 · K={args.k}")
    print("=" * 60)
    print(f"{'检索方式':<12}{'Recall@K':>12}{'MRR':>10}")
    print("-" * 60)

    reports = []
    for mode in modes:
        report = evaluate(retriever, cases, args.k, mode)
        reports.append(report)
        print(f"{mode:<12}{report['recall']:>11.1%}{report['mrr']:>10.3f}")

    print("-" * 60)
    best = max(reports, key=lambda r: (r["recall"], r["mrr"]))
    print(f"最佳：{best['mode']}  Recall@{args.k}={best['recall']:.1%}  MRR={best['mrr']:.3f}")

    from app.config import get_settings

    provider = get_settings().embedding_provider
    if provider == "hashing":
        print(
            "\n说明：当前用的是离线哈希向量（只懂字面重合），BM25 往往不输混合。\n"
            "      把 EMBEDDING_PROVIDER 改成 local 或 openai（记得重新 ingest）再跑，\n"
            "      才能看到向量与混合在同义改写上的优势。"
        )
    else:
        print(
            f"\n说明：当前 embedding provider = {provider}（真实语义向量）。\n"
            "      对比上面三行：向量单路应该明显强于哈希版，混合的 MRR 通常最高。\n"
            "      换模型/改切分后重跑这里，就知道改动是变好还是变坏。"
        )

    if args.verbose:
        for report in reports:
            if not report["misses"]:
                continue
            print(f"\n[{report['mode']}] 未命中 {len(report['misses'])} 条：")
            for miss in report["misses"]:
                print(f"  Q: {miss['q']}")
                print(f"     期望: {miss['expect']}")
                print(f"     实际: {miss['got']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
