"""建索引脚本：把 data/docs 下的文档切分、向量化、存进 data/index.json。

用法：
    python -m scripts.ingest
    python -m scripts.ingest --docs docs --out data/index.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.config import get_settings
from app.rag.store import KnowledgeBase, reset_knowledge_base


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="构建本地知识库索引")
    parser.add_argument("--docs", default=settings.docs_dir, help="文档目录")
    parser.add_argument("--out", default=settings.index_path, help="索引输出路径")
    args = parser.parse_args()

    docs_dir = Path(args.docs)
    if not docs_dir.exists():
        print(f"目录不存在：{docs_dir.resolve()}")
        return 1

    kb = KnowledgeBase(index_path=args.out)
    count = kb.rebuild(docs_dir)
    reset_knowledge_base()

    print("=" * 56)
    print(f"文档目录：{docs_dir.resolve()}")
    print(f"索引文件：{Path(args.out).resolve()}")
    print(f"切分块数：{count}")
    print(f"Embedding：{settings.embedding_provider}")
    print("=" * 56)
    if count == 0:
        print("没有可索引的内容，检查一下 data/docs 里是否有 .md / .txt 文件。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
