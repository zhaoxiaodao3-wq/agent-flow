"""第 7 周：RAG 基础 —— 让模型答得出“你自己的资料”。

运行：
    python -m lessons.w08_rag_basic

RAG 五步，每一步都能单独调试：
    加载 -> 切分 -> 向量化 -> 检索 -> 生成

本课你会亲手跑一遍前四步，然后看模型怎么用检索结果回答并标注出处。
"""

from __future__ import annotations

from app.config import get_settings
from app.llm import banner
from app.rag.loader import load_documents
from app.rag.pipeline import answer, format_context
from app.rag.splitter import split_documents
from app.rag.store import get_knowledge_base, reset_knowledge_base

banner("第 7 周 · RAG 基础")
settings = get_settings()

# ---------------------------------------------------------------------------
# 1) 加载：文件 -> Document(正文 + metadata)
#    metadata 里的 source 是后面“引用出处”的唯一依据，不能省。
# ---------------------------------------------------------------------------
print("\n[1] 加载文档")
docs = load_documents(settings.docs_dir)
for doc in docs:
    print(f"  {doc.metadata['source']:<26} {doc.metadata['chars']:>5} 字")

# ---------------------------------------------------------------------------
# 2) 切分：为什么要切？
#    - 整篇塞进去：贵、噪声大、超出上下文；
#    - 切太碎：语义不完整，检索到的片段答不了问题。
#    经验值：中文 300~600 字，重叠 10%~20%。
# ---------------------------------------------------------------------------
print("\n[2] 切分成块")
chunks = split_documents(docs)
print(f"  原文 {len(docs)} 篇 -> 切出 {len(chunks)} 块（chunk_size={settings.chunk_size}）")
print("  第 1 块预览：")
print("   ", chunks[0].page_content[:80].replace("\n", " "), "...")
print("  它的 metadata:", chunks[0].metadata)

# ---------------------------------------------------------------------------
# 3) 建索引 + 检索：把问题也变成向量，找最相近的几块
#    注意：真实项目这里是“离线建索引、在线只检索”，不会每次重算。
# ---------------------------------------------------------------------------
print("\n[3] 检索 Top-K")
reset_knowledge_base()
kb = get_knowledge_base()
print(f"  索引里共 {kb.count} 块，embedding={settings.embedding_provider}")

for query in ["checkpointer 有什么用", "RAG 效果不好先查哪里", "工具描述怎么写"]:
    hits = kb.search(query, k=3)
    print(f"\n  问题：{query}")
    for i, hit in enumerate(hits, 1):
        src = hit.metadata.get("source")
        idx = hit.metadata.get("chunk_index")
        print(f"    [{i}] {src} #块{idx}  {hit.page_content[:40].replace(chr(10), ' ')}...")

# ---------------------------------------------------------------------------
# 4) 拼上下文：一定要编号！
#    编号 = 让模型能引用 + 让用户能核对。没有编号的 RAG 无法排查幻觉。
# ---------------------------------------------------------------------------
print("\n[4] 拼进 Prompt 的上下文长这样")
top = kb.search("checkpointer 有什么用", k=2)
print("  " + format_context(top).replace("\n", "\n  ")[:300] + "...")

# ---------------------------------------------------------------------------
# 5) 生成：带引用的回答
# ---------------------------------------------------------------------------
print("\n[5] 最终回答（带引用）")
result = answer("LangGraph 的 checkpointer 是干什么的？", k=4)
print("  " + result["answer"].replace("\n", "\n  "))
print("\n  引用来源：")
for s in result["sources"]:
    print(f"    [{s['index']}] {s['source']} #{s['chunk_index']} —— {s['preview']}")

print(
    "\n排错顺序（很重要）：\n"
    "1. 先看检索结果对不对 —— 检索错了，再强的模型也答不对；\n"
    "2. 再看 Prompt 约束够不够 —— 有没有“只依据资料回答”；\n"
    "3. 最后才怀疑模型。\n"
    "\n你会发现问题：换个说法就检索不到了（同义词/口语）。\n"
    "下一课用“混合检索 + 重排”解决 -> lessons/w09_rag_advanced.py"
)
