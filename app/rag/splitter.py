"""文本切分（Chunking）。

为什么要切？
- 模型上下文有限、按 token 计费；
- 检索粒度太粗 -> 噪声多；太细 -> 语义不完整。

三个关键参数：
- chunk_size    每块最大字符数（中文一般 300~600）
- chunk_overlap 相邻块重叠，防止一句话被切断后语义丢失
- separators    优先在段落、句号处切，实在不行才按字符切（中文要自定义分隔符！）
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings

# 中文友好的分隔符顺序：段落 -> 换行 -> 句末标点 -> 逗号 -> 空格 -> 单字
CHINESE_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def build_splitter(chunk_size: int | None = None, chunk_overlap: int | None = None) -> RecursiveCharacterTextSplitter:
    settings = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=CHINESE_SEPARATORS,
        keep_separator="end",
        add_start_index=True,  # 记录每块在原文中的位置，便于引用与调试
    )


def split_documents(
    docs: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """切分并补上 chunk_index，方便输出“文件名 #第几块”这样的引用。"""
    splitter = build_splitter(chunk_size, chunk_overlap)
    chunks: list[Document] = []

    for doc in docs:
        pieces = splitter.split_documents([doc])
        for i, piece in enumerate(pieces):
            piece.metadata = {**piece.metadata, "chunk_index": i, "source": doc.metadata.get("source", "unknown")}
            chunks.append(piece)

    return chunks
