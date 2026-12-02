"""文档加载：把磁盘上的文件变成 LangChain 的 Document 对象。

Document = page_content（正文） + metadata（来源、页码、标题……）。
metadata 是后面“带引用回答”的基础，千万不要省。
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_SUFFIXES = {".md", ".txt"}


def load_file(path: Path) -> Document:
    """读单个文件。PDF/Word 在进阶阶段接 pypdf、markitdown 等解析器即可。"""
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return Document(
        page_content=text,
        metadata={
            "source": path.name,
            "path": str(path),
            "suffix": path.suffix.lower(),
            "chars": len(text),
        },
    )


def load_documents(docs_dir: str | Path = "data/docs") -> list[Document]:
    """递归加载目录下所有受支持的文件，按文件名排序保证结果稳定。"""
    root = Path(docs_dir)
    if not root.exists():
        return []

    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            doc = load_file(path)
            if doc.page_content:
                docs.append(doc)
    return docs


if __name__ == "__main__":
    for d in load_documents():
        print(f"{d.metadata['source']:<28} {d.metadata['chars']:>6} 字")
