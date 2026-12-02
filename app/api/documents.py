"""文档管理：上传、列表、删除。

为什么单独一个 router？
因为它和聊天是两条生命周期：聊天是“读”，文档是“写 + 触发重建索引”。
分开后，将来给文档接口单独加限流、加权限、挪到异步 Worker 都更容易。

注意：这里每次上传都会**全量重建索引**。几千块以内没问题；
上了十万块要改成增量写入 + 后台任务（旧平台用 RQ 做的就是这个）。
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import get_settings
from app.rag.store import get_knowledge_base, reset_knowledge_base

router = APIRouter()

ALLOWED_SUFFIXES = {".md", ".txt"}
MAX_BYTES = 2 * 1024 * 1024  # 单文件 2MB，够放几百页笔记


def _docs_dir() -> Path:
    path = Path(get_settings().docs_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_name(name: str) -> str:
    """只取文件名部分，防止 ../../etc/passwd 这类路径穿越。"""
    base = Path(name).name.strip()
    if not base or base.startswith("."):
        raise HTTPException(status_code=400, detail="文件名不合法")
    if Path(base).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"只支持 {', '.join(sorted(ALLOWED_SUFFIXES))} 文件")
    return base


def _chunk_map() -> dict[str, int]:
    """当前索引里每篇文档切了多少块。"""
    counts: dict[str, int] = {}
    for doc in get_knowledge_base().all_documents():
        name = str(doc.metadata.get("source", ""))
        counts[name] = counts.get(name, 0) + 1
    return counts


@router.get("")
def list_documents() -> list[dict]:
    counts = _chunk_map()
    items = []
    for path in sorted(_docs_dir().glob("*")):
        if path.is_file() and path.suffix.lower() in ALLOWED_SUFFIXES:
            stat = path.stat()
            items.append(
                {
                    "name": path.name,
                    "size": stat.st_size,
                    "chunks": counts.get(path.name, 0),
                    "updated_at": stat.st_mtime,
                }
            )
    return items


@router.post("", status_code=201)
async def upload_document(file: UploadFile = File(...)) -> dict:
    name = _safe_name(file.filename or "")
    raw = await file.read()

    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"文件超过 {MAX_BYTES // 1024 // 1024}MB")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="文件必须是 UTF-8 编码的文本") from None
    if not text.strip():
        raise HTTPException(status_code=400, detail="文件内容为空")

    target = _docs_dir() / name
    target.write_text(text, encoding="utf-8")

    reset_knowledge_base()
    kb = get_knowledge_base()
    total = kb.rebuild()

    return {
        "name": name,
        "chars": len(text),
        "chunks": _chunk_map().get(name, 0),
        "total_chunks": total,
    }


@router.delete("/{name}")
def delete_document(name: str) -> dict:
    safe = _safe_name(name)
    target = _docs_dir() / safe
    if not target.exists():
        raise HTTPException(status_code=404, detail="文档不存在")

    # 软删除：挪到 .trash，误删还能找回
    trash = _docs_dir().parent / ".trash"
    trash.mkdir(parents=True, exist_ok=True)
    target.replace(trash / safe)

    reset_knowledge_base()
    total = get_knowledge_base().rebuild()
    return {"deleted": safe, "total_chunks": total}
