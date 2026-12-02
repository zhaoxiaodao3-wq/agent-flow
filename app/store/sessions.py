"""会话元数据存储（SQLite）。

为什么不和 LangGraph 的 checkpointer 共用一个库？
- checkpointer 存的是**引擎状态**（消息、节点快照），格式由框架决定，随时可能变；
- 这里存的是**业务数据**（会话标题、用的哪个模型、什么时候聊的），你说了算。
两者混在一起，将来换数据库或换框架会被绑死。分开放，边界清晰。

生产环境把 sqlite3 换成 SQLAlchemy + PostgreSQL 即可，接口不用改。
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL DEFAULT '',
    model      TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC);
"""


@dataclass
class Session:
    id: str
    title: str
    model: str
    created_at: float
    updated_at: float

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title or "新对话",
            "model": self.model,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def make_title(text: str, limit: int = 24) -> str:
    """用第一句话当标题：去掉换行、压缩空白、截断。"""
    cleaned = " ".join(text.split())
    return cleaned[:limit] + ("…" if len(cleaned) > limit else "")


class SessionStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """每次操作开一个短连接：简单、线程安全，SQLite 够快。

        WAL 模式让“读”和“写”不互相阻塞（SSE 长连接时很重要）。
        """
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---------------- 写 ----------------
    def create(self, model: str = "", title: str = "") -> Session:
        now = time.time()
        session = Session(
            id=uuid.uuid4().hex[:16],
            title=title,
            model=model,
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title, model, created_at, updated_at) VALUES (?,?,?,?,?)",
                (session.id, session.title, session.model, session.created_at, session.updated_at),
            )
        return session

    def touch(self, session_id: str, *, title: str | None = None, model: str | None = None) -> None:
        """更新活跃时间；标题为空时用新标题补上（只在第一轮生效）。"""
        fields = ["updated_at = ?"]
        values: list[object] = [time.time()]
        if title:
            fields.append("title = CASE WHEN title = '' THEN ? ELSE title END")
            values.append(title)
        if model:
            fields.append("model = ?")
            values.append(model)
        values.append(session_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE sessions SET {', '.join(fields)} WHERE id = ?", values)

    def delete(self, session_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cursor.rowcount > 0

    # ---------------- 读 ----------------
    def get(self, session_id: str) -> Session | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._row(row) if row else None

    def list(self, limit: int = 50) -> list[Session]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row(row) for row in rows]

    @staticmethod
    def _row(row: sqlite3.Row) -> Session:
        return Session(
            id=row["id"],
            title=row["title"],
            model=row["model"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
