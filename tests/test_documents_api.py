"""文档接口单测：上传 → 可检索 → 删除。

这些测试会真的写文件、重建索引，所以 conftest 把 DOCS_DIR 指到了临时目录。
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from app.api.main import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _unique_name() -> str:
    return f"pytest-{uuid.uuid4().hex[:8]}.md"


def test_upload_makes_document_searchable(client):
    name = _unique_name()
    content = "# 测试文档\n\nLangPilot 的向量维度默认是 512，用哈希算法生成。\n"

    response = client.post(
        "/api/documents",
        files={"file": (name, content.encode("utf-8"), "text/markdown")},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["name"] == name
    assert body["chunks"] >= 1

    names = [item["name"] for item in client.get("/api/documents").json()]
    assert name in names

    # 新文档应该能被检索到（走真实检索链路，不是查列表）
    from app.rag.retriever import HybridRetriever

    hits = HybridRetriever().search("向量维度默认是多少", k=4)
    assert any(hit.source == name for hit in hits)

    # 清理
    assert client.delete(f"/api/documents/{name}").status_code == 200


def test_upload_rejects_unsupported_suffix(client):
    response = client.post(
        "/api/documents",
        files={"file": ("evil.exe", b"x", "application/octet-stream")},
    )
    assert response.status_code == 400


def test_upload_rejects_path_traversal(client):
    response = client.post(
        "/api/documents",
        files={"file": ("../../secret.md", b"# hi", "text/markdown")},
    )
    # 文件名会被切成 secret.md，落在文档目录内，不会穿越到上级
    assert response.status_code in (201, 400)
    if response.status_code == 201:
        assert "/" not in response.json()["name"]
        client.delete(f"/api/documents/{response.json()['name']}")


def test_upload_rejects_empty_file(client):
    response = client.post(
        "/api/documents",
        files={"file": ("empty.md", b"   ", "text/markdown")},
    )
    assert response.status_code == 400


def test_delete_missing_document_returns_404(client):
    assert client.delete("/api/documents/not-exist.md").status_code == 404
