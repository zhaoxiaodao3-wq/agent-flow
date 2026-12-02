"""接口层单测：不启动服务器，用 TestClient 直接打。

注意 `with TestClient(app)` 的写法：FastAPI 的 lifespan 只有作为上下文管理器
使用时才会执行，而图、检查点、会话库都是在 lifespan 里创建的。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api.main import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_health_reports_mock_mode(client):
    data = client.get("/api/health").json()
    assert data["status"] == "ok"
    assert data["mock_mode"] is True
    assert "mock" in data["models"]


def test_models_endpoint(client):
    models = client.get("/api/models").json()
    assert models and models[0]["id"] == "mock"
    assert models[0]["mock"] is True


def test_create_and_list_session(client):
    created = client.post("/api/sessions", json={}).json()
    assert created["title"] == "新对话"

    ids = [s["id"] for s in client.get("/api/sessions").json()]
    assert created["id"] in ids


def test_chat_persists_history(client):
    session = client.post("/api/sessions", json={}).json()

    first = client.post("/api/chat", json={"message": "计算 6 * 7", "session_id": session["id"]})
    assert first.status_code == 200
    body = first.json()
    assert "42" in body["answer"]
    assert body["session_id"] == session["id"]
    assert any(step["type"] == "tool_call" for step in body["steps"])

    history = client.get(f"/api/sessions/{session['id']}/messages").json()
    assert history[0]["role"] == "user"
    assert history[-1]["role"] == "assistant"

    # 标题用第一句话自动生成
    sessions = {s["id"]: s for s in client.get("/api/sessions").json()}
    assert "计算" in sessions[session["id"]]["title"]


def test_chat_creates_session_when_missing(client):
    body = client.post("/api/chat", json={"message": "你好"}).json()
    assert body["session_id"]
    assert client.get("/api/sessions").json()


def test_unknown_session_returns_404(client):
    response = client.post("/api/chat", json={"message": "hi", "session_id": "not-exist"})
    assert response.status_code == 404


def test_delete_session(client):
    session = client.post("/api/sessions", json={}).json()
    assert client.delete(f"/api/sessions/{session['id']}").status_code == 200
    assert client.delete(f"/api/sessions/{session['id']}").status_code == 404
    assert session["id"] not in [s["id"] for s in client.get("/api/sessions").json()]


def test_chat_rejects_empty_message(client):
    response = client.post("/api/chat", json={"message": ""})
    assert response.status_code == 422


def test_stream_emits_sse_frames(client):
    session = client.post("/api/sessions", json={}).json()

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "现在几点了", "session_id": session["id"]},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())

    assert "event: start" in body
    assert "event: token" in body
    assert "event: done" in body


def test_two_sessions_are_isolated(client):
    a = client.post("/api/sessions", json={}).json()
    b = client.post("/api/sessions", json={}).json()
    client.post("/api/chat", json={"message": "计算 1+1", "session_id": a["id"]})

    assert len(client.get(f"/api/sessions/{a['id']}/messages").json()) >= 2
    assert client.get(f"/api/sessions/{b['id']}/messages").json() == []
