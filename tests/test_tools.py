"""工具层单测：不调用任何外部服务，纯函数，跑得飞快。"""

from __future__ import annotations

from app.tools.basic import calculator, current_time, delete_document, search_knowledge


def test_calculator_handles_arithmetic():
    assert calculator.invoke({"expression": "(12 + 3) * 4"}) == "(12 + 3) * 4 = 60"
    assert calculator.invoke({"expression": "2 ** 10"}) == "2 ** 10 = 1024"


def test_calculator_rejects_code_injection():
    """安全底线：只允许数字和四则运算，不能让它执行任意 Python。"""
    result = calculator.invoke({"expression": "__import__('os').system('echo hacked')"})
    assert "计算失败" in result


def test_current_time_returns_chinese_weekday():
    text = current_time.invoke({})
    assert "星期" in text
    assert "20" in text  # 年份


def test_delete_document_refuses_path_traversal():
    result = delete_document.invoke({"doc_id": "../../etc/passwd"})
    assert "拒绝执行" in result or "文件不存在" in result


def test_search_knowledge_reports_empty_index(monkeypatch):
    """知识库为空时，工具应给出可操作的提示，而不是抛异常。"""

    class EmptyKB:
        count = 0

        def search(self, query, k=4):  # pragma: no cover - 不会被调用
            return []

    monkeypatch.setattr("app.rag.store.get_knowledge_base", lambda: EmptyKB())
    assert "知识库还是空的" in search_knowledge.invoke({"query": "任意问题"})
