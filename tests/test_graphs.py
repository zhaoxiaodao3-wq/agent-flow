"""图与 Agent 的单测：用 Mock 模型，不花 token。

测试 Agent 的难点是“模型输出不确定”。解决办法就是本项目里的 MockChatModel：
把模型替换成确定性的假实现，图的控制流就能被稳定断言。
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.graphs.assistant_graph import build_assistant_graph
from app.graphs.chat_graph import build_chat_graph
from app.llm import build_chat_model
from app.tools import ALL_TOOLS


def test_chat_graph_keeps_history_per_thread():
    graph = build_chat_graph()
    config = {"configurable": {"thread_id": "t-1"}}

    graph.invoke({"messages": [HumanMessage("第一句")]}, config)
    result = graph.invoke({"messages": [HumanMessage("第二句")]}, config)

    # 2 轮问答 = 2 条 user + 2 条 assistant
    assert len(result["messages"]) == 4
    assert graph.get_state(config).values["messages"][-1].content


def test_threads_are_isolated():
    graph = build_chat_graph()
    graph.invoke({"messages": [HumanMessage("你好")]}, {"configurable": {"thread_id": "A"}})
    state_b = graph.get_state({"configurable": {"thread_id": "B"}})
    assert not state_b.values.get("messages")


def test_assistant_graph_calls_calculator():
    graph = build_assistant_graph(checkpointer=InMemorySaver())
    result = graph.invoke(
        {"messages": [HumanMessage("计算 (12 + 3) * 4")]},
        {"configurable": {"thread_id": "calc"}},
    )

    kinds = [type(m).__name__ for m in result["messages"]]
    assert "ToolMessage" in kinds

    tool_messages = [m for m in result["messages"] if type(m).__name__ == "ToolMessage"]
    assert "60" in str(tool_messages[0].content)


def test_assistant_graph_ends_without_tool_call():
    """不需要工具的普通问题，图应该 agent -> END，一步结束。"""
    graph = build_assistant_graph()
    result = graph.invoke(
        {"messages": [HumanMessage("你好")]},
        {"configurable": {"thread_id": "hello"}},
    )
    assert len(result["messages"]) == 2  # 用户 + 助手
    assert not [m for m in result["messages"] if type(m).__name__ == "ToolMessage"]


def test_graph_has_expected_nodes():
    graph = build_assistant_graph()
    nodes = set(graph.get_graph().nodes)
    assert {"agent", "tools"} <= nodes


def test_bind_tools_returns_new_instance():
    """bind_tools 是不可变的：原模型不受影响，方便并发复用。"""
    model = build_chat_model()
    bound = model.bind_tools(ALL_TOOLS)
    assert bound is not model
    assert getattr(bound, "tool_names") != getattr(model, "tool_names")
