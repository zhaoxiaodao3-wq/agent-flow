"""最小对话图：START -> model -> END，但带了 checkpointer，所以天然支持多轮。

这就是“为什么需要 LangGraph”的最小示例：
不用自己维护 messages 列表、不用自己拼历史，只要给同一个 thread_id。
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.graphs.state import ChatState
from app.llm import build_chat_model
from app.prompts import CHAT_SYSTEM


def build_chat_graph(model: BaseChatModel | None = None, checkpointer=None):
    """编译并返回图。checkpointer 决定记忆存在哪里。"""
    llm = model or build_chat_model()

    def call_model(state: ChatState) -> dict:
        # 系统提示词每次现拼，不存进 state（避免历史里堆积重复的 system 消息）
        response = llm.invoke([SystemMessage(content=CHAT_SYSTEM), *state["messages"]])
        return {"messages": [response]}

    builder = StateGraph(ChatState)
    builder.add_node("model", call_model)
    builder.add_edge(START, "model")
    builder.add_edge("model", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def print_mermaid(graph) -> None:
    """把图打印成 Mermaid 文本，粘到支持 Mermaid 的编辑器里就能看到流程图。"""
    print(graph.get_graph().draw_mermaid())
