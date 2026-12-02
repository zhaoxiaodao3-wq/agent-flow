"""手搭一个 ReAct Agent：agent <-> tools 循环。

真实项目里你可以一行 `create_agent(...)` 搞定，但**先手写一遍**才知道它内部发生了什么，
出问题时也才知道该改哪里。这个图和 create_agent 的结构基本一致：

    START -> agent --(有 tool_calls)--> tools --> agent
                  \\--(没有 tool_calls)--> END
"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.graphs.state import ChatState
from app.llm import chat_model_for
from app.tools import ALL_TOOLS

ASSISTANT_SYSTEM = """你是一个知识库助手，可以使用工具。

规则：
1. 需要查资料时调用 search_knowledge，不要凭记忆编造文档内容。
2. 需要精确计算时调用 calculator；需要当前时间时调用 current_time。
3. 引用知识库内容时标注来源文件名。
4. 如果工具返回“知识库为空”或查不到，如实告知，并给出下一步建议。
5. 中文、简洁、先结论后解释。"""


def build_assistant_graph(
    model: BaseChatModel | None = None,
    tools: Sequence[BaseTool] | None = None,
    checkpointer: Any | None = None,
):
    tools = list(tools) if tools is not None else list(ALL_TOOLS)

    def agent_node(state: ChatState, config: RunnableConfig) -> dict:
        # 模型是“运行时参数”，不是“构图时参数”——同一个编译好的图可以服务多个模型。
        # 前端选中的模型放在 config["configurable"]["model"] 里传进来。
        model_id = (config.get("configurable") or {}).get("model") if config else None
        llm = model or chat_model_for(model_id)
        response = llm.bind_tools(tools).invoke(
            [SystemMessage(content=ASSISTANT_SYSTEM), *state["messages"]]
        )
        return {"messages": [response]}

    def should_continue(state: ChatState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    builder = StateGraph(ChatState)
    builder.add_node("agent", agent_node)
    # handle_tool_errors=True：工具抛异常时，把错误信息作为 ToolMessage 返回给模型，
    # 让模型有机会自我纠正，而不是让整张图崩掉。
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=checkpointer or InMemorySaver())
