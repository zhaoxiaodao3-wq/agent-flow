"""第 9 周：把 RAG 变成 Agent —— 让模型自己决定要不要查资料。

运行：
    python -m lessons.w10_rag_agent

前 8 周你把检索写死成“每次都必须检索”。现实里用户会问：
    “现在几点了”      -> 不该查知识库
    “帮我算 128*7”     -> 该调计算器
    “上次说的 checkpointer 是啥” -> 该查知识库
让模型自己选工具，就是 Agent。

本课对比两种写法：
A. 一行 create_agent（生产环境首选，功能全）
B. 手搭 StateGraph（w04 那段 while 循环的“图形化版本”，便于定制）
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from app.graphs.assistant_graph import build_assistant_graph
from app.llm import banner, build_chat_model
from app.tools import ALL_TOOLS

banner("第 9 周 · RAG Agent")
model = build_chat_model()

# ===========================================================================
# A. 官方预置：create_agent（内部就是 agent <-> tools 的图，自带持久化/流式/重试）
# ===========================================================================
print("\n[A] 一行 create_agent")
try:
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    agent = create_agent(
        model,
        tools=ALL_TOOLS,
        system_prompt="你是知识库助手。需要查资料就调用 search_knowledge，不要编造。",
        checkpointer=InMemorySaver(),
    )
    out = agent.invoke(
        {"messages": [HumanMessage("帮我算一下 128 * 7，另外现在几点了")]},
        {"configurable": {"thread_id": "demo-a"}},
    )
    for message in out["messages"]:
        calls = getattr(message, "tool_calls", None) or []
        print(f"  {type(message).__name__:<12} {str(message.content)[:56]!r}")
        for call in calls:
            print(f"      -> 调用工具 {call['name']} {call['args']}")
except Exception as exc:  # 不同版本签名略有差异，失败也不影响 B 部分
    print("  create_agent 调用失败：", exc)

# ===========================================================================
# B. 手搭图：看得见每个节点在干什么
# ===========================================================================
print("\n[B] 手搭 StateGraph（结构见 app/graphs/assistant_graph.py）")
agent_graph = build_assistant_graph(model)
print(agent_graph.get_graph().draw_mermaid())

CONFIG = {"configurable": {"thread_id": "demo-b"}}
QUESTIONS = [
    "现在几点了",
    "计算 128 * 7",
    "知识库里说 checkpointer 有什么好处",
]

for question in QUESTIONS:
    print("\n" + "-" * 62)
    print("用户:", question)
    # stream_mode="updates" 每次给出“刚刚执行完的节点 + 它的增量”
    for update in agent_graph.stream({"messages": [HumanMessage(question)]}, CONFIG, stream_mode="updates"):
        for node, payload in update.items():
            messages = payload.get("messages", []) if isinstance(payload, dict) else []
            for message in messages:
                tag = type(message).__name__
                calls = getattr(message, "tool_calls", None) or []
                if calls:
                    print(f"  [{node}] {tag}: 请求调用 {[c['name'] for c in calls]}")
                else:
                    print(f"  [{node}] {tag}: {str(message.content)[:60].replace(chr(10), ' ')}")

state = agent_graph.get_state(CONFIG)
print("\n本次会话累计消息数:", len(state.values["messages"]))

print(
    "\n什么时候该用 Agent，什么时候别用？\n"
    "  用：步骤不确定、需要模型临场选工具（客服、研究助手、运维排障）。\n"
    "  别用：流程固定（“总结这篇文章”）、对延迟和成本极敏感、需要 100% 可预测。\n"
    "  经验：能画成流程图的，就用普通 Chain / 固定图，别上 Agent。\n"
    "\n下一步：把它变成一个能给别人用的网页服务 -> app/api/main.py（第 10 周）"
)
