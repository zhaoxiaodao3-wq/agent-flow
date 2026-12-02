"""第 5 周：持久化（checkpointer）与人工介入（human-in-the-loop）。

运行：
    python -m lessons.w06_persistence_hitl

这一课解决两个真实痛点：
1. 多轮对话不想自己拼历史 -> checkpointer + thread_id
2. 危险操作不能全自动       -> interrupt() 暂停，等人确认后再 Command(resume=...) 继续

这两个能力是“demo”和“能上线的 Agent”之间最大的分水岭。
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from app.graphs.chat_graph import build_chat_graph
from app.llm import banner

banner("第 5 周 · 持久化与人工介入")

# ===========================================================================
# 第一部分：checkpointer 让“记忆”变成配置项，而不是代码
# ===========================================================================
print("\n[1] 多轮对话：同一个 thread_id 自动带历史")
chat = build_chat_graph()
config = {"configurable": {"thread_id": "user-42"}}

for question in ["我叫小明，在做知识库项目", "我叫什么？我在做什么？"]:
    result = chat.invoke({"messages": [HumanMessage(question)]}, config)
    print(f"  用户: {question}")
    print(f"  模型: {str(result['messages'][-1].content)[:50]}...")

state = chat.get_state(config)
print(f"  该线程共保存了 {len(state.values['messages'])} 条消息（不用你手动维护）")

print("\n[2] 换一个 thread_id = 一段全新的对话")
other = {"configurable": {"thread_id": "user-99"}}
print("  新线程历史条数:", len(chat.get_state(other).values.get("messages", [])))

# ===========================================================================
# 第二部分：interrupt —— 图跑到一半停下来，等人点“同意”
# ===========================================================================
print("\n[3] 删除文档前先暂停，等人审批")


class ApprovalState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    doc_id: str
    decision: str
    result: str


def prepare_and_ask(state: ApprovalState) -> dict:
    """interrupt() 会抛出一个“暂停信号”，把当前状态存进 checkpointer 后停下。"""
    doc_id = state.get("doc_id") or "unknown.md"
    # 注意：interrupt 的返回值 = 外部 resume 时传进来的值
    answer = interrupt(
        {
            "type": "approval_required",
            "question": f"即将删除《{doc_id}》，此操作不可撤销。是否继续？",
            "doc_id": doc_id,
        }
    )
    return {"decision": "yes" if answer else "no"}


def do_delete(state: ApprovalState) -> dict:
    from app.tools.basic import delete_document

    output = delete_document.invoke({"doc_id": state["doc_id"]})
    print(f"  [delete] {output}")
    return {"result": str(output)}


def cancel(state: ApprovalState) -> dict:
    print("  [cancel] 用户拒绝，流程终止，什么都没删")
    return {"result": "已取消"}


def route_decision(state: ApprovalState) -> str:
    return "delete" if state["decision"] == "yes" else "cancel"


builder = StateGraph(ApprovalState)
builder.add_node("ask", prepare_and_ask)
builder.add_node("delete", do_delete)
builder.add_node("cancel", cancel)
builder.add_edge(START, "ask")
builder.add_conditional_edges("ask", route_decision, {"delete": "delete", "cancel": "cancel"})
builder.add_edge("delete", END)
builder.add_edge("cancel", END)

approval_graph = builder.compile(checkpointer=InMemorySaver())

# 造一个一次性文件，演示“真的删掉了”
demo_file = Path("data/docs/_demo-temp.md")
demo_file.parent.mkdir(parents=True, exist_ok=True)
demo_file.write_text("# 临时文件\n这节课结束后会被删除。\n", encoding="utf-8")
print(f"  准备演示文件: {demo_file} 存在={demo_file.exists()}")

cfg = {"configurable": {"thread_id": "approval-1"}}
paused = approval_graph.invoke(
    {"messages": [HumanMessage("删除 _demo-temp.md")], "doc_id": "_demo-temp.md"}, cfg
)

print("\n  图停在了这里，等待人工决定：")
for item in paused.get("__interrupt__", ()):
    print("   ", item.value)

print("\n[4] 用户点了“同意” -> Command(resume=True) 从断点继续")
final = approval_graph.invoke(Command(resume=True), cfg)
print("  最终结果:", final.get("result"))
print("  文件还在吗:", demo_file.exists())

print("\n[5] 再跑一次，这次点“拒绝”")
paused2 = approval_graph.invoke(
    {"messages": [HumanMessage("删除 _demo-temp.md")], "doc_id": "_demo-temp.md"},
    {"configurable": {"thread_id": "approval-2"}},
)
for item in paused2.get("__interrupt__", ()):
    print("   暂停原因:", item.value["question"])
final2 = approval_graph.invoke(Command(resume=False), {"configurable": {"thread_id": "approval-2"}})
print("  最终结果:", final2.get("result"))

print(
    "\n工程上的注意点：\n"
    "1. InMemorySaver 重启即丢，生产要换 SqliteSaver / PostgresSaver；\n"
    "2. 暂停期间用户可以离开几小时，恢复时靠 thread_id 找回现场；\n"
    "3. 审批结果要落库（谁批的、什么时候批的），这是审计要求；\n"
    "4. 别把 interrupt 写在循环里没人管，超时要有兜底策略。\n"
    "\n下一步：RAG —— 让模型答得出你自己的资料 -> lessons/w08_rag_basic.py"
)
