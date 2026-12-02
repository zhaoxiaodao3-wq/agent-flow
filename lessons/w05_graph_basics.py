"""第 4 周：LangGraph 入门 —— 把 if/while 画成一张图。

运行：
    python -m lessons.w05_graph_basics

本课用一个“写稿 -> 评审 -> 不合格就重写”的小流程，覆盖 LangGraph 的 5 个基本零件：
  1. State    带类型的状态字典
  2. Node     普通函数：读 state，返回要更新的字段
  3. Edge     固定跳转
  4. 条件边   根据 state 决定跳哪
  5. 循环     回到之前的节点（必须自己保证能退出！）
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from app.llm import banner, build_chat_model

banner("第 4 周 · LangGraph 最小图")
model = build_chat_model()


# ---------------------------------------------------------------------------
# 1) State：节点之间传的东西。不用 reducer 的字段 = “后写覆盖先写”。
# ---------------------------------------------------------------------------
class DraftState(TypedDict):
    topic: str
    draft: str
    feedback: str
    attempts: int


# ---------------------------------------------------------------------------
# 2) Node：入参是整个 state，返回值只写“我改了什么”。
#    不返回的字段保持不变，这是 LangGraph 和普通函数最不一样的地方。
# ---------------------------------------------------------------------------
def draft_node(state: DraftState) -> dict:
    round_no = state.get("attempts", 0) + 1
    hint = f"\n上一轮评审意见：{state['feedback']}" if state.get("feedback") else ""
    reply = model.invoke(
        [HumanMessage(content=f"用一句话介绍「{state['topic']}」，不超过 40 字。{hint}")]
    )
    print(f"  [draft] 第 {round_no} 稿：{str(reply.content)[:60]}")
    return {"draft": str(reply.content), "attempts": round_no}


def review_node(state: DraftState) -> dict:
    """评审。这里故意用规则而不是 LLM：先把“图怎么流转”看清楚。"""
    draft = state["draft"]
    passed = 20 <= len(draft) <= 60
    feedback = "" if passed else f"长度 {len(draft)} 字，不在 20~60 之间"
    print(f"  [review] 通过={passed} {feedback}")
    return {"feedback": feedback}


def route_after_review(state: DraftState) -> str:
    """条件边：返回的字符串必须和 add_conditional_edges 里注册的键对上。"""
    if not state["feedback"]:
        return "done"
    if state["attempts"] >= 3:  # 必须有的“刹车”，否则可能死循环
        print("  [route] 达到最大轮数，强制结束")
        return "done"
    return "retry"


# ---------------------------------------------------------------------------
# 3) 组装图：add_node / add_edge / add_conditional_edges
# ---------------------------------------------------------------------------
builder = StateGraph(DraftState)
builder.add_node("draft", draft_node)
builder.add_node("review", review_node)

builder.add_edge(START, "draft")
builder.add_edge("draft", "review")
builder.add_conditional_edges("review", route_after_review, {"retry": "draft", "done": END})

graph = builder.compile()

print("\n[1] 图长这样（可粘贴到 Mermaid 编辑器查看）")
print(graph.get_graph().draw_mermaid())

print("\n[2] 逐节点执行（stream_mode='values' 每次给出完整 state）")
final_state: dict = {}
for snapshot in graph.stream({"topic": "LangGraph", "attempts": 0}, stream_mode="values"):
    final_state = snapshot
    print(f"    -> 当前状态: attempts={snapshot.get('attempts')} feedback={snapshot.get('feedback')!r}")

print("\n[3] 最终结果")
print("  稿子:", final_state.get("draft"))
print("  轮数:", final_state.get("attempts"))

print(
    "\n三个容易踩的坑：\n"
    "1. 循环没有终止条件 -> 无限调用、烧钱。永远给 attempts 加一个上限。\n"
    "2. 条件边返回了没注册的字符串 -> 运行时报错，键名要严格对上。\n"
    "3. 节点返回了 state 里没声明的字段 -> 被静默丢弃，你以为写进去了其实没有。\n"
    "\n下一步：让图“记得住”上一轮，并且能在中途停下来等人 -> lessons/w06_persistence_hitl.py"
)
