"""第 6 周：图的进阶 —— 路由、并行、子图。

运行：
    python -m lessons.w07_router_graph

真实 Agent 不是“一条直线”，而是：
    - 先判断意图（路由 / routing）
    - 不同意图走不同分支
    - 有些分支可以同时跑，最后合并（并行 / fan-out & fan-in）
    - 分支里还能再套一张图（子图 / subgraph）

本课用两个小图分别演示。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.llm import banner, build_chat_model
from app.rag.pipeline import format_context
from app.rag.store import get_knowledge_base
from app.tools.basic import calculator

banner("第 6 周 · 路由、并行与子图")
model = build_chat_model()


# ===========================================================================
# 图 A：路由三分支
# ===========================================================================
class RouterState(TypedDict, total=False):
    question: str
    route: str
    context: str
    answer: str


def classify(state: RouterState) -> dict:
    """判断意图。

    生产环境这里通常换成：
        route = model.with_structured_output(Route).invoke(...).route
    本课用规则，是为了让离线模式也能稳定看到三条分支。
    注意：分类器只做“判断”，不要顺手把问题也答了。
    """
    question = state["question"]
    if any(word in question for word in ("计算", "多少", "等于", "+", "*", "/")):
        route = "calc"
    elif any(word in question for word in ("知识库", "文档", "资料", "笔记", "讲过")):
        route = "retrieve"
    else:
        route = "chat"
    print(f"  [classify] 判定为 -> {route}")
    return {"route": route}


def branch_calc(state: RouterState) -> dict:
    expr = state["question"].replace("计算", "").strip()
    return {"context": f"计算结果：{calculator.invoke({'expression': expr})}"}


def branch_retrieve(state: RouterState) -> dict:
    kb = get_knowledge_base()
    docs = kb.search(state["question"], k=3)
    print(f"  [retrieve] 命中 {len(docs)} 块")
    return {"context": format_context(docs)}


def branch_chat(state: RouterState) -> dict:
    return {"context": "（闲聊，无需外部资料）"}


def compose_answer(state: RouterState) -> dict:
    reply = model.invoke(
        [
            SystemMessage(content="你是助手。有资料就依据资料回答并标注引用，没有就正常聊天。"),
            HumanMessage(content=f"问题：{state['question']}\n\n可用信息：\n{state.get('context', '')}"),
        ]
    )
    return {"answer": str(reply.content)}


builder = StateGraph(RouterState)
builder.add_node("classify", classify)
builder.add_node("calc", branch_calc)
builder.add_node("retrieve", branch_retrieve)
builder.add_node("chat", branch_chat)
builder.add_node("answer", compose_answer)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    lambda state: state["route"],          # 直接用 state 里的字段当“开关”
    {"calc": "calc", "retrieve": "retrieve", "chat": "chat"},
)
for node in ("calc", "retrieve", "chat"):
    builder.add_edge(node, "answer")
builder.add_edge("answer", END)

router_graph = builder.compile()

print("\n[A] 路由图")
print(router_graph.get_graph().draw_mermaid())
for question in ["计算 (88 + 12) / 4", "知识库里 RAG 的五个环节是什么", "今天心情不错"]:
    print(f"\n  问题：{question}")
    out = router_graph.invoke({"question": question})
    print(f"  走的分支：{out['route']}")
    print(f"  回答：{str(out['answer'])[:70]}")


# ===========================================================================
# 图 B：并行分支 + 结果合并
# 关键：notes 字段用 Annotated[list, operator.add]，两个分支各写各的，自动拼接。
# 不加 reducer 的话，后写的会把先写的覆盖掉（顺序还不确定）。
# ===========================================================================
class ReviewState(TypedDict, total=False):
    topic: str
    notes: Annotated[list[str], operator.add]


def pros(state: ReviewState) -> dict:
    print("  [pros] 分析优点")
    return {"notes": ["优点：上手快，生态全"]}


def cons(state: ReviewState) -> dict:
    print("  [cons] 分析缺点")
    return {"notes": ["缺点：抽象层多，排错需要看源码"]}


def merge(state: ReviewState) -> dict:
    print(f"  [merge] 收到 {len(state['notes'])} 条，合并完成")
    return {}


parallel = StateGraph(ReviewState)
parallel.add_node("pros", pros)
parallel.add_node("cons", cons)
parallel.add_node("merge", merge)
# START 同时连两条边 = 同一超步并行执行
parallel.add_edge(START, "pros")
parallel.add_edge(START, "cons")
parallel.add_edge("pros", "merge")
parallel.add_edge("cons", "merge")
parallel.add_edge("merge", END)
parallel_graph = parallel.compile()

print("\n[B] 并行图")
print(parallel_graph.get_graph().draw_mermaid())
result = parallel_graph.invoke({"topic": "LangGraph"})
print("  合并结果:", result["notes"])

print(
    "\n三个进阶概念，遇到再深入：\n"
    "1. 子图（subgraph）：把一张编译好的图当成另一个图的节点，适合把“检索流程”独立成模块；\n"
    "2. Send API：一个节点动态派发 N 个并行任务（比如把长文按章节分给 N 个 Agent）；\n"
    "3. Supervisor：用一个“主管”节点决定下一个该哪个专家 Agent 干活（多智能体常见形态）。\n"
    "\n下一步：做 RAG —— 让模型答得出你自己的资料 -> lessons/w08_rag_basic.py"
)
