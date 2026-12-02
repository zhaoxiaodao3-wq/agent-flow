"""第 3 周：工具调用（tool calling）与手写 ReAct 循环。

运行：
    python -m lessons.w04_tools_react

这是整个课程的分水岭：从“模型会说话”到“模型会做事”。

关键认知：模型**不会**执行你的代码。它只是输出一段结构化 JSON：
    {"name": "calculator", "args": {"expression": "12*3"}}
真正的执行、权限、超时、重试，全部由你的程序负责。
"""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from app.llm import banner, build_chat_model
from app.tools import current_time, search_knowledge
from app.tools.basic import calculator

banner("第 3 周 · 工具调用与 ReAct 循环")
model = build_chat_model()

TOOLS = [calculator, current_time, search_knowledge]
TOOL_MAP = {t.name: t for t in TOOLS}

# ---------------------------------------------------------------------------
# 1) 工具长什么样：名字 + 描述 + 参数 schema，全部由函数签名自动生成
#    模型就是靠 description 决定“该不该调用、调用哪个”。
# ---------------------------------------------------------------------------
print("\n[1] 工具的三要素")
for tool in TOOLS:
    schema = tool.args_schema.model_json_schema()
    print(f"  {tool.name:<18} 参数: {list(schema.get('properties', {}))}")
    print(f"  {'':<18} 描述: {tool.description.splitlines()[0]}")

# ---------------------------------------------------------------------------
# 2) bind_tools：把工具清单“附加”到模型请求里
#    返回的是一个新对象，原模型不变（不可变风格，方便复用与并发）。
# ---------------------------------------------------------------------------
print("\n[2] 模型决定调用哪个工具")
bound = model.bind_tools(TOOLS)
ai_message = bound.invoke("帮我算一下 (12 + 3) * 4 等于多少")
print("  content   :", repr(ai_message.content))
print("  tool_calls:", json.dumps(ai_message.tool_calls, ensure_ascii=False, indent=2))

# ---------------------------------------------------------------------------
# 3) 手写 ReAct 循环（不加任何框架）
#    1. 模型返回 tool_calls -> 2. 执行工具 -> 3. 结果作为 ToolMessage 回填 -> 4. 再问模型
#    循环到“模型不再要求调工具”为止。这就是所有 Agent 框架的核心。
# ---------------------------------------------------------------------------
print("\n[3] 手写循环：最多 4 轮")


def run_react(question: str, max_steps: int = 4) -> str:
    messages: list = [SystemMessage(content="你可以使用工具，需要时直接调用。"), HumanMessage(content=question)]

    for step in range(1, max_steps + 1):
        ai = bound.invoke(messages)
        messages.append(ai)

        if not ai.tool_calls:
            print(f"  第{step}步: 模型给出最终回答")
            return str(ai.content)

        for call in ai.tool_calls:
            tool = TOOL_MAP[call["name"]]
            print(f"  第{step}步: 调用 {call['name']} 参数={call['args']}")
            try:
                output = tool.invoke(call["args"])
            except Exception as exc:  # 工具出错也要回填，让模型有机会纠正
                output = f"工具执行失败：{exc}"
            print(f"         结果: {str(output)[:60].replace(chr(10), ' ')}")
            messages.append(ToolMessage(content=str(output), tool_call_id=call["id"], name=call["name"]))

    return "达到最大轮数，强制结束（防止死循环）"


print("\n  --- 案例 A：计算 ---")
print("  最终回答:", run_react("计算 (12 + 3) * 4")[:80])

print("\n  --- 案例 B：查知识库 ---")
print("  最终回答:", run_react("知识库里 LangGraph 的 checkpointer 是干什么的")[:120])

print(
    "\n几个必须记住的工程细节：\n"
    "1. 一定要设 max_steps，模型可能反复调同一个工具（死循环烧钱）；\n"
    "2. 工具抛异常不要冒泡，转成文字回填，模型通常能自我修正一次；\n"
    "3. 工具描述写清“什么时候用”，比写“函数做什么”有效得多；\n"
    "4. 危险操作（删除/支付/发消息）必须加人工确认，别交给模型决定。\n"
    "\n下一步：这段 while 循环手写容易乱 —— 用 LangGraph 把它画成图 -> lessons/w05_graph_basics.py"
)
