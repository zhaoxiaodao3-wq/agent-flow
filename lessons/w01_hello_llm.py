"""第 1 周：把模型调通，理解“一次调用”到底发生了什么。

运行：
    python -m lessons.w01_hello_llm

本课目标（45 分钟）：
1. 知道 messages 的三种角色，以及 system 提示词为什么放在最前面；
2. 会看返回值：content、tool_calls、usage_metadata；
3. 会流式输出（stream），理解前端“打字机效果”从哪来。
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm import banner, build_chat_model

banner("第 1 周 · 第一次调用大模型")
model = build_chat_model()

# ---------------------------------------------------------------------------
# 1) 最小调用：一条用户消息
# ---------------------------------------------------------------------------
print("\n[1] 最小调用")
reply = model.invoke("用一句话解释什么是大语言模型")
print("content :", reply.content)
print("类型    :", type(reply).__name__)          # AIMessage
print("工具调用:", reply.tool_calls)              # 空列表=模型没要求调工具

# ---------------------------------------------------------------------------
# 2) 三种角色：system 定人设，user 提问题，assistant 是模型的历史回答
#    角色是“对话结构”，不是“代码结构”。system 只该有一条，且放最前面。
# ---------------------------------------------------------------------------
print("\n[2] 加一个 system 提示词，观察回答风格变化")
messages = [
    SystemMessage(content="你是一个惜字如金的工程师，回答不超过 15 个字。"),
    HumanMessage(content="用一句话解释什么是大语言模型"),
]
print(model.invoke(messages).content)

# ---------------------------------------------------------------------------
# 3) 流式输出：模型是一个 token 一个 token 生成的
#    这就是 ChatGPT 页面“一个字一个字蹦出来”的原理。
# ---------------------------------------------------------------------------
print("\n[3] 流式输出（stream）")
print("回答：", end="", flush=True)
for chunk in model.stream("列出学习 LangChain 的三个阶段，每个阶段一句话"):
    print(chunk.content, end="", flush=True)
print()

# ---------------------------------------------------------------------------
# 4) 关键参数：temperature
#    0.0 稳定可复现（做抽取、分类、RAG），0.7+ 有创造力（写文案）。
#    注意：Mock 模式是确定性的，看不到差异；换真实模型再对比一次。
# ---------------------------------------------------------------------------
print("\n[4] temperature 对比（真实模型下才有差异）")
for temperature in (0.0, 1.0):
    llm = build_chat_model(temperature=temperature)
    text = llm.invoke("给这个学习项目起一个名字，只输出名字").content
    print(f"  temperature={temperature}: {text[:40]}")

# ---------------------------------------------------------------------------
# 5) 用量与成本：真实模型会返回 token 数，这是你算成本的依据
# ---------------------------------------------------------------------------
print("\n[5] 用量信息 usage_metadata")
usage = getattr(reply, "usage_metadata", None)
print(" ", usage or "（Mock 模式没有 token 统计；真实模型会返回 input_tokens/output_tokens）")

print(
    "\n小结：invoke 拿全文，stream 拿增量，batch 批量跑。\n"
    "下一步：把“一句话调用”升级成可复用的流水线 -> lessons/w02_structured_output.py"
)
