"""第 2 周（下）：LCEL —— 用 `|` 把组件拼成流水线。

运行：
    python -m lessons.w03_lcel

LCEL = LangChain Expression Language，核心就一个运算符 `|`（管道）：
    输入 -> prompt -> model -> parser -> 输出

它给你免费带来：流式、批量、异步、重试、回调追踪，因为你拼出来的是一条 Runnable。
但记住：**LCEL 只能表达“直线”**。需要循环、分支、暂停时，就轮到 LangGraph 了（第 4 周）。
"""

from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel

from app.llm import banner, build_chat_model

banner("第 2 周 · LCEL 流水线")
model = build_chat_model()

# ---------------------------------------------------------------------------
# 1) 最小流水线：prompt | model | parser
#    prompt 里的 {topic} 是变量；invoke 时传字典填充。
# ---------------------------------------------------------------------------
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个技术讲师，回答控制在 3 句话内。"),
        ("human", "用初学者能懂的话解释：{topic}"),
    ]
)
chain = prompt | model | StrOutputParser()

print("\n[1] 单次调用")
print(chain.invoke({"topic": "什么是向量数据库"}))

# ---------------------------------------------------------------------------
# 2) batch：一次跑多条。真实模型下会并发请求，比 for 循环快很多。
# ---------------------------------------------------------------------------
print("\n[2] batch 批量")
for topic, answer in zip(
    ["RAG", "Agent", "MCP"],
    chain.batch([{"topic": "RAG"}, {"topic": "Agent"}, {"topic": "MCP"}]),
):
    print(f"  {topic}: {str(answer)[:50].replace(chr(10), ' ')}...")

# ---------------------------------------------------------------------------
# 3) 并行：同一个输入，同时走两条不同的 prompt，结果合成一个字典。
#    真实场景：一篇文章同时要“摘要”和“关键词”，没必要串行等两次。
# ---------------------------------------------------------------------------
print("\n[3] RunnableParallel 并行分支")
summarize = ChatPromptTemplate.from_template("用一句话总结：{text}") | model | StrOutputParser()
keywords = ChatPromptTemplate.from_template("提取 3 个关键词，用逗号分隔：{text}") | model | StrOutputParser()

parallel = RunnableParallel(summary=summarize, keywords=keywords)
out = parallel.invoke({"text": "LangGraph 用状态图的方式编排 Agent，支持循环、分支和断点续跑。"})
print("  summary :", str(out["summary"])[:60].replace("\n", " "))
print("  keywords:", str(out["keywords"])[:60].replace("\n", " "))

# ---------------------------------------------------------------------------
# 4) RunnableLambda：在流水线里插入任意 Python 函数（清洗、截断、查库……）
# ---------------------------------------------------------------------------
print("\n[4] 自定义步骤 RunnableLambda")
clean = RunnableLambda(lambda text: text.replace("\n\n", "\n").strip())
post_chain = prompt | model | StrOutputParser() | clean
print("  长度:", len(post_chain.invoke({"topic": "LCEL"})))

# ---------------------------------------------------------------------------
# 5) stream：整条链一起流式
# ---------------------------------------------------------------------------
print("\n[5] 流式")
print("  ", end="")
for piece in chain.stream({"topic": "为什么要有 LangGraph"}):
    print(piece, end="", flush=True)
print()

print(
    "\n小结：LCEL 擅长“数据流”，不擅长“控制流”。\n"
    "当你要“如果检索不到就换个问法再查一次”时，| 就写不出来了 —— 这正是不久后学 LangGraph 的理由。\n"
    "下一步：让模型能调用工具 -> lessons/w04_tools_react.py"
)
