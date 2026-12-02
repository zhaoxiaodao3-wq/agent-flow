"""第 2 周（上）：结构化输出 —— 让模型返回“程序能直接用的数据”。

运行：
    python -m lessons.w02_structured_output

为什么重要？
真实业务里 80% 的 LLM 调用不是“聊天”，而是“从文本里抽字段 / 做分类 / 生成 JSON”。
如果你用正则去解析模型返回的自然语言，迟早会崩。

三种做法，从差到好：
1. 让它“输出 JSON”，再用 json.loads 硬解       -> 经常带 ```json 包裹、字段缺失
2. JsonOutputParser + 格式说明                  -> 好一些，但仍可能格式错
3. with_structured_output(Pydantic 模型)        -> 由框架生成 schema 并校验，推荐
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from app.llm import banner, build_chat_model

banner("第 2 周 · 结构化输出")
model = build_chat_model()


# ---------------------------------------------------------------------------
# 1) 用 Pydantic 定义“我要什么形状的数据”
#    Field(description=...) 会进入 JSON Schema，模型靠它理解每个字段的含义。
#    字段描述写得越清楚，抽取准确率越高 —— 这是最便宜的优化手段。
# ---------------------------------------------------------------------------
class Sentiment(str, Enum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"


class Feedback(BaseModel):
    """一条用户反馈的结构化结果"""

    sentiment: Sentiment = Field(description="情感倾向")
    topic: str = Field(description="反馈主题，2-6 个字，例如“登录失败”")
    urgency: int = Field(description="紧急程度 1-5，5 最紧急", ge=1, le=5)
    need_human: bool = Field(description="是否需要人工介入")


print("\n[1] 定义 schema 后直接拿到对象")
structured_model = model.with_structured_output(Feedback)
result = structured_model.invoke("你们这个登录一直转圈，十分钟了还进不去，客户在催！")
print("  类型:", type(result).__name__)
print("  内容:", result)

# ---------------------------------------------------------------------------
# 2) 嵌套结构：现实中的抽取往往是“一个对象里套一个列表”
# ---------------------------------------------------------------------------
class ActionItem(BaseModel):
    owner: str = Field(description="负责人")
    task: str = Field(description="待办事项")
    deadline: str = Field(description="截止日期，格式 YYYY-MM-DD，没有就填 unknown")


class MeetingNotes(BaseModel):
    """会议纪要"""

    title: str = Field(description="会议主题")
    decisions: list[str] = Field(description="已达成的结论，每条一句话")
    actions: list[ActionItem] = Field(description="待办事项列表")


notes = model.with_structured_output(MeetingNotes).invoke(
    "今天开会定了：下周一上线知识库问答，张伟负责评测集，李娜负责前端。"
)
print("\n[2] 嵌套结构")
print(f"  标题: {notes.title}")
print(f"  结论: {notes.decisions}")
for action in notes.actions:
    print(f"  - {action.owner} / {action.task} / {action.deadline}")

# ---------------------------------------------------------------------------
# 3) 不加约束会怎样？演示“自由文本 -> 手写解析”的脆弱性
#    （真实模型经常输出 ```json ... ```，json.loads 直接报错）
# ---------------------------------------------------------------------------
print("\n[3] 反面教材：让它自由输出 JSON")
import json

raw = model.invoke('请只输出 JSON：{"sentiment": "negative"}').content
print("  原始返回:", str(raw)[:60].replace("\n", " "))
try:
    print("  json.loads 结果:", json.loads(str(raw)))
except json.JSONDecodeError as exc:
    print(f"  解析失败: {exc}  <- 所以要用 with_structured_output")

print(
    "\n小结：schema = 你和模型之间的接口契约。\n"
    "注意：structured output 底层就是 tool calling（模型填一个“假工具”的参数），\n"
    "所以下一课我们先讲工具调用，再回头看它会更清楚。"
)
