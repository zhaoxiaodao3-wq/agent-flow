"""图的状态定义。

State 就是“在节点之间流动的那个字典”。三个要点：
1. 用 TypedDict 声明字段，类型检查器能帮你发现拼写错误；
2. 字段用 Annotated[..., reducer] 指定“多个节点都写这个字段时如何合并”；
   messages 用 add_messages 就是“追加”而不是“覆盖”；
3. 只放**需要在节点之间共享**的数据，不要把整个数据库塞进来。
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


class ChatState(TypedDict):
    """最小对话状态：只有消息列表。"""

    messages: Annotated[list[AnyMessage], add_messages]


class AssistantState(TypedDict, total=False):
    """带路由信息的助手状态（第 9 周用）。"""

    messages: Annotated[list[AnyMessage], add_messages]
    route: str          # retrieve / tool / direct
    sources: list[dict]  # 本次回答引用的资料
