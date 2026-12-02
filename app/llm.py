"""模型工厂：全项目只在这里创建模型对象。

为什么单独一个文件？
- 方便统一加超时、重试、回调、追踪；
- 切换厂商时只改 .env，不动业务代码；
- 测试时可以直接塞一个假模型进来（见 tests/）。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_core.language_models import BaseChatModel

from app.config import Settings, get_settings
from app.mock_llm import MockChatModel
from app.models_catalog import resolve_model_id


def build_chat_model(
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    settings: Settings | None = None,
    **kwargs: Any,
) -> BaseChatModel:
    """按配置返回一个聊天模型；没 Key 就返回离线 Mock。"""
    settings = settings or get_settings()

    if settings.is_mock:
        return MockChatModel(temperature=temperature if temperature is not None else 0.0)

    # 延迟导入：Mock 模式下不需要 langchain-openai / openai 这套依赖
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.resolved_model,
        api_key=settings.llm_api_key,  # type: ignore[arg-type]
        base_url=settings.resolved_base_url,
        temperature=settings.llm_temperature if temperature is None else temperature,
        max_tokens=settings.llm_max_tokens if max_tokens is None else max_tokens,
        timeout=60,
        max_retries=2,
        **kwargs,
    )


def banner(title: str) -> None:
    """每个示例脚本开头都打印一下当前模型，方便确认自己没跑错配置。"""
    settings = get_settings()
    line = "=" * 64
    print(line)
    print(f"  {title}")
    print(f"  模型：{settings.describe()}")
    print(line)


@lru_cache(maxsize=8)
def chat_model_for(model_id: str | None = None) -> BaseChatModel:
    """按“前端选中的模型 id”取客户端，带缓存。

    为什么要缓存？
    ChatOpenAI 内部持有 HTTP 连接池，每个请求 new 一个会把连接数打爆。
    图里的节点每次被调用都会要模型，这里用 lru_cache 保证同一模型只建一次。

    为什么不直接改 build_chat_model？
    build_chat_model 是“配置文件里怎么写就用什么”，给脚本和 lesson 用；
    chat_model_for 是“运行时按请求选模型”，给服务用。两者职责不同。
    """
    settings = get_settings()
    chosen = resolve_model_id(model_id)

    if settings.is_mock or chosen == "mock":
        return MockChatModel()

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=chosen,
        api_key=settings.llm_api_key,  # type: ignore[arg-type]
        base_url=settings.resolved_base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=60,
        max_retries=2,
    )


def reset_model_cache() -> None:
    """测试或运行中改了配置后，清掉已建的客户端。"""
    chat_model_for.cache_clear()
