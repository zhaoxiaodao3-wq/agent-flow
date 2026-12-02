"""可选模型清单。

真实平台会把模型配置落库（每家一个 Key、一个 base_url、一个价格）。
学习项目先做一层薄薄的“目录”：当前 provider 下的若干模型名 + 离线 Mock。

换模型的本质：换 `ChatOpenAI(model=...)` 里的那个字符串。
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import PROVIDER_PRESETS, get_settings


@dataclass(frozen=True)
class ModelOption:
    id: str  # 前端传回来的标识
    label: str  # 下拉框里显示的名字
    model: str  # 真正传给 API 的模型名
    mock: bool = False


def list_models() -> list[ModelOption]:
    """返回当前可切换的模型。没配 Key 时只有 Mock。"""
    settings = get_settings()

    if settings.is_mock:
        return [ModelOption(id="mock", label="离线模拟（Mock）", model="mock-llm", mock=True)]

    names = [settings.resolved_model]
    names += [item.strip() for item in settings.extra_models.split(",") if item.strip()]

    options: list[ModelOption] = []
    seen: set[str] = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        options.append(ModelOption(id=name, label=f"{name}（{settings.llm_provider}）", model=name))

    return options


def resolve_model_id(model_id: str | None) -> str:
    """校验前端传来的模型 id，非法就回退到默认模型（永远不要信任客户端）。"""
    options = list_models()
    valid = {option.id for option in options}
    if model_id and model_id in valid:
        return model_id
    return options[0].id if options else "mock"


def describe(model_id: str | None) -> str:
    settings = get_settings()
    chosen = resolve_model_id(model_id)
    if settings.is_mock:
        return "MockChatModel（离线模拟）"
    return f"{chosen} @ {settings.resolved_base_url}"


__all__ = ["ModelOption", "list_models", "resolve_model_id", "describe", "PROVIDER_PRESETS"]
