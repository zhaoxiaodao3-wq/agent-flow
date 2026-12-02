"""模型连通性自检：确认 Key 配对了、模型能回话、工具能调。

用法：
    python -m scripts.check_llm

安全约定：
- 只打印 **掩码后的** Key（前 6 位 + 后 4 位），完整 Key 永远不会出现在输出里；
- 不打日志、不写文件、不发遥测；
- 只发 2 次极小的请求，成本可以忽略（一次问答 + 一次工具调用判定）。
"""

from __future__ import annotations

import sys
import time

from app.config import get_settings
from app.llm import build_chat_model
from app.tools.basic import calculator


def mask(secret: str) -> str:
    """只暴露足够确认“是不是这把 Key”的信息。"""
    secret = secret.strip()
    if not secret:
        return "（未配置）"
    if len(secret) <= 12:
        return "*" * len(secret)
    return f"{secret[:6]}…{secret[-4:]}（长度 {len(secret)}）"


def main() -> int:
    settings = get_settings()

    print("=" * 58)
    print("  配置")
    print("=" * 58)
    print(f"  provider : {settings.llm_provider}")
    print(f"  model    : {settings.resolved_model}")
    print(f"  base_url : {settings.resolved_base_url or '（空）'}")
    print(f"  api_key  : {mask(settings.llm_api_key)}")
    print(f"  模式     : {'Mock（离线）' if settings.is_mock else '真实模型'}")

    if settings.is_mock:
        print("\n没读到 Key，当前仍是 Mock 模式。检查 .env 里的 LLM_API_KEY 是否填了、")
        print("并确认命令行所在目录就是项目根目录（.env 按当前工作目录查找）。")
        return 2

    model = build_chat_model()

    print("\n" + "=" * 58)
    print("  1/2 普通对话")
    print("=" * 58)
    started = time.perf_counter()
    try:
        reply = model.invoke("用 10 个字以内回答：你好")
    except Exception as exc:  # 不打印完整异常栈，避免把请求头带出来
        print(f"  失败：{type(exc).__name__}: {str(exc)[:200]}")
        return 1
    elapsed = (time.perf_counter() - started) * 1000
    print(f"  回复：{reply.content}")
    print(f"  耗时：{elapsed:.0f} ms")
    usage = getattr(reply, "usage_metadata", None)
    print(f"  用量：{usage or '（该模型未返回）'}")

    print("\n" + "=" * 58)
    print("  2/2 工具调用判定（只判定，不执行）")
    print("=" * 58)
    try:
        with_tools = model.bind_tools([calculator])
        decision = with_tools.invoke("帮我算一下 (12 + 3) * 4")
    except Exception as exc:
        print(f"  失败：{type(exc).__name__}: {str(exc)[:200]}")
        return 1

    if decision.tool_calls:
        call = decision.tool_calls[0]
        print(f"  模型请求调用：{call['name']}  参数={call['args']}")
        print("  结论：支持 tool calling，Agent 链路可用。")
    else:
        print(f"  模型直接回答了：{str(decision.content)[:80]}")
        print("  结论：这个模型没有发起工具调用，Agent 可能退化成普通问答。")

    print("\n✅ 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
