"""工具集：Agent 的“手和脚”。

第 4 周重点：`@tool` 装饰器做了三件事
1. 函数名 -> 工具名；docstring -> 工具描述（模型靠它决定什么时候调用）；
2. 类型注解 -> JSON Schema（模型据此生成参数）；
3. 返回值统一转成字符串塞回对话（ToolMessage）。

写工具的 3 条铁律：
- 描述写清楚“什么时候用”，而不是“这个函数做了什么”；
- 参数少而明确，能让模型一次填对；
- 失败要返回可读的错误信息，而不是抛异常炸掉整条链（Agent 会读错误并重试）。
"""

from __future__ import annotations

import ast
import operator
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

from app.config import get_settings

# ---------------------------------------------------------------------------
# 1) 计算器：演示“如何安全地让模型执行代码”
# ---------------------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval(node: ast.AST) -> float:
    """只允许数字和四则运算，杜绝 eval 带来的注入风险。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("只支持数字和 + - * / // % ** 运算")


@tool
def calculator(expression: str) -> str:
    """计算数学表达式，支持 + - * / // % ** 和括号。

    当用户需要精确计算（算术、百分比、单位换算前的数值计算）时使用。
    参数 expression 必须是纯算式，例如 "(12 + 3) * 4"。
    """
    try:
        value = _safe_eval(ast.parse(expression.strip(), mode="eval").body)
    except Exception as exc:  # 返回错误文本，而不是抛异常
        return f"计算失败：{exc}。请检查表达式是否为纯算式。"
    return f"{expression} = {value:g}"


# ---------------------------------------------------------------------------
# 2) 当前时间：演示“模型不需要知道的事实，交给工具”
# ---------------------------------------------------------------------------
@tool
def current_time() -> str:
    """获取当前日期和时间（中国时区）。用户问“今天几号/现在几点”时使用。"""
    try:
        tz = ZoneInfo("Asia/Shanghai")
    except Exception:
        # Windows 上没装 tzdata 时 zoneinfo 会找不到时区，退化为固定 +8 时区
        from datetime import timedelta, timezone

        tz = timezone(timedelta(hours=8))
    now = datetime.now(tz)
    weekdays = "一二三四五六日"
    return f"{now:%Y-%m-%d %H:%M:%S} 星期{weekdays[now.weekday()]}（Asia/Shanghai）"


# ---------------------------------------------------------------------------
# 3) 知识库检索：把 RAG 包装成工具（第 9 周的核心）
# ---------------------------------------------------------------------------
@tool
def search_knowledge(query: str) -> str:
    """检索本地知识库（data/docs 下的笔记与文档），返回最相关的片段。

    当用户询问项目资料、技术笔记、之前记录过的内容时使用。
    参数 query 用自然语言描述要找什么，不要只给一两个关键词。
    """
    # 延迟导入：避免 RAG 模块和工具模块循环依赖
    from app.rag import context as rag_context
    from app.rag.pipeline import format_context
    from app.rag.retriever import get_retriever
    from app.rag.store import get_knowledge_base

    kb = get_knowledge_base()
    if kb.count == 0:
        return "知识库还是空的。请先运行 `python -m scripts.ingest` 建索引。"
    hits = get_retriever().search(query, k=get_settings().retrieval_k)
    rag_context.record(hits)  # 顺手把引用记下来，接口层要展示
    return format_context([hit.document for hit in hits])


# ---------------------------------------------------------------------------
# 4) 危险操作：删除文档（第 6 周用它演示 Human-in-the-loop）
# ---------------------------------------------------------------------------
@tool
def delete_document(doc_id: str) -> str:
    """删除知识库中的一份文档。属于不可逆操作，必须由人确认后才能执行。

    参数 doc_id 是文件名，例如 "langgraph-basics.md"。
    """
    settings = get_settings()
    docs_dir = Path(settings.docs_dir).resolve()
    target = (docs_dir / Path(doc_id).name).resolve()

    if docs_dir not in target.parents:
        return "拒绝执行：只能删除知识库目录内的文件。"
    if not target.exists():
        return f"文件不存在：{doc_id}"

    trash = docs_dir.parent / ".trash"
    trash.mkdir(parents=True, exist_ok=True)
    # replace 而不是 rename：重复删除同名文件时覆盖旧副本，保证脚本可以反复运行
    target.replace(trash / target.name)
    return f"已删除 {doc_id}（移动到 {trash}）。记得重新运行 ingest 更新索引。"


BASIC_TOOLS = [calculator, current_time]
ALL_TOOLS = [calculator, current_time, search_knowledge, delete_document]
