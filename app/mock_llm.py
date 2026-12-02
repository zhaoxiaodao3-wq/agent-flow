"""离线模拟模型：没有 API Key 也能把整条链路跑通。

它用“关键词 + 正则”假装成一个会调用工具的模型，行为是**确定性**的，
所以非常适合学习阶段观察 LangChain / LangGraph 到底在做什么：

- 看到“计算 / 算式”  -> 发起 calculator 工具调用
- 看到“知识库 / 文档” -> 发起 search_knowledge 工具调用
- 看到“现在几点”      -> 发起 current_time 工具调用
- 收到 ToolMessage     -> 把工具结果包装成最终回答
- Prompt 里有【参考资料】 -> 输出一段带 [1][2] 引用的回答
- 被要求输出结构化结果   -> 按 JSON Schema 填一份占位数据

真实模型的 tool_calls 长这样，Mock 完全按同一协议输出，所以上层代码不用改。
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Iterator

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

_MATH_RE = re.compile(r"[-+*/%().\d\s]{3,}")
_REF_BLOCK_RE = re.compile(r"\[(\d+)\] 来源：(.+?)\n(.*?)(?=\n\n\[\d+\]|\Z)", re.S)


class MockChatModel(BaseChatModel):
    """一个最小可用、支持 tool calling 与结构化输出的假模型。"""

    model_name: str = "mock-llm"
    temperature: float = 0.0
    tool_names: list[str] = Field(default_factory=list)
    tool_schemas: list[dict[str, Any]] = Field(default_factory=list)
    tool_choice: Any = None

    @property
    def _llm_type(self) -> str:
        return "mock-chat-model"

    # ---- bind_tools：真实模型会把这堆 schema 塞进请求体，Mock 只记下来 ----
    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> Any:
        from langchain_core.utils.function_calling import convert_to_openai_tool

        schemas = [convert_to_openai_tool(t) for t in tools]
        names = [s["function"]["name"] for s in schemas]
        return self.model_copy(
            update={"tool_names": names, "tool_schemas": schemas, "tool_choice": tool_choice}
        )

    # ---- 核心：根据最后一条消息决定“调工具”还是“直接回答” ----
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = self._decide(messages)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """把最终结果切成小片吐出来，前端就能看到“打字机效果”。"""
        message = self._decide(messages)
        if message.tool_calls:
            chunks = [
                {
                    "name": tc["name"],
                    "args": json.dumps(tc["args"], ensure_ascii=False),
                    "id": tc["id"],
                    "index": i,
                    "type": "tool_call_chunk",
                }
                for i, tc in enumerate(message.tool_calls)
            ]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=chunks))
            return

        text = str(message.content)
        for i in range(0, len(text), 8):
            yield ChatGenerationChunk(message=AIMessageChunk(content=text[i : i + 8]))

    # ------------------------------------------------------------------
    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]

        # 1) 工具执行完，收尾
        if isinstance(last, ToolMessage):
            return AIMessage(
                content=(
                    f"【Mock 回答】工具 `{last.name}` 返回：\n{last.content}\n\n"
                    "（这是离线模拟结果；在 .env 里填好 API Key 后，这里会变成真实大模型的回答）"
                )
            )

        text = str(getattr(last, "content", ""))

        # 2) 结构化输出：tool_choice 被显式指定时，按 schema 填一份占位数据
        structured = self._structured_call(text)
        if structured is not None:
            return structured

        # 3) 需要调用工具
        call = self._pick_tool(text)
        if call is not None:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": call[0],
                        "args": call[1],
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "tool_call",
                    }
                ],
            )

        # 4) RAG 场景：按参考资料拼一段带引用的回答
        if "【参考资料】" in text:
            return AIMessage(content=self._answer_from_context(text))

        return AIMessage(content=self._canned_answer(text))

    # ------------------------------------------------------------------
    def _structured_call(self, text: str) -> AIMessage | None:
        """模拟 with_structured_output：把 schema 的必填字段填上占位值。"""
        # tool_choice = "any"/"required"/具体工具名 时，表示“必须调用工具”
        must_call = self.tool_choice in ("any", "required") or isinstance(self.tool_choice, str) and self.tool_choice not in ("auto", "none")
        if not must_call or not self.tool_schemas:
            return None

        name = self.tool_choice if isinstance(self.tool_choice, str) and self.tool_choice not in ("any", "required") else self.tool_schemas[0]["function"]["name"]
        schema = next(
            (s["function"] for s in self.tool_schemas if s["function"]["name"] == name),
            self.tool_schemas[0]["function"],
        )
        args = self._fill(schema.get("parameters", {}))
        return AIMessage(
            content="",
            tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}],
        )

    def _fill(self, schema: dict[str, Any]) -> dict[str, Any]:
        """按 JSON Schema 生成一份“形状正确”的假数据。"""
        props: dict[str, Any] = schema.get("properties", {})
        required = schema.get("required", list(props))
        result: dict[str, Any] = {}
        for key in required:
            spec = props.get(key, {})
            result[key] = self._fake_value(spec)
        return result

    def _fake_value(self, spec: dict[str, Any]) -> Any:
        kind = spec.get("type", "string")
        if kind == "object":
            return self._fill(spec)
        if kind == "array":
            return [self._fake_value(spec.get("items", {}))]
        if kind in ("integer", "number"):
            return spec.get("minimum", 2025)
        if kind == "boolean":
            return True
        if "enum" in spec:
            return spec["enum"][0]
        return "（Mock 占位值）"

    # ------------------------------------------------------------------
    def _pick_tool(self, text: str) -> tuple[str, dict[str, Any]] | None:
        available = set(self.tool_names)

        if "calculator" in available:
            explicit = re.search(r"计算[：:\s]*(.+)", text)
            expr = explicit.group(1).strip() if explicit else ""
            if not expr:
                found = _MATH_RE.search(text)
                if found and any(op in found.group(0) for op in "+-*/"):
                    expr = found.group(0).strip()
            if expr and any(ch.isdigit() for ch in expr):
                return "calculator", {"expression": expr}

        if "search_knowledge" in available and any(
            kw in text for kw in ("知识库", "文档", "资料", "笔记", "讲过", "说过")
        ):
            query = text
            for kw in ("查一下", "查查", "知识库", "里", "文档", "资料"):
                query = query.replace(kw, "")
            return "search_knowledge", {"query": query.strip() or text}

        if "current_time" in available and any(kw in text for kw in ("几点", "时间", "日期", "今天")):
            return "current_time", {}

        if "delete_document" in available and "删除" in text:
            match = re.search(r"[\w\-]+\.(md|txt|pdf)", text)
            return "delete_document", {"doc_id": match.group(0) if match else "unknown.md"}

        return None

    def _answer_from_context(self, text: str) -> str:
        """把检索到的片段改写成“带引用”的回答，演示 RAG 的输出形态。"""
        blocks = _REF_BLOCK_RE.findall(text)
        if not blocks:
            return "【Mock 回答】没有解析到参考资料，请检查检索环节。"

        lines = ["【Mock 回答】根据知识库资料："]
        for index, source, body in blocks[:3]:
            snippet = " ".join(body.split())[:60]
            lines.append(f"- {snippet}…… [{index}]（{source.strip()}）")
        lines.append("")
        lines.append("以上每一条都来自检索结果；换成真实模型后，它会把这些资料组织成连贯的答案，并保留 [编号] 引用。")
        return "\n".join(lines)

    @staticmethod
    def _canned_answer(text: str) -> str:
        preview = " ".join(text.split())[:40] or "(空消息)"
        return (
            f"【Mock 回答】收到：“{preview}”。当前是离线模拟，没有调用真实模型。\n"
            "试试这三句，观察不同的执行路径：计算 (12 + 3) * 4 / 知识库里 LangGraph 讲了什么 / 现在几点了"
        )
