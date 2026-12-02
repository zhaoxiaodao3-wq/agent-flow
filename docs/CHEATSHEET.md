# 速查表：写代码时最常翻的一页

> 版本基准：`langchain 1.5.x` / `langgraph 1.2.x`

---

## 1. 模型调用

```python
from langchain_core.messages import SystemMessage, HumanMessage

model = build_chat_model()                       # 本项目封装；原生写法见下
model.invoke("你好")                              # 字符串会自动包成 HumanMessage
model.invoke([SystemMessage("规则"), HumanMessage("问题")])
for chunk in model.stream("讲个笑话"):            # 流式
    print(chunk.content, end="")

# 原生写法（不依赖本项目）
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="deepseek-chat", api_key="sk-xx", base_url="https://api.deepseek.com/v1")
```

**参数速记**：`temperature` 0=稳定 / 0.7=发散；`max_tokens` 限制输出长度；`timeout` 必设。

---

## 2. 结构化输出

```python
from pydantic import BaseModel, Field

class Info(BaseModel):
    title: str = Field(description="标题")
    tags: list[str] = Field(default_factory=list, description="标签")

info = model.with_structured_output(Info).invoke("……一段文本……")
info.title
```

**要点**：`description` 写清楚；schema 嵌套不要太深（模型会填错）。

---

## 3. LCEL

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([("system", "…"), ("human", "{q}")])
chain = prompt | model | StrOutputParser()

chain.invoke({"q": "问题"})
chain.batch([{"q": "a"}, {"q": "b"}])
chain.stream({"q": "问题"})
```

**记住**：LCEL 只能表达直线数据流。有 if/while 就用 LangGraph。

---

## 4. 工具（tool calling）

```python
from langchain_core.tools import tool

@tool
def weather(city: str) -> str:
    """查询城市天气。用户问天气时使用。"""   # ← 这句话决定模型会不会调用
    return f"{city} 晴 25℃"

bound = model.bind_tools([weather])
ai = bound.invoke("北京天气怎么样")
ai.tool_calls      # [{'name': 'weather', 'args': {'city': '北京'}, 'id': 'call_...'}]

# 执行后回填
from langchain_core.messages import ToolMessage
ToolMessage(content="北京 晴 25℃", tool_call_id=ai.tool_calls[0]["id"])
```

---

## 5. LangGraph 最小骨架

```python
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.checkpoint.memory import InMemorySaver

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def node(state: State) -> dict:          # 只返回“改动的字段”
    return {"messages": [model.invoke(state["messages"])]}

g = StateGraph(State)
g.add_node("chat", node)
g.add_edge(START, "chat")
g.add_edge("chat", END)
graph = g.compile(checkpointer=InMemorySaver())

graph.invoke({"messages": [HumanMessage("hi")]},
             {"configurable": {"thread_id": "u1"}})
```

**条件边**

```python
g.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else END,
                        {"tools": "tools", END: END})
```

**并行合并**

```python
class S(TypedDict):
    notes: Annotated[list[str], operator.add]   # 两个分支都写，自动拼接
```

---

## 6. 人工介入

```python
from langgraph.types import interrupt, Command

def ask(state):
    ok = interrupt({"question": "确认删除？"})   # 停在这里
    return {"approved": bool(ok)}

# 第一次：跑到 interrupt 返回，结果里有 __interrupt__
result = graph.invoke(inputs, config)
# 恢复：
graph.invoke(Command(resume=True), config)
```

---

## 7. RAG 骨架

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400, chunk_overlap=80,
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    keep_separator="end", add_start_index=True,
)
chunks = splitter.split_documents(docs)

prompt = ChatPromptTemplate.from_messages([
    ("system", "只依据资料回答，用 [编号] 标注来源；没有就说不知道。"),
    ("human", "【资料】\n{context}\n\n【问题】{question}"),
])
```

**排查顺序**：检索结果对不对 → Prompt 约束够不够 → 最后才怀疑模型。

**混合检索（本项目实现）**

```python
from app.rag.retriever import get_retriever

hits = get_retriever().search("checkpointer 有什么用", k=4)      # 向量 + BM25 + RRF
for h in hits:
    print(h.source, h.chunk_index, h.display_score)             # 分数可直接展示

# 想对比单路效果
get_retriever().search("...", k=4, mode="vector")
get_retriever().search("...", k=4, mode="keyword")
```

**评测**

```powershell
python -m scripts.eval_retrieval --verbose   # Recall@K / MRR，改检索前后各跑一次
```


---

## 8. FastAPI + SSE

```python
from fastapi.responses import StreamingResponse

@app.post("/chat")
async def chat(req: Req):
    async def gen():
        async for chunk, meta in graph.astream(inputs, config, stream_mode="messages"):
            if chunk.content and meta.get("langgraph_node") == "agent":
                yield f"data: {json.dumps({'text': chunk.content})}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
```

**坑**：生成器里不能有同步阻塞调用；异常要写进流里告诉前端。

---

## 9. 本项目常用命令

```powershell
python -m scripts.ingest          # 重建索引
python -m pytest -q               # 跑测试（不花钱）
uvicorn app.api.main:app --reload # 起服务
```

---

## 10. 报错速查

| 报错 | 原因 | 解法 |
|---|---|---|
| `InvalidUpdateError` | 并行分支写同一字段且无 reducer | 加 `Annotated[list, operator.add]` |
| 条件边报 `KeyError` | 返回的字符串没注册 | 检查 `add_conditional_edges` 的映射 |
| `ZoneInfoNotFoundError` | 缺时区数据 | `pip install tzdata`（已内置兜底） |
| `NoneType has no attribute content` | 流式 chunk 可能是空 | 判断 `chunk.content` 再拼接 |
| `401 Unauthorized` | Key 错/过期/base_url 不匹配 | 先 `curl $BASE_URL/models` 验证 |
| 回答还是 Mock | `.env` 没生效 | 确认 `LLM_PROVIDER` + `LLM_API_KEY`，看启动横幅 |
| 中文乱码 | 终端编码 | `$env:PYTHONIOENCODING="utf-8"` |
| 图跑不完 | 循环没出口 | 加 `attempts` 上限 |
