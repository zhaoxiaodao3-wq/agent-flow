# LangPilot · LangChain + LangGraph 学习项目

一个**能跑起来**的个人知识库助手，用来学大模型应用开发。

它不是一个“功能齐全的产品”，而是一套**按周递进的教学代码**：每一周的课都在同一个项目上加一层能力，
最后长成一个带 RAG、工具调用、多轮记忆、人工审批、流式网页的完整应用。

> 没有 API Key 也能跑。程序会自动切到离线 Mock 模型，先把整条链路跑通，再花钱调真实模型。

**当前版本 v0.3**：混合检索（向量 + BM25 + RRF）、结构化引用、文档上传、检索评测集。

---

## 30 秒开始

```powershell
# 1. 装依赖（Python 3.11+）
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. 建一下知识库索引（用 data/docs 里的示例笔记）
python -m scripts.ingest

# 3. 跑第一课
python -m lessons.w01_hello_llm
```

想看网页版：

```powershell
uvicorn app.api.main:app --reload
# 打开 http://127.0.0.1:8000
```

想接真实模型：`copy .env.example .env`，填上 `LLM_API_KEY` 即可（默认走 DeepSeek）。

---

## 这一版做了什么

| 能力 | 实现方式 | 为什么重要 |
|---|---|---|
| 会话持久化 | `AsyncSqliteSaver` 检查点 + `sessions` 表 | 刷新页面、重启服务，聊天记录都还在 |
| 会话列表 | `GET /api/sessions` | 一个真正的聊天应用该有的样子 |
| 多模型切换 | `app/models_catalog.py` + 图里读 `config["configurable"]["model"]` | 模型是运行时参数，不是构图时参数 |
| 流式对话 | SSE + `stream_mode="messages"` | 首字延迟从秒级降到几百毫秒 |
| 工具调用 | 手搭 ReAct 图（`agent ⇄ tools`） | 检索、计算、时间、删除都是工具 |
| 混合检索 | 向量 + BM25 → RRF 融合 | 专有名词靠关键词，同义改写靠向量 |
| 引用溯源 | `sources: [{source, chunk_index, score}]` | 每个 [n] 都能对应到具体文件和块 |
| 文档管理 | `POST /api/documents` 上传即重建索引 | 把自己的笔记丢进去就能问 |
| 执行轨迹 | `astream_events` → SSE `step` 事件 | 调了什么工具、参数是什么、花了多久，全程可见 |
| 耗时与用量 | SSE `metrics` 事件 | 首字延迟、总耗时、token 消耗，像专业工具那样可量化 |
| 流式 Markdown | 70ms 节流增量渲染 | 打字过程中就是排好版的，不会先看到一堆 `**` |
| 停止生成 | `AbortController` | 长回答可以随时中断，保留已生成部分 |
| 检索评测 | 29 条评测集 + Recall@K / MRR | 改检索前后有数字可对比，不靠感觉 |
| 前端 | 移动优先 H5 + 亮色全息风格 | 手机上能直接用，不是“桌面端缩一缩” |

**一个关键设计**：模型由 `config` 传进图，而不是写死在构图时。
所以**一张编译好的图可以服务多个模型**——这是 LangGraph 比“每个模型建一个 Agent”更省的地方。

---

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查（模型、知识块数） |
| GET | `/api/models` | 可选模型列表 |
| GET | `/api/sessions` | 会话列表（按活跃时间倒序） |
| POST | `/api/sessions` | 新建会话 |
| DELETE | `/api/sessions/{id}` | 删除会话 |
| GET | `/api/sessions/{id}/messages` | 历史消息 |
| POST | `/api/chat` | 普通问答（JSON，含 sources） |
| POST | `/api/chat/stream` | 流式问答（SSE） |
| GET | `/api/documents` | 知识库文档列表 |
| POST | `/api/documents` | 上传 .md/.txt（表单字段 `file`） |
| DELETE | `/api/documents/{name}` | 删除文档（移到 `.trash`） |

启动后打开 `http://127.0.0.1:8000/docs` 可以直接在 Swagger 里点。

---

## 界面

移动优先的 H5 页面，**亮色全息**风格：白纸底 + 电光蓝 + 薄荷绿 + 细网格 + 玻璃层，
不是常见的深色对话框。手机上点左上角滑出会话抽屉，桌面上是常驻侧栏。

**手机端（390px）**

<img src="docs/screenshots/mobile-hero.png" width="320" alt="移动端空态" />
<img src="docs/screenshots/mobile-chat.png" width="320" alt="移动端对话" />

**桌面端（1440px）**

![桌面端空态](docs/screenshots/desktop-hero.png)
![桌面端对话](docs/screenshots/desktop-trace.png)

细节说明：

- 工具调用不占气泡，渲染成一条 `ACTION` 行 + 胶囊标签（`search_knowledge` / `current_time`）
- 消息带序号（`001` `002`），像日志一样可追溯
- 支持深链：`/?s=<session_id>` 直接打开某段对话
- 手机上隐藏键盘快捷键提示，输入框 `font-size:16px` 防止 iOS 自动放大

带引用的回答（真实 DeepSeek 模型 + 本地 BGE 检索）：

<img src="docs/screenshots/mobile-real.png" width="320" alt="真实模型回答" />

历史截图（Mock 模式）：

<img src="docs/screenshots/mobile-citations.png" width="320" alt="引用溯源" />

---

## AI 在做什么：执行轨迹

主流 AI 应用都不会让你对着一个转圈的图标干等。这里把 Agent 的每一步都摊开：

<img src="docs/screenshots/mobile-trace.png" width="320" alt="执行轨迹" />

生成过程中展开，显示：

- **当前阶段**：正在思考 → 正在调用某个工具 → 正在生成
- **每一步**：工具名（`检索知识库` / `计算表达式` …）、入参（`query=checkpointer 有什么好处`）、耗时（`8ms`）、结果预览
- **状态点**：蓝色脉冲 = 进行中，薄荷绿 = 成功，红色 = 失败

生成结束后自动收起成一行「执行了 N 步 · 2.02s」，点一下可以重新展开。

回答下方是这一轮的量化指标：

```
首字 1.31s | 总 2.02s | 2,226 tokens
```

### 事件协议

后端用 `astream_events(v2)` 拿细粒度事件，翻译成 6 种 SSE 帧：

| 事件 | 时机 | 内容 |
|---|---|---|
| `start` | 请求开始 | `session_id` / `model` |
| `step` | 工具开始与结束 | `name` / `args` / `status` / `duration_ms` / `preview` |
| `token` | 模型每段输出 | `text` |
| `sources` | 检索完成 | 引用列表（文件/块/分数） |
| `metrics` | 生成结束 | `ttft_ms` / `total_ms` / `usage` |
| `done` | 流结束 | `total_ms` |

为什么不用 `stream_mode="messages"`？它只给你文本增量，拿不到“工具什么时候开始、参数是什么、花了多久”。
`astream_events` 是 LangChain 的回调体系，能直接拿到每个 Runnable 的输入输出和生命周期，做追踪最省事。

---

## 模型与向量（都能免费跑）

| 用途 | 方案 | 成本 |
|---|---|---|
| 对话 / 工具调用 | DeepSeek `deepseek-chat`（OpenAI 兼容） | 按量计费，这次验证 2 次调用不到 1 分钱 |
| 向量化 | 本地 `BAAI/bge-small-zh-v1.5`（fastembed + ONNX） | **完全免费**，不需要 Key，断网可用 |
| 兜底 | `HashingEmbeddings` | 免费，零依赖，只懂字面重合 |

本地向量的安装与切换：

```powershell
pip install -e ".[local]"          # 装 fastembed（约 150MB）
# .env 里改一行
# EMBEDDING_PROVIDER=local
python -m scripts.ingest           # 换 embedding 必须重建索引
```

首次运行会从 `hf-mirror.com` 下载约 100MB 模型权重到 `data/models/`（已 gitignore），
之后加载约 2 秒、单条文本向量化约 10ms。

> 为什么不用 DeepSeek 做 embedding？它只提供 chat/completions，**没有 embedding 接口**。
> 想用云端向量得另找一家（硅基流动的 BGE-M3、百炼的 text-embedding-v3 等）。

验证真实模型是否接通：

```powershell
python -m scripts.check_llm
```

它会打印**掩码后的 Key**、模型名、一次对话的延迟与 token 用量，以及 tool calling 是否可用。

---

## 检索质量（可复现的数字）

```powershell
python -m scripts.eval_retrieval --verbose   # 对比向量 / BM25 / 混合
```

同一套 29 条评测题，换 embedding 前后的对比：

| 配置 | Recall@4 | MRR |
|---|---|---|
| 哈希向量 · 纯向量 | 89.7% | 0.802 |
| 哈希向量 · 纯 BM25 | 96.6% | 0.897 |
| 哈希向量 · 混合 | 96.6% | 0.848 |
| **本地 BGE · 纯向量** | **96.6%** | 0.848 |
| **本地 BGE · 混合** | **96.6%** | **0.931** |

两件事值得注意：

1. **换成真实向量后，纯向量从 89.7% 跳到 96.6%**——哈希向量只懂字面重合，同义改写一概搜不到。
2. **混合的价值体现在 MRR（0.931 最高），不是 Recall**。召回率到 96.6% 已经撞到天花板（20 块里取 4 块，只剩 1 条没命中），
   但混合能把“正确答案排在第几位”往前推，这对喂给模型的上下文质量影响很大。

`BM25 96.6 / 0.897` 这一行始终不变——它就是那条基准线，用来判断“加向量到底有没有用”。

---

## 这个项目最后长什么样

```
浏览器（web/index.html：侧边栏会话 + 模型下拉 + 流式气泡）
   │  POST /api/chat/stream（SSE）
   ▼
FastAPI（app/api/main.py）  —— 协议层：校验、会话、SSE 翻译
   │
   ▼
LangGraph 图（app/graphs/assistant_graph.py）

   START ──► agent ──有 tool_calls──► tools ──┐
               │  ▲                          │
               │  └──────────────────────────┘
               └──没有 tool_calls──► END

   tools：search_knowledge / calculator / current_time / delete_document
   │
   ▼
Checkpointer（SQLite：多轮记忆、断点续跑、人工介入）
```

RAG 部分：`加载 → 切分 → 向量化 → 检索（向量 + BM25）→ 拼上下文 → 带引用生成`

---

## 目录结构 & 它对应哪一周

```
app/
  config.py          全局配置（.env → 类型安全对象）          第 1 周
  llm.py             模型工厂 + 按请求选模型                   第 1 周 / v0.2
  mock_llm.py        离线假模型（没有 Key 也能学）             第 1 周
  models_catalog.py  可选模型清单                               v0.2
  prompts.py         提示词集中管理                            第 1-2 周
  tools/basic.py     4 个工具：计算/时间/检索/删除              第 3 周
  graphs/state.py    状态定义（TypedDict + reducer）           第 4 周
  graphs/chat_graph.py        最小对话图 + 记忆                第 4-5 周
  graphs/assistant_graph.py   手搭 ReAct 图（按 config 选模型） 第 9 周 / v0.2
  rag/                加载/切分/向量化/向量库                 第 7 周
  rag/retriever.py   混合检索：向量 + BM25 + RRF               v0.3
  rag/context.py     按请求收集引用（ContextVar）              v0.3
  store/sessions.py   会话元数据（SQLite）                      v0.2
  api/main.py         FastAPI + SSE 流式                       第 10 周
  api/documents.py    文档上传 / 列表 / 删除                    v0.3
lessons/              每周一课，全部可独立运行
scripts/ingest.py     建索引脚本
scripts/eval_retrieval.py  检索评测（Recall@K / MRR）          v0.3
data/eval/questions.json   29 条带标准答案的评测集              v0.3
tests/                39 个用例，不花一分钱 token             第 11 周
web/index.html        聊天前端（会话侧边栏 + 模型选择）
data/docs/*.md        示例语料（顺便就是学习笔记）
docs/LEARNING_ROADMAP.md   ← 12 周详细路线，从这里开始
docs/CHEATSHEET.md         ← API 速查 + 报错对照表
docs/PLATFORM_PLAN.md      ← 从“学习项目”长成“平台”的分片计划
```

---

## 每周一课（按顺序跑）

| 周 | 命令 | 学到什么 |
|---|---|---|
| 1 | `python -m lessons.w01_hello_llm` | 消息角色、流式、temperature、token |
| 2 | `python -m lessons.w02_structured_output` | Pydantic 结构化输出 |
| 2 | `python -m lessons.w03_lcel` | LCEL 流水线、batch、并行 |
| 3 | `python -m lessons.w04_tools_react` | 工具调用、手写 ReAct 循环 |
| 4 | `python -m lessons.w05_graph_basics` | State / Node / 条件边 / 循环 |
| 5 | `python -m lessons.w06_persistence_hitl` | checkpointer、多轮、人工审批 |
| 6 | `python -m lessons.w07_router_graph` | 路由、并行分支、reducer |
| 7 | `python -m lessons.w08_rag_basic` | 加载/切分/检索/带引用生成 |
| 8 | `python -m lessons.w09_rag_advanced` | 混合检索、RRF、重排 |
| 9 | `python -m lessons.w10_rag_agent` | RAG 变成 Agent 工具 |
| 10 | `uvicorn app.api.main:app --reload` | 服务化 + 流式 + 会话持久化 |
| 11 | `python -m pytest` | 测试、评估、追踪 |
| 12 | 部署 + 复盘 | Docker、文档、作品集 |

详细的目标、验收标准、常见坑、自测题在 **[docs/LEARNING_ROADMAP.md](docs/LEARNING_ROADMAP.md)**。
写代码时手边常备 **[docs/CHEATSHEET.md](docs/CHEATSHEET.md)**；
想继续往“平台”演进，看 **[docs/PLATFORM_PLAN.md](docs/PLATFORM_PLAN.md)**。

---

## 设计上的几个取舍（都是刻意的）

**1. 为什么内置一个 Mock 模型？**
初学者最常见的卡点是“环境没配好就放弃了”。Mock 让 `git clone` 完就能看到完整的工具调用、
图流转、流式输出。等你买了 Key，只改 `.env` 一行，上层代码一个字都不用动 —— 这本身就是
“面向接口编程”最好的一课。

**2. 为什么用 SQLite 存会话？**
`InMemorySaver` 重启即丢，你没法验证“多轮记忆”到底是真记忆还是巧合。
SQLite 零运维、单文件、能直接打开看，正好够学习用。生产换 `AsyncPostgresSaver`，接口不变。

**3. 为什么 checkpoint 和业务库分开两个文件？**
checkpoint 存的是**引擎状态**（格式由框架决定），业务库存的是**你的数据**（标题、模型）。
混在一起，将来换框架会被绑死。

**4. 为什么先手写 ReAct，再用 create_agent？**
`create_agent(...)` 一行就能跑，但出问题时你不知道该改图、改提示词还是改工具。
手写一遍 `agent ⇄ tools` 之后，框架对你就不再是黑盒了。

---

## 常用命令

```powershell
python -m scripts.ingest              # 重建知识库索引
python -m scripts.eval_retrieval      # 检索评测（Recall@K / MRR）
python -m app.rag.pipeline            # 命令行问一次 RAG
python -m pytest -q                   # 跑测试（不花钱）
uvicorn app.api.main:app --reload     # 启动网页服务
```

---

## 常见问题

**Q：终端里中文是乱码？**
PowerShell 先执行 `$env:PYTHONIOENCODING="utf-8"`，或在 Windows 设置里开启“Beta: 使用 Unicode UTF-8”。

**Q：报 `ZoneInfoNotFoundError`？**
缺时区数据，`pip install tzdata`（已写进依赖）。代码里也做了 `+8` 时区兜底。

**Q：端口 8000 被占用？**
`uvicorn app.api.main:app --port 8001`。

**Q：接了真实模型，回答还是 Mock 的？**
检查 `.env` 里 `LLM_PROVIDER` 和 `LLM_API_KEY` 是否都填了，并确认没有设成 `mock`。
启动时的横幅和 `/api/health` 都会告诉你当前用的是哪个模型。

**Q：想删掉测试数据？**
删 `data/app.sqlite` 和 `data/checkpoints.sqlite` 两个文件即可，重启自动重建。

**Q：能不能直接上 LangChain 1.x 的中文教程？**
注意区分：网上大量教程基于 0.1/0.2，`AgentExecutor`、`initialize_agent` 那套在 1.x 已经不是主路径。
本项目按 **langchain 1.5 / langgraph 1.2** 的 API 编写。
