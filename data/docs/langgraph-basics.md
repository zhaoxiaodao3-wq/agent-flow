# LangGraph 基础概念

## 它解决什么问题

LangChain 的 LCEL 适合“一条线走到底”的流程。但真实 Agent 经常要**循环**（调工具→看结果→再调）、
**分支**（简单问题直接答，复杂问题走检索）、**暂停**（等人审批）。LangGraph 就是为此设计的：
把流程写成一张**状态图**，节点是函数，边是跳转规则。

## 三个核心对象

- **State（状态）**：一个带类型的字典，在所有节点之间传递。常用 `TypedDict` 定义。
- **Node（节点）**：普通函数，入参是 State，返回值是“要更新的字段”。
- **Edge（边）**：普通边是“下一步固定走 A”，条件边是“根据 State 决定走 A 还是 B”。

## 循环与终止

Agent 的典型结构是 `agent -> tools -> agent`。循环必须有出口，否则会一直转。
常见做法是用条件边判断：“还有 tool_calls 就继续，没有就结束（END）”。

## Checkpointer

编译图时传入 `checkpointer=InMemorySaver()`，每次执行都会把 State 存成快照。
好处有三个：

1. 多轮对话：同一个 `thread_id` 会自动带上历史，不用自己拼接 messages。
2. 断点续跑：进程崩了可以从上一个快照恢复。
3. 人工介入：在某个节点前中断，等人确认后再恢复执行。

生产环境把 `InMemorySaver` 换成 `SqliteSaver` 或 `PostgresSaver`，语义不变。
