# Mini Agent Runtime

用 Python 和 `httpx` 从零手写的最小 Agent Runtime, 不依赖 LangChain 等 Agent 框架.

目标是用尽量少的代码 (单文件 `main.py`, 312 行) 理解 Agent 的核心机制: 模型怎样通过 Tool Call 调用外部函数, 主循环怎样驱动多轮推理, 工具和 API 出错时怎样处理, 上下文和 Token 怎样管理. 配套 `test_main.py` 提供 26 个离线测试, 不触网即可验证运行时逻辑.

> 项目按 4 个步骤迭代推进 (每步一个 `step-N` 分支), 步骤 1-4 已完成.

## 核心机制与不变量

一句话原理: **Agent = `while` 循环 + 不断变长的 `messages`**. 模型从不执行函数, 只返回"想调用哪个工具、参数是什么"; 真正执行 `run_tool()` 的是本地代码, 结果以 `role: "tool"` 追加回历史后再问模型, 直到模型不再返回 `tool_calls`.

一次提问的消息演化 (以"查一下苏州的天气"为例):

```text
system
 -> user(查一下苏州的天气)
 -> assistant(tool_calls: geocode)   # 第 1 圈, run_tool 执行后追加对应的 tool 消息
 -> tool(tool_call_id=...)
 -> assistant(tool_calls: weather)   # 第 2 圈
 -> tool(tool_call_id=...)
 -> assistant(最终回答)              # 第 3 圈, 无 tool_calls 即退出主循环
```

运行时必须守住四条不变量:

1. **配对**: 每个 `tool_call` 都要紧跟一条 `role="tool"` 且 `tool_call_id` 匹配的消息, 否则接口返回 400.
2. **留存**: 模型返回的 assistant 消息 (含 `tool_calls` 和最终回答) 都原样追加进历史; 否则下一问模型会"失忆".
3. **按轮裁剪**: 超过 `MAX_CONTEXT_TOKENS` 时按完整"轮" (一条 `user` 到下一个 `user` 之前) 从最老处删除, 永远保留 `system` 和最后一轮, 因此不会拆散配对.
4. **失败回滚**: 每次提问前 `Session.snapshot()` 保存消息和估算基线, 请求或响应失败时整轮恢复, 不留下半截 `user` 或没配对的 `tool_calls`; `usage_total` 不回滚 (已发出的请求真实消耗了 token).

Token 粗估公式:

```text
估算值 = 上一轮实际 prompt_tokens + 之后新增消息 JSON 字符数 // 2 + 1
```

裁剪每删一轮, 就从 `last_prompt_tokens` 基线里扣掉该轮的 `JSON 字符数 // 2 + 1`, 降到阈值以下即停. 这只是近似值: 首次请求还没算上 tools schema 的固定开销, 中文与 JSON 的实际 token 比也不固定.

## 当前进度

| 步骤 | 内容 | 状态 |
| --- | --- | --- |
| 1 | Tool Call 协议往返: `chat()` 封装与手工拼接两轮消息 | 已完成 |
| 2 | Agent 主循环与运行记录: `run(session, user_input, max_iterations=10)`, 每圈运行记录, `while True: input()` 入口 | 已完成 |
| 3 | 工具注册与错误回传: 高德 `geocode` / `weather` 真实工具, `run_tool()` 统一错误文本 | 已完成 |
| 4 | Token 统计与按轮裁剪上下文: `Session`, 响应检查, `trim_messages()`, 失败回滚, 离线测试 | 已完成 |

## 迭代记录

### 步骤 1: Tool Call 协议往返

- `chat(messages, tools=None)`: 封装 DeepSeek Chat Completions 请求. 模型用 `deepseek-flash`, 关闭思考模式, 超时 60 秒, 仅在传入 `tools` 时带上工具定义.
- 手工写 `get_weather` 的 JSON Schema, 走通一次完整的两轮往返: 第 1 轮带 `tools` 请求, 模型返回 `finish_reason == "tool_calls"` 和 JSON 字符串参数; 代码 `json.loads(arguments)` 执行本地函数, 原样追加 assistant 的 `tool_calls` 消息和一条 `role="tool"` 消息; 第 2 轮拿到最终回答.
- 当时使用的 `tools` 变量与本地 `get_weather` 是中间形态, 步骤 3 已替换为 `TOOLS` 与高德 `geocode` / `weather`, 当前代码中不再保留.

### 步骤 2: Agent 主循环与运行记录

- `run(messages, user_input, max_iterations=10)`: 追加用户输入后最多循环 `max_iterations` 圈; 每圈请求模型并原样追加返回的 assistant 消息; 无 `tool_calls` 时结束, `finish_reason == "length"` 时提示输出被截断; 有 `tool_calls` 时逐个执行并追加 `tool` 消息.
- 每圈打印运行记录: 圈数, 工具名, 参数, 成功/失败, 耗时和 `roles` 序列; 最终回答也打印一行和 `助手:` 内容. 步骤 4 起每圈额外先打印一行 `[Token]`.
- 跑满 `max_iterations` 圈仍未结束时打印 `[提示] 已达到最大轮数 N, 停止`.
- `__main__`: `while True: input()` 多轮入口, 所有提问共享同一份对话历史.

### 步骤 3: 工具注册与错误回传

- `TOOLS` 显式工具注册表: 工具名 -> `schema` / `fn`, 每次请求把全部工具的 schema 传给模型.
- 2 个工具: 高德 `geocode`(地点名 -> adcode 和经纬度), 高德 `weather`(按 adcode 查实时天气). 高德接口检查 JSON 的 `status == "1"`(HTTP 200 也可能业务报错), 并处理空 `geocodes` / `lives`.
- `run_tool(call)` 统一处理未知工具、缺少 `function`、JSON 解析失败、参数不是对象、缺少必填参数和工具执行异常, 一律返回 `"ERROR: ..."` 作为 `tool` 消息回传, 让模型自纠错, 循环不崩.
- `run()` 按 `result.startswith("ERROR")` 判 `Succeed` / `Failed`; 工具描述收紧为查天气必须先调 `geocode` 获取 adcode.
- 历史快照里曾包含 `write_file` / `slow_or_fail` 两个演练工具, 后精简为 2 个真实工具.

### 步骤 4: Token 统计与按轮裁剪上下文

- `Session`: 集中保存 `messages`、`usage_total`、`last_prompt_tokens`、`last_request_len`, 提供 `snapshot()` / `restore()`; 各函数显式接收 `session`, 不再依赖模块级可变全局变量.
- `chat(session, tools=None)`: 检查 HTTP 状态码、JSON 解析、响应是否为 dict 以及是否含 `choices`, 失败抛带简短说明的 `RuntimeError`; 成功把 `usage` 的 `prompt_tokens` / `completion_tokens` / `total_tokens` 累加进 `session.usage_total`.
- 每圈打印 `[Token] 本圈 prompt=... completion=... total=... | 累计 total=...`.
- 上下文管理: `MAX_CONTEXT_TOKENS = 4000`, `estimate_tokens()` / `split_turns()` / `trim_messages()` 按完整轮裁剪, 每删一轮同步扣减估算基线; 永远保留 `system` 和最后一轮, `assistant(tool_calls)` 与对应 `tool` 消息一起保留或删除.
- `ask(session, user_input)`: 提问前快照, 捕获 `run()` 异常并打印 `[错误] ...`, 失败的一轮整轮回滚 (含裁剪掉的旧轮次和估算基线); 已消耗的 token 仍留在 `usage_total`.
- `test_main.py`: 26 个离线 `unittest`, 覆盖 `run_tool` 各错误分支、`split_turns`、`trim_messages` 与配对保持、`Session` 快照恢复、`chat` 响应检查与用量累计、`run` mock 闭环和 `ask` 整轮回滚.

**核心实验 4** (真实 API 实测):

1. 拆散配对: 构造 `assistant(tool_calls)` 后直接接 `user` 的消息调用 `chat()`, 接口返回 400:

   ```text
   RuntimeError: HTTP 400: {"error":{"message":"An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'. (insufficient tool messages following tool_calls message) ...
   ```

2. 小阈值裁剪: 临时把 `MAX_CONTEXT_TOKENS` 设为 200, 连续问"查一下苏州的天气"和"再查一下杭州的天气", 第二问请求前触发:

   ```text
   [裁剪] 删除最早 1 轮, 保留 2 条消息
   [Token] 本圈 prompt=388 completion=37 total=425 | 累计 total=1875
   [第 1 圈] geocode 参数={"address": "杭州"} Succeed 耗时=0.11s | roles: system -> user -> assistant -> tool
   ```

   历史只剩 `system -> user(杭州)` 2 条, 配对完整. 裁剪开头会破坏 DeepSeek 前缀缓存, 所以生产阈值不宜过小.

## 快速开始

要求 Python >= 3.13 和 [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

在 `mini_agent/` 根目录创建 `.env` (已被 `.gitignore` 忽略), 变量清单见 `.env.example`:

```dotenv
# DeepSeek
DEEPSEEK_API_URL=https://api.deepseek.com/chat/completions
DEEPSEEK_API_KEY=sk-your-api-key

# 高德 Web 服务
AMAP_GEOCODE_URL=https://restapi.amap.com/v3/geocode/geo
AMAP_WEATHER_URL=https://restapi.amap.com/v3/weather/weatherInfo
AMAP_API_KEY=your-amap-web-service-key
```

`main.py` 启动时用 `python-dotenv` 的 `load_dotenv()` 读取它, 缺少任意一个变量会直接报 `KeyError`. 两个 Key 分别到 DeepSeek 开放平台和高德开放平台申请 Web 服务 Key.

运行:

```bash
uv run python main.py
```

输出 (真实运行示例, token 数会随问题变化):

```text
你: 查一下苏州的天气
[Token] 本圈 prompt=387 completion=37 total=424 | 累计 total=424
[第 1 圈] geocode 参数={"address": "苏州"} Succeed 耗时=0.14s | roles: system -> user -> assistant -> tool
[Token] 本圈 prompt=452 completion=37 total=489 | 累计 total=913
[第 2 圈] weather 参数={"city": "320500"} Succeed 耗时=0.15s | roles: system -> user -> assistant -> tool -> assistant -> tool
[Token] 本圈 prompt=517 completion=20 total=537 | 累计 total=1450
[第 3 圈] 最终回答 耗时=0.41s | roles: system -> user -> assistant -> tool -> assistant -> tool -> assistant
助手: 苏州天气：小雨，气温 5℃，东风 ≤3 级。出门记得带伞。
```

运行离线测试 (不调用真实 API, 不依赖 `.env`):

```bash
uv run python -m unittest -v test_main.py
```

`geocode` / `weather` 调用高德 Web 服务; 查不到地名或接口业务失败时, 工具返回 `ERROR: ...` 文本交给模型解释.

## 设计取舍

- **不依赖框架**: 直接用 `httpx` 调接口, 请求体, `tool_calls`, 消息角色和配对规则都自己处理.
- **单文件运行时**: 不做多文件拆分, 注意力放在运行时机制而不是工程结构上; 测试单独放 `test_main.py`.
- **显式工具定义**: 手工写 JSON Schema, 不用装饰器反射自动生成.
- **DeepSeek 专用**: `model: deepseek-flash` 和 `thinking: {"type": "disabled"}` 直接写在 `chat()` 里; 关闭思考模式让输出结构更简单, 便于观察 Tool Call 协议.
- **先跳过流式输出**: 最小版本只用非流式响应.
- **基础容错**: `chat()` 只检查状态码, JSON, 响应类型和 `choices` 并抛可读错误, 不做错误码分类与重试; 失败的一轮由 `ask()` 整轮回滚. `usage_total` 不回滚, 因为失败前发出的请求已经真实消耗了 token.
- **按轮裁剪**: 只按整轮删除并保留 `system` 与最后一轮, 不做摘要; 估算用字符数近似, 首次请求不含 tools schema 开销; 裁剪开头会破坏 DeepSeek 前缀缓存, `MAX_CONTEXT_TOKENS` 不宜过小.
- **max_iterations 边界**: 跑满上限时只打印提示并保留当时历史 (最后一条通常是 `tool` 结果, 没有最终 assistant 答案), 下一次提问直接接在其后, 不做自动总结或回滚.
- **砍掉的步骤**: API 错误分类与工具超时(原步骤 4), 人工审批钩子(原步骤 6)移入进阶方向.

## 进阶方向

- **求职展示与工程化**: 把结构化 Trace 做成静态互动回放页 (GitHub Pages / Vercel); 将单文件拆分为 `llm.py` / `tools.py` / `agent.py` / `usage.py`.
- **运行时增强**: API 错误分类 (4xx 直接清晰报错, 429/5xx 指数退避重试), 工具超时 (`ThreadPoolExecutor` 或 `asyncio`), 人工审批钩子 (`requires_approval` + `y/n`, 拒绝也作为 `tool` 消息回传), 流式输出 (SSE + `delta.tool_calls` 分片拼接), `@tool` 反射装饰器, 连续失败阈值, 上下文摘要, 过长工具结果截断, `length + tool_calls` 与 Ctrl+C 中断补齐配对, `max_iterations` 终止收尾, 假 `chat()` 离线集成测试.
- **模型与工具进阶**: 思考模式 (回传 `reasoning_content`), Beta `strict` 模式, 并行工具调用, 扩展高德 `route` / POI 与 `/usage` / `/reset` 命令.

## 项目结构

```text
mini_agent/
├── main.py         # 全部运行时逻辑 (312 行)
├── test_main.py    # 26 个离线单元测试, stdlib unittest
├── pyproject.toml
├── uv.lock
├── .env.example    # 环境变量模板
└── .env            # 本地环境变量, 不提交
```
