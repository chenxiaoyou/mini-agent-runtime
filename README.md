# Mini Agent Runtime

用 Python 和 `httpx` 从零手写的最小 Agent Runtime, 不依赖 LangChain 等 Agent 框架, 核心运行时集中在单文件 `main.py`.

## 特性

- **原生 Tool Call 协议**: 显式 `TOOLS` 注册表 + 手写 JSON Schema, `run()` 驱动多轮循环直到模型给出最终回答, 支持一次返回多个工具调用.
- **真实工具链**: 接入高德 `geocode` / `weather` 两步查询城市天气; 未知工具、参数解析失败、缺必填参数和工具异常统一返回 `ERROR: ...` 交给模型自纠错.
- **上下文与 Token 管理**: 统计每轮与累计 token; 超过 `MAX_CONTEXT_TOKENS` 时按完整轮裁剪, 永远保留 `system` 与最后一轮, 不拆散 `tool_calls` 与 `tool` 配对.
- **容错与回滚**: `chat()` 检查 HTTP 状态、JSON 与 `choices`; 单次提问失败时整轮回滚消息和裁剪基线, 不留下半截历史.
- **离线测试**: `test_main.py` 提供 26 个 `unittest`, 不触网即可验证主循环、工具错误处理、裁剪与回滚逻辑.

## 工作原理

Agent = `while` 循环 + 持续增长的 `messages`. 一次提问的完整流程:

```mermaid
flowchart TD
    U["用户输入 user_input"] --> R["run(): 追加 user 消息"]
    R --> T{"估算 Token 超过阈值?"}
    T -- 是 --> TR["trim_messages(): 按整轮删最老对话"]
    T -- 否 --> C["chat(): 请求 DeepSeek"]
    TR --> C
    C --> A["追加 assistant 消息, 累计 Token"]
    A --> D{"存在 tool_calls?"}
    D -- 否 --> F["输出最终回答, 结束 run()"]
    D -- 是 --> E["run_tool(): 逐个执行工具"]
    E --> M["追加 tool 消息, 匹配 tool_call_id"]
    M --> N{"达到 max_iterations?"}
    N -- 否 --> T
    N -- 是 --> S["打印提示并停止"]
    C -. 请求或响应异常 .-> X["ask(): 打印错误并 restore 快照"]
```

以"查一下苏州的天气"为例, 消息在多轮 Tool Call 中的流转:

```mermaid
sequenceDiagram
    participant U as 用户
    participant R as run / Session
    participant L as DeepSeek API
    participant T as run_tool / 高德
    U->>R: 查一下苏州的天气
    R->>L: chat(system, user, tools)
    L-->>R: assistant(tool_calls: geocode 苏州)
    R->>T: run_tool(geocode)
    T-->>R: adcode=320500 location=...
    R->>L: chat(追加 assistant 和 tool)
    L-->>R: assistant(tool_calls: weather 320500)
    R->>T: run_tool(weather)
    T-->>R: 苏州市: 小雨, 5℃...
    R->>L: chat(追加 assistant 和 tool)
    L-->>R: assistant(最终回答)
    R-->>U: 输出回答
```

模型只返回想调用的工具和参数, 本地 `run_tool()` 执行后把结果以 `role="tool"` 追加回历史再请求模型; 没有 `tool_calls` 时结束循环, 最多迭代 `max_iterations` 圈.

Token 粗估使用 `上一轮 prompt_tokens + 新增消息 JSON 字符数 // 2 + 1`, 超过阈值时从最老的完整轮开始删除并同步扣减估算基线. 失败的一轮由 `Session.snapshot()` / `restore()` 整轮回滚; `usage_total` 不回滚, 已发出的请求已经真实消耗 token.

## 快速开始

要求 Python >= 3.13 和 [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

在 `mini_agent/` 根目录创建 `.env` (格式见 `.env.example`, 已被 `.gitignore` 忽略):

```dotenv
# DeepSeek
DEEPSEEK_API_URL=https://api.deepseek.com/chat/completions
DEEPSEEK_API_KEY=sk-your-api-key

# 高德 Web 服务
AMAP_GEOCODE_URL=https://restapi.amap.com/v3/geocode/geo
AMAP_WEATHER_URL=https://restapi.amap.com/v3/weather/weatherInfo
AMAP_API_KEY=your-amap-web-service-key
```

缺少任意变量会在启动时直接报 `KeyError`.

运行:

```bash
uv run python main.py
```

输出示例 (token 数随问题变化):

```text
你: 查一下苏州的天气
[Token] 本圈 prompt=387 completion=37 total=424 | 累计 total=424
[第 1 圈] geocode 参数={"address": "苏州"} Succeed 耗时=0.14s | roles: system -> user -> assistant -> tool
...
助手: 苏州天气：小雨，气温 5℃，东风 ≤3 级。出门记得带伞。
```

运行离线测试 (不调用真实 API, 不依赖 `.env`):

```bash
uv run python -m unittest -v test_main.py
```

## 项目结构

```text
mini_agent/
├── main.py         # 运行时: 工具注册 / 主循环 / Token 与裁剪 / Session 回滚
├── test_main.py    # 26 个离线单元测试
├── pyproject.toml
├── uv.lock
├── .env.example    # 环境变量模板
└── .env            # 本地环境变量, 不提交
```

## 设计取舍

- **不依赖框架**: 直接用 `httpx` 调接口, 请求体、`tool_calls`、消息角色和配对规则都自己处理.
- **单文件运行时**: 不做多文件拆分, 注意力放在运行时机制而不是工程结构; 测试单独放在 `test_main.py`.
- **显式工具定义**: 手工写 JSON Schema, 不用装饰器反射自动生成.
- **DeepSeek 专用**: `model: deepseek-flash` 与关闭思考模式固定写在 `chat()` 中, 输出结构简单, 便于观察 Tool Call 协议.
- **保持最小**: 非流式响应; 只做基础容错, 不做错误码分类与重试; 裁剪只按整轮删除不做摘要, 阈值不宜过小以免破坏 DeepSeek 前缀缓存.

## 后续可扩展

- **运行时增强**: API 错误分类与 429/5xx 重试、工具超时、人工审批钩子、流式输出.
- **工程化**: 按 `llm.py` / `tools.py` / `agent.py` 拆分模块, 增加 Trace 回放页.
- **模型与工具**: 思考模式 (回传 `reasoning_content`)、并行工具调用、扩展高德 `route` / POI 工具.
