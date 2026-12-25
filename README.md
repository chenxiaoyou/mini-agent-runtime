# Mini Agent Runtime

用 Python 和 `httpx` 从零手写的最小 Agent Runtime, 不依赖 LangChain 等 Agent 框架, 核心运行时集中在单文件 `main.py`.

## 特性

- **原生 Tool Call 协议**: 显式 `TOOLS` 注册表 + 手写 JSON Schema, `run()` 驱动多轮循环直到模型给出最终回答, 支持一次返回多个工具调用 (逐个顺序执行).
- **真实工具链**: 接入高德 `geocode` / `weather`; 未知工具、参数错误和工具异常统一返回 `ERROR: ...` 交给模型自纠错.
- **上下文与 Token 管理**: 统计每轮与累计 token; 超过 `MAX_CONTEXT_TOKENS` 时按完整轮裁剪, 保留 `system` 与最后一轮, 不拆散 `tool_calls` / `tool` 配对.
- **容错与回滚**: `chat()` 检查 HTTP 状态、JSON 与 `choices`; 单次提问失败时整轮回滚消息和裁剪基线.

## 工作原理

Agent = `while` 循环 + 持续增长的 `messages`:

```text
user → trim_if_needed() → chat() ─┬─ 无 tool_calls → 最终回答
                                  └─ 有 tool_calls → run_tool() → 追加 tool 消息 → 回到 trim_if_needed()
```

模型只返回想调用的工具和参数, 本地 `run_tool()` 执行后把结果以 `role="tool"` 追加回历史再请求模型; 没有 `tool_calls` 时结束循环, 最多迭代 `max_iterations` 圈.

Token 粗估: `上次已知 known_tokens + 新增消息 rough_tokens()`, 超阈值时由 `Session.trim_if_needed()` 从最老的完整轮删除并同步扣减锚点. 失败的一轮由 `Session.save_checkpoint()` / `rollback()` 整轮回滚; `total_usage` 不回滚.

## 快速开始

要求 Python >= 3.13 和 [uv](https://docs.astral.sh/uv/). 复制 `.env.example` 为 `.env` 并填入 DeepSeek 与高德 Key (缺任意变量启动时会报 `KeyError`).

```bash
uv sync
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

## 项目结构与设计取舍

```text
mini-agent/
├── main.py         # 工具注册 / 主循环 / Token 与裁剪 / Session 回滚
├── README.md       # 项目介绍
├── pyproject.toml
├── uv.lock
├── .gitignore      # 忽略 .env / .venv 等
├── .env.example    # 环境变量模板
└── .env            # 本地环境变量, 不提交
```

- **不依赖框架**: 直接用 `httpx`, 消息角色、`tool_calls` 和配对规则都自己处理; 单文件, 不做工程拆分.
- **显式工具定义**: 手工写 JSON Schema, 不用装饰器反射自动生成.
- **DeepSeek 专用**: `model: deepseek-flash` 与关闭思考模式固定写在 `chat()` 中.
- **保持最小**: 非流式响应; 不做错误码分类与重试; 裁剪按整轮删除, 阈值不宜过小以免破坏前缀缓存.

## 后续可扩展

- **运行时增强**: API 错误分类与 429/5xx 重试、工具超时、人工审批钩子、流式输出.
- **工程化**: 按 `llm.py` / `tools.py` / `agent.py` / `usage.py` 拆分模块, 增加 Trace 回放页.
- **模型与工具**: 思考模式 (回传 `reasoning_content`)、并行执行多个工具调用 (当前逐个顺序执行)、扩展高德 `route` / POI 工具.
