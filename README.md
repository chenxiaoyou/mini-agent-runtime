# Mini Agent Runtime

用 Python 和 `httpx` 从零手写的最小 Agent Runtime, 不依赖 LangChain 等 Agent 框架.

目标是用尽量少的代码 (单文件 `main.py`, 参考实现约 266 行) 理解 Agent 的核心机制: 模型怎样通过 Tool Call 调用外部函数, 主循环怎样驱动多轮推理, 工具和 API 出错时怎样处理, 上下文和 Token 怎样管理.

> 项目按 6 个步骤迭代推进, 当前已完成步骤 1-3, 其余步骤按计划实现中.

## 当前进度

| 步骤 | 内容 | 状态 |
| --- | --- | --- |
| 1 | Tool Call 协议往返: `chat()` 封装与手工拼接两轮消息 | 已完成 |
| 2 | Agent 主循环与运行记录: `run(messages, user_input, max_iterations=10)`, 每圈一行运行记录, `while True: input()` 入口 | 已完成 |
| 3 | 工具注册与错误回传: 高德 `geocode` / `weather` 真实工具, `write_file`, `slow_or_fail` | 已完成 |
| 4 | API 错误分类与工具超时 | 计划中 |
| 5 | Token 统计与按轮裁剪上下文 | 计划中 |
| 6 | 人工审批钩子 | 计划中 |

## 已实现的步骤 1

- `chat(messages, tools=None)`: 封装 DeepSeek Chat Completions 请求. 模型用 `deepseek-flash`, 关闭思考模式, 超时 60 秒, 仅在传入 `tools` 时带上工具定义.
- `tools`: 手写 `get_weather` 的 JSON Schema (函数名, 描述, 参数 `location` 及 `required`).
- `get_weather(location)`: 本地假数据 (杭州, 北京, 上海), 真实的高德 `geocode` 与 `weather` 在步骤 3 接入.
- 主流程走通一次完整的 Tool Call 两轮往返:
  1. 第一轮发送 `system`, `user` 消息和 `tools`, 模型返回 `finish_reason` 为 `tool_calls` 以及参数 JSON 字符串.
  2. 用 `json.loads` 解析 `arguments`, 本地执行 `get_weather(**args)`.
  3. 把 assistant 的 `tool_calls` 消息原样追加回 `messages`, 再追加一条 `role` 为 `tool`, `tool_call_id` 与调用对应的结果消息.
  4. 第二轮带上工具结果再次请求, 拿到最终回答.

## 已实现的步骤 2

- `run(messages, user_input, max_iterations=10)`: 追加用户输入后最多循环 `max_iterations` 圈; 每圈请求模型并原样追加返回的 assistant 消息; 无 `tool_calls` 时结束, `finish_reason == "length"` 时提示输出被截断; 有 `tool_calls` 时逐个执行并追加 `tool` 消息.
- 每圈打印 1 行运行记录: 圈数, 工具名, 参数, 成功/失败, 耗时和 `roles` 序列; 最终回答也打印一行和 `助手:` 内容.
- 工具参数 JSON 解析失败、未知工具或执行异常时, 把错误文本作为 `tool` 结果回传, 不让循环崩溃.
- 跑满 `max_iterations` 圈仍未结束时打印 `[提示] 已达到最大轮数 N, 停止`.
- `__main__`: `while True: input()` 多轮入口, 所有提问共用同一份 `messages`.

## 已实现的步骤 3

- `TOOLS` 显式工具注册表: 工具名 -> `schema` / `fn` / `requires_approval`, 每次请求把全部工具的 schema 传给模型.
- 4 个工具: 高德 `geocode`(地点名 -> adcode 和经纬度), 高德 `weather`(按 adcode 查实时天气), 本地 `write_file`(`requires_approval=True`, 留给步骤 6 审批), `slow_or_fail`(sleep 10 秒或抛异常, 用于超时和错误演练).
- 高德接口检查 JSON 的 `status == "1"`(HTTP 200 也可能业务报错), 并处理空 `geocodes` / `lives`.
- `run_tool(call)` 统一校验未知工具, JSON 解析失败, 缺少必填参数, 参数不是对象和工具执行异常, 一律返回 `"ERROR: ..."` 作为 `tool` 消息回传, 让模型自纠错.
- `run()` 改调 `run_tool`, 运行记录按 `result.startswith("ERROR")` 判 `Succeed` / `Failed`.
- 工具描述收紧: 查天气必须先调 `geocode` 获取 adcode, `weather` 的 `city` 只接受 adcode.

## 快速开始

要求 Python >= 3.13 和 [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

在项目根目录创建 `.env` (已被 `.gitignore` 忽略), 变量清单见 `.env.example`:

```dotenv
# DeepSeek
DEEPSEEK_API_URL=https://api.deepseek.com/chat/completions
DEEPSEEK_API_KEY=sk-your-api-key

# 高德 Web 服务
AMAP_GEOCODE_URL=https://restapi.amap.com/v3/geocode/geo
AMAP_WEATHER_URL=https://restapi.amap.com/v3/weather/weatherInfo
AMAP_API_KEY=your-amap-web-service-key
```

`main.py` 启动时用 `python-dotenv` 的 `load_dotenv()` 读取它, 缺少任意一个变量会直接报 `KeyError`.

运行:

```bash
uv run python main.py
```

输出 (示例, 以实际运行为准):

```text
你: 查一下苏州的天气
[第 1 圈] geocode 参数={"address": "苏州"} Succeed 耗时=0.20s | roles: system -> user -> assistant -> tool
[第 2 圈] weather 参数={"city": "320500"} Succeed 耗时=0.16s | roles: system -> user -> assistant -> tool -> assistant -> tool
[第 3 圈] 最终回答 耗时=1.67s | roles: system -> user -> assistant -> tool -> assistant -> tool -> assistant
助手: 苏州目前天气晴，气温 3℃，东北风 ≤3 级。
```

`geocode` / `weather` 调用高德 Web 服务, 需要 `.env` 里的 `AMAP_API_KEY`; 查不到地名或接口业务失败时, 工具返回 `ERROR: ...` 文本交给模型解释.

## 设计取舍

- **不依赖框架**: 直接用 `httpx` 调接口, 请求体, `tool_calls`, 消息角色和配对规则都自己处理.
- **单文件**: 不做多文件拆分, 注意力放在运行时机制而不是工程结构上.
- **显式工具定义**: 手工写 JSON Schema, 不用装饰器反射自动生成.
- **关闭思考模式**: 请求体固定 `thinking: {"type": "disabled"}`, 输出结构更简单, 便于观察 Tool Call 协议.
- **先跳过流式输出**: 最小版本只用非流式响应.

## 项目结构

```text
mini-agent-runtime/
├── main.py         # 全部运行时逻辑
├── pyproject.toml
├── uv.lock
├── .env.example    # 环境变量模板
└── .env            # 本地环境变量, 不提交
```
