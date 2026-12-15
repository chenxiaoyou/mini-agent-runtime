# Mini Agent Runtime

用 Python 和 `httpx` 从零手写的最小 Agent Runtime, 不依赖 LangChain 等 Agent 框架.

目标是用尽量少的代码 (单文件 `main.py`, 参考实现约 266 行) 理解 Agent 的核心机制: 模型怎样通过 Tool Call 调用外部函数, 主循环怎样驱动多轮推理, 工具和 API 出错时怎样处理, 上下文和 Token 怎样管理.

> 项目按 6 个步骤迭代推进, 当前已完成步骤 1, 其余步骤按计划实现中.

## 当前进度

| 步骤 | 内容 | 状态 |
| --- | --- | --- |
| 1 | Tool Call 协议往返: `chat()` 封装与手工拼接两轮消息 | 已完成 |
| 2 | Agent 主循环与运行记录: `run(messages, user_input, max_iterations=10)`, 每圈一行运行记录, `while True: input()` 入口 | 计划中 |
| 3 | 工具注册与错误回传: 高德 `geocode` / `weather` 真实工具, `write_file`, `slow_or_fail` | 计划中 |
| 4 | API 错误分类与工具超时 | 计划中 |
| 5 | Token 统计与按轮裁剪上下文 | 计划中 |
| 6 | 人工审批钩子 | 计划中 |

## 已实现的步骤 1

- `chat(messages, tools=None)`: 封装 DeepSeek Chat Completions 请求. 模型用 `deepseek-flash`, 关闭思考模式, 超时 60 秒, 仅在传入 `tools` 时带上工具定义.
- `tools`: 手写 `get_weather` 的 JSON Schema (函数名, 描述, 参数 `location` 及 `required`).
- `get_weather(location)`: 本地假数据 (杭州, 北京, 上海), 真实的高德 `geocode` 与 `weather` 在步骤 3 接入.
- `__main__`: 手工跑通一次完整的 Tool Call 两轮往返:
  1. 第一轮发送 `system`, `user` 消息和 `tools`, 模型返回 `finish_reason` 为 `tool_calls` 以及参数 JSON 字符串.
  2. 用 `json.loads` 解析 `arguments`, 本地执行 `get_weather(**args)`.
  3. 把 assistant 的 `tool_calls` 消息原样追加回 `messages`, 再追加一条 `role` 为 `tool`, `tool_call_id` 与调用对应的结果消息.
  4. 第二轮带上工具结果再次请求, 拿到最终回答. 两轮都会打印完整响应 JSON.

## 快速开始

要求 Python >= 3.13 和 [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

在项目根目录创建 `.env` (已被 `.gitignore` 忽略):

```dotenv
DEEPSEEK_API_URL=https://api.deepseek.com/chat/completions
DEEPSEEK_API_KEY=sk-your-api-key
```

`main.py` 启动时用 `python-dotenv` 的 `load_dotenv()` 读取它, 缺少 `DEEPSEEK_API_URL` 或 `DEEPSEEK_API_KEY` 会直接报 `KeyError`. 步骤 3 接入高德后还会用到 `AMAP_API_KEY`.

运行:

```bash
uv run python main.py
```

输出 (省略两轮完整 JSON, 以实际运行为准):

```text
第一轮 finish_reason: tool_calls
参数: {'location': '苏州'} 工具结果: 苏州 的天气暂不可用

第二轮 finish_reason stop
回答: 抱歉，苏州当前的天气信息暂时无法获取，请稍后再试。
```

假天气数据里没有苏州, 所以工具返回"暂不可用", 模型如实转告.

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
└── .env            # 本地环境变量, 不提交
```
