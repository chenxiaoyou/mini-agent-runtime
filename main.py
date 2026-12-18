import os
import json
import time
import httpx
from typing import Any
from dotenv import load_dotenv

load_dotenv()

# 配置从 .env 读入环境变量, 缺任意一个会在启动时直接报 KeyError
DEEPSEEK_API_URL = os.environ["DEEPSEEK_API_URL"]
DEEPSEEK_API_KEY = os.environ["DEEPSEEK_API_KEY"]

AMAP_GEOCODE_URL = os.environ["AMAP_GEOCODE_URL"]
AMAP_WEATHER_URL = os.environ["AMAP_WEATHER_URL"]
AMAP_API_KEY = os.environ["AMAP_API_KEY"]


# 高德地理编码: 地点名 -> adcode 和经纬度; 业务成功要看 JSON 的 status == "1" (HTTP 200 也可能失败)
def geocode(address: str) -> str:
    resp = httpx.get(
        AMAP_GEOCODE_URL,
        params={"key": AMAP_API_KEY, "address": address},
        timeout=10,
    )
    data = resp.json()
    if data.get("status") != "1":
        return f"ERROR: 高德地图编码失败: {data.get('info')}"
    geocodes = data.get("geocodes") or []
    if not geocodes:
        return f"ERROR: 未找到地点 {address}"
    g = geocodes[0]
    return f"adcode={g['adcode']} location={g['location']}"


# 高德天气: extensions="base" 返回实况 lives; 高德接口的 city 可以是城市名或 adcode, 本工具 schema 约定模型只传 adcode
def weather(city: str) -> str:
    resp = httpx.get(
        AMAP_WEATHER_URL,
        params={"key": AMAP_API_KEY, "city": city, "extensions": "base"},
        timeout=10,
    )
    data = resp.json()
    if data.get("status") != "1":
        return f"ERROR: 高德天气查询失败: {data.get('info')}"
    lives = data.get("lives") or []
    if not lives:
        return f"ERROR: 未查到 {city} 的天气"
    w = lives[0]
    return f"{w['city']}: {w['weather']}, 气温 {w['temperature']}℃, {w['winddirection']} {w['windpower']}级"


# 显式工具注册表: 工具名 -> schema (发给模型), fn (本地执行)
TOOLS: dict[str, dict[str, Any]] = {
    "geocode": {
        "schema": {
            "type": "function",
            "function": {
                "name": "geocode",
                "description": "把地点名(如 西湖、苏州)转换为高德 adcode 和经纬度; 查询天气前必须先调用本工具获取 adcode",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "address": {
                            "type": "string",
                            "description": "地点名, 例如 西湖",
                        }
                    },
                    "required": ["address"],
                },
            },
        },
        "fn": geocode,
    },
    "weather": {
        "schema": {
            "type": "function",
            "function": {
                "name": "weather",
                "description": "查询城市或地区天气, city 必须传 geocode 返回的 adcode, 不能直接传城市名",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "geocode 返回的 adcode",
                        }
                    },
                    "required": ["city"],
                },
            },
        },
        "fn": weather,
    },
}

# 每次请求 chat() 时把全部工具的 schema 传给模型
TOOL_SCHEMAS: list[dict[str, Any]] = [t["schema"] for t in TOOLS.values()]


def run_tool(call: dict[str, Any]) -> str:
    # 统一执行一个 tool_call: 未知工具、参数解析失败、缺必填参数或执行异常都返回 "ERROR: ..." 字符串, 交给模型自纠错
    func = call.get("function") or {}
    name = func.get("name")
    if not isinstance(name, str) or name not in TOOLS:
        return f"ERROR: 未知工具 {name}"
    try:
        args = json.loads(func.get("arguments", ""))
    except (TypeError, json.JSONDecodeError) as e:
        return f"ERROR: 参数 json 解析失败: {e}"
    # 参数必须是 JSON 对象, 再检查 schema 里 required 的必填参数是否齐全
    required = TOOLS[name]["schema"]["function"]["parameters"].get("required", [])
    if not isinstance(args, dict):
        return f"ERROR: 参数必须是 JSON 对象, 实际是 {type(args).__name__}"
    missing = [k for k in required if k not in args]
    if missing:
        return f"ERROR: 缺少必填参数 {missing}"
    try:
        return str(TOOLS[name]["fn"](**args))
    except Exception as e:
        # 工具函数内部抛出的异常也转成错误文本, 不让循环崩溃
        return f"ERROR: 工具执行失败: {e}"


# 上下文 Token 估算阈值: trim_messages() 超过它就按整轮删最老的对话
MAX_CONTEXT_TOKENS = 4000


class Session:
    """一次会话的状态: 消息历史、Token 累计和裁剪估算基线."""

    # 初始化会话状态: 消息历史引用、跨请求累计的 usage_total、裁剪估算基线
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.messages = messages
        # 跨请求累计的真实 usage; 失败回滚也不清, 因为已发出的请求确实消耗了 token
        self.usage_total = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        # 估算基线: 上一次成功请求时的 prompt_tokens 和 messages 长度,
        # 只有 last_request_len 之后新增的消息需要再额外估算
        self.last_prompt_tokens = 0
        self.last_request_len = 0

    # 提问前保存现场, 失败时 ask() 用它整轮回滚: 返回消息列表浅拷贝和两个估算基线
    def snapshot(self) -> tuple[list[dict[str, Any]], int, int]:
        # 浅拷贝即可: 运行期只 append/delete 顶层消息, 不会原地修改某条消息 dict
        return self.messages.copy(), self.last_prompt_tokens, self.last_request_len

    # 把消息列表和估算基线恢复成快照状态; 用切片赋值原地修改, 因为 run() 持有同一个列表引用;
    # usage_total 不回滚, 已发出的请求真实消耗了 token
    def restore(self, snapshot: tuple[list[dict[str, Any]], int, int]) -> None:
        messages, self.last_prompt_tokens, self.last_request_len = snapshot
        self.messages[:] = messages


def estimate_tokens(session: Session) -> int:
    # 上一轮 prompt_tokens(裁剪时按已删轮次扣减) + 之后新增消息的粗略估算 (JSON 字符数 // 2 + 1)
    new_messages = session.messages[session.last_request_len :]
    return (
        session.last_prompt_tokens
        + len(json.dumps(new_messages, ensure_ascii=False)) // 2
        + 1
    )


def split_turns(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    # 把 messages[1:] 按每条 role=="user" 切分成完整轮次列表
    turns = []
    for msg in messages[1:]:
        if msg["role"] == "user":
            turns.append([msg])
        elif turns:
            turns[-1].append(msg)
    return turns


def trim_messages(session: Session) -> None:
    # 超过阈值时从最老的完整轮开始删, 降到阈值以下即停, 保留 system 和最后一轮;
    # 配对关系随整轮一起保留
    messages = session.messages
    turns = split_turns(messages)
    removed_turns = 0
    while len(turns) > 1 and estimate_tokens(session) > MAX_CONTEXT_TOKENS:
        removed = turns.pop(0)
        del messages[1 : 1 + len(removed)]
        session.last_request_len = max(0, session.last_request_len - len(removed))
        session.last_prompt_tokens = max(
            0,
            session.last_prompt_tokens
            - (len(json.dumps(removed, ensure_ascii=False)) // 2 + 1),
        )
        removed_turns += 1
    if removed_turns:
        print(f"[裁剪] 删除最早 {removed_turns} 轮, 保留 {len(messages)} 条消息")


def chat(session: Session, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """调用 DeepSeek API.

    成功时把 usage 累加进 session.usage_total, 并更新估算基线
    (last_prompt_tokens / last_request_len); 响应不合法时抛 RuntimeError.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
    }
    payload = {
        "model": "deepseek-flash",
        "messages": session.messages,
        "thinking": {"type": "disabled"},  # 关闭思考模式, 输出结构更简单
    }
    if tools:
        payload["tools"] = tools
    # 显式给 60 秒超时, httpx 默认 5 秒太短
    response = httpx.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=60)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(f"响应不是 json: {response.text[:200]}")
    if not isinstance(data, dict):
        raise RuntimeError(f"响应不是 JSON 对象: {str(data)[:200]}")
    if not data.get("choices"):
        raise RuntimeError(f"响应缺少 choices: {data}")
    usage = data.get("usage") or {}
    for key in session.usage_total:
        session.usage_total[key] += usage.get(key, 0)
    session.last_prompt_tokens = usage.get("prompt_tokens", 0)
    session.last_request_len = len(session.messages)
    return data


def run(session: Session, user_input: str, max_iterations: int = 10) -> None:
    messages = session.messages
    # 把这一轮用户输入追加进共享历史. messages 就是 Session 持有的列表,
    # 原地 append 才能让下一次提问也看到之前的对话
    messages.append({"role": "user", "content": user_input})

    # 主循环: 最多跑 max_iterations 圈, i 记录当前是第几圈
    for i in range(1, max_iterations + 1):
        # 这一圈开始的时间, 用来算整圈耗时(perf_counter 是单调计时器, 适合量耗时)
        start = time.perf_counter()
        # 超过阈值先按整轮裁剪, 再发请求
        trim_messages(session)
        # 带着当前全部 messages 和 TOOL_SCHEMAS 请求模型
        data = chat(session, TOOL_SCHEMAS)
        choice = data["choices"][0]
        message = choice["message"]
        # 不管要不要调工具, 都先把 assistant 消息原样追加进历史,
        # 包括最终回答: 否则下一问模型就不知道自己说过什么
        messages.append(message)
        # 每圈打印本圈用量和累计用量
        usage = data.get("usage") or {}
        print(
            f"[Token] 本圈 prompt={usage.get('prompt_tokens', 0)} "
            f"completion={usage.get('completion_tokens', 0)} "
            f"total={usage.get('total_tokens', 0)} | 累计 total={session.usage_total['total_tokens']}"
        )
        # 没有 tool_calls, 说明模型给出了最终回答, 这是主循环的正常出口
        if not message.get("tool_calls"):
            # 输出撞到 max_tokens 被截断, 提示一句
            if choice["finish_reason"] == "length":
                print("[提示] 输出被截断, 回答没有说完")
            # 把当前所有消息的角色拼成一行, 让状态机可见
            roles = " -> ".join(m["role"] for m in messages)
            print(
                f"[第 {i} 圈] 最终回答 耗时={time.perf_counter() - start:.2f}s | roles: {roles}"
            )
            print("助手:", message.get("content"))
            # 结束这一次 run() 调用(回到 while 循环继续问下一句), 不是退出程序
            return
        # 模型可能一次要调多个工具, 逐个执行; 它们都属于同一圈 i
        for call in message["tool_calls"]:
            func = call.get("function") or {}
            name = func.get("name")
            args_text = func.get("arguments")  # 还是 JSON 字符串
            tool_start = time.perf_counter()
            # 统一走 run_tool: 工具不存在, 参数解析失败, 缺必填参数或执行异常
            # 都会转成 "ERROR: ..." 文本作为工具结果回传给模型, 不让循环崩溃
            result = run_tool(call)
            elapsed = time.perf_counter() - tool_start  # 工具执行耗时
            # 协议要求: 每个 tool_call 都要配一条 role=tool 的消息,
            # tool_call_id 必须和 call["id"] 对上, 否则接口返回 400
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": result,
                }
            )
            # 按约定: result 以 "ERROR" 开头算失败 (run_tool 返回的错误文本)
            status = "Failed" if result.startswith("ERROR") else "Succeed"
            roles = " -> ".join(m["role"] for m in messages)
            print(
                f"[第 {i} 圈] {name} 参数={args_text} {status} 耗时={elapsed:.2f}s | roles: {roles}"
            )
    # 只有 for 循环完整跑完 max_iterations 圈都没 return 才会走到这里
    # (例如工具一直失败, 模型一直要求重试)
    print(f"[提示] 已达到最大轮数 {max_iterations}, 停止")


def ask(session: Session, user_input: str) -> None:
    # 提问前快照消息和估算基线: trim_messages 可能已经删过旧轮次,
    # 用下标切片回滚会错位, 整份恢复才能保证失败的一轮完全丢弃.
    # usage_total 不回滚: 失败前发出的请求已经真实消耗了 token
    snapshot = session.snapshot()
    try:
        run(session, user_input)
    except Exception as e:
        print(f"[错误] {e}")
        # 失败的一轮整轮丢弃, 避免留下半截 user 或没配对的 tool_calls
        session.restore(snapshot)


if __name__ == "__main__":
    # 交互式入口: 所有提问共享同一个 Session, 模型能记住之前的对话
    session = Session([{"role": "system", "content": "你是一个简洁的助手."}])
    while True:
        user_input = input("\n你: ").strip()
        if user_input:
            ask(session, user_input)
