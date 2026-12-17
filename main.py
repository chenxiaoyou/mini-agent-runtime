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
def geocode(address):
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


# 高德天气: extensions="base" 返回实况 lives; city 可以是城市名或 geocode 返回的 adcode
def weather(city):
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


# 本地工具: 写文件; requires_approval=True 会在步骤 6 触发人工审批
def write_file(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"已写入 {path}"


# 故障演练工具: mode="sleep" 睡 10 秒 (步骤 4 测超时), 其他值抛异常 (测错误回传)
def slow_or_fail(mode="sleep"):
    if mode == "sleep":
        time.sleep(10)
        return "done"
    raise RuntimeError("slow_or_fail 故意失败")


# 显式工具注册表: 工具名 -> schema (发给模型), fn (本地执行), requires_approval (步骤 6 用)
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
        "requires_approval": False,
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
                        "city": {"type": "string", "description": "geocode 返回的 adcode"}
                    },
                    "required": ["city"],
                },
            },
        },
        "fn": weather,
        "requires_approval": False,
    },
    "write_file": {
        "schema": {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "把文本内容写入本地文件",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "文件路径"},
                        "content": {"type": "string", "description": "要写入的文本"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        "fn": write_file,
        "requires_approval": True,
    },
    "slow_or_fail": {
        "schema": {
            "type": "function",
            "function": {
                "name": "slow_or_fail",
                "description": "测试用工具: mode=sleep 睡 10 秒, mode=fail 抛异常",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "description": "sleep 或 fail"}
                    },
                    "required": ["mode"],
                },
            },
        },
        "fn": slow_or_fail,
        "requires_approval": False,
    },
}

# 每次请求 chat() 时把全部工具的 schema 传给模型
TOOL_SCHEMAS = [t["schema"] for t in TOOLS.values()]


def run_tool(call):
    # 统一执行一个 tool_call: 任何错误都返回 "ERROR: ..." 字符串, 交给模型自纠错
    name = call["function"]["name"]
    if name not in TOOLS:
        return f"ERROR: 未知工具 {name}"
    try:
        args = json.loads(call["function"]["arguments"])
    except json.JSONDecodeError as e:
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


def chat(messages, tools=None):
    """调用 DeepSeek API"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
    }
    payload = {
        "model": "deepseek-flash",
        "messages": messages,
        "thinking": {"type": "disabled"},  # 关闭思考模式, 输出结构更简单
    }
    if tools:
        payload["tools"] = tools
    # 显式给 60 秒超时, httpx 默认 5 秒太短
    response = httpx.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=60)
    return response.json()


def run(messages, user_input, max_iterations=10):
    # 把这一轮用户输入追加进共享历史. messages 是 while 循环外面建的那个列表,
    # 原地 append 才能让下一次提问也看到之前的对话
    messages.append({"role": "user", "content": user_input})

    # 主循环: 最多跑 max_iterations 圈, i 记录当前是第几圈
    for i in range(1, max_iterations + 1):
        # 这一圈开始的时间, 用来算整圈耗时(perf_counter 是单调计时器, 适合量耗时)
        start = time.perf_counter()
        # 带着当前全部 messages 和 TOOL_SCHEMAS 请求模型
        data = chat(messages, TOOL_SCHEMAS)
        choice = data["choices"][0]
        message = choice["message"]
        # 不管要不要调工具, 都先把 assistant 消息原样追加进历史,
        # 包括最终回答: 否则下一问模型就不知道自己说过什么
        messages.append(message)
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
            name = call["function"]["name"]
            args_text = call["function"]["arguments"]  # 还是 JSON 字符串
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


if __name__ == "__main__":
    # 交互式入口: 所有提问共享同一份 messages, 模型能记住之前的对话
    messages = [
        {"role": "system", "content": "你是一个简洁的助手."},
    ]
    while True:
        user_input = input("\n你: ").strip()
        if user_input:
            run(messages, user_input)
