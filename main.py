import json
import os
import time
import httpx
from dotenv import load_dotenv

# ============================================================
# 1. 读取配置（从 .env 文件加载 API 地址和密钥）
# ============================================================

load_dotenv()

# 缺任何一个配置，启动时会直接报 KeyError 提醒你补上
DEEPSEEK_API_URL = os.environ["DEEPSEEK_API_URL"]
DEEPSEEK_API_KEY = os.environ["DEEPSEEK_API_KEY"]

AMAP_GEOCODE_URL = os.environ["AMAP_GEOCODE_URL"]
AMAP_WEATHER_URL = os.environ["AMAP_WEATHER_URL"]
AMAP_API_KEY = os.environ["AMAP_API_KEY"]

# 对话历史估算超过 4000 token 时，自动删掉最早的几轮对话
MAX_CONTEXT_TOKENS = 4000


# ============================================================
# 2. 定义工具（真正干活的函数：查地点编码、查天气）
# ============================================================


def geocode(address):
    """把地点名（如“西湖”“苏州”）转成高德城市编码 adcode 和经纬度。"""
    resp = httpx.get(
        AMAP_GEOCODE_URL,
        params={"key": AMAP_API_KEY, "address": address},
        timeout=10,
    )
    data = resp.json()

    # 高德接口即使 HTTP 200 也可能业务失败，要看 status 是否等于 "1"
    if data.get("status") != "1":
        return f"ERROR: 高德地图编码失败: {data.get('info')}"

    geocodes = data.get("geocodes")
    if not geocodes:
        return f"ERROR: 未找到地点 {address}"

    first = geocodes[0]
    return f"adcode={first['adcode']} location={first['location']}"


def weather(city):
    """用高德城市编码 adcode 查询实时天气。"""
    resp = httpx.get(
        AMAP_WEATHER_URL,
        params={"key": AMAP_API_KEY, "city": city, "extensions": "base"},
        timeout=10,
    )
    data = resp.json()

    if data.get("status") != "1":
        return f"ERROR: 高德天气查询失败: {data.get('info')}"

    lives = data.get("lives")
    if not lives:
        return f"ERROR: 未查到 {city} 的天气"

    w = lives[0]
    return f"{w['city']}: {w['weather']}, 气温 {w['temperature']}℃, {w['winddirection']} {w['windpower']}级"


# ============================================================
# 3. 注册工具 & 安全执行工具
#    - schema：给大模型看的“工具说明书”
#    - fn：本地真正要运行的 Python 函数
# ============================================================

TOOLS = {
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

# 把所有工具的说明书整理成一个列表，每次发请求时交给大模型
TOOL_SCHEMAS = []
for tool_info in TOOLS.values():
    TOOL_SCHEMAS.append(tool_info["schema"])


def run_tool(call):
    """安全执行大模型请求的工具。

    无论遇到工具不存在、参数格式不对、缺参数还是执行报错，
    都返回 "ERROR: ..." 文本交给大模型自己纠错，不让整个程序崩溃。
    """
    func = call.get("function") or {}
    name = func.get("name")

    # 1. 检查工具是否存在
    if not isinstance(name, str) or name not in TOOLS:
        return f"ERROR: 未知工具 {name}"

    # 2. 把大模型传来的 JSON 字符串参数，解析成 Python 字典
    raw_args = func.get("arguments", "")
    try:
        args = json.loads(raw_args)
    except (TypeError, json.JSONDecodeError) as e:
        return f"ERROR: 参数 json 解析失败: {e}"

    if not isinstance(args, dict):
        return f"ERROR: 参数必须是 JSON 对象, 实际是 {type(args).__name__}"

    # 3. 检查必填参数有没有漏传
    required_keys = TOOLS[name]["schema"]["function"]["parameters"].get("required", [])
    missing_keys = []
    for key in required_keys:
        if key not in args:
            missing_keys.append(key)
    if missing_keys:
        return f"ERROR: 缺少必填参数 {missing_keys}"

    # 4. 真正调用对应的工具函数（**args 会把字典展开成关键字参数传进去）
    try:
        tool_fn = TOOLS[name]["fn"]
        result = tool_fn(**args)
        return str(result)
    except Exception as e:
        return f"ERROR: 工具执行失败: {e}"


# ============================================================
# 4. 会话管理（Session）：记住对话、算账、删旧对话、出错读档
# ============================================================


def rough_tokens(messages):
    """粗略估算几条消息大概占多少 token（JSON 字符数的一半 + 1）。"""
    text = json.dumps(messages, ensure_ascii=False)
    return len(text) // 2 + 1


def split_turns(messages):
    """把 system 之后的消息，按每条 user 拆成“一轮一轮”的列表。

    例如：[system, user1, ai1, tool1, ai2, user2, ai3]
    拆完得到 2 轮：
      第 1 轮：[user1, ai1, tool1, ai2]
      第 2 轮：[user2, ai3]
    这样删旧对话时就能整轮一起删，不会把工具调用和工具结果拆散。
    """
    turns = []
    for msg in messages[1:]:  # 跳过第 0 条 system 消息
        if msg["role"] == "user":
            turns.append([msg])  # 遇到新的 user，开启新一轮
        elif turns:
            turns[-1].append(msg)  # 否则归到当前这一轮里
    return turns


class Session:
    """管理一次连续对话的全部状态。

    可以把它想成两本册子：
    - 草稿本（出错可回滚）：对话记录 messages + 两个 token 估算锚点
    - 账单本（永远不回滚）：total_usage（花过的 token 不能抹掉）
    """

    def __init__(self, system_prompt):
        # 1. 对话记录（第 0 条永远是 system 提示词）
        self.messages = [{"role": "system", "content": system_prompt}]

        # 2. 估算锚点：记录上一次 API 告诉我们的真实 token 数，以及当时发了多少条消息
        self.known_tokens = 0
        self.known_msg_count = 0

        # 3. 累计账单：记录总共花掉了多少 token（失败也不会清零）
        self.total_usage = {
            "prompt_tokens": 0,  # 输入 token：我们发给大模型的内容（system + 历史对话 + 工具说明书）
            "completion_tokens": 0,  # 输出 token：大模型新生成的内容（最终回答或工具调用指令）
            "total_tokens": 0,  # 总计 token：输入 + 输出（prompt_tokens + completion_tokens）
        }

    def record_usage(self, usage):
        """每次 API 请求成功后调用：记一笔账，并更新估算锚点。"""
        self.total_usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.total_usage["completion_tokens"] += usage.get("completion_tokens", 0)
        self.total_usage["total_tokens"] += usage.get("total_tokens", 0)

        # 这一次发出去的全部 messages，API 已经算出了准确的 prompt_tokens
        self.known_tokens = usage.get("prompt_tokens", 0)
        self.known_msg_count = len(self.messages)

    def estimate_tokens(self):
        """估算当前总 token = 上次已知的 token + 后来新增消息的粗估。"""
        new_messages = self.messages[self.known_msg_count :]
        return self.known_tokens + rough_tokens(new_messages)

    def trim_if_needed(self, max_tokens):
        """如果估算 token 超标，就从最老的一整轮开始删，直到降回上限以内。"""
        turns = split_turns(self.messages)
        removed_turns = 0

        # len(turns) > 1 保证至少保留最新的一轮，不会把当前问题删掉
        while len(turns) > 1 and self.estimate_tokens() > max_tokens:
            oldest_turn = turns.pop(0)
            delete_count = len(oldest_turn)

            # 从下标 1 开始删（保留下标 0 的 system）
            del self.messages[1 : 1 + delete_count]

            # 同步扣减锚点，保持最低为 0 不变负数
            self.known_msg_count = max(0, self.known_msg_count - delete_count)
            self.known_tokens = max(0, self.known_tokens - rough_tokens(oldest_turn))
            removed_turns += 1

        if removed_turns > 0:
            print(
                f"[裁剪] 删除最早 {removed_turns} 轮, 保留 {len(self.messages)} 条消息"
            )

    def save_checkpoint(self):
        """提问前先存个档（只存草稿本，不存账单本）。"""
        return {
            "messages": self.messages.copy(),  # 复制一份列表，防止后面修改影响存档
            "known_tokens": self.known_tokens,
            "known_msg_count": self.known_msg_count,
        }

    def rollback(self, checkpoint):
        """这一轮出错时读档恢复，但 total_usage 账单保持不变。"""
        self.messages = checkpoint["messages"]
        self.known_tokens = checkpoint["known_tokens"]
        self.known_msg_count = checkpoint["known_msg_count"]


# ============================================================
# 5. 调用大模型（chat）
# ============================================================


def chat(session, tools=None):
    """把当前对话历史和工具列表发给 DeepSeek API，并返回解析后的结果。"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
    }
    payload = {
        "model": "deepseek-flash",
        "messages": session.messages,
        "thinking": {"type": "disabled"},  # 关闭思考模式，返回结构更简单
    }
    if tools:
        payload["tools"] = tools

    # 给 60 秒超时（默认 5 秒太短，大模型回答容易超时）
    response = httpx.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=60)

    # 依次检查：HTTP 状态码 -> 是否是合法 JSON -> 是否是字典 -> 有没有 choices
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

    # 请求成功了，记账并更新估算锚点
    usage = data.get("usage") or {}
    session.record_usage(usage)
    return data


# ============================================================
# 6. Agent 主循环（run）与出错回滚（ask）
# ============================================================


def format_roles(messages):
    """把消息角色拼成 'system -> user -> assistant -> tool'，方便观察流程。"""
    role_list = []
    for msg in messages:
        role_list.append(msg["role"])
    return " -> ".join(role_list)


def run(session, user_input, max_iterations=10):
    """执行一次用户提问：不断循环“问模型 -> 调工具 -> 把结果喂回模型”，直到拿到最终回答。"""
    # 先把用户说的话放进对话历史
    session.messages.append({"role": "user", "content": user_input})

    # 最多循环 max_iterations 圈，防止模型死循环一直调工具
    for step in range(1, max_iterations + 1):
        start_time = time.perf_counter()

        # 1. 发请求前，先检查对话有没有超长，超长就删最老的几轮
        session.trim_if_needed(MAX_CONTEXT_TOKENS)

        # 2. 请求大模型
        data = chat(session, TOOL_SCHEMAS)
        choice = data["choices"][0]
        ai_message = choice["message"]

        # 3. 把大模型的回复（不管是调工具还是最终回答）存进对话历史
        session.messages.append(ai_message)

        # 4. 打印这一圈和累计的 token 消耗
        #    prompt=输入给模型的 token，completion=模型新生成的 token，total=两者之和
        usage = data.get("usage") or {}
        print(
            f"[Token] 本圈 prompt={usage.get('prompt_tokens', 0)} "
            f"completion={usage.get('completion_tokens', 0)} "
            f"total={usage.get('total_tokens', 0)} | "
            f"累计 total={session.total_usage['total_tokens']}"
        )

        # 5. 如果大模型没有要求调工具，说明这就是最终回答，结束本轮！
        tool_calls = ai_message.get("tool_calls")
        if not tool_calls:
            if choice["finish_reason"] == "length":
                print("[提示] 输出被截断, 回答没有说完")
            cost_sec = time.perf_counter() - start_time
            print(
                f"[第 {step} 圈] 最终回答 耗时={cost_sec:.2f}s | roles: {format_roles(session.messages)}"
            )
            print("助手:", ai_message.get("content"))
            return

        # 6. 如果大模型要求调工具，就按顺序一个个执行，并把结果写回对话历史
        for call in tool_calls:
            func = call.get("function") or {}
            tool_name = func.get("name")
            args_text = func.get("arguments")

            tool_start = time.perf_counter()
            result = run_tool(call)
            tool_sec = time.perf_counter() - tool_start

            # 协议规定：每个 tool_call 必须配一条 role="tool" 且 tool_call_id 一致的消息
            session.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": result,
                }
            )

            status = "Failed" if result.startswith("ERROR") else "Succeed"
            print(
                f"[第 {step} 圈] {tool_name} 参数={args_text} {status} "
                f"耗时={tool_sec:.2f}s | roles: {format_roles(session.messages)}"
            )

    # 如果跑满 max_iterations 圈还没结束，就主动停下来
    print(f"[提示] 已达到最大轮数 {max_iterations}, 停止")


def ask(session, user_input):
    """带“存档/读档”保护的提问入口：中途报错就把这一轮整轮撤销。"""
    checkpoint = session.save_checkpoint()
    try:
        run(session, user_input)
    except Exception as e:
        print(f"[错误] {e}")
        # 恢复到提问前的状态，避免留下半截对话导致下次请求报错
        session.rollback(checkpoint)


# ============================================================
# 7. 启动命令行对话
# ============================================================

if __name__ == "__main__":
    # 整个程序只创建一个 Session，所以每次提问模型都能记住前面的对话
    session = Session("你是一个简洁的助手.")

    while True:
        user_input = input("\n你: ").strip()
        if user_input:
            ask(session, user_input)
