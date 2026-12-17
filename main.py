import os
import json
import time
import httpx
from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_URL = os.environ["DEEPSEEK_API_URL"]
DEEPSEEK_API_KEY = os.environ["DEEPSEEK_API_KEY"]

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定地点的天气信息, 用户需要先提供地点",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "城市, 例如苏州",
                    },
                },
                "required": ["location"],
            }
        }
    }
]


def get_weather(location):
    # 这里替换成真实的天气 API 调用
    weather_data = {
        "杭州": "24℃ 晴",
        "北京": "18℃ 多云",
        "上海": "22℃ 阴",
    }
    return weather_data.get(location, f"{location} 的天气暂不可用")


def chat(messages, tools=None):
    """调用 DeepSeek API"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
    }
    payload = {
        "model": "deepseek-flash",
        "messages": messages,
        "thinking": {"type": "disabled"},
    }
    if tools:
        payload["tools"] = tools
    response = httpx.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=60)
    return response.json()


def run(messages, user_input, max_iterations=10):
    # 把这一轮用户输入追加进共享历史. messages 是 while 循环外面建的那个列表,
    # 原地 append 才能让下一次提问也看到之前的对话
    messages.append({
        "role": "user",
        "content": user_input
    })

    # 主循环: 最多跑 max_iterations 圈, i 记录当前是第几圈
    for i in range(1, max_iterations + 1):
        # 这一圈开始的时间, 用来算整圈耗时(perf_counter 是单调计时器, 适合量耗时)
        start = time.perf_counter()
        # 带着当前全部 messages 和 工具定义 请求模型
        data = chat(messages, tools)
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
            print(f"[第 {i} 圈] 最终回答 耗时={time.perf_counter() - start:.2f}s | roles: {roles}")
            print("助手:", message.get("content"))
            # 结束这一次 run() 调用(回到 while 循环继续问下一句), 不是退出程序
            return
        # 模型可能一次要调多个工具, 逐个执行; 它们都属于同一圈 i
        for call in message["tool_calls"]:
            name = call["function"]["name"]
            args_text = call["function"]["arguments"] # 还是 JSON 字符串
            tool_start = time.perf_counter()
            # 解析参数和执行工具都可能出错, 捕获后把错误文本当作工具结果回传给模型,
            # 而不是让整个程序崩溃
            try:
                args = json.loads(args_text) # 解析成 dict, 后面才能 **args 按参数名传入
                # 按工具名分发; 未知工具也回传一段错误文本
                result = get_weather(**args) if name == "get_weather" else f"错误: 未知工具 {name}"
            except Exception as e:
                result = f"错误: {e}"
            elapsed = time.perf_counter() - tool_start # 工具执行耗时
            # 协议要求: 每个 tool_call 都要配一条 role=tool 的消息,
            # tool_call_id 必须和 call["id"] 对上, 否则接口返回 400
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result,
            })
            # 按约定: result 以 "错误" 开头算失败(对应上面的错误文本)
            status = "Failed" if result.startswith("错误") else "Succeed"
            roles = " -> ".join(m["role"] for m in messages)
            print(f"[第 {i} 圈] {name} 参数={args_text} {status} 耗时={elapsed:.2f}s | roles: {roles}")
    # 只有 for 循环完整跑完 max_iterations 圈都没 return 才会走到这里
    # (例如工具一直失败, 模型一直要求重试)
    print(f"[提示] 已达到最大轮数 {max_iterations}, 停止")


if __name__ == '__main__':
    messages = [
        {"role": "system", "content": "你是一个简洁的助手."},
    ]
    while True:
        user_input = input("\n你: ").strip()
        if user_input:
            run(messages, user_input)
