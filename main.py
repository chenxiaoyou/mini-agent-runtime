import os
import json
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


if __name__ == '__main__':
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "苏州现在天气怎么样?"},
    ]

    # 第一轮: 发送用户消息 + tools, 让模型决定是否调用工具
    data = chat(messages, tools)
    print("第一轮完整响应:")
    print(json.dumps(data, ensure_ascii=False, indent=2))  # 打印完整返回, 方便调试

    message = data["choices"][0]["message"]
    tool_call = message["tool_calls"][0] # 取出第一个工具调用
    args = json.loads(tool_call["function"]["arguments"]) # 解析函数参数
    result = get_weather(**args) # 本地执行工具函数
    print("第一轮 finish_reason:", data["choices"][0]["finish_reason"])
    print("参数:", args, "工具结果:", result)

    # 第二轮: 把模型的 tool_call 消息 + 工具执行结果追加到对话历史
    messages.append(message) # 追加 assistant 的 tool_calls 消息
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call["id"], # 必须和 tool_call 的 id 对应
            "content": result, # 工具返回的结果(字符串)）
        }
    )

    # 再次调用模型, 让它根据工具结果生成最终回答
    data = chat(messages, tools)
    print("\n第二轮完整响应:")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    print("第二轮 finish_reason", data["choices"][0]["finish_reason"])
    print("回答:", data["choices"][0]["message"]["content"])