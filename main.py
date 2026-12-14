import os
import json
import httpx
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://api.deepseek.com/chat/completions"

API_KEY = os.environ["DEEPSEEK_API_KEY"]

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {API_KEY}",
}

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询某个地点当前的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "城市名, 例如杭州",
                    },
                },
                "required": ["location"],
            },
        },
    }
]


def chat(messages, tools=None):
    payload = {
        "model": "deepseek-flash",
        "messages": messages,
        "thinking": {"type": "disabled"},
    }
    if tools:
        payload["tools"] = tools
    response = httpx.post(API_URL, json=payload, headers=headers, timeout=60)
    return response.json()


def get_weather(location):
    return "12°, 小雨"


if __name__ == '__main__':
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "苏州天气怎么样?"},
    ]

    # 第一轮
    data = chat(messages, tools)
    message = data["choices"][0]["message"]
    tool_call = message["tool_calls"][0]
    args = json.loads(tool_call["function"]["arguments"])
    result = get_weather(**args)
    print("第一轮 finish_reason:", data["choices"][0]["finish_reason"])
    print("参数:", args, "工具结果:", result)

    # 第二轮
    messages.append(message)
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": result,
        }
    )
    data = chat(messages, tools)
    print("第二轮 finish_reason", data["choices"][0]["finish_reason"])
    print("回答:", data["choices"][0]["message"]["content"])
    print(data)