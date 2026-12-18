import contextlib
import io
import json
import os
import unittest
from unittest import mock

# main.py 在 import 时就从环境变量读取配置, 这里先塞占位值, 让测试不依赖 .env
for key in (
    "DEEPSEEK_API_URL",
    "DEEPSEEK_API_KEY",
    "AMAP_GEOCODE_URL",
    "AMAP_WEATHER_URL",
    "AMAP_API_KEY",
):
    os.environ.setdefault(key, "test")

import main

SYSTEM = {"role": "system", "content": "你是一个简洁的助手."}


# 构造一条 tool_call, 默认参数对应一次 geocode 调用
def tool_call(call_id="call_1", name="geocode", arguments='{"address": "苏州"}'):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


# 构造一轮完整对话: user -> assistant(tool_calls) -> tool -> assistant(最终回答)
def make_turn(turn_id):
    return [
        {"role": "user", "content": f"问题 {turn_id}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call(f"c{turn_id}")],
        },
        {"role": "tool", "tool_call_id": f"c{turn_id}", "content": "工具结果"},
        {"role": "assistant", "content": f"回答 {turn_id}"},
    ]


# 构造 system + turn_count 轮对话的历史, 用于裁剪和回滚测试
def make_history(turn_count=2):
    messages = [SYSTEM]
    for turn_id in range(1, turn_count + 1):
        messages.extend(make_turn(turn_id))
    return messages


# 替代 httpx 响应对象: 按需返回 payload 或让 .json() 抛异常
class FakeResponse:
    def __init__(self, status_code=200, payload=None, text="", json_error=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self._json_error = json_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload


class RunToolTests(unittest.TestCase):
    def test_unknown_tool(self):
        result = main.run_tool({"function": {"name": "nope", "arguments": "{}"}})
        self.assertEqual(result, "ERROR: 未知工具 nope")

    def test_missing_function(self):
        self.assertEqual(main.run_tool({}), "ERROR: 未知工具 None")

    def test_bad_json(self):
        call = {"function": {"name": "geocode", "arguments": "not json"}}
        self.assertTrue(main.run_tool(call).startswith("ERROR: 参数 json 解析失败"))

    def test_non_object_args(self):
        call = {"function": {"name": "geocode", "arguments": "[1, 2]"}}
        self.assertEqual(
            main.run_tool(call), "ERROR: 参数必须是 JSON 对象, 实际是 list"
        )

    def test_missing_required(self):
        call = {"function": {"name": "geocode", "arguments": "{}"}}
        self.assertEqual(main.run_tool(call), "ERROR: 缺少必填参数 ['address']")

    def test_unexpected_kwarg(self):
        # 多传了 schema 之外的 x: geocode(**args) 抛 TypeError, 被 run_tool 兜成 ERROR 文本
        call = {
            "function": {"name": "geocode", "arguments": '{"address": "苏州", "x": 1}'}
        }
        self.assertTrue(main.run_tool(call).startswith("ERROR: 工具执行失败"))

    def test_tool_exception_becomes_error_text(self):
        def boom(text):
            raise ValueError("boom")

        fake_tool = {
            "schema": {"function": {"parameters": {"required": ["text"]}}},
            "fn": boom,
        }
        call = {"function": {"name": "fake", "arguments": '{"text": "hi"}'}}
        with mock.patch.dict(main.TOOLS, {"fake": fake_tool}):
            self.assertEqual(main.run_tool(call), "ERROR: 工具执行失败: boom")

    def test_success(self):
        fake_tool = {
            "schema": {"function": {"parameters": {"required": ["text"]}}},
            "fn": lambda text: f"echo:{text}",
        }
        call = {"function": {"name": "fake", "arguments": '{"text": "hi"}'}}
        with mock.patch.dict(main.TOOLS, {"fake": fake_tool}):
            self.assertEqual(main.run_tool(call), "echo:hi")


class SplitTurnsTests(unittest.TestCase):
    def test_groups_by_user_role_and_ignores_leading_non_user(self):
        messages = [
            SYSTEM,
            {"role": "assistant", "content": "orphan"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "tool", "tool_call_id": "c1", "content": "r1"},
            {"role": "user", "content": "u2"},
        ]
        turns = main.split_turns(messages)
        self.assertEqual([len(t) for t in turns], [3, 1])
        self.assertEqual(turns[0][0]["content"], "u1")
        self.assertEqual(turns[1][0]["content"], "u2")

    def test_no_user_messages(self):
        self.assertEqual(main.split_turns([SYSTEM]), [])


class TokenTrimTests(unittest.TestCase):
    def test_estimate_is_last_prompt_tokens_plus_new_messages(self):
        session = main.Session([SYSTEM])
        session.last_prompt_tokens = 100
        session.last_request_len = 1
        session.messages.append({"role": "user", "content": "hi"})
        new_messages = session.messages[1:]
        expected = 100 + len(json.dumps(new_messages, ensure_ascii=False)) // 2 + 1
        self.assertEqual(main.estimate_tokens(session), expected)

    def test_under_threshold_keeps_everything(self):
        session = main.Session(make_history(2))
        before = list(session.messages)
        session.last_prompt_tokens = 50
        session.last_request_len = len(session.messages)
        with mock.patch.object(main, "MAX_CONTEXT_TOKENS", 10000):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main.trim_messages(session)
        self.assertEqual(session.messages, before)
        self.assertEqual(session.last_prompt_tokens, 50)
        self.assertEqual(out.getvalue(), "")

    def test_removes_oldest_whole_turn_and_updates_baseline(self):
        # 阈值设为 1 保证一定超限: 两轮删到只剩最后一轮, 基线同步扣减
        session = main.Session(make_history(2))
        session.last_prompt_tokens = 500
        session.last_request_len = len(session.messages)
        with mock.patch.object(main, "MAX_CONTEXT_TOKENS", 1):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main.trim_messages(session)
        self.assertEqual(
            [m["role"] for m in session.messages],
            ["system", "user", "assistant", "tool", "assistant"],
        )
        self.assertEqual(session.messages[1]["content"], "问题 2")
        self.assertEqual(session.last_request_len, 5)
        self.assertLess(session.last_prompt_tokens, 500)
        self.assertIn("[裁剪] 删除最早 1 轮, 保留 5 条消息", out.getvalue())

    def test_stops_as_soon_as_estimate_drops_under_threshold(self):
        # 阈值恰好等于"删掉第一轮后"的估算值: 再删就多余了, 验证删一轮即停
        session = main.Session(make_history(3))
        total = len(json.dumps(session.messages, ensure_ascii=False)) // 2 + 1
        first_turn = make_turn(1)
        after_first = [
            session.messages[0],
            *session.messages[1 + len(first_turn) :],
        ]
        remaining = len(json.dumps(after_first, ensure_ascii=False)) // 2 + 1
        self.assertLess(remaining, total)
        with mock.patch.object(main, "MAX_CONTEXT_TOKENS", remaining):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main.trim_messages(session)
        self.assertEqual([m["role"] for m in session.messages][:2], ["system", "user"])
        self.assertEqual(session.messages[1]["content"], "问题 2")
        self.assertEqual(len(main.split_turns(session.messages)), 2)
        self.assertIn("删除最早 1 轮", out.getvalue())

    def test_keeps_pairing_of_tool_calls_and_tool_messages(self):
        session = main.Session(make_history(3))
        with mock.patch.object(main, "MAX_CONTEXT_TOKENS", 1):
            with contextlib.redirect_stdout(io.StringIO()):
                main.trim_messages(session)
        call_ids = [
            call["id"] for msg in session.messages for call in msg.get("tool_calls", [])
        ]
        tool_ids = [
            msg["tool_call_id"] for msg in session.messages if msg["role"] == "tool"
        ]
        self.assertEqual(call_ids, ["c3"])
        self.assertEqual(tool_ids, ["c3"])

    def test_never_removes_last_turn(self):
        # 阈值设为 0 也删不光: 最后一轮必须保留
        session = main.Session([SYSTEM, *make_turn(1)])
        before = list(session.messages)
        with mock.patch.object(main, "MAX_CONTEXT_TOKENS", 0):
            with contextlib.redirect_stdout(io.StringIO()):
                main.trim_messages(session)
        self.assertEqual(session.messages, before)


class SessionTests(unittest.TestCase):
    def test_snapshot_and_restore(self):
        messages = make_history(1)
        session = main.Session(messages)
        session.last_prompt_tokens = 60
        session.last_request_len = 3
        snapshot = session.snapshot()
        session.messages.append({"role": "user", "content": "new"})
        del session.messages[1]
        session.last_prompt_tokens = 0
        session.last_request_len = 0
        session.restore(snapshot)
        self.assertIs(session.messages, messages)
        self.assertEqual(session.messages, make_history(1))
        self.assertEqual(session.last_prompt_tokens, 60)
        self.assertEqual(session.last_request_len, 3)


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.session = main.Session([SYSTEM, {"role": "user", "content": "hi"}])

    def test_non_200_raises(self):
        resp = FakeResponse(status_code=401, text="unauthorized")
        with mock.patch.object(main.httpx, "post", return_value=resp) as post:
            with self.assertRaisesRegex(RuntimeError, "HTTP 401: unauthorized"):
                main.chat(self.session)
        self.assertEqual(post.call_args.kwargs["timeout"], 60)

    def test_invalid_json_raises(self):
        resp = FakeResponse(json_error=ValueError("bad"))
        with mock.patch.object(main.httpx, "post", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "响应不是 json"):
                main.chat(self.session)

    def test_non_dict_json_raises(self):
        resp = FakeResponse(payload=[1, 2])
        with mock.patch.object(main.httpx, "post", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "响应不是 JSON 对象"):
                main.chat(self.session)

    def test_missing_choices_raises(self):
        resp = FakeResponse(payload={"choices": []})
        with mock.patch.object(main.httpx, "post", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "响应缺少 choices"):
                main.chat(self.session)

    def test_success_accumulates_usage_and_sets_baseline(self):
        payload = {
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
            },
        }
        tools = [{"type": "function", "function": {"name": "x"}}]
        with mock.patch.object(
            main.httpx, "post", return_value=FakeResponse(payload=payload)
        ) as post:
            data = main.chat(self.session, tools)
        self.assertEqual(data, payload)
        self.assertEqual(
            self.session.usage_total,
            {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        )
        self.assertEqual(self.session.last_prompt_tokens, 100)
        self.assertEqual(self.session.last_request_len, 2)
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["model"], "deepseek-flash")
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["tools"], tools)
        self.assertEqual(body["messages"], self.session.messages)

    def test_usage_accumulates_across_calls(self):
        payloads = [
            {
                "choices": [{"message": {"role": "assistant", "content": "a"}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "b"}}],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 3,
                    "total_tokens": 23,
                },
            },
        ]
        responses = [FakeResponse(payload=p) for p in payloads]
        with mock.patch.object(main.httpx, "post", side_effect=responses):
            main.chat(self.session)
            main.chat(self.session)
        self.assertEqual(
            self.session.usage_total,
            {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
        )
        self.assertEqual(self.session.last_prompt_tokens, 20)


class RunTests(unittest.TestCase):
    def test_run_executes_tool_and_finishes(self):
        session = main.Session([SYSTEM])
        first = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tool_call()],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        second = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "苏州今天晴"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
        }
        with (
            mock.patch.object(main, "chat", side_effect=[first, second]) as chat,
            mock.patch.object(
                main, "run_tool", return_value="adcode=320500"
            ) as run_tool,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main.run(session, "查一下苏州的天气")
        self.assertEqual(
            [m["role"] for m in session.messages],
            ["system", "user", "assistant", "tool", "assistant"],
        )
        self.assertEqual(session.messages[3]["tool_call_id"], "call_1")
        self.assertEqual(session.messages[3]["content"], "adcode=320500")
        self.assertEqual(session.messages[4]["content"], "苏州今天晴")
        run_tool.assert_called_once_with(tool_call())
        self.assertEqual(chat.call_count, 2)
        chat.assert_any_call(session, main.TOOL_SCHEMAS)


class AskTests(unittest.TestCase):
    def test_restores_messages_and_baselines_on_error(self):
        session = main.Session(make_history(1))
        session.last_prompt_tokens = 80
        session.last_request_len = 4
        before = list(session.messages)
        out = io.StringIO()
        with mock.patch.object(main, "chat", side_effect=RuntimeError("boom")):
            with contextlib.redirect_stdout(out):
                main.ask(session, "新问题")
        self.assertEqual(session.messages, before)
        self.assertEqual(session.last_prompt_tokens, 80)
        self.assertEqual(session.last_request_len, 4)
        self.assertIn("[错误] boom", out.getvalue())

    def test_restores_history_trimmed_before_error(self):
        # 阈值设为 1 让 ask 内部先发生裁剪, 再让 chat 报错, 验证回滚能恢复被裁掉的旧轮
        session = main.Session(make_history(2))
        before = list(session.messages)
        out = io.StringIO()
        with (
            mock.patch.object(main, "MAX_CONTEXT_TOKENS", 1),
            mock.patch.object(main, "chat", side_effect=RuntimeError("boom")),
            contextlib.redirect_stdout(out),
        ):
            main.ask(session, "新问题")
        self.assertEqual(session.messages, before)
        self.assertIn("[裁剪]", out.getvalue())
        self.assertIn("[错误] boom", out.getvalue())


if __name__ == "__main__":
    unittest.main()
