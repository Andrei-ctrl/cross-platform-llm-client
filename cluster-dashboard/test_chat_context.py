import io
import json
import unittest
import urllib.error
from unittest import mock

import server


class FakeSSEResponse:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def read(self, _size=-1):
        if not self._chunks:
            return b""
        return self._chunks.pop(0)

    def close(self):
        pass


def _streaming_handler():
    handler = object.__new__(server.Handler)
    handler.close_connection = False
    handler.wfile = io.BytesIO()
    handler.send_response = mock.Mock()
    handler.send_header = mock.Mock()
    handler.end_headers = mock.Mock()
    handler._send = mock.Mock()
    return handler


def _json_error_handler():
    handler = object.__new__(server.Handler)
    handler._send = mock.Mock()
    return handler


def _ready_status(*, model_info=None, model="stories15M Q4_0"):
    return {
        "ready": True,
        "healthy": True,
        "deployment": {"state": "HEALTHY"},
        "model": model,
        "model_info": model_info if model_info is not None else {"ctx": 2048},
    }


def _http_error(body: str, code: int = 400):
    return urllib.error.HTTPError(
        "http://llama.test/v1/chat/completions",
        code,
        "bad request",
        {},
        io.BytesIO(body.encode()),
    )


class ChatContextDetectionTests(unittest.TestCase):
    def test_props_default_generation_n_ctx_overrides_launch_context(self):
        status = _ready_status(model_info={"name": "stories15M Q4_0", "ctx": 2048})
        with mock.patch.object(
            server,
            "_fetch_llama_props",
            return_value={"default_generation_settings": {"n_ctx": 128}},
        ):
            self.assertEqual(server._llama_effective_context(status), 128)

    def test_context_is_not_hardcoded_to_128(self):
        status = _ready_status(model_info={"name": "other-model", "ctx": 4096})
        with mock.patch.object(
            server,
            "_fetch_llama_props",
            return_value={"default_generation_settings": {"n_ctx": 512}},
        ):
            self.assertEqual(server._llama_effective_context(status), 512)

    def test_context_uses_smallest_reported_runtime_or_trained_bound(self):
        status = _ready_status(model_info={"name": "tiny", "ctx": 2048, "ctx_train": 128})
        with mock.patch.object(server, "_fetch_llama_props", return_value=None):
            self.assertEqual(server._llama_effective_context(status), 128)

    def test_context_falls_back_to_status_when_props_unavailable(self):
        status = _ready_status(model_info={"name": "fixture", "ctx": 2048})
        with mock.patch.object(server, "_fetch_llama_props", return_value=None):
            self.assertEqual(server._llama_effective_context(status), 2048)

    def test_props_probe_works_even_when_model_info_is_empty(self):
        status = _ready_status(model_info={})
        with mock.patch.object(
            server,
            "_fetch_llama_props",
            return_value={"default_generation_settings": {"n_ctx": 256}},
        ):
            self.assertEqual(server._llama_effective_context(status), 256)
        with mock.patch.object(server, "_fetch_llama_props", return_value=None):
            self.assertIsNone(
                server._llama_effective_context(
                    {"ready": True, "healthy": True, "model": "fixture", "model_info": {}}
                )
            )


class ChatContextBudgetTests(unittest.TestCase):
    def test_trims_oldest_history_and_preserves_system_and_latest_user(self):
        messages = [{"role": "system", "content": "Answer briefly."}]
        for index in range(8):
            messages.append({"role": "user", "content": f"Old question {index} " + ("details " * 8)})
            messages.append(
                {"role": "assistant", "content": f"Old answer {index} " + ("history " * 8)}
            )
        messages.append({"role": "user", "content": "What is the capital of France?"})

        trimmed, info = server.fit_chat_messages_to_context(messages, 128)

        self.assertEqual(trimmed[0], messages[0])
        self.assertEqual(trimmed[-1], messages[-1])
        self.assertGreater(info["trimmed_messages"], 0)
        self.assertLessEqual(info["estimated_tokens"], 128 - server.CHAT_CONTEXT_SAFETY_MARGIN)
        self.assertEqual(info["context_limit"], 128)
        self.assertEqual(trimmed[-1]["content"], "What is the capital of France?")
        # Dropping a history pair must not leave an orphan assistant message.
        first_non_system = trimmed[1] if len(trimmed) > 1 else None
        if first_non_system is not None:
            self.assertEqual(first_non_system["role"], "user")

    def test_latest_message_that_cannot_fit_raises_instead_of_dropping_it(self):
        messages = [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "latest prompt " * 100},
        ]
        with self.assertRaises(server.ChatContextError) as raised:
            server.fit_chat_messages_to_context(messages, 128)
        self.assertEqual(raised.exception.context_limit, 128)
        self.assertGreater(raised.exception.required_tokens, 120)

    def test_preflight_rejects_too_large_latest_message_without_calling_upstream(self):
        handler = _json_error_handler()
        status = _ready_status(model_info={"ctx": 2048})
        messages = [{"role": "user", "content": "latest prompt " * 100}]
        with (
            mock.patch("server.llama_status", return_value=status),
            mock.patch.object(
                server,
                "_fetch_llama_props",
                return_value={"default_generation_settings": {"n_ctx": 128}},
            ),
            mock.patch(
                "server.urllib.request.urlopen",
                side_effect=AssertionError("oversized request must not reach llama-server"),
            ),
        ):
            handler._proxy_chat_llama("stories15M Q4_0", messages)

        handler._send.assert_called_once()
        code, payload, content_type = handler._send.call_args.args
        self.assertEqual(code, 400)
        self.assertEqual(content_type, "application/json")
        self.assertEqual(payload["code"], "context_limit_exceeded")
        self.assertEqual(payload["context_limit"], 128)
        self.assertEqual(payload["model"], "stories15M Q4_0")
        self.assertIn("larger context window", payload["error"])
        self.assertIn("shorter message", payload["error"])
        self.assertNotIn("try increasing it", payload["error"])

    def test_128_token_server_trims_long_history_and_streams(self):
        handler = _streaming_handler()
        status = _ready_status(model_info={"name": "stories15M Q4_0", "ctx": 2048})
        messages = [{"role": "system", "content": "Answer briefly."}]
        for index in range(18):
            messages.append(
                {"role": "user", "content": f"Old question {index}: " + ("details " * 10)}
            )
            messages.append(
                {"role": "assistant", "content": f"Old answer {index}: " + ("history " * 10)}
            )
        messages.append({"role": "user", "content": "What is the capital of France?"})

        captured = {}

        def fake_urlopen(request, timeout=0):
            captured["request"] = request
            captured["timeout"] = timeout
            return FakeSSEResponse(
                [
                    b'data: {"choices":[{"delta":{"content":"Paris"}}]}\n\n',
                    b'data: {"choices":[{"delta":{"content":"."}}]}\n\n',
                    b'data: [DONE]\n\n',
                ]
            )

        with (
            mock.patch("server.llama_status", return_value=status),
            mock.patch.object(
                server,
                "_fetch_llama_props",
                return_value={"default_generation_settings": {"n_ctx": 128}},
            ),
            mock.patch("server.urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            handler._proxy_chat_llama("stories15M Q4_0", messages)

        handler._send.assert_not_called()
        handler.send_response.assert_called_once_with(200)
        sent_payload = json.loads(captured["request"].data.decode())
        sent_messages = sent_payload["messages"]
        self.assertLess(len(sent_messages), len(messages))
        self.assertEqual(sent_messages[0], messages[0])
        self.assertEqual(sent_messages[-1]["role"], "user")
        self.assertTrue(sent_messages[-1]["content"].endswith("What is the capital of France?"))
        self.assertIn("Today's date is", sent_messages[-1]["content"])
        self.assertLessEqual(
            server.estimate_chat_tokens(sent_messages),
            128 - server.CHAT_CONTEXT_SAFETY_MARGIN,
        )
        events = [
            json.loads(line)
            for line in handler.wfile.getvalue().decode().splitlines()
            if line.strip()
        ]
        self.assertEqual("".join(event.get("message", {}).get("content", "") for event in events), "Paris.")
        self.assertTrue(events[-1]["done"])

    def test_raw_upstream_context_error_is_returned_as_structured_400_without_recovery(self):
        handler = _json_error_handler()
        status = _ready_status(model_info={"ctx": 2048})
        raw = "request (166 tokens) exceeds the available context size (128 tokens), try increasing it"
        with (
            mock.patch("server.llama_status", return_value=status),
            mock.patch.object(
                server,
                "_fetch_llama_props",
                return_value={"default_generation_settings": {"n_ctx": 128}},
            ),
            mock.patch(
                "server.urllib.request.urlopen",
                side_effect=_http_error(json.dumps({"error": {"message": raw}})),
            ),
            mock.patch("server.recover_worker_loss") as recover,
            mock.patch("server.note_inference_failure") as note_failure,
        ):
            handler._proxy_chat_llama("stories15M Q4_0", [{"role": "user", "content": "hi"}])

        handler._send.assert_called_once()
        code, payload, content_type = handler._send.call_args.args
        self.assertEqual(code, 400)
        self.assertEqual(content_type, "application/json")
        self.assertEqual(payload["code"], "context_limit_exceeded")
        self.assertEqual(payload["context_limit"], 128)
        self.assertEqual(payload["estimated_tokens"], 166)
        self.assertIn("larger context window", payload["error"])
        self.assertNotIn("try increasing it", payload["error"])
        self.assertNotIn("recovery", payload)
        recover.assert_not_called()
        note_failure.assert_not_called()

    def test_ollama_context_error_is_also_structured(self):
        handler = _json_error_handler()
        raw = "request (166 tokens) exceeds the available context size (128 tokens), try increasing it"
        with mock.patch(
            "server.urllib.request.urlopen",
            side_effect=_http_error(json.dumps({"error": raw})),
        ):
            handler._proxy_chat_ollama("fixture", [{"role": "user", "content": "hi"}])

        handler._send.assert_called_once()
        code, payload, _content_type = handler._send.call_args.args
        self.assertEqual(code, 400)
        self.assertEqual(payload["code"], "context_limit_exceeded")
        self.assertEqual(payload["context_limit"], 128)
        self.assertNotIn("try increasing it", payload["error"])


if __name__ == "__main__":
    unittest.main()
