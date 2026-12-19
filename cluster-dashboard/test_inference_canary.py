import json
import unittest
import urllib.error
from unittest import mock

import inference_canary


class FakeResponse:
    def __init__(self, payload=None, *, status=200, raw=None, read_error=None):
        self.status = status
        self._raw = raw
        self._payload = payload
        self._read_error = read_error

    def read(self):
        if self._read_error is not None:
            raise self._read_error
        if self._raw is not None:
            return self._raw
        if self._payload is None:
            return b""
        if isinstance(self._payload, bytes):
            return self._payload
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeOpener:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def __call__(self, request, timeout=None):
        self.calls.append((request, timeout))
        if self.error is not None:
            raise self.error
        return self.response


class InferenceCanaryTests(unittest.TestCase):
    def test_successful_completion_returns_tokens_and_detail(self):
        payload = {
            "choices": [
                {"message": {"role": "assistant", "content": "OK"}}
            ],
            "usage": {"completion_tokens": 2},
        }
        opener = FakeOpener(FakeResponse(payload, status=200))
        result = inference_canary.run_inference_canary(
            "http://127.0.0.1:8080/", "stories15M", opener=opener, timeout=3.5
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["model"], "stories15M")
        self.assertEqual(result["completion_tokens"], 2)
        self.assertEqual(result["http_status"], 200)
        self.assertIsNone(result["error"])
        self.assertTrue(result["detail"])
        self.assertIsInstance(result["latency_ms"], float)
        self.assertGreaterEqual(result["latency_ms"], 0.0)
        self.assertEqual(
            set(result),
            {
                "ok",
                "model",
                "latency_ms",
                "completion_tokens",
                "detail",
                "error",
                "http_status",
            },
        )

        request, timeout = opener.calls[0]
        self.assertEqual(timeout, 3.5)
        self.assertEqual(
            request.full_url, "http://127.0.0.1:8080/v1/chat/completions"
        )
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["model"], "stories15M")
        self.assertEqual(
            body["messages"], [{"role": "user", "content": "Reply with OK."}]
        )
        self.assertEqual(body["max_tokens"], 2)
        self.assertEqual(body["temperature"], 0)
        self.assertIs(body["stream"], False)

    def test_usage_completion_tokens_can_pass_with_empty_content_without_fabrication(self):
        opener = FakeOpener(
            FakeResponse(
                {
                    "choices": [{"message": {"content": ""}}],
                    "usage": {"completion_tokens": 3},
                }
            )
        )
        result = inference_canary.run_inference_canary(
            "http://localhost:9", "m", opener=opener
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["completion_tokens"], 3)
        self.assertIn("usage", result["detail"].lower())

        no_usage = FakeOpener(
            FakeResponse({"choices": [{"message": {"content": "OK"}}]})
        )
        result_no_usage = inference_canary.run_inference_canary(
            "http://localhost:9", "m", opener=no_usage
        )
        self.assertTrue(result_no_usage["ok"])
        self.assertIsNone(result_no_usage["completion_tokens"])

    def test_http_error_raised_is_reported_without_raising(self):
        error = urllib.error.HTTPError(
            "http://localhost:9/v1/chat/completions",
            500,
            "Internal Server Error",
            {},
            None,
        )
        error.read = lambda: b'{"error": {"message": "boom"}}'
        opener = FakeOpener(error=error)
        result = inference_canary.run_inference_canary(
            "http://localhost:9", "m", opener=opener
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["http_status"], 500)
        self.assertEqual(result["completion_tokens"], None)
        self.assertIn("500", result["error"])
        self.assertIn("boom", result["error"])
        self.assertIsNotNone(result["latency_ms"])

    def test_non_200_response_is_not_ok_even_with_content(self):
        opener = FakeOpener(
            FakeResponse(
                {
                    "choices": [{"message": {"content": "OK"}}],
                    "error": {"message": "overloaded"},
                },
                status=503,
            )
        )
        result = inference_canary.run_inference_canary(
            "http://localhost:9", "m", opener=opener
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["http_status"], 503)
        self.assertIn("503", result["error"])
        self.assertEqual(result["completion_tokens"], None)
        self.assertTrue(result["detail"])

    def test_timeout_network_and_os_errors_are_reported(self):
        cases = [
            (
                "connection refused",
                inference_canary.run_inference_canary(
                    "http://localhost:9",
                    "m",
                    opener=FakeOpener(error=urllib.error.URLError("connection refused")),
                ),
            ),
            (
                "timed out",
                inference_canary.run_inference_canary(
                    "http://localhost:9",
                    "m",
                    opener=FakeOpener(error=TimeoutError("timed out")),
                ),
            ),
            (
                "socket closed",
                inference_canary.run_inference_canary(
                    "http://localhost:9",
                    "m",
                    opener=FakeOpener(error=OSError("socket closed")),
                ),
            ),
        ]
        for expected, result in cases:
            self.assertFalse(result["ok"])
            self.assertIsNone(result["http_status"])
            self.assertIsNone(result["completion_tokens"])
            self.assertIn(expected, result["error"])
            self.assertIsInstance(result["latency_ms"], float)

    def test_read_timeout_is_reported_without_raising(self):
        opener = FakeOpener(FakeResponse(read_error=TimeoutError("slow body")))
        result = inference_canary.run_inference_canary(
            "http://localhost:9", "m", opener=opener
        )
        self.assertFalse(result["ok"])
        self.assertTrue(result["error"])
        self.assertIsInstance(result["latency_ms"], float)

    def test_malformed_json_and_malformed_payloads_do_not_raise(self):
        malformed_json = inference_canary.run_inference_canary(
            "http://localhost:9",
            "m",
            opener=FakeOpener(FakeResponse(raw=b"{not json", status=200)),
        )
        self.assertFalse(malformed_json["ok"])
        self.assertEqual(malformed_json["http_status"], 200)
        self.assertIn("JSON", malformed_json["error"])
        self.assertIsNone(malformed_json["completion_tokens"])

        listed = inference_canary.run_inference_canary(
            "http://localhost:9",
            "m",
            opener=FakeOpener(FakeResponse({"choices": "bad"}, status=200)),
        )
        self.assertFalse(listed["ok"])
        self.assertEqual(listed["http_status"], 200)
        self.assertTrue(listed["detail"] or listed["error"])

        non_object = inference_canary.run_inference_canary(
            "http://localhost:9",
            "m",
            opener=FakeOpener(FakeResponse([1, 2, 3], status=200)),
        )
        self.assertFalse(non_object["ok"])
        self.assertIn("malformed", non_object["error"])

    def test_empty_and_whitespace_completion_is_not_ok(self):
        for content in ("", "   \n\t"):
            result = inference_canary.run_inference_canary(
                "http://localhost:9",
                "m",
                opener=FakeOpener(
                    FakeResponse(
                        {
                            "choices": [
                                {"message": {"role": "assistant", "content": content}}
                            ]
                        }
                    )
                ),
            )
            self.assertFalse(result["ok"])
            self.assertEqual(result["http_status"], 200)
            self.assertEqual(result["detail"], "empty canary completion")
            self.assertTrue(result["error"])
            self.assertIsNone(result["completion_tokens"])

    def test_invalid_usage_tokens_are_not_fabricated_or_accepted(self):
        for usage in (
            {"completion_tokens": True},
            {"completion_tokens": -1},
            {"completion_tokens": "2"},
            {"prompt_tokens": 5},
        ):
            result = inference_canary.run_inference_canary(
                "http://localhost:9",
                "m",
                opener=FakeOpener(
                    FakeResponse(
                        {
                            "choices": [{"message": {"content": ""}}],
                            "usage": usage,
                        }
                    )
                ),
            )
            self.assertFalse(result["ok"])
            self.assertIsNone(result["completion_tokens"])

    def test_latency_ms_uses_monotonic_clock(self):
        opener = FakeOpener(
            FakeResponse({"choices": [{"message": {"content": "OK"}}]})
        )
        with mock.patch.object(
            inference_canary.time, "monotonic", side_effect=[10.0, 10.025]
        ):
            result = inference_canary.run_inference_canary(
                "http://localhost:9", "m", opener=opener
            )
        self.assertTrue(result["ok"])
        self.assertEqual(result["latency_ms"], 25.0)


if __name__ == "__main__":
    unittest.main()
