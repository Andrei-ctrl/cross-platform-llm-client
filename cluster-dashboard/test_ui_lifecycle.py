import re
import unittest
from pathlib import Path


class UiLifecycleContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (Path(__file__).resolve().parent / "index.html").read_text(
            encoding="utf-8"
        )

    def _function_body(self, name):
        start = self.html.index(f"function {name}(")
        brace = self.html.index("{", start)
        depth = 0
        for index in range(brace, len(self.html)):
            char = self.html[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return self.html[start : index + 1]
        self.fail(f"unterminated function {name}")

    def _handler_body(self, element_id):
        anchor = f"$('{element_id}').onclick="
        start = self.html.index(anchor)
        brace = self.html.index("{", start)
        depth = 0
        for index in range(brace, len(self.html)):
            char = self.html[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return self.html[start : index + 1]
        self.fail(f"unterminated handler for {element_id}")

    def test_factory_exposes_loading_lifecycle_progress_and_error_area(self):
        html = self.html
        factory_start = html.index('id="view-factory"')
        factory_end = html.index('id="view-bench"')
        factory = html[factory_start:factory_end]
        for element_id in (
            "lifecycleBox",
            "lifecycleStage",
            "lifecycleModel",
            "lifecycleElapsed",
            "lifecycleUpdated",
            "lifecycleBar",
            "lifecycleError",
            "cancelLoad",
        ):
            self.assertIn(f'id="{element_id}"', factory)

        for stage in (
            "QUEUED",
            "VALIDATING_MODEL",
            "CHECKING_RESOURCES",
            "PLANNING_ALLOCATION",
            "CONNECTING_WORKERS",
            "ALLOCATING_BUFFERS",
            "TRANSFERRING_WEIGHTS",
            "INITIALIZING_CONTEXT",
            "VERIFYING_PLACEMENT",
            "RUNNING_CANARY",
            "READY",
            "FAILED",
            "CANCELLED",
        ):
            self.assertIn(f"'{stage}'", html)

    def test_lifecycle_renderer_uses_safe_job_and_llama_state(self):
        infer = self._function_body("inferLifecycleState")
        render = self._function_body("renderLifecycle")
        refresh = self._function_body("refresh")

        self.assertIn("data.job&&typeof data.job==='object'?data.job:{}", infer)
        self.assertIn("data.llama&&typeof data.llama==='object'?data.llama:{}", infer)
        self.assertIn("job.running===true", infer)
        self.assertIn("job.ok===false", infer)
        self.assertIn("llama.running===true", infer)
        self.assertIn("placement_verification", infer)
        self.assertIn("lifecycleStageFromText(jobMessage)", infer)
        self.assertIn("job.failure", infer)
        self.assertIn("lifecycleElapsedSeconds", infer)
        self.assertIn("lifecycleLocalStart", infer)

        self.assertIn("$('lifecycleStage')", render)
        self.assertIn("$('lifecycleElapsed')", render)
        self.assertIn("$('lifecycleError')", render)
        self.assertIn("$('cancelLoad')", render)
        self.assertIn("cancel.disabled=!state.active", render)
        self.assertIn("$('lifecycleBar')", render)
        self.assertIn("renderLifecycle(data);", refresh)
        self.assertIn("renderLifecycle({});", refresh)

    def test_cancel_load_posts_to_cancel_endpoint_and_handles_unsupported(self):
        handler = self._handler_body("cancelLoad")
        self.assertIn("fetch('/api/llama/cancel'", handler)
        self.assertIn("method:'POST'", handler)
        self.assertIn(
            "if(res.status===404||res.status===405||res.status===501)", handler
        )
        self.assertIn("not supported by this backend", handler)
        self.assertIn("Cancel request failed:", handler)
        self.assertIn("await refresh();", handler)
        self.assertNotIn("post('/api/llama/cancel'", handler)

    def test_benchmark_button_uses_real_start_status_and_cancel_endpoints(self):
        html = self.html
        bench_start = html.index('id="view-bench"')
        bench_end = html.index('id="view-radio"')
        bench = html[bench_start:bench_end]
        self.assertIn('id="benchRunStatus"', bench)
        self.assertIn('id="cancelBenchmark"', bench)

        self.assertNotIn("BENCHMARK — pending API (no /api/benchmark yet)", html)
        self.assertNotIn("Benchmark API not wired", html)
        self.assertNotIn("Benchmark button: pending API", html)

        handler = self._handler_body("btnBenchmark")
        self.assertIn("setView('bench')", handler)
        self.assertIn("fetch('/api/benchmark/start'", handler)
        self.assertIn("method:'POST'", handler)
        self.assertIn("JSON.stringify(body)", handler)
        self.assertIn(
            "if(res.status===404||res.status===405||res.status===501)", handler
        )
        self.assertIn("Benchmark API unavailable", handler)
        self.assertIn("scheduleBenchmarkPoll(0)", handler)
        self.assertIn("BENCHMARK START FAIL", handler)

        poll = self._function_body("pollBenchmarkStatus")
        self.assertIn("fetch('/api/benchmark/status')", poll)
        self.assertIn("benchmarkStatus=data&&typeof data==='object'?data:{}", poll)
        self.assertIn("benchmarkIsRunning(benchmarkStatus)", poll)
        self.assertIn("scheduleBenchmarkPoll(2000)", poll)
        self.assertIn("if(res.status===404||res.status===405||res.status===501)", poll)
        self.assertIn("BENCHMARK FAILED", poll)
        self.assertIn("BENCHMARK STATUS FAIL", poll)

        cancel = self._handler_body("cancelBenchmark")
        self.assertIn("fetch('/api/benchmark/cancel'", cancel)
        self.assertIn("method:'POST'", cancel)
        self.assertIn(
            "if(res.status===404||res.status===405||res.status===501)", cancel
        )
        self.assertIn("BENCHMARK CANCEL", cancel)
        self.assertIn("scheduleBenchmarkPoll(500)", cancel)

        render = self._function_body("renderBenchmarkRun")
        self.assertIn("$('benchRunStatus')", render)
        self.assertIn("$('cancelBenchmark')", render)
        self.assertIn("$('btnBenchmark')", render)
        self.assertIn("st.unsupported", render)
        self.assertIn("error: ${error}", render)
        self.assertIn("cancel.disabled=!running", render)
        self.assertIn("start.disabled=running", render)

    def test_benchmark_status_handles_truthy_and_terminal_states_honestly(self):
        running = self._function_body("benchmarkIsRunning")
        self.assertIn("if(!st||st.unsupported) return false;", running)
        self.assertIn("if(st.running===true) return true;", running)
        self.assertIn("if(st.running===false) return false;", running)
        for terminal in ("completed", "failed", "error", "cancelled", "idle"):
            self.assertIn(f"'{terminal}'", running)
        render = self._function_body("renderBenchmarkRun")
        self.assertIn("STATUS · ${state}", render)
        self.assertIn("Benchmark API unavailable", render)

    def test_dashboard_script_has_balanced_blocks(self):
        script_start = self.html.index("<script>") + len("<script>")
        script_end = self.html.index("</script>", script_start)
        script = self.html[script_start:script_end]

        def assert_balanced(source):
            stack = []
            pairs = {")": "(", "]": "[", "}": "{"}
            regex_prefix = set("(,=:[!&|?{};")
            prev = ""
            index = 0
            length = len(source)
            while index < length:
                char = source[index]
                nxt = source[index + 1] if index + 1 < length else ""
                if char == "/" and nxt == "/":
                    end = source.find("\n", index)
                    if end == -1:
                        break
                    index = end + 1
                    continue
                if char == "/" and nxt == "*":
                    end = source.find("*/", index + 2)
                    self.assertNotEqual(end, -1, "unterminated block comment")
                    index = end + 2
                    continue
                if char in ("'", '"'):
                    quote = char
                    index += 1
                    while index < length:
                        if source[index] == "\\":
                            index += 2
                            continue
                        if source[index] == quote:
                            index += 1
                            break
                        index += 1
                    else:
                        self.fail("unterminated string literal")
                    prev = "str"
                    continue
                if char == "`":
                    index += 1
                    while index < length:
                        if source[index] == "\\":
                            index += 2
                            continue
                        if source[index] == "`":
                            index += 1
                            break
                        index += 1
                    else:
                        self.fail("unterminated template literal")
                    prev = "str"
                    continue
                if char == "/" and (
                    (prev in regex_prefix)
                    or re.search(r"(return|case|throw|typeof|delete|void|in|of)$", prev or "")
                ):
                    index += 1
                    in_class = False
                    while index < length:
                        current = source[index]
                        if current == "\\":
                            index += 2
                            continue
                        if current == "[":
                            in_class = True
                        elif current == "]":
                            in_class = False
                        elif current == "/" and not in_class:
                            index += 1
                            break
                        elif current == "\n":
                            self.fail("unterminated regex literal")
                        index += 1
                    prev = "regex"
                    continue
                if char in "([{":
                    stack.append(char)
                elif char in ")]}":
                    self.assertTrue(
                        stack and stack[-1] == pairs[char],
                        f"mismatched {char} in dashboard script",
                    )
                    stack.pop()
                if not char.isspace():
                    prev = char
                index += 1
            self.assertEqual(stack, [], "unclosed blocks in dashboard script")

        assert_balanced(script)


if __name__ == "__main__":
    unittest.main()
