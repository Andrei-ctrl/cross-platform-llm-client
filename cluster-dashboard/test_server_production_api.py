import io
import json
import unittest
from unittest import mock

import benchmark_runner
import server


class FakeRunner:
    def __init__(self):
        self.state = "idle"
        self.started = []
        self.cancelled = 0

    def status(self):
        return {
            "state": self.state,
            "job_id": "job-1" if self.state != "idle" else None,
            "model_id": "stories15M-q4_0",
            "error": None,
            "errors": [],
            "progress": {"phase": "idle"},
        }

    def start(self, model=None, config=None, **kwargs):
        self.started.append((model, config, kwargs))
        self.state = "running"
        return self.status()

    def cancel(self):
        self.cancelled += 1
        if self.state == "running":
            self.state = "cancelled"
            return {**self.status(), "cancel_requested": True}
        return self.status()

    def history(self, limit=100):
        return [
            {
                "created_at": "2026-12-19T00:00:00+00:00",
                "config_id": "cfg",
                "kind": "measured",
                "measured": True,
                "ttft_ms": 10.0,
                "prefill_tok_s": 20.0,
                "decode_tok_s": 5.0,
                "e2e_s": 1.0,
            }
        ][:limit]


class FakeHandler:
    def __init__(self, path, body=b"{}", client_ip="127.0.0.1"):
        self.path = path
        self.headers = {"Content-Length": str(len(body)), "Host": "127.0.0.1:8787"}
        self.client_address = (client_ip, 1234)
        self.rfile = io.BytesIO(body)
        self.responses = []
        self._send = lambda code, payload, content_type, extra_headers=None: self.responses.append(
            (code, payload, content_type, extra_headers)
        )
        self.send_response = mock.Mock()
        self.send_header = mock.Mock()
        self.end_headers = mock.Mock()
        self.wfile = io.BytesIO()


class BenchmarkApiTests(unittest.TestCase):
    def setUp(self):
        self.runner = FakeRunner()
        self.original = server.BENCHMARK_RUNNER
        server.BENCHMARK_RUNNER = self.runner

    def tearDown(self):
        server.BENCHMARK_RUNNER = self.original

    def test_status_and_history_get_routes(self):
        status = FakeHandler("/api/benchmark/status")
        server.Handler.do_GET(status)
        code, payload, _ctype, _headers = status.responses[0]
        self.assertEqual(code, 200)
        self.assertEqual(payload["state"], "idle")
        self.assertFalse(payload["running"])

        history = FakeHandler("/api/benchmark/history?limit=5")
        server.Handler.do_GET(history)
        code, payload, _ctype, _headers = history.responses[0]
        self.assertEqual(code, 200)
        self.assertEqual(payload["history"][0]["kind"], "measured")
        self.assertTrue(payload["history"][0]["measured"])

    def test_start_cancel_and_conflict(self):
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(
                server,
                "_benchmark_status_snapshot",
                return_value={
                    "running": True,
                    "ready": True,
                    "healthy": True,
                    "placement_verification": "runtime_verified",
                    "placement_match": True,
                    "model_info": {"id": "stories15M-q4_0"},
                    "runtime_version": "b13501-test",
                },
            ),
        ):
            handler = FakeHandler("/api/benchmark/start", json.dumps({"model": "stories15M-q4_0"}).encode())
            server.Handler.do_POST(handler)
            code, payload, _ctype, _headers = handler.responses[0]
            self.assertEqual(code, 202)
            self.assertTrue(payload["running"])
            self.assertEqual(self.runner.started[0][0], "stories15M-q4_0")
            self.assertEqual(self.runner.started[0][2]["runtime_version"], "b13501-test")

            cancel = FakeHandler("/api/benchmark/cancel")
            server.Handler.do_POST(cancel)
            code, payload, _ctype, _headers = cancel.responses[0]
            self.assertEqual(code, 200)
            self.assertTrue(payload["ok"])
            self.assertEqual(self.runner.cancelled, 1)

    def test_start_rejects_unverified_placement(self):
        error = benchmark_runner.PlacementVerificationError(["placement_verification='unavailable'"])
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(server, "benchmark_start_payload", side_effect=error),
        ):
            handler = FakeHandler("/api/benchmark/start")
            server.Handler.do_POST(handler)
        code, payload, _ctype, _headers = handler.responses[0]
        self.assertEqual(code, 422)
        self.assertIn("reasons", payload)
        self.assertFalse(payload["ok"])


class SecuritySessionApiTests(unittest.TestCase):
    def test_session_issues_random_cookie_not_raw_token(self):
        body = b'{"token":"secret"}'
        fake = FakeHandler("/api/auth/session", body, client_ip="192.168.1.42")
        fake.headers.update({"Origin": "https://192.168.1.14:8787", "Host": "192.168.1.14:8787"})
        with (
            mock.patch.object(server, "HOST", "0.0.0.0"),
            mock.patch.object(server, "AUTH_TOKEN", "secret"),
            mock.patch.object(server, "TRUSTED_NETWORKS", "192.168.1.0/24"),
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
            mock.patch.object(server, "issue_session", return_value="random-session-id"),
        ):
            server.Handler.do_POST(fake)
        code, _payload, _ctype, headers = fake.responses[0]
        self.assertEqual(code, 200)
        self.assertIn("compute_kombinat_session=random-session-id", headers["Set-Cookie"])

    def test_trusted_lan_viewer_cannot_mutate_without_session(self):
        fake = FakeHandler("/api/llama/load", b"{}", client_ip="192.168.1.42")
        fake.headers.update({"Origin": "https://192.168.1.14:8787", "Host": "192.168.1.14:8787"})
        with (
            mock.patch.object(server, "HOST", "0.0.0.0"),
            mock.patch.object(server, "AUTH_TOKEN", "secret"),
            mock.patch.object(server, "TRUSTED_NETWORKS", "192.168.1.0/24"),
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
            mock.patch.object(server, "ALLOW_TRUSTED_LAN_ADMIN", False),
        ):
            server.Handler.do_POST(fake)
        code, payload, _ctype, _headers = fake.responses[0]
        self.assertEqual(code, 401)
        self.assertIn("authorization", payload["error"])
        self.assertTrue(payload["admin_required"])
        self.assertTrue(payload["auth_required"])
        self.assertEqual(payload["login_url"], "/login")
        self.assertFalse(payload["ok"])

    def test_trusted_lan_local_model_control_is_token_free_by_default(self):
        fake = object.__new__(server.Handler)
        fake.path = "/api/llama/load"
        fake.headers = {
            "Content-Length": "2",
            "Origin": "https://192.168.1.14:8787",
            "Host": "192.168.1.14:8787",
        }
        fake.client_address = ("192.168.1.42", 1234)
        fake.rfile = io.BytesIO(b"{}")
        fake.responses = []
        fake._send = lambda code, payload, content_type, extra_headers=None: fake.responses.append(
            (code, payload, content_type, extra_headers)
        )
        with (
            mock.patch.object(server, "HOST", "0.0.0.0"),
            mock.patch.object(server, "AUTH_TOKEN", "secret"),
            mock.patch.object(server, "TRUSTED_NETWORKS", "192.168.1.0/24"),
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
            mock.patch.object(server, "ALLOW_TRUSTED_LAN_ADMIN", True),
        ):
            server.Handler.do_POST(fake)
        code, payload, _ctype, _headers = fake.responses[0]
        # Reached model validation (not authorization rejection).
        self.assertEqual(code, 400)
        self.assertIn("Choose a model", payload["error"])
        self.assertNotIn("admin_required", payload)

    def test_session_remember_sets_max_age_and_uses_longer_ttl(self):
        body = b'{"token":"secret","remember":true}'
        fake = FakeHandler("/api/auth/session", body, client_ip="192.168.1.42")
        fake.headers.update({"Origin": "https://192.168.1.14:8787", "Host": "192.168.1.14:8787"})
        with (
            mock.patch.object(server, "HOST", "0.0.0.0"),
            mock.patch.object(server, "AUTH_TOKEN", "secret"),
            mock.patch.object(server, "TRUSTED_NETWORKS", "192.168.1.0/24"),
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
            mock.patch.object(server, "issue_session", return_value="remembered-session") as issue,
        ):
            server.Handler.do_POST(fake)
        code, payload, _ctype, headers = fake.responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload["auth"]["admin"])
        self.assertEqual(issue.call_args.kwargs["ttl_seconds"], 7 * 24 * 60 * 60)
        cookie = headers["Set-Cookie"]
        self.assertIn("compute_kombinat_session=remembered-session", cookie)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        self.assertIn("Secure", cookie)
        self.assertIn(f"Max-Age={7 * 24 * 60 * 60}", cookie)

    def test_get_session_status_distinguishes_viewer_and_admin(self):
        headers = {
            "Host": "192.168.1.14:8787",
            "Origin": "https://192.168.1.14:8787",
        }
        viewer = FakeHandler("/api/auth/session", client_ip="192.168.1.42")
        viewer.headers = dict(headers)
        admin = FakeHandler("/api/auth/session", client_ip="192.168.1.42")
        admin.headers = {**headers, "Authorization": "Bearer secret"}
        with (
            mock.patch.object(server, "HOST", "0.0.0.0"),
            mock.patch.object(server, "AUTH_TOKEN", "secret"),
            mock.patch.object(server, "TRUSTED_NETWORKS", "192.168.1.0/24"),
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
            mock.patch.object(server, "ALLOW_TRUSTED_LAN_ADMIN", False),
        ):
            server.Handler.do_GET(viewer)
            server.Handler.do_GET(admin)
        code, payload, _ctype, _headers = viewer.responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload["auth"]["viewer"])
        self.assertFalse(payload["auth"]["admin"])
        self.assertEqual(payload["auth"]["role"], "viewer")
        code, payload, _ctype, _headers = admin.responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload["auth"]["admin"])
        self.assertEqual(payload["auth"]["role"], "administrator")

    def test_login_page_posts_remember_flag_to_session_endpoint(self):
        fake = FakeHandler("/login", client_ip="192.168.1.42")
        with (
            mock.patch.object(server, "HOST", "0.0.0.0"),
            mock.patch.object(server, "AUTH_TOKEN", "secret"),
            mock.patch.object(server, "TRUSTED_NETWORKS", "192.168.1.0/24"),
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
            mock.patch.object(server, "ALLOW_TRUSTED_LAN_ADMIN", False),
        ):
            server.Handler.do_GET(fake)
        code, html, _ctype, _headers = fake.responses[0]
        self.assertEqual(code, 200)
        self.assertIn("Remember this workstation", html)
        self.assertIn("remember:remember.checked", html)
        self.assertIn("/api/auth/session", html)


class CancelJobTests(unittest.TestCase):
    def setUp(self):
        self.original_job = dict(server._job)
        server._job.update(
            running=True,
            action="llama_load",
            ok=None,
            message="Working…",
            model="stories15M-q4_0",
            stage="PLANNING_ALLOCATION",
            cancel_requested=False,
        )
        server.CANCEL_LOAD.clear()

    def tearDown(self):
        server._job.clear()
        server._job.update(self.original_job)
        server.CANCEL_LOAD.clear()

    def test_cancel_endpoint_requests_cooperative_cancel(self):
        fake = FakeHandler("/api/llama/cancel", b"{}")
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
        ):
            server.Handler.do_POST(fake)
        code, payload, _ctype, _headers = fake.responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload["cancelled"])
        self.assertTrue(server._job["cancel_requested"])
        self.assertTrue(server.CANCEL_LOAD.is_set())

    def test_lifecycle_projection_is_exposed_in_state_snapshot(self):
        server.CANCEL_LOAD.clear()
        snapshot = server._state_snapshot(
            {"job": dict(server._job), "llama": {"running": False}},
            captured_at=100.0,
        )
        self.assertIn("lifecycle", snapshot)
        self.assertEqual(snapshot["lifecycle"]["stage"], "PLANNING_ALLOCATION")
        self.assertTrue(snapshot["lifecycle"]["active"])


if __name__ == "__main__":
    unittest.main()
