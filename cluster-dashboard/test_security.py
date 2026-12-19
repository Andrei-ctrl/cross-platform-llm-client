import io
import threading
import unittest
from unittest import mock

from security import (
    DEFAULT_SESSION_STORE,
    DEFAULT_SESSION_TTL_SECONDS,
    OPTIMIZE_QUERY_KEYS,
    READ_ONLY_API_PATHS,
    REMEMBER_SESSION_TTL_SECONDS,
    SESSION_COOKIE_NAME,
    SessionStore,
    authorize_admin_request,
    authorize_api_request,
    authorize_route_request,
    authorize_session_issuance,
    is_admin_route,
    issue_session,
    resolve_session_ttl,
    revoke_session,
    session_cookie_attributes,
    session_cookie_header,
    validate_bind_configuration,
    validate_session,
    validate_tls_configuration,
)


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class DashboardSecurityTests(unittest.TestCase):
    def test_loopback_does_not_require_token(self):
        validate_bind_configuration("127.0.0.1", "")
        self.assertTrue(authorize_api_request("127.0.0.1", "", None))

    def test_non_loopback_requires_token(self):
        with self.assertRaises(ValueError):
            validate_bind_configuration("192.168.1.14", "")
        with self.assertRaises(ValueError):
            validate_bind_configuration("0.0.0.0", "change-me-before-start")
        validate_bind_configuration("192.168.1.14", "secret")
        self.assertFalse(authorize_api_request("192.168.1.14", "secret", "Bearer wrong"))
        self.assertTrue(authorize_api_request("192.168.1.14", "secret", "Bearer secret"))

    def test_raw_token_cookie_is_rejected(self):
        store = SessionStore(clock=FakeClock())
        session_id = store.issue()
        self.assertTrue(
            authorize_api_request(
                "192.168.1.14",
                "secret",
                None,
                f"{SESSION_COOKIE_NAME}={session_id}",
                session_store=store,
            )
        )
        self.assertFalse(
            authorize_api_request(
                "192.168.1.14",
                "secret",
                None,
                "compute_kombinat_session=secret",
                session_store=store,
            )
        )
        self.assertFalse(
            authorize_api_request(
                "192.168.1.14",
                "secret",
                None,
                "compute_kombinat_session=secret",
            )
        )

    def test_session_cookie_expires(self):
        clock = FakeClock()
        store = SessionStore(ttl_seconds=60, clock=clock)
        session_id = store.issue()
        cookie = f"{SESSION_COOKIE_NAME}={session_id}"
        self.assertTrue(
            authorize_api_request(
                "192.168.1.14",
                "secret",
                None,
                cookie,
                session_store=store,
                clock=clock,
            )
        )
        clock.advance(59)
        self.assertTrue(store.validate(session_id))
        clock.advance(1)
        self.assertFalse(store.validate(session_id))
        self.assertFalse(
            authorize_api_request(
                "192.168.1.14",
                "secret",
                None,
                cookie,
                session_store=store,
                clock=clock,
            )
        )

    def test_session_cookie_uses_injected_clock_without_store_clock(self):
        store = SessionStore(ttl_seconds=30)
        session_id = store.issue(now=100)
        self.assertTrue(
            authorize_api_request(
                "192.168.1.14",
                "secret",
                None,
                f"{SESSION_COOKIE_NAME}={session_id}",
                session_store=store,
                clock=lambda: 110,
            )
        )
        self.assertFalse(
            authorize_api_request(
                "192.168.1.14",
                "secret",
                None,
                f"{SESSION_COOKIE_NAME}={session_id}",
                session_store=store,
                clock=lambda: 130,
            )
        )

    def test_session_revocation(self):
        store = SessionStore(clock=FakeClock())
        session_id = store.issue()
        self.assertTrue(store.validate(session_id))
        self.assertTrue(store.revoke(session_id))
        self.assertFalse(store.validate(session_id))
        self.assertFalse(store.revoke(session_id))
        self.assertFalse(
            authorize_api_request(
                "192.168.1.14",
                "secret",
                None,
                f"{SESSION_COOKIE_NAME}={session_id}",
                session_store=store,
            )
        )
        other = store.issue()
        store.revoke_all()
        self.assertFalse(store.validate(other))

    def test_session_ids_are_random_and_not_the_bearer_token(self):
        store = SessionStore(clock=FakeClock())
        ids = {store.issue() for _ in range(32)}
        self.assertEqual(len(ids), 32)
        for session_id in ids:
            self.assertNotEqual(session_id, "secret")
            self.assertGreaterEqual(len(session_id), 32)

    def test_session_store_enforces_max_sessions(self):
        store = SessionStore(max_sessions=2, clock=FakeClock())
        first = store.issue()
        second = store.issue()
        third = store.issue()
        self.assertFalse(store.validate(first))
        self.assertTrue(store.validate(second))
        self.assertTrue(store.validate(third))
        self.assertEqual(store.active_count(), 2)

    def test_session_store_is_thread_safe(self):
        store = SessionStore(max_sessions=64, clock=FakeClock())
        issued = []
        lock = threading.Lock()

        def worker():
            local = [store.issue() for _ in range(10)]
            with lock:
                issued.extend(local)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(issued), 80)
        self.assertEqual(len(set(issued)), 80)
        self.assertLessEqual(store.active_count(), 64)

    def test_global_session_helpers(self):
        session_id = issue_session(now=10)
        try:
            self.assertTrue(validate_session(session_id, now=11))
            self.assertTrue(revoke_session(session_id))
            self.assertFalse(validate_session(session_id, now=11))
        finally:
            DEFAULT_SESSION_STORE.revoke_all()

    def test_configured_lan_network_can_skip_token(self):
        self.assertTrue(
            authorize_api_request(
                "0.0.0.0", "secret", None, None, "192.168.1.42", "192.168.1.0/24"
            )
        )
        self.assertFalse(
            authorize_api_request(
                "0.0.0.0", "secret", None, None, "100.119.147.60", "192.168.1.0/24"
            )
        )

    def test_loopback_peer_can_skip_token_on_lan_bind(self):
        self.assertTrue(
            authorize_api_request(
                "0.0.0.0", "secret", None, None, "127.0.0.1", "192.168.1.0/24"
            )
        )

    def test_admin_route_classification(self):
        for path, method in (
            ("/api/state", "GET"),
            ("/api/models", "GET"),
            ("/api/v1/workers", "GET"),
            ("/api/v1/workers/phone-a", "GET"),
            ("/api/layers/optimize", "GET"),
            ("/api/auth/session", "POST"),
            ("/api/placement/preview", "GET"),
            ("/api/placement/preview?model=qwen&mode=auto", "GET"),
            ("/api/placement/preview?model=qwen", "HEAD"),
            ("/api/deployments/history", "GET"),
            ("/api/deployments/history?limit=25", "GET"),
            ("/api/auth/session", "GET"),
            ("/api/auth/session", "HEAD"),
            ("/api/auth/session", "OPTIONS"),
        ):
            self.assertFalse(is_admin_route(path, method), f"{method} {path}")

        for path, method in (
            ("/api/llama/load", "POST"),
            ("/api/llama/unload", "POST"),
            ("/api/models/download", "POST"),
            ("/api/layers/rebalance", "POST"),
            ("/api/layers/optimize", "POST"),
            ("/api/layers/optimize?model=qwen", "GET"),
            ("/api/layers/optimize?mode=auto", "GET"),
            ("/api/layers/optimize?auto_distribute=true", "GET"),
            ("/api/placement/preview", "POST"),
            ("/api/placement/preview?model=qwen", "POST"),
            ("/api/deployments/history", "POST"),
            ("/api/auth/session", "DELETE"),
            ("/api/tailnet/scan", "POST"),
            ("/api/chat", "POST"),
            ("/api/unknown", "GET"),
            ("/api/unknown?view=all", "GET"),
            ("/api/unknown", "POST"),
        ):
            self.assertTrue(is_admin_route(path, method), f"{method} {path}")

        self.assertIn("/api/placement/preview", READ_ONLY_API_PATHS)
        self.assertIn("/api/deployments/history", READ_ONLY_API_PATHS)
        self.assertIn("model", OPTIMIZE_QUERY_KEYS)
        self.assertIn("mode", OPTIMIZE_QUERY_KEYS)
        self.assertIn("auto_distribute", OPTIMIZE_QUERY_KEYS)

    def test_trusted_lan_viewer_new_read_only_routes_and_admin_writes(self):
        args = (
            "0.0.0.0",
            "secret",
            None,
            None,
            "192.168.1.42",
            "192.168.1.0/24",
        )
        for path, method in (
            ("/api/placement/preview?model=qwen&mode=auto", "GET"),
            ("/api/deployments/history?limit=25", "GET"),
            ("/api/auth/session", "GET"),
        ):
            self.assertTrue(
                authorize_route_request(
                    "0.0.0.0",
                    "secret",
                    path,
                    method,
                    None,
                    None,
                    "192.168.1.42",
                    "192.168.1.0/24",
                ),
                f"{method} {path}",
            )
        self.assertFalse(
            authorize_route_request(
                "0.0.0.0",
                "secret",
                "/api/placement/preview",
                "POST",
                None,
                None,
                "192.168.1.42",
                "192.168.1.0/24",
            )
        )
        self.assertFalse(authorize_admin_request(*args))
        # Loopback peers still retain admin access for local maintenance.
        self.assertTrue(
            authorize_admin_request(
                "0.0.0.0",
                "secret",
                None,
                None,
                "127.0.0.1",
                "192.168.1.0/24",
            )
        )

    def test_remember_session_ttl_helpers(self):
        self.assertEqual(DEFAULT_SESSION_TTL_SECONDS, 12 * 60 * 60)
        self.assertEqual(REMEMBER_SESSION_TTL_SECONDS, 7 * 24 * 60 * 60)
        self.assertGreater(REMEMBER_SESSION_TTL_SECONDS, DEFAULT_SESSION_TTL_SECONDS)
        self.assertEqual(
            resolve_session_ttl(False), float(DEFAULT_SESSION_TTL_SECONDS)
        )
        self.assertEqual(
            resolve_session_ttl(True), float(REMEMBER_SESSION_TTL_SECONDS)
        )
        self.assertEqual(resolve_session_ttl(False, 60), 60.0)
        self.assertEqual(resolve_session_ttl(True, 60), 60.0)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                resolve_session_ttl(False, bad)

    def test_remember_session_expires_via_injected_clock(self):
        clock = FakeClock()
        ttl = resolve_session_ttl(True)
        store = SessionStore(ttl_seconds=ttl, clock=clock)
        session_id = store.issue()
        cookie = f"{SESSION_COOKIE_NAME}={session_id}"
        clock.advance(ttl - 1)
        self.assertTrue(
            authorize_api_request(
                "192.168.1.14",
                "secret",
                None,
                cookie,
                session_store=store,
                clock=clock,
            )
        )
        self.assertTrue(
            authorize_admin_request(
                "192.168.1.14",
                "secret",
                None,
                cookie,
                "192.168.1.42",
                "192.168.1.0/24",
                session_store=store,
                clock=clock,
            )
        )
        clock.advance(1)
        self.assertFalse(store.validate(session_id))
        self.assertFalse(
            authorize_api_request(
                "192.168.1.14",
                "secret",
                None,
                cookie,
                session_store=store,
                clock=clock,
            )
        )
        self.assertFalse(
            authorize_admin_request(
                "192.168.1.14",
                "secret",
                None,
                cookie,
                "192.168.1.42",
                "192.168.1.0/24",
                session_store=store,
                clock=clock,
            )
        )

    def test_session_cookie_helpers_and_flags(self):
        self.assertEqual(
            session_cookie_attributes(secure=False),
            "HttpOnly; SameSite=Strict; Path=/",
        )
        self.assertEqual(
            session_cookie_attributes(secure=True),
            "HttpOnly; SameSite=Strict; Path=/; Secure",
        )
        self.assertEqual(
            session_cookie_attributes(secure=False, max_age=3600),
            "HttpOnly; SameSite=Strict; Path=/; Max-Age=3600",
        )
        self.assertEqual(
            session_cookie_attributes(secure=True, max_age=604800),
            "HttpOnly; SameSite=Strict; Path=/; Secure; Max-Age=604800",
        )
        self.assertEqual(
            session_cookie_header("abc123", secure=False),
            f"{SESSION_COOKIE_NAME}=abc123; HttpOnly; SameSite=Strict; Path=/",
        )
        self.assertEqual(
            session_cookie_header("abc123", secure=True, max_age=120),
            f"{SESSION_COOKIE_NAME}=abc123; HttpOnly; SameSite=Strict; Path=/; Secure; Max-Age=120",
        )
        with self.assertRaises(ValueError):
            session_cookie_attributes(secure=True, max_age=-1)
        for invalid in ("", "bad;id", "bad\r\nid"):
            with self.assertRaises(ValueError):
                session_cookie_header(invalid, secure=True)

    def test_trusted_lan_cannot_mint_session_without_token(self):
        store = SessionStore(clock=FakeClock())
        for supplied, authorization, cookie in (
            (None, None, None),
            ("", None, None),
            ("wrong", None, None),
            (None, "Bearer wrong", None),
            (None, None, f"{SESSION_COOKIE_NAME}=secret"),
            (None, None, f"{SESSION_COOKIE_NAME}=unknown-session"),
        ):
            self.assertFalse(
                authorize_session_issuance(
                    "192.168.1.14",
                    "secret",
                    supplied,
                    authorization,
                    cookie,
                    session_store=store,
                ),
                (supplied, authorization, cookie),
            )
        # Trusted-LAN viewer status never grants admin, even after remembering.
        self.assertFalse(
            authorize_admin_request(
                "0.0.0.0",
                "secret",
                None,
                None,
                "192.168.1.42",
                "192.168.1.0/24",
                session_store=store,
            )
        )

    def test_trusted_lan_is_viewer_only_for_admin_routes(self):
        store = SessionStore(clock=FakeClock())
        session_id = store.issue()
        args = (
            "0.0.0.0",
            "secret",
            None,
            None,
            "192.168.1.42",
            "192.168.1.0/24",
        )
        self.assertTrue(
            authorize_route_request(
                "0.0.0.0", "secret", "/api/state", "GET", None, None,
                "192.168.1.42", "192.168.1.0/24",
                session_store=store,
            )
        )
        self.assertFalse(
            authorize_route_request(
                "0.0.0.0", "secret", "/api/llama/load", "POST", None, None,
                "192.168.1.42", "192.168.1.0/24",
                session_store=store,
            )
        )
        self.assertFalse(authorize_admin_request(*args, session_store=store))
        self.assertTrue(
            authorize_admin_request(
                *args, allow_trusted_networks_for_admin=True, session_store=store
            )
        )
        self.assertTrue(
            authorize_admin_request(
                "0.0.0.0", "secret", "Bearer secret", None,
                "192.168.1.42", "192.168.1.0/24",
            )
        )
        self.assertTrue(
            authorize_admin_request(
                "0.0.0.0", "secret", None,
                f"{SESSION_COOKIE_NAME}={session_id}",
                "192.168.1.42", "192.168.1.0/24",
                session_store=store,
            )
        )
        self.assertFalse(
            authorize_admin_request(
                "0.0.0.0", "secret", None,
                "compute_kombinat_session=secret",
                "192.168.1.42", "192.168.1.0/24",
                session_store=store,
            )
        )

    def test_session_issuance_requires_token_proof(self):
        store = SessionStore(clock=FakeClock())
        self.assertFalse(
            authorize_session_issuance(
                "0.0.0.0",
                "secret",
                "wrong",
                None,
                None,
                session_store=store,
            )
        )
        self.assertTrue(
            authorize_session_issuance(
                "0.0.0.0", "secret", "secret", None, None, session_store=store
            )
        )
        self.assertTrue(
            authorize_session_issuance(
                "0.0.0.0", "secret", "", "Bearer secret", None, session_store=store
            )
        )
        session_id = store.issue()
        self.assertTrue(
            authorize_session_issuance(
                "0.0.0.0",
                "secret",
                None,
                None,
                f"{SESSION_COOKIE_NAME}={session_id}",
                session_store=store,
            )
        )
        self.assertFalse(
            authorize_session_issuance(
                "0.0.0.0",
                "secret",
                None,
                None,
                "compute_kombinat_session=secret",
                session_store=store,
            )
        )
        self.assertTrue(authorize_session_issuance("127.0.0.1", ""))

    def test_non_loopback_requires_complete_tls_pair(self):
        validate_tls_configuration("127.0.0.1", "", "")
        with self.assertRaises(ValueError):
            validate_tls_configuration("0.0.0.0", "/etc/cert.pem", "")
        validate_tls_configuration("192.168.1.14", "/etc/cert.pem", "/etc/key.pem")

    def test_https_origin_is_allowed_when_tls_is_configured(self):
        import server

        with (
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
        ):
            self.assertTrue(server.origin_allowed("https://192.168.1.14:8787", "192.168.1.14:8787"))
            self.assertFalse(server.origin_allowed("http://192.168.1.14:8787", "192.168.1.14:8787"))

    def test_browser_session_post_parses_body_and_requires_token(self):
        import server

        def make_handler(body):
            fake = type("FakeHandler", (), {})()
            fake.path = "/api/auth/session"
            fake.headers = {
                "Content-Length": str(len(body)),
                "Origin": "https://192.168.1.14:8787",
                "Host": "192.168.1.14:8787",
            }
            fake.client_address = ("192.168.1.42", 1234)
            fake.rfile = io.BytesIO(body)
            fake._send = mock.Mock()
            return fake

        with (
            mock.patch.object(server, "HOST", "0.0.0.0"),
            mock.patch.object(server, "AUTH_TOKEN", "secret"),
            mock.patch.object(server, "TRUSTED_NETWORKS", "192.168.1.0/24"),
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
        ):
            denied = make_handler(b'{"token":"wrong"}')
            server.Handler.do_POST(denied)
            self.assertEqual(denied._send.call_args.args[0], 401)

            allowed = make_handler(b'{"token":"secret"}')
            server.Handler.do_POST(allowed)
            self.assertEqual(allowed._send.call_args.args[0], 200)
            headers = allowed._send.call_args.args[3]
            cookie = headers["Set-Cookie"]
            self.assertIn(f"{SESSION_COOKIE_NAME}=", cookie)
            self.assertNotIn("=secret;", cookie)
            self.assertIn("HttpOnly", cookie)
            self.assertIn("Secure", cookie)


if __name__ == "__main__":
    unittest.main()
