import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import deployment_history
import server


MIB = 1024 * 1024
GIB = 1024 * MIB


class FakeHandler:
    def __init__(self, path, body=b"{}", client_ip="127.0.0.1", headers=None):
        self.path = path
        self.headers = {
            "Content-Length": str(len(body)),
            "Host": "127.0.0.1:8787",
            "Origin": "https://127.0.0.1:8787",
        }
        if headers:
            self.headers.update(headers)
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


class StatePatchStack:
    def __init__(
        self,
        *,
        peers,
        rpc,
        registry=None,
        memory=(0, 0),
        server_stats=None,
        llama=None,
    ):
        self.peers = peers
        self.rpc = rpc
        self.registry = registry or []
        self.memory = memory
        self.server_stats = server_stats or {"ok": False}
        self.llama = llama or {"running": False}
        self.stack = contextlib.ExitStack()

    def __enter__(self):
        self.stack.enter_context(mock.patch.object(server, "PC_NAME", "desktop"))
        self.stack.enter_context(mock.patch.object(server, "PC_ENDPOINT", "192.168.1.3:50052"))
        self.stack.enter_context(mock.patch.object(server, "SERVER_NAME", "andruserver"))
        self.stack.enter_context(mock.patch.object(server, "SERVER_ENDPOINT", "127.0.0.1:50053"))
        self.stack.enter_context(mock.patch.object(server, "PHONE_NAME", ""))
        self.stack.enter_context(mock.patch.object(server, "cluster_peers", return_value=self.peers))
        self.stack.enter_context(mock.patch.object(server, "discover_live_workers", return_value=[]))
        self.stack.enter_context(mock.patch.object(server, "mdns_services", return_value=[]))
        self.stack.enter_context(mock.patch.object(server, "_registry_rows", return_value=self.registry))
        self.stack.enter_context(mock.patch.object(server, "memory_status", return_value=self.memory))
        self.stack.enter_context(mock.patch.object(server, "server_stats", return_value=self.server_stats))
        self.stack.enter_context(mock.patch.object(server, "refresh_rpc", return_value=self.rpc))
        self.stack.enter_context(
            mock.patch.object(
                server,
                "configured_rpc_endpoints",
                return_value=["192.168.1.3:50052", "127.0.0.1:50053"],
            )
        )
        self.stack.enter_context(mock.patch.object(server, "port_open", return_value=False))
        self.stack.enter_context(
            mock.patch.object(
                server,
                "ollama_state",
                return_value={"running": False, "models": [], "loaded": []},
            )
        )
        self.stack.enter_context(mock.patch.object(server, "nvidia_gpus", return_value=[]))
        self.stack.enter_context(mock.patch.object(server, "llama_status", return_value=self.llama))
        self.stack.enter_context(mock.patch.object(server, "adaptive_scheduler_state", return_value={}))
        self.stack.enter_context(mock.patch.object(server, "inference_active_count", return_value=0))
        self.stack.enter_context(mock.patch.object(server, "build_workers_status", return_value=[]))
        self.stack.enter_context(mock.patch.object(server, "list_gguf_models", return_value=[]))
        self.stack.enter_context(mock.patch.object(server, "_enriched_gguf_models", return_value=[]))
        self.stack.enter_context(mock.patch.object(server, "_history_recent", return_value=[]))
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)


class ServerResourceCapTests(unittest.TestCase):
    def setUp(self):
        self.original_cache = {
            key: value for key, value in server._cache.items()
            if key not in {"rpc", "rpc_at", "rpc_observed_at", "state", "state_at"}
        }
        with server._lock:
            server._cache["schedule_model"] = ""
            server._cache["schedule_plan"] = None

    def tearDown(self):
        with server._lock:
            server._cache.update(self.original_cache)

    def test_linux_cpu_pool_is_capped_by_os_available_memory(self):
        server_peer = {
            "name": "andruserver",
            "ip": "192.168.1.14",
            "lan_ip": "192.168.1.14",
            "tailscale_ip": "100.119.147.60",
            "os": "linux",
            "online": True,
            "lan_online": True,
            "tailscale_online": True,
            "mobile": False,
        }
        rpc = [
            {
                "id": "RPC0",
                "endpoint": "127.0.0.1:50053",
                "kind": "server-gpu",
                "total_mib": 2047,
                "free_mib": 1600,
            },
            {
                "id": "RPC1",
                "endpoint": "127.0.0.1:50053",
                "kind": "server-cpu",
                "total_mib": 16000,
                "free_mib": 16000,
            },
        ]
        with StatePatchStack(
            peers=[server_peer],
            rpc=rpc,
            memory=(16 * GIB, 14 * GIB),
        ):
            state = server.build_state()
        cpu = next(
            row for row in state["rpc"]
            if row["endpoint"] == "127.0.0.1:50053" and row["kind"] == "server-cpu"
        )
        gpu = next(
            row for row in state["rpc"]
            if row["endpoint"] == "127.0.0.1:50053" and row["kind"] == "server-gpu"
        )
        self.assertEqual(cpu["free_mib"], 14 * 1024)
        self.assertEqual(cpu["free_mib_raw"], 16000)
        self.assertEqual(cpu["memory_source"], "os_memory_cap")
        self.assertTrue(cpu["memory_cap"]["applied"])
        self.assertEqual(gpu["free_mib"], 1600)
        accounting = next(
            row for row in state["memory_accounting"]["endpoints"]
            if row["kind"] == "server-cpu"
        )
        self.assertEqual(accounting["reported_free_mib"], 14 * 1024)
        self.assertEqual(accounting["memory_source"], "os_memory_cap")
        self.assertTrue(accounting["memory_cap"]["applied"])

    def test_windows_worker_registry_sample_applies_configurable_reserve(self):
        pc_peer = {
            "name": "desktop",
            "ip": "192.168.1.3",
            "lan_ip": "192.168.1.3",
            "tailscale_ip": "100.96.224.9",
            "os": "windows",
            "online": True,
            "lan_online": True,
            "tailscale_online": True,
            "mobile": False,
        }
        rpc = [
            {
                "id": "RPC0",
                "endpoint": "192.168.1.3:50052",
                "kind": "gpu",
                "total_mib": 2047,
                "free_mib": 1605,
            },
            {
                "id": "RPC1",
                "endpoint": "192.168.1.3:50052",
                "kind": "pc-cpu",
                "total_mib": 16269,
                "free_mib": 5066,
            },
        ]
        registry = [
            {
                "device_id": "desktop",
                "name": "desktop",
                "agent_state": "ready",
                "stale": False,
                "metrics_stale": False,
                "last_heartbeat_at": time.time(),
                "endpoints": {"lan": "192.168.1.3:50052"},
                "metrics": {
                    "memory_total_mib": 16269,
                    "memory_available_mib": 9000,
                    "memory_reserve_mib": 4096,
                },
            }
        ]
        with StatePatchStack(peers=[pc_peer], rpc=rpc, registry=registry):
            state = server.build_state()
        cpu = next(row for row in state["rpc"] if row["kind"] == "pc-cpu")
        gpu = next(row for row in state["rpc"] if row["kind"] == "gpu")
        self.assertEqual(cpu["free_mib"], 9000 - 4096)
        self.assertEqual(cpu["free_mib_raw"], 5066)
        self.assertEqual(gpu["free_mib"], 1605)
        machine = next(m for m in state["machines"] if m["name"] == "desktop")
        self.assertEqual(machine["memory_source"], "worker_registry")
        self.assertEqual(machine["ram_free"], 9000 * MIB)
        self.assertEqual(machine["memory_reserve_mib"], 4096)
        accounting = next(
            row for row in state["memory_accounting"]["endpoints"]
            if row["kind"] == "pc-cpu"
        )
        self.assertLessEqual(accounting["reported_free_mib"], 9000 - 4096)


class LaunchDeviceReconciliationTests(unittest.TestCase):
    def test_launch_joint_devices_use_cached_host_cap_and_correct_kinds(self):
        original_state = server._cache.get("state")
        try:
            server._cache["state"] = {
                "host_memory": {
                    "samples": {
                        "127.0.0.1": {
                            "available_mib": 14000,
                            "total_mib": 16000,
                            "reserve_mib": 0,
                            "source": "os_memory_status",
                            "stale": False,
                        }
                    }
                }
            }
            rows = server._reconcile_launch_devices(
                [
                    {
                        "id": "RPC0",
                        "endpoint": "127.0.0.1:50053",
                        "total_mib": 16000,
                        "free_mib": 16000,
                    },
                    {
                        "id": "RPC1",
                        "endpoint": "192.168.1.3:50052",
                        "total_mib": 16269,
                        "free_mib": 5500,
                    },
                ],
                set(),
            )
        finally:
            server._cache["state"] = original_state
        server_cpu = next(row for row in rows if row["endpoint"] == "127.0.0.1:50053")
        pc_cpu = next(row for row in rows if row["endpoint"] == "192.168.1.3:50052")
        self.assertEqual(server_cpu["free_mib"], 14000)
        self.assertEqual(server_cpu["kind"], "server-cpu")
        self.assertEqual(server_cpu["memory_source"], "os_memory_cap")
        self.assertEqual(pc_cpu["free_mib"], 5500)
        self.assertEqual(pc_cpu["kind"], "pc-cpu")
        # The launch snapshot fed to admission is a copy; caller rows are intact.
        self.assertEqual(rows[0]["free_mib"], 14000)


class PreviewEndpointTests(unittest.TestCase):
    def _state(self):
        return {
            "rpc": [
                {
                    "id": "RPC0",
                    "endpoint": "192.168.1.3:50052",
                    "kind": "gpu",
                    "total_mib": 2047,
                    "free_mib": 885,
                }
            ],
            "online_worker_endpoints": ["192.168.1.3:50052"],
            "phone_hosts": ["192.168.1.17"],
            "machines": [
                {
                    "name": "galaxy-s10",
                    "ip": "192.168.1.17",
                    "os": "android",
                    "mobile": True,
                }
            ],
            "schedule_mode": "fastest",
            "schedule_model": "",
            "schedule_ctx": 2048,
            "auto_distribute": True,
        }

    def test_get_preview_is_viewer_safe_and_does_not_mutate_selection(self):
        preview = {
            "ok": True,
            "available": True,
            "error": None,
            "warnings": [],
            "model": {"model_id": "qwen3.5-35b-a3b-q3_k_m", "n_layers": 41},
            "ctx": 4096,
            "mode": "balanced",
            "auto_distribute": False,
            "plan": {"ok": True, "n_layers": 41, "devices": [], "excluded": []},
            "devices": [],
            "excluded": [],
            "capacity": {"sufficient": True, "deficit_mib": 0},
            "fingerprint": "fp-test",
            "computed_at": 1.0,
        }
        fake = FakeHandler(
            "/api/placement/preview?model=qwen3.5-35b-a3b-q3_k_m&mode=balanced&ctx=4096&auto_distribute=false",
            client_ip="192.168.1.42",
            headers={
                "Host": "192.168.1.14:8787",
                "Origin": "https://192.168.1.14:8787",
            },
        )
        with (
            mock.patch.object(server, "HOST", "0.0.0.0"),
            mock.patch.object(server, "AUTH_TOKEN", "secret"),
            mock.patch.object(server, "TRUSTED_NETWORKS", "192.168.1.0/24"),
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
            mock.patch.object(server, "current_state", return_value=self._state()),
            mock.patch.object(server, "build_placement_preview", return_value=preview) as build,
        ):
            before = dict(server._cache)
            server.Handler.do_GET(fake)
            after = dict(server._cache)
        code, payload, _ctype, _headers = fake.responses[0]
        self.assertEqual(code, 200)
        self.assertEqual(payload["fingerprint"], "fp-test")
        build.assert_called_once()
        kwargs = build.call_args.kwargs
        self.assertEqual(build.call_args.args[0], "qwen3.5-35b-a3b-q3_k_m")
        self.assertEqual(kwargs["mode"], "balanced")
        self.assertEqual(kwargs["ctx"], 4096)
        self.assertFalse(kwargs["auto_distribute"])
        self.assertEqual(kwargs["online_endpoints"], {"192.168.1.3:50052"})
        self.assertIn("192.168.1.17", kwargs["phone_hosts"])
        self.assertEqual(before["schedule_model"], after["schedule_model"])
        self.assertEqual(before["schedule_plan"], after["schedule_plan"])

    def test_get_preview_missing_model_is_400(self):
        fake = FakeHandler("/api/placement/preview", client_ip="127.0.0.1")
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.dict(server._cache, {"schedule_model": ""}),
        ):
            server.Handler.do_GET(fake)
        code, payload, _ctype, _headers = fake.responses[0]
        self.assertEqual(code, 400)
        self.assertFalse(payload["ok"])
        self.assertIn("Choose a model", payload["error"])


class DeploymentApiTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.original_history = server.DEPLOYMENT_HISTORY
        self.original_job = dict(server._job)
        self.original_thread = server.threading.Thread
        server.DEPLOYMENT_HISTORY = deployment_history.DeploymentHistory(
            Path(self.tempdir.name) / "deployments.sqlite3"
        )
        server.CANCEL_LOAD.clear()
        server._job.clear()
        server._job.update(self.original_job)
        self.cache_keys = (
            "schedule_model",
            "schedule_mode",
            "schedule_ctx",
            "auto_distribute",
            "schedule_plan",
        )
        self.original_cache = {key: server._cache.get(key) for key in self.cache_keys}
        with server._lock:
            server._cache["schedule_model"] = ""
            server._cache["schedule_mode"] = "fastest"
            server._cache["schedule_ctx"] = 2048
            server._cache["auto_distribute"] = True
            server._cache["schedule_plan"] = None

    def tearDown(self):
        server.DEPLOYMENT_HISTORY = self.original_history
        server.threading.Thread = self.original_thread
        server._job.clear()
        server._job.update(self.original_job)
        server.CANCEL_LOAD.clear()
        with server._lock:
            for key, value in self.original_cache.items():
                server._cache[key] = value
        self.tempdir.cleanup()

    def _preview(self, **overrides):
        payload = {
            "ok": True,
            "available": True,
            "error": None,
            "warnings": [],
            "model": {"model_id": "fixture", "n_layers": 2},
            "ctx": 2048,
            "mode": "fastest",
            "auto_distribute": True,
            "plan": {
                "ok": True,
                "n_layers": 2,
                "devices": [],
                "excluded": [],
            },
            "devices": [],
            "excluded": [],
            "capacity": {"sufficient": True, "deficit_mib": 0, "message": "fits"},
            "fingerprint": "fresh-fp",
            "computed_at": 1.0,
        }
        payload.update(overrides)
        return payload

    def _call_load(self, body, preview):
        handler = FakeHandler("/api/llama/load", json.dumps(body).encode())
        handler.headers["Content-Length"] = str(len(json.dumps(body).encode()))
        with (
            mock.patch.object(server, "try_acquire_work", return_value=True),
            mock.patch.object(server, "release_work") as release,
            mock.patch.object(server, "current_state", return_value={"rpc": []}),
            mock.patch.object(server, "_preview_for_state", return_value=preview),
        ):
            server.Handler._llama_route(handler, body)
        return handler.responses[0], release

    def test_deploy_rejects_stale_preview_fingerprint(self):
        preview = self._preview(fingerprint="current-fp")
        (code, payload, _ctype, _headers), release = self._call_load(
            {
                "model": "fixture",
                "mode": "fastest",
                "ctx": 2048,
                "expected_preview_fingerprint": "old-fp",
            },
            preview,
        )
        self.assertEqual(code, 409)
        self.assertTrue(payload["preview_stale"])
        self.assertEqual(payload["current_fingerprint"], "current-fp")
        self.assertEqual(payload["placement_preview"]["fingerprint"], "current-fp")
        self.assertEqual(release.call_count, 1)
        self.assertFalse(server._job.get("running"))

    def test_deploy_rejects_capacity_deficit_with_actionable_payload(self):
        preview = self._preview(
            ok=False,
            error="Insufficient capacity: need 20000 MiB but only 1000 MiB",
            capacity={
                "sufficient": False,
                "deficit_mib": 19000,
                "message": "free at least 19000 MiB",
            },
        )
        (code, payload, _ctype, _headers), release = self._call_load(
            {"model": "fixture", "mode": "fastest", "ctx": 2048},
            preview,
        )
        self.assertEqual(code, 422)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["capacity"]["deficit_mib"], 19000)
        self.assertIn("free at least", payload["error"])
        self.assertEqual(payload["placement_preview"]["capacity"]["deficit_mib"], 19000)
        self.assertEqual(release.call_count, 1)
        self.assertFalse(server._job.get("running"))

    def test_deploy_accepts_fresh_preview_records_request_and_history(self):
        preview = self._preview(fingerprint="fresh-fp")
        started = []

        class FakeThread:
            def __init__(self, target=None, daemon=None, **kwargs):
                self.target = target
                self.daemon = daemon

            def start(self):
                started.append(True)

        server.threading.Thread = FakeThread
        body = {
            "model": "fixture",
            "mode": "fastest",
            "ctx": 2048,
            "auto_distribute": True,
            "expected_preview_fingerprint": "fresh-fp",
            "request_id": "req-wave1-test",
        }
        handler = FakeHandler("/api/llama/load", json.dumps(body).encode())
        handler.headers["Content-Length"] = str(len(json.dumps(body).encode()))
        with (
            mock.patch.object(server, "try_acquire_work", return_value=True),
            mock.patch.object(server, "release_work") as release,
            mock.patch.object(server, "current_state", return_value={"rpc": []}),
            mock.patch.object(server, "_preview_for_state", return_value=preview),
        ):
            server.Handler._llama_route(handler, body)
        code, payload, _ctype, _headers = handler.responses[0]
        self.assertEqual(code, 202)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["request_id"], "req-wave1-test")
        self.assertEqual(payload["job"]["request_id"], "req-wave1-test")
        self.assertEqual(started, [True])
        release.assert_not_called()
        history = server.DEPLOYMENT_HISTORY.recent(5)
        self.assertEqual(history[0]["request_id"], "req-wave1-test")
        self.assertEqual(history[0]["model"], "fixture")
        self.assertEqual(history[0]["stage"], "QUEUED")
        self.assertEqual(server._cache["schedule_model"], "fixture")
        self.assertEqual(server._cache["schedule_plan"]["n_layers"], 2)

    def test_optimize_returns_model_specific_preview_compat_shape(self):
        state = {
            "rpc": [],
            "machines": [],
            "online_worker_endpoints": [],
            "schedule_mode": "balanced",
            "schedule_model": "fixture",
            "schedule_ctx": 4096,
            "auto_distribute": False,
            "schedule_plan": None,
            "placement_preview": None,
            "excluded_devices": [],
            "memory_total_free_bytes": 1,
            "memory_online_workers_bytes": 1,
            "memory_available_for_model_bytes": 1,
            "layer_note": "note",
        }
        preview = self._preview(
            mode="balanced",
            ctx=4096,
            auto_distribute=False,
            plan={"ok": True, "n_layers": 2, "devices": [], "excluded": [], "weight_mib": 10},
        )
        state["placement_preview"] = preview
        handler = FakeHandler("/api/layers/optimize", json.dumps({"model": "fixture", "mode": "balanced", "ctx": 4096, "auto_distribute": False}).encode())
        handler.headers["Content-Length"] = str(len(handler.rfile.getvalue()))
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(server, "refresh_rpc", return_value=[]) as refresh,
            mock.patch.object(server, "build_state", return_value=state) as build,
        ):
            server.Handler._with_slot(handler, lambda: server.Handler._optimize_layers(handler, json.loads(handler.rfile.getvalue())))
        refresh.assert_called_once()
        build.assert_called_once()
        code, payload, _ctype, _headers = handler.responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["model"], "fixture")
        self.assertEqual(payload["mode"], "balanced")
        self.assertEqual(payload["plan"]["n_layers"], 2)
        self.assertEqual(payload["capacity"]["sufficient"], True)
        self.assertEqual(server._cache["schedule_model"], "fixture")
        self.assertEqual(server._cache["schedule_ctx"], 4096)
        self.assertFalse(server._cache["auto_distribute"])

    def test_unload_job_finishes_deployment_history(self):
        server._history_start("unload-req-1", model="unload")
        with mock.patch.object(server, "unload_llama", return_value="llama-server stopped.") as unload:
            server.run_job("llama_unload", request_id="unload-req-1")
        unload.assert_called_once()
        history = server.DEPLOYMENT_HISTORY.recent(5)
        record = next(item for item in history if item["request_id"] == "unload-req-1")
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["stage"], "READY")
        self.assertIn("stopped", record["message"])
        self.assertIsNotNone(record["finished_at"])

    def test_deployment_history_endpoint_and_state_expose_history(self):
        server.DEPLOYMENT_HISTORY.start("req-1", model="fixture", mode="fastest", ctx=2048)
        server.DEPLOYMENT_HISTORY.finish("req-1", "completed", message="ready")
        fake = FakeHandler("/api/deployments/history?limit=5", client_ip="127.0.0.1")
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
        ):
            server.Handler.do_GET(fake)
        code, payload, _ctype, _headers = fake.responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["deployments"][0]["request_id"], "req-1")
        self.assertEqual(payload["deployments"][0]["status"], "completed")

    def test_state_endpoint_includes_auth_and_deployment_history(self):
        state = {"machines": [], "llama": {"running": False}}
        fake = FakeHandler("/api/state", client_ip="127.0.0.1")
        server.DEPLOYMENT_HISTORY.start("req-2", model="fixture")
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(server, "current_state", return_value=dict(state)),
            mock.patch.object(
                server,
                "backend_info_payload",
                return_value={"api_schema_version": 2},
            ),
        ):
            server.Handler.do_GET(fake)
        code, payload, _ctype, _headers = fake.responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload["auth"]["admin"])
        self.assertEqual(payload["deployment_history"][0]["request_id"], "req-2")


if __name__ == "__main__":
    unittest.main()
