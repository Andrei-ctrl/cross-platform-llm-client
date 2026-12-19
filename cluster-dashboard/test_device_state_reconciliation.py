import contextlib
import copy
import time
import unittest
from unittest import mock

import server
import watchdog
import worker_states


PC_ENDPOINT = "192.168.1.3:50052"
SERVER_ENDPOINT = "127.0.0.1:50053"
OBSERVED_AT = "2026-12-19T10:00:00+00:00"


def active_pc_llama(*, observed_at=OBSERVED_AT):
    devices = [
        {
            "id": "RPC0",
            "endpoint": PC_ENDPOINT,
            "total_mib": 2047,
            "free_mib": 1605,
            "kind": "gpu",
            "layers": 12,
        },
        {
            "id": "RPC1",
            "endpoint": PC_ENDPOINT,
            "total_mib": 16269,
            "free_mib": 6009,
            "kind": "pc-cpu",
            "layers": 29,
        },
    ]
    return {
        "running": True,
        "ready": True,
        "healthy": True,
        "orphan": False,
        "rpc": PC_ENDPOINT,
        "placement_match": True,
        "placement_verification": "runtime_verified",
        "placement": {
            "predicted_devices": copy.deepcopy(devices),
            "devices": copy.deepcopy(devices),
            "observed_at": observed_at,
            "source": "runtime_log",
        },
        "actual_allocation": {
            "devices": [
                {"id": "RPC0", "layers": 12},
                {"id": "RPC1", "layers": 29},
            ],
            "source": "runtime_log",
            "device_observed": True,
            "observed_at": observed_at,
        },
        "membership": {
            "endpoints": [PC_ENDPOINT],
            "devices": copy.deepcopy(devices),
            "profile": "core",
        },
        "deployment": {"state": "HEALTHY"},
    }


def pc_peer(*, online=False):
    return {
        "name": "pc",
        "ip": "192.168.1.3",
        "lan_ip": "192.168.1.3",
        "tailscale_ip": "100.96.224.9",
        "os": "windows",
        "online": online,
        "lan_online": online,
        "tailscale_online": True,
        "mobile": False,
    }


class BuildStatePatches:
    def __init__(self, *, peers, llama, rpc=None, mdns=None, registry=None):
        self.peers = peers
        self.llama = llama
        self.rpc = rpc or []
        self.mdns = mdns or []
        self.registry = registry or []
        self._stack = None

    def __enter__(self):
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(mock.patch.object(server, "PC_NAME", "pc"))
        self._stack.enter_context(mock.patch.object(server, "PC_ENDPOINT", PC_ENDPOINT))
        self._stack.enter_context(mock.patch.object(server, "SERVER_NAME", ""))
        self._stack.enter_context(mock.patch.object(server, "PHONE_NAME", ""))
        self._stack.enter_context(mock.patch.object(server, "SERVER_ENDPOINT", ""))
        self._stack.enter_context(mock.patch.object(server, "cluster_peers", return_value=self.peers))
        self._stack.enter_context(mock.patch.object(server, "discover_live_workers", return_value=[]))
        self._stack.enter_context(mock.patch.object(server, "mdns_services", return_value=self.mdns))
        self._stack.enter_context(mock.patch.object(server, "_registry_rows", return_value=self.registry))
        self._stack.enter_context(mock.patch.object(server, "memory_status", return_value=(0, 0)))
        self._stack.enter_context(mock.patch.object(server, "server_stats", return_value={"ok": False}))
        self._stack.enter_context(mock.patch.object(server, "refresh_rpc", return_value=self.rpc))
        self._stack.enter_context(mock.patch.object(server, "configured_rpc_endpoints", return_value=[PC_ENDPOINT]))
        self._stack.enter_context(mock.patch.object(server, "port_open", return_value=False))
        self._stack.enter_context(
            mock.patch.object(server, "ollama_state", return_value={"running": False, "models": [], "loaded": []})
        )
        self._stack.enter_context(mock.patch.object(server, "nvidia_gpus", return_value=[]))
        self._stack.enter_context(mock.patch.object(server, "llama_status", return_value=self.llama))
        self._stack.enter_context(mock.patch.object(server, "adaptive_scheduler_state", return_value={}))
        self._stack.enter_context(mock.patch.object(server, "inference_active_count", return_value=0))
        return self

    def __exit__(self, *args):
        return self._stack.__exit__(*args)


class ActivePlacementReconciliationTests(unittest.TestCase):
    def setUp(self):
        watchdog.reset_watchdog_for_tests()
        self.cache_backup = {
            key: copy.deepcopy(server._cache.get(key))
            for key in ("rpc", "rpc_at", "rpc_observed_at", "schedule_plan")
        }

    def tearDown(self):
        watchdog.reset_watchdog_for_tests()
        with server._lock:
            for key, value in self.cache_backup.items():
                server._cache[key] = value

    def test_active_windows_member_with_blocked_probe_stays_serving_with_resources(self):
        with BuildStatePatches(peers=[pc_peer()], llama=active_pc_llama()):
            state = server.build_state()

        pc = next(m for m in state["machines"] if m["name"] == "pc")
        self.assertTrue(pc["online"])
        self.assertEqual(pc["worker"], "up")
        self.assertTrue(pc["serving"])
        self.assertTrue(pc["inference_member"])
        self.assertTrue(pc["active_member"])
        self.assertTrue(pc["probe_blocked"])
        self.assertEqual(pc["device_state"]["state"], "serving")
        self.assertEqual(pc["device_state"]["placement_observed_at"], OBSERVED_AT)
        self.assertEqual(pc["freshness"]["placement_observed_at"], OBSERVED_AT)
        # Verified placement device rows populate Windows RAM/VRAM without a
        # fresh probe (and retain explicit provenance).
        self.assertEqual(pc["ram_total"], 16269 * 1024 * 1024)
        self.assertEqual(pc["ram_free"], 6009 * 1024 * 1024)
        self.assertEqual(pc["memory_source"], "verified_placement")
        self.assertEqual(pc["resource_provenance"], "verified_placement")
        self.assertEqual(pc["gpus"][0]["total"], 2047 * 1024 * 1024)
        self.assertEqual(pc["gpus"][0]["free"], 1605 * 1024 * 1024)
        self.assertEqual(len(pc["devices"]), 2)

        self.assertIn(PC_ENDPOINT, state["inference_members"])
        self.assertTrue(state["device_state"]["placement"]["active"])
        self.assertEqual(state["device_state"]["placement"]["observed_at"], OBSERVED_AT)
        self.assertIn(PC_ENDPOINT, state["device_state"]["active_members"])

        row = next(w for w in state["workers_status"] if w["endpoint"] == PC_ENDPOINT)
        self.assertEqual(row["state"], watchdog.READY)
        self.assertEqual(row["membership"], worker_states.ACTIVE_WORKER)
        self.assertTrue(row["inference_member"])
        self.assertTrue(row["serving"])
        self.assertTrue(row["probe_blocked"])

        # Memory summaries, accounting and schedule preview retain the active
        # placed device even though the fresh probe was blocked.
        self.assertGreaterEqual(
            state["memory_total_free_bytes"],
            pc["ram_free"] + pc["gpus"][0]["free"],
        )
        self.assertGreaterEqual(state["memory_online_workers_bytes"], pc["ram_free"])
        endpoint_rows = [
            row for row in state["memory_accounting"]["endpoints"]
            if row["endpoint"] == PC_ENDPOINT and row["deployable"]
        ]
        self.assertTrue(endpoint_rows)
        self.assertTrue(any(row.get("memory_source") == "verified_placement" for row in endpoint_rows))
        self.assertIsNotNone(state["schedule_plan"])
        planned_endpoints = {row["endpoint"] for row in state["schedule_plan"]["devices"]}
        self.assertIn(PC_ENDPOINT, planned_endpoints)

    def test_stale_probe_does_not_fake_fresh_failure_or_timestamp(self):
        old_observed = "2026-12-19T08:00:00+00:00"
        with BuildStatePatches(peers=[pc_peer()], llama=active_pc_llama(observed_at=old_observed)):
            state = server.build_state()
        pc = next(m for m in state["machines"] if m["name"] == "pc")
        self.assertEqual(pc["device_state"]["state"], "serving")
        self.assertEqual(pc["device_state"]["placement_observed_at"], old_observed)
        self.assertEqual(pc["freshness"]["placement_observed_at"], old_observed)
        # No fabricated fresh RPC probe timestamp: only the placement
        # observation time is reported.
        self.assertIsNone(pc["freshness"]["rpc_observed_at"])
        self.assertEqual(pc["freshness"]["memory_observed_at"], old_observed)
        self.assertIsNone(state["device_state"]["rpc_observed_at"])
        self.assertFalse(worker_states.is_quarantined(PC_ENDPOINT))

    def test_offline_non_member_stays_offline(self):
        offline_peer = {
            "name": "other",
            "ip": "192.168.1.44",
            "os": "linux",
            "online": False,
            "lan_online": False,
            "tailscale_online": False,
            "mobile": False,
        }
        with BuildStatePatches(peers=[offline_peer], llama=active_pc_llama()):
            state = server.build_state()
        other = next(m for m in state["machines"] if m["name"] == "other")
        self.assertFalse(other["online"])
        self.assertTrue(other["offline"])
        self.assertEqual(other["device_state"]["state"], "offline")
        self.assertFalse(other["serving"])
        self.assertFalse(other["inference_member"])
        self.assertNotEqual(other["worker"], "up")
        # The active placement endpoint is still materialized and serving.
        active_names = [m for m in state["machines"] if m["inference_member"]]
        self.assertEqual(len(active_names), 1)
        self.assertTrue(active_names[0]["online"])

    def test_stale_mdns_and_stale_registry_metrics_do_not_fake_online_worker(self):
        stale_mdns = {
            "service_name": "PrivateLM Pixel 9._privatelm._tcp.local",
            "name": "PrivateLM Pixel 9",
            "ip": "192.168.1.99",
            "worker_id": "worker-pixel",
            "model": "Pixel 9",
            "ram_mb": 5000,
            "stale": True,
            "last_seen": time.time() - 500,
        }
        stale_registry = {
            "device_id": "galaxy-s10",
            "name": "galaxy-s10",
            "agent_state": "stale",
            "stale": True,
            "metrics_stale": True,
            "metrics": {"memory_total_mib": 7424, "memory_available_mib": 9999},
        }
        old_mdns = {
            "service_name": "PrivateLM SM-G973F._privatelm._tcp.local",
            "name": "PrivateLM SM-G973F",
            "ip": "192.168.1.17",
            "worker_id": "worker-s10",
            "model": "SM-G973F",
            "ram_mb": 4561,
            "stale": True,
        }
        phone_peer = {
            "name": "galaxy-s10",
            "ip": "192.168.1.17",
            "os": "android",
            "online": True,
            "mobile": True,
        }
        with BuildStatePatches(
            peers=[phone_peer],
            llama={"running": False},
            mdns=[old_mdns, stale_mdns],
            registry=[stale_registry],
        ):
            # Preload the stale regression patch's own short-circuit.
            state = server.build_state()
        names = [m["name"] for m in state["machines"]]
        self.assertNotIn("Pixel 9", names)
        phone = next(m for m in state["machines"] if m["name"] == "galaxy-s10")
        self.assertNotEqual(phone["worker"], "up")
        self.assertFalse(phone["serving"])
        self.assertEqual(phone["device_state"]["state"], "candidate")
        # Stale registry metrics (9999 MiB) never overwrite the stale-marked
        # last measured mDNS value; provenance stays explicit.
        self.assertNotEqual(phone["ram_free"], 9999 * 1024 * 1024)
        self.assertIsNone(phone["ram_total"])

    def test_active_refresh_rpc_skips_cli_compatibility_discovery(self):
        llama = active_pc_llama()
        with (
            mock.patch.object(server, "rpc_targets", return_value=PC_ENDPOINT),
            mock.patch.object(
                server,
                "_list_rpc_devices_resilient",
                side_effect=AssertionError("CLI compatibility probe must not run"),
            ) as resilient,
            mock.patch.object(
                server,
                "_probe_rpc_devices_cli",
                side_effect=AssertionError("CLI compatibility probe must not run"),
            ) as cli_probe,
        ):
            devices = server.refresh_rpc(force=True, scope="core", llama=llama)
        resilient.assert_not_called()
        cli_probe.assert_not_called()
        self.assertEqual(len(devices), 2)
        self.assertEqual({row["endpoint"] for row in devices}, {PC_ENDPOINT})
        self.assertEqual(
            {row["observation_source"] for row in devices},
            {"verified_placement"},
        )
        self.assertEqual({row["observed_at"] for row in devices}, {OBSERVED_AT})
        self.assertEqual({row["memory_source"] for row in devices}, {"verified_placement"})

    def test_loopback_linux_server_cpu_pool_is_labeled_server_not_pc(self):
        server_dev = {
            "id": "RPC0",
            "endpoint": SERVER_ENDPOINT,
            "total_mib": 16000,
            "free_mib": 8000,
        }
        server_peer = {
            "name": "andruserver",
            "ip": "192.168.1.14",
            "lan_ip": "192.168.1.14",
            "os": "linux",
            "online": True,
            "lan_online": True,
            "tailscale_online": False,
            "mobile": False,
        }
        with (
            mock.patch.object(server, "PC_NAME", "pc"),
            mock.patch.object(server, "PC_ENDPOINT", PC_ENDPOINT),
            mock.patch.object(server, "SERVER_NAME", "andruserver"),
            mock.patch.object(server, "SERVER_ENDPOINT", SERVER_ENDPOINT),
            mock.patch.object(server, "PHONE_NAME", ""),
            mock.patch.object(server, "cluster_peers", return_value=[server_peer]),
            mock.patch.object(server, "discover_live_workers", return_value=[]),
            mock.patch.object(server, "mdns_services", return_value=[]),
            mock.patch.object(server, "_registry_rows", return_value=[]),
            mock.patch.object(server, "memory_status", return_value=(0, 0)),
            mock.patch.object(server, "server_stats", return_value={"ok": False}),
            mock.patch.object(server, "refresh_rpc", return_value=[server_dev]),
            mock.patch.object(server, "configured_rpc_endpoints", return_value=[SERVER_ENDPOINT]),
            mock.patch.object(server, "port_open", return_value=False),
            mock.patch.object(server, "ollama_state", return_value={"running": False, "models": [], "loaded": []}),
            mock.patch.object(server, "nvidia_gpus", return_value=[]),
            mock.patch.object(server, "llama_status", return_value={"running": False}),
            mock.patch.object(server, "build_workers_status", return_value=[]),
            mock.patch.object(server, "adaptive_scheduler_state", return_value={}),
        ):
            state = server.build_state()
        rpc_row = next(row for row in state["rpc"] if row["endpoint"] == SERVER_ENDPOINT)
        self.assertEqual(rpc_row["kind"], "server-cpu")
        accounting_row = next(
            row for row in state["memory_accounting"]["endpoints"]
            if row["endpoint"] == SERVER_ENDPOINT
        )
        self.assertEqual(accounting_row["kind"], "server-cpu")
        self.assertIsNotNone(state["schedule_plan"])
        plan_kinds = [
            row["kind"] for row in state["schedule_plan"]["devices"]
            if row["endpoint"] == SERVER_ENDPOINT
        ]
        self.assertTrue(plan_kinds)
        self.assertTrue(all(kind == "server-cpu" for kind in plan_kinds))


class DiscoveryProbeBudgetTests(unittest.TestCase):
    def test_discover_live_workers_probes_expected_port_per_peer(self):
        peers = [
            {"name": "pc", "ip": "10.20.0.1", "os": "windows", "online": True},
            {"name": "andruserver", "ip": "10.20.0.2", "os": "linux", "online": True},
            {"name": "phone", "ip": "10.20.0.3", "os": "android", "online": True},
        ]
        cache_backup = {
            key: copy.deepcopy(server._cache.get(key))
            for key in ("live", "live_at", "extra", "scanned_ips", "endpoints", "phone_hosts")
        }
        try:
            with (
                mock.patch.object(server, "PC_NAME", "pc"),
                mock.patch.object(server, "SERVER_NAME", "andruserver"),
                mock.patch.object(server, "PHONE_NAME", "phone"),
                mock.patch.object(server, "PC_ENDPOINT", ""),
                mock.patch.object(server, "SERVER_ENDPOINT", ""),
                mock.patch.object(server, "PHONE_ENDPOINT", ""),
                mock.patch.object(server, "configured_rpc_endpoints", return_value=[]),
                mock.patch.object(server, "cluster_peers", return_value=peers),
                mock.patch.object(server, "_probe_worker", return_value=None) as probe,
            ):
                result = server.discover_live_workers(force=True, scope="all")
        finally:
            with server._lock:
                server._cache.update(cache_backup)
        self.assertEqual(result, [])
        probes = [(call.args[0][0]["name"], call.args[0][2]) for call in probe.call_args_list]
        self.assertEqual(
            sorted(probes),
            sorted([("pc", 50052), ("andruserver", 50053), ("phone", 50052)]),
        )


class ReleaseMetadataTests(unittest.TestCase):
    def test_backend_info_adds_release_metadata_and_keeps_v2_keys(self):
        payload = server.backend_info_payload()
        self.assertEqual(payload["api_schema_version"], 2)
        for key in (
            "source_stale",
            "loaded_source_mtime_ns",
            "current_source_mtime_ns",
            "started_at",
            "source_error",
            "transport_mode",
            "transport_config_error",
        ):
            self.assertIn(key, payload)
        self.assertIn("git_revision", payload)
        self.assertTrue(payload["git_revision"] is None or len(payload["git_revision"]) >= 7)
        self.assertIn("source_build_timestamp", payload)
        self.assertIn("runtime_version", payload)
        self.assertTrue(payload["runtime_version"])
        self.assertIn("python_version", payload)


if __name__ == "__main__":
    unittest.main()
