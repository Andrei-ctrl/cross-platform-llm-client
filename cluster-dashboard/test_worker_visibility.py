import copy
import time
import unittest
from unittest import mock

import server
import watchdog
import worker_states


class MdnsCacheTests(unittest.TestCase):
    def setUp(self):
        self.original_cache = copy.deepcopy(server._mdns_cache)

    def tearDown(self):
        with server._mdns_lock:
            server._mdns_cache.clear()
            server._mdns_cache.update(self.original_cache)

    def _row(self, **overrides):
        row = {
            "service_name": "PrivateLM SM-G973F._privatelm._tcp.local",
            "name": "PrivateLM SM-G973F",
            "host": "Android.local",
            "ip": "192.168.1.17",
            "port": 50052,
            "worker_id": "worker-s10",
            "model": "SM-G973F",
            "bandwidth_gbps": 20.0,
            "ram_mb": 4561,
            "total_ram_mb": None,
            "stale": False,
        }
        row.update(overrides)
        return row

    def test_empty_scan_keeps_last_measured_service_with_stale_marker(self):
        with server._mdns_lock:
            server._mdns_cache.clear()
            server._mdns_cache.update(at=0.0, services=[], last_seen={})
        with mock.patch.object(
            server, "discover_privatelm_services", side_effect=[[self._row()], []]
        ):
            first = server.mdns_services(force=True)
            self.assertEqual(len(first), 1)
            self.assertEqual(first[0]["ram_mb"], 4561)
            self.assertFalse(first[0]["stale"])
            old = time.time() - 60.0
            with server._mdns_lock:
                server._mdns_cache["last_seen"]["worker-s10"] = old
            second = server.mdns_services(force=True)
        self.assertEqual(len(second), 1)
        self.assertTrue(second[0]["stale"])
        self.assertEqual(second[0]["ram_mb"], 4561)
        self.assertGreaterEqual(second[0]["age_s"], 45.0)

    def test_mdns_cache_drops_entries_after_stale_ttl(self):
        with server._mdns_lock:
            server._mdns_cache.clear()
            server._mdns_cache.update(at=0.0, services=[], last_seen={})
        with mock.patch.object(
            server, "discover_privatelm_services", side_effect=[[self._row()], []]
        ):
            server.mdns_services(force=True)
            with server._mdns_lock:
                server._mdns_cache["last_seen"]["worker-s10"] = time.time() - server.MDNS_STALE_TTL - 5
            rows = server.mdns_services(force=True)
        self.assertEqual(rows, [])


class MdnsMaterializationTests(unittest.TestCase):
    def test_unknown_mdns_phone_becomes_inventory_row(self):
        peer = {
            "name": "galaxy-s10",
            "ip": "192.168.1.17",
            "os": "android",
            "online": True,
            "mobile": True,
        }
        new_phone = {
            "service_name": "PrivateLM Pixel 9._privatelm._tcp.local",
            "name": "PrivateLM Pixel 9",
            "host": "Pixel.local",
            "ip": "192.168.1.99",
            "port": 50052,
            "worker_id": "worker-pixel",
            "model": "Pixel 9",
            "bandwidth_gbps": 30.0,
            "ram_mb": 5000,
            "total_ram_mb": 8192,
            "stale": False,
        }
        with (
            mock.patch.object(server, "cluster_peers", return_value=[peer]),
            mock.patch.object(server, "discover_live_workers", return_value=[]),
            mock.patch.object(server, "mdns_services", return_value=[new_phone]),
            mock.patch.object(server, "_registry_rows", return_value=[]),
            mock.patch.object(server, "memory_status", return_value=(0, 0)),
            mock.patch.object(server, "server_stats", return_value={"ok": False}),
            mock.patch.object(server, "refresh_rpc", return_value=[]),
            mock.patch.object(server, "port_open", return_value=False),
            mock.patch.object(server, "ollama_state", return_value={"running": False, "models": [], "loaded": []}),
            mock.patch.object(server, "nvidia_gpus", return_value=[]),
            mock.patch.object(server, "llama_status", return_value={"running": False}),
            mock.patch.object(server, "build_workers_status", return_value=[]),
            mock.patch.object(server, "adaptive_scheduler_state", return_value={}),
        ):
            state = server.build_state()
        names = [m["name"] for m in state["machines"]]
        self.assertIn("Pixel 9", names)
        pixel = next(m for m in state["machines"] if m["name"] == "Pixel 9")
        self.assertTrue(pixel["mobile"])
        self.assertEqual(pixel["ram_free"], 5000 * 1024 * 1024)
        self.assertEqual(pixel["ram_total"], 8192 * 1024 * 1024)
        self.assertEqual(pixel["memory_source"], "mdns_available")


class StaleMdnsMaterializationTests(unittest.TestCase):
    def test_stale_mdns_entry_is_not_materialized_as_online_worker(self):
        peer = {
            "name": "galaxy-s10",
            "ip": "192.168.1.17",
            "os": "android",
            "online": True,
            "mobile": True,
        }
        stale_phone = {
            "service_name": "PrivateLM Pixel 9._privatelm._tcp.local",
            "name": "PrivateLM Pixel 9",
            "host": "Pixel.local",
            "ip": "192.168.1.99",
            "port": 50052,
            "worker_id": "worker-pixel",
            "model": "Pixel 9",
            "ram_mb": 5000,
            "stale": True,
        }
        with (
            mock.patch.object(server, "cluster_peers", return_value=[peer]),
            mock.patch.object(server, "discover_live_workers", return_value=[]),
            mock.patch.object(server, "mdns_services", return_value=[stale_phone]),
            mock.patch.object(server, "_registry_rows", return_value=[]),
            mock.patch.object(server, "memory_status", return_value=(0, 0)),
            mock.patch.object(server, "server_stats", return_value={"ok": False}),
            mock.patch.object(server, "refresh_rpc", return_value=[]),
            mock.patch.object(server, "port_open", return_value=False),
            mock.patch.object(server, "ollama_state", return_value={"running": False, "models": [], "loaded": []}),
            mock.patch.object(server, "nvidia_gpus", return_value=[]),
            mock.patch.object(server, "llama_status", return_value={"running": False}),
            mock.patch.object(server, "build_workers_status", return_value=[]),
            mock.patch.object(server, "adaptive_scheduler_state", return_value={}),
        ):
            state = server.build_state()
        self.assertNotIn("Pixel 9", [m["name"] for m in state["machines"]])


class PcStatusSeparationTests(unittest.TestCase):
    def test_build_state_preserves_pc_tailscale_presence_when_lan_rpc_blocked(self):
        peer = {
            "name": "pc",
            "ip": "192.168.1.3",
            "lan_ip": "192.168.1.3",
            "tailscale_ip": "100.96.224.9",
            "os": "windows",
            "online": False,
            "lan_online": False,
            "tailscale_online": True,
            "mobile": False,
        }
        with (
            mock.patch.object(server, "PC_NAME", "pc"),
            mock.patch.object(server, "PC_ENDPOINT", "192.168.1.3:50052"),
            mock.patch.object(server, "cluster_peers", return_value=[peer]),
            mock.patch.object(server, "discover_live_workers", return_value=[]),
            mock.patch.object(server, "mdns_services", return_value=[]),
            mock.patch.object(server, "_registry_rows", return_value=[]),
            mock.patch.object(server, "memory_status", return_value=(0, 0)),
            mock.patch.object(server, "server_stats", return_value={"ok": False}),
            mock.patch.object(server, "refresh_rpc", return_value=[]),
            mock.patch.object(server, "port_open", return_value=False),
            mock.patch.object(server, "ollama_state", return_value={"running": False, "models": [], "loaded": []}),
            mock.patch.object(server, "nvidia_gpus", return_value=[]),
            mock.patch.object(server, "llama_status", return_value={"running": False}),
            mock.patch.object(server, "build_workers_status", return_value=[]),
            mock.patch.object(server, "adaptive_scheduler_state", return_value={}),
        ):
            state = server.build_state()
        pc = state["machines"][0]
        self.assertTrue(pc["tailscale_online"])
        self.assertFalse(pc["lan_online"])
        self.assertFalse(pc["online"])
        self.assertEqual(pc["worker"], "down")


class ServingProbeProtectionTests(unittest.TestCase):
    def setUp(self):
        watchdog.reset_watchdog_for_tests()

    def tearDown(self):
        watchdog.reset_watchdog_for_tests()

    def test_offline_probe_does_not_quarantine_verified_serving_worker_or_fake_freshness(self):
        ep = "127.0.0.1:50052"
        device = {
            "id": "RPC0",
            "endpoint": ep,
            "total_mib": 8000,
            "free_mib": 4000,
        }
        llama = {
            "running": True,
            "ready": True,
            "healthy": True,
            "rpc": ep,
            "placement": {"predicted_devices": [{"id": "RPC0", "endpoint": ep}]},
            "placement_verification": "runtime_verified",
            "deployment": {"state": "HEALTHY"},
        }
        first = watchdog.build_workers_status(
            [{"name": "pc", "endpoint": ep}],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [device],
            llama=llama,
        )
        self.assertEqual(first[0]["membership"], worker_states.ACTIVE_WORKER)
        active = worker_states.get_worker(ep)
        last_ok = active["last_ok_at"]
        self.assertIsNotNone(last_ok)

        for _ in range(4):
            rows = watchdog.build_workers_status(
                [{"name": "pc", "endpoint": ep}],
                port_open=lambda *_a, **_k: False,
                list_devices=lambda _ep: [],
                llama=llama,
            )
            self.assertEqual(rows[0]["state"], watchdog.READY)
            self.assertIn("diagnostic probe blocked", rows[0]["detail"])
            self.assertEqual(rows[0]["membership"], worker_states.ACTIVE_WORKER)
        self.assertFalse(worker_states.is_quarantined(ep))
        self.assertEqual(worker_states.get_worker(ep)["last_ok_at"], last_ok)

    def test_protected_endpoint_skips_port_and_list_devices_probes(self):
        ep = "192.168.1.3:50052"
        llama = {
            "running": True,
            "ready": True,
            "healthy": True,
            "rpc": ep,
            "placement": {"predicted_devices": [{"id": "RPC0", "endpoint": ep}]},
            "placement_verification": "runtime_verified",
            "deployment": {"state": "HEALTHY"},
        }
        port_calls = []
        device_calls = []

        def probe_port(*_args, **_kwargs):
            port_calls.append(True)
            raise AssertionError("protected endpoint TCP probe must be skipped")

        def probe_devices(endpoint):
            device_calls.append(endpoint)
            raise AssertionError("protected endpoint --list-devices must be skipped")

        rows = watchdog.build_workers_status(
            [{"name": "pc", "endpoint": ep}],
            port_open=probe_port,
            list_devices=probe_devices,
            llama=llama,
        )
        self.assertEqual(port_calls, [])
        self.assertEqual(device_calls, [])
        self.assertEqual(rows[0]["state"], watchdog.READY)
        self.assertIn("diagnostic probe blocked", rows[0]["detail"])
        self.assertEqual(rows[0]["membership"], worker_states.ACTIVE_WORKER)
        self.assertTrue(rows[0]["inference_member"])
        self.assertTrue(rows[0]["serving"])
        self.assertTrue(rows[0]["probe_blocked"])
        self.assertIsNone(rows[0]["last_ok"])

    def test_protected_endpoint_preserves_real_probe_timestamp(self):
        ep = "192.168.1.3:50052"
        device = {"id": "RPC0", "endpoint": ep, "total_mib": 8000, "free_mib": 4000}
        first = watchdog.build_workers_status(
            [{"name": "pc", "endpoint": ep}],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [device],
        )
        self.assertEqual(first[0]["state"], watchdog.READY)
        real_last_ok = first[0]["last_ok"]
        self.assertIsNotNone(real_last_ok)

        llama = {
            "running": True,
            "ready": True,
            "healthy": True,
            "rpc": ep,
            "placement": {"predicted_devices": [{"id": "RPC0", "endpoint": ep}]},
            "placement_verification": "runtime_verified",
            "deployment": {"state": "HEALTHY"},
        }

        def fail_probe(*_args, **_kwargs):
            raise AssertionError("protected probe must be skipped")

        for _ in range(3):
            rows = watchdog.build_workers_status(
                [{"name": "pc", "endpoint": ep}],
                port_open=fail_probe,
                list_devices=fail_probe,
                llama=llama,
            )
            self.assertEqual(rows[0]["state"], watchdog.READY)
            self.assertEqual(rows[0]["last_ok"], real_last_ok)
            self.assertEqual(rows[0]["membership"], worker_states.ACTIVE_WORKER)
            self.assertTrue(rows[0]["serving"])


if __name__ == "__main__":
    unittest.main()
