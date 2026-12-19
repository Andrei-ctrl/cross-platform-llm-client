import time
import unittest
from pathlib import Path
from unittest import mock

import server


class MobileTelemetryTests(unittest.TestCase):
    def _peer(self):
        return {
            "name": "galaxy-s10",
            "ip": "192.168.1.17",
            "os": "android",
            "online": True,
            "mobile": True,
        }

    def _mdns(self):
        return {
            "service_name": "PrivateLM SM-G973F._privatelm._tcp.local",
            "ip": "192.168.1.17",
            "worker_id": "worker-s10",
            "model": "SM-G973F",
            "bandwidth_gbps": 20.0,
            "ram_mb": 4561,
            "total_ram_mb": None,
        }

    def test_mdns_available_ram_is_reported_without_inventing_total(self):
        item = {"ram_total": None, "ram_free": None}
        server._apply_mobile_telemetry(item, self._peer(), self._mdns(), [])
        self.assertEqual(item["ram_free"], 4561 * 1024 * 1024)
        self.assertIsNone(item["ram_total"])
        self.assertEqual(item["ram_free_source"], "mdns_txt")
        self.assertEqual(item["memory_source"], "mdns_available")
        self.assertEqual(item["worker_id"], "worker-s10")
        self.assertEqual(item["bandwidth_gbps"], 20.0)
        self.assertEqual(item["mdns"]["ram_available_mib"], 4561)

    def test_fresh_registry_telemetry_supplies_total_and_available(self):
        now = time.time()
        row = {
            "device_id": "galaxy-s10",
            "name": "galaxy-s10",
            "agent_state": "running",
            "stale": False,
            "last_heartbeat_at": now,
            "endpoints": {"lan": "192.168.1.17:50052"},
            "metrics": {
                "memory_total_mib": 7424,
                "memory_available_mib": 4300,
            },
        }
        item = {"ram_total": None, "ram_free": None}
        server._apply_mobile_telemetry(item, self._peer(), self._mdns(), [row])
        self.assertEqual(item["ram_total"], 7424 * 1024 * 1024)
        self.assertEqual(item["ram_free"], 4300 * 1024 * 1024)
        self.assertEqual(item["ram_free_source"], "worker_registry")
        self.assertEqual(item["memory_source"], "worker_registry")

    def test_stale_registry_telemetry_is_ignored(self):
        row = {
            "device_id": "galaxy-s10",
            "agent_state": "stale",
            "stale": True,
            "metrics": {"memory_total_mib": 7424, "memory_available_mib": 1},
        }
        item = {"ram_total": None, "ram_free": None}
        server._apply_mobile_telemetry(item, self._peer(), self._mdns(), [row])
        self.assertEqual(item["ram_free"], 4561 * 1024 * 1024)
        self.assertIsNone(item["ram_total"])

    def test_stale_metrics_are_ignored_even_with_fresh_heartbeat(self):
        row = {
            "device_id": "galaxy-s10",
            "agent_state": "ready",
            "stale": False,
            "metrics_stale": True,
            "metrics": {"memory_total_mib": 7424, "memory_available_mib": 1},
        }
        item = {"ram_total": None, "ram_free": None}
        server._apply_mobile_telemetry(item, self._peer(), self._mdns(), [row])
        self.assertEqual(item["ram_free"], 4561 * 1024 * 1024)
        self.assertIsNone(item["ram_total"])
        self.assertEqual(item["memory_source"], "mdns_available")

    def test_build_state_attaches_mdns_ram_to_mobile_machine(self):
        peers = [self._peer()]
        with (
            mock.patch.object(server, "cluster_peers", return_value=peers),
            mock.patch.object(server, "discover_live_workers", return_value=[]),
            mock.patch.object(server, "mdns_services", return_value=[self._mdns()]),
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
        machine = state["machines"][0]
        self.assertEqual(machine["worker"], "up")
        self.assertEqual(machine["ram_free"], 4561 * 1024 * 1024)
        self.assertIsNone(machine["ram_total"])
        self.assertEqual(machine["memory_source"], "mdns_available")
        self.assertEqual(machine["gpus"][0]["free"], machine["ram_free"])
        self.assertEqual(state["mdns_services"][0]["worker_id"], "worker-s10")
        self.assertEqual(state["memory_total_free_bytes"], 4561 * 1024 * 1024)


class DashboardUiContractTests(unittest.TestCase):
    def setUp(self):
        self.html = (Path(__file__).resolve().parent / "index.html").read_text(encoding="utf-8")

    def test_radio_input_is_not_disabled_without_loaded_model(self):
        self.assertIn("$('chatSend').disabled=chatBusy;", self.html)
        self.assertIn("$('chatInput').disabled=chatBusy;", self.html)
        self.assertNotIn("$('chatInput').disabled=!loadedName", self.html)
        self.assertIn("Load a model in Model Factory before transmitting.", self.html)

    def test_benchmark_history_hides_unmeasured_rows(self):
        self.assertIn("function benchmarkMetricCell", self.html)
        self.assertIn("0 measured · ${unmeasured} load-only", self.html)
        self.assertNotIn("displayNumber(run.ttft_ms)", self.html)
        self.assertNotIn("displayNumber(run.decode_tok_s)", self.html)

    def test_machine_row_shows_available_ram_when_total_is_unknown(self):
        self.assertIn("const freeKnown=", self.html)
        self.assertIn("freeKnown?gb(free)", self.html)
        self.assertIn("total RAM not reported", self.html)


if __name__ == "__main__":
    unittest.main()
