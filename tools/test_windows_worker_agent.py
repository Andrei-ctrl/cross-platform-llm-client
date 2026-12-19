import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import windows_worker_agent as agent

_DASHBOARD = Path(__file__).resolve().parent.parent / "cluster-dashboard"
if str(_DASHBOARD) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD))
from worker_registry import WorkerRegistry  # noqa: E402


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.payload


class WorkerAgentTests(unittest.TestCase):
    def config(self, pause_file=None):
        return agent.AgentConfig("http://linux:8787", "desktop", "192.168.1.3:50052", "100.96.224.9:50052", "192.168.1.3:50052", pause_file=pause_file)

    def test_register_heartbeat_metrics_use_token(self):
        requests = []
        responses = iter([{"registration_token": "secret"}, {"ok": True}, {"ok": True}])

        def opener(request, timeout):
            requests.append(json.loads(request.data.decode()))
            return FakeResponse(next(responses))

        client = agent.WorkerApiClient(self.config(), opener=opener)
        client.register()
        client.heartbeat("ready")
        client.metrics({"cpu_percent": 1})
        self.assertEqual(client.token, "secret")
        self.assertEqual(requests[1]["registration_token"], "secret")
        self.assertEqual(requests[2]["metrics"]["cpu_percent"], 1)

    def test_pause_file_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            pause = Path(directory) / "pause"
            pause.touch()
            metrics = agent.collect_metrics(self.config(pause))
        self.assertTrue(metrics["paused"])
        self.assertEqual(metrics["memory_reserve_mib"], 4096)
        for key, value in metrics.items():
            self.assertIsInstance(value, (int, float), key)
            self.assertNotIsInstance(value, bool, key)

    def test_collect_metrics_reports_total_available_reserve_when_mocked(self):
        config = agent.AgentConfig(
            "http://linux:8787",
            "desktop",
            "192.168.1.3:50052",
            "100.96.224.9:50052",
            "192.168.1.3:50052",
            reserve_ram_gib=2.5,
        )
        with (
            mock.patch.object(agent, "available_memory_mib", return_value=7000),
            mock.patch.object(agent, "total_memory_mib", return_value=16384),
            mock.patch.object(agent.os, "cpu_count", return_value=16),
        ):
            metrics = agent.collect_metrics(config)
        self.assertEqual(metrics["memory_available_mib"], 7000)
        self.assertEqual(metrics["memory_total_mib"], 16384)
        self.assertEqual(metrics["memory_reserve_mib"], 2560)
        self.assertEqual(metrics["cpu_count"], 16)
        self.assertEqual(metrics["paused"], 0)
        for key, value in metrics.items():
            self.assertIsInstance(value, (int, float), key)
            self.assertNotIsInstance(value, bool, key)

    def test_collect_metrics_omits_unknown_windows_values(self):
        config = self.config()
        with (
            mock.patch.object(agent, "available_memory_mib", return_value=None),
            mock.patch.object(agent, "total_memory_mib", return_value=None),
            mock.patch.object(agent.os, "cpu_count", return_value=None),
        ):
            metrics = agent.collect_metrics(config)
        self.assertEqual(metrics["memory_reserve_mib"], 4096)
        self.assertIn("paused", metrics)
        self.assertNotIn("memory_available_mib", metrics)
        self.assertNotIn("memory_total_mib", metrics)
        self.assertNotIn("cpu_count", metrics)
        for key, value in metrics.items():
            self.assertIsInstance(value, (int, float), key)
            self.assertNotIsInstance(value, bool, key)

    def test_collected_metrics_are_accepted_by_worker_registry(self):
        config = self.config()
        registry = WorkerRegistry()
        token = registry.register(
            {
                "device_id": config.device_id,
                "platform": "windows",
                "endpoints": {"lan": config.lan_endpoint},
            }
        )["registration_token"]
        row = registry.metrics(
            config.device_id, agent.collect_metrics(config), token=token
        )
        self.assertIn("memory_reserve_mib", row["metrics"])
        self.assertIn("paused", row["metrics"])

    def test_dry_run_has_no_network_dependency(self):
        config = self.config()
        payload = {"config": config.__dict__, "metrics": agent.collect_metrics(config)}
        self.assertEqual(payload["config"]["device_id"], "desktop")

    def test_token_file_survives_agent_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            token_file = Path(directory) / "worker.token"
            responses = iter([{"registration_token": "persisted"}, {"ok": True}])
            requests = []

            def opener(request, timeout):
                requests.append(json.loads(request.data.decode()))
                return FakeResponse(next(responses))

            first = agent.WorkerApiClient(self.config(), opener=opener)
            first.config = agent.AgentConfig(**{**first.config.__dict__, "token_file": token_file})
            first.register()
            self.assertEqual(token_file.read_text(encoding="utf-8").strip(), "persisted")

            second_config = agent.AgentConfig(**{**self.config().__dict__, "token_file": token_file})
            second = agent.WorkerApiClient(second_config, opener=opener)
            self.assertEqual(second.token, "persisted")
            second.register()
            self.assertEqual(requests[1]["registration_token"], "persisted")


if __name__ == "__main__":
    unittest.main()
