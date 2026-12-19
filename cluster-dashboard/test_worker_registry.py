import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from worker_registry import WorkerRegistry


class WorkerRegistryTests(unittest.TestCase):
    def _payload(self):
        return {
            "device_id": "galaxy-s23",
            "platform": "android",
            "endpoints": {"lan": "192.168.1.16:50052", "tailscale": "100.87.95.74:50052"},
            "capabilities": {"rpc": True, "backends": ["Vulkan"]},
        }

    def test_register_is_idempotent_across_endpoints(self):
        registry = WorkerRegistry()
        first = registry.register(self._payload())
        second = registry.register({**self._payload(), "registration_token": first["registration_token"], "endpoints": {"lan": "192.168.1.16:50052"}})
        self.assertEqual(first["device_id"], second["device_id"])
        self.assertEqual(len(registry.snapshot()), 1)
        self.assertEqual(second["endpoints"]["tailscale"], "100.87.95.74:50052")
        self.assertNotIn("token_hash", registry.snapshot()[0])
        self.assertTrue(registry.snapshot()[0]["authenticated"])
        self.assertEqual(registry.snapshot()[0]["binding"], "registration_token")

    def test_heartbeat_and_metrics_do_not_qualify_inference(self):
        registry = WorkerRegistry()
        registered = registry.register(self._payload())
        token = registered["registration_token"]
        row = registry.heartbeat("galaxy-s23", token=token, observed_at=100.0)
        row = registry.metrics("galaxy-s23", {"memory_available_mib": 4096}, token=token, observed_at=101.0)
        self.assertEqual(row["agent_state"], "ready")
        self.assertNotIn("membership", row)
        self.assertEqual(row["metrics"]["memory_available_mib"], 4096)

    def test_stale_expiry_is_explicit(self):
        registry = WorkerRegistry(heartbeat_ttl_s=10)
        token = registry.register(self._payload())["registration_token"]
        registry.heartbeat("galaxy-s23", token=token, observed_at=100.0)
        self.assertEqual(registry.expire_stale(now=105.0), [])
        expired = registry.expire_stale(now=111.0)
        self.assertEqual(expired[0]["agent_state"], "stale")

    def test_persistence_is_atomic_and_reloadable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workers.json"
            registry = WorkerRegistry(path)
            registered = registry.register(self._payload())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 1)
            reloaded = WorkerRegistry(path)
            self.assertEqual(reloaded.snapshot()[0]["device_id"], "galaxy-s23")
            self.assertTrue(reloaded.authenticate("galaxy-s23", registered["registration_token"]))

    def test_invalid_token_is_rejected(self):
        registry = WorkerRegistry()
        registry.register(self._payload())
        with self.assertRaises(PermissionError):
            registry.heartbeat("galaxy-s23", token="wrong")

    def test_future_observed_at_is_rejected(self):
        registry = WorkerRegistry(heartbeat_ttl_s=10)
        token = registry.register(self._payload())["registration_token"]
        with mock.patch("worker_registry._now", return_value=1000.0):
            with self.assertRaises(ValueError):
                registry.heartbeat("galaxy-s23", token=token, observed_at=1031.0)
            with self.assertRaises(ValueError):
                registry.metrics(
                    "galaxy-s23",
                    {"cpu_percent": 12},
                    token=token,
                    observed_at=1031.0,
                )
            # Small clock skew inside the tolerance is accepted.
            row = registry.metrics(
                "galaxy-s23",
                {"cpu_percent": 12},
                token=token,
                observed_at=1029.0,
            )
            self.assertEqual(row["metrics_observed_at"], 1029.0)

    def test_invalid_metric_values_are_rejected(self):
        registry = WorkerRegistry(heartbeat_ttl_s=10)
        token = registry.register(self._payload())["registration_token"]
        with mock.patch("worker_registry._now", return_value=1000.0):
            registry.metrics(
                "galaxy-s23",
                {"memory_available_mib": 4096},
                token=token,
                observed_at=1000.0,
            )
            invalid_values = (
                float("nan"),
                float("inf"),
                float("-inf"),
                -1,
                True,
                "12",
                None,
            )
            for value in invalid_values:
                with self.subTest(value=value):
                    with self.assertRaises(ValueError):
                        registry.metrics(
                            "galaxy-s23",
                            {"memory_available_mib": value},
                            token=token,
                            observed_at=1000.0,
                        )
            row = registry.snapshot(now=1000.0)[0]
            self.assertEqual(row["metrics"]["memory_available_mib"], 4096)

    def test_stale_metrics_are_not_refreshed_by_fresh_heartbeat(self):
        registry = WorkerRegistry(heartbeat_ttl_s=10)
        with mock.patch("worker_registry._now", return_value=100.0):
            token = registry.register(self._payload())["registration_token"]
            registry.heartbeat("galaxy-s23", token=token, observed_at=100.0)
            metrics_row = registry.metrics(
                "galaxy-s23",
                {"memory_available_mib": 4096},
                token=token,
                observed_at=100.0,
            )
            self.assertFalse(metrics_row["metrics_stale"])
            self.assertEqual(metrics_row["metrics_observed_at"], 100.0)
            self.assertEqual(metrics_row["metrics_received_at"], 100.0)

        with mock.patch("worker_registry._now", return_value=105.0):
            fresh = registry.heartbeat("galaxy-s23", token=token, observed_at=105.0)
            self.assertFalse(fresh["metrics_stale"])

        with mock.patch("worker_registry._now", return_value=120.0):
            beating = registry.heartbeat("galaxy-s23", token=token, observed_at=120.0)
            self.assertFalse(beating["stale"])
            self.assertEqual(beating["agent_state"], "ready")
            self.assertTrue(beating["metrics_stale"])
            self.assertEqual(beating["metrics_observed_at"], 100.0)
            self.assertEqual(beating["metrics_received_at"], 100.0)
            self.assertEqual(registry.expire_stale(now=120.0), [])
            snapshot = registry.snapshot(now=120.0)[0]
            self.assertFalse(snapshot["stale"])
            self.assertTrue(snapshot["metrics_stale"])
            self.assertEqual(snapshot["metrics"]["memory_available_mib"], 4096)

    def test_persisted_metrics_and_freshness_survive_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workers.json"
            with mock.patch("worker_registry._now", return_value=100.0):
                registry = WorkerRegistry(path, heartbeat_ttl_s=10)
                token = registry.register(self._payload())["registration_token"]
                registry.heartbeat("galaxy-s23", token=token, observed_at=100.0)
                registry.metrics(
                    "galaxy-s23",
                    {"memory_available_mib": 4096},
                    token=token,
                    observed_at=100.0,
                )
                payload = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(payload["schema_version"], 1)
                persisted = payload["workers"][0]
                self.assertEqual(persisted["metrics_observed_at"], 100.0)
                self.assertEqual(persisted["metrics_received_at"], 100.0)

                reloaded = WorkerRegistry(path, heartbeat_ttl_s=10)
                self.assertTrue(reloaded.authenticate("galaxy-s23", token))
                snapshot = reloaded.snapshot(now=100.0)[0]
                self.assertEqual(snapshot["metrics"]["memory_available_mib"], 4096)
                self.assertEqual(snapshot["metrics_observed_at"], 100.0)
                self.assertEqual(snapshot["metrics_received_at"], 100.0)
                self.assertFalse(snapshot["metrics_stale"])
                self.assertEqual(reloaded.expire_stale(now=111.0)[0]["agent_state"], "stale")
                self.assertTrue(reloaded.snapshot(now=111.0)[0]["metrics_stale"])


if __name__ == "__main__":
    unittest.main()
