import json
import unittest
from pathlib import Path
from unittest import mock

import distributed
import server
import watchdog
import worker_states


class RuntimeVersionFallbackTests(unittest.TestCase):
    def test_props_build_info_is_used_when_version_endpoint_is_404(self):
        class Response:
            def __init__(self, payload):
                self.payload = payload

            def read(self, _limit=-1):
                return json.dumps(self.payload).encode()

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def urlopen(url, timeout=0):
            if url.endswith("/version"):
                raise server.urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return Response({"build_info": "b13501-76559a2ae"})

        server._RUNTIME_VERSION_CACHE.clear()
        status = {
            "running": True,
            "healthy": True,
            "orphan": False,
            "url": "http://127.0.0.1:8080",
            "pid": 4242,
        }
        with mock.patch.object(server.urllib.request, "urlopen", side_effect=urlopen):
            version, error = server._llama_runtime_version(status)
        self.assertEqual(version, "b13501-76559a2ae")
        self.assertIsNone(error)


class ActualAllocationRetentionTests(unittest.TestCase):
    def test_refresh_does_not_wipe_runtime_log_evidence(self):
        runtime_actual = {
            "tensor_split": "12,29",
            "devices": [{"id": "RPC0", "layers": 12}, {"id": "RPC1", "layers": 29}],
            "source": "runtime_log",
            "device_observed": True,
        }
        with (
            mock.patch.object(distributed, "_actual_allocation", dict(runtime_actual)),
            mock.patch.object(distributed, "_allocation_lines", []),
            mock.patch.object(distributed, "_log_lines", ["server listening"]),
        ):
            result = distributed.refresh_actual_allocation()
            self.assertEqual(result, runtime_actual)
            self.assertEqual(distributed._actual_allocation, runtime_actual)


class WatchdogPlacementOverlayTests(unittest.TestCase):
    def setUp(self):
        watchdog.reset_watchdog_for_tests()

    def tearDown(self):
        watchdog.reset_watchdog_for_tests()

    def test_stale_deployment_failure_does_not_quarantine_verified_placement(self):
        endpoint = "127.0.0.1:50052"
        device = {
            "id": "RPC0",
            "endpoint": endpoint,
            "total_mib": 8000,
            "free_mib": 4000,
        }
        rows = watchdog.build_workers_status(
            [{"name": "pc", "endpoint": endpoint}],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [device],
            llama={
                "running": True,
                "ready": True,
                "healthy": True,
                "rpc": endpoint,
                "placement": {
                    "predicted_devices": [{"id": "RPC0", "endpoint": endpoint}]
                },
                "placement_verification": "runtime_verified",
                "deployment": {
                    "state": "FAILED",
                    "circuit_open": True,
                    "last_error": "post-reload placement verification failed",
                },
            },
        )
        self.assertEqual(rows[0]["state"], watchdog.READY)
        self.assertEqual(rows[0]["membership"], worker_states.ACTIVE_WORKER)
        self.assertTrue(rows[0]["inference_member"])
        self.assertFalse(worker_states.is_quarantined(endpoint))

    def test_previous_member_outside_verified_placement_returns_to_standby(self):
        active_ep = "127.0.0.1:50052"
        old_ep = "192.168.1.3:50052"
        worker_states.note_individually_verified(old_ep, name="pc")
        worker_states.note_jointly_verified(old_ep, name="pc")
        worker_states.mark_inference_qualified(old_ep, name="pc")
        device = {
            "id": "RPC0",
            "endpoint": active_ep,
            "total_mib": 8000,
            "free_mib": 4000,
        }
        rows = watchdog.build_workers_status(
            [{"name": "server", "endpoint": active_ep}],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [device],
            llama={
                "running": True,
                "ready": True,
                "healthy": True,
                "rpc": active_ep,
                "placement": {
                    "predicted_devices": [{"id": "RPC0", "endpoint": active_ep}]
                },
                "placement_verification": "runtime_verified",
                "deployment": {"state": "HEALTHY"},
            },
        )
        self.assertEqual(rows[0]["membership"], worker_states.ACTIVE_WORKER)
        self.assertEqual(worker_states.get_state(old_ep), worker_states.INDIVIDUALLY_VERIFIED)
        self.assertNotIn(old_ep, worker_states.inference_membership())


class StandbyTests(unittest.TestCase):
    def setUp(self):
        worker_states.reset_worker_states_for_tests()

    def tearDown(self):
        worker_states.reset_worker_states_for_tests()

    def test_standby_demotes_member_without_quarantine(self):
        ep = "10.0.0.9:50052"
        worker_states.note_individually_verified(ep)
        worker_states.note_jointly_verified(ep)
        worker_states.mark_inference_qualified(ep)
        row = worker_states.standby(ep, detail="standby: not in active placement")
        self.assertEqual(row["state"], worker_states.INDIVIDUALLY_VERIFIED)
        self.assertEqual(row["detail"], "standby: not in active placement")
        self.assertFalse(worker_states.is_quarantined(ep))
        self.assertEqual(worker_states.inference_membership(), [])


class ActiveCoordinatorProbeTests(unittest.TestCase):
    def test_busy_local_rpc_endpoint_uses_active_membership_devices(self):
        status = {
            "running": True,
            "orphan": False,
            "membership": {
                "endpoints": ["127.0.0.1:50053"],
                "devices": [
                    {"id": "RPC0", "endpoint": "127.0.0.1:50053", "total_mib": 2294, "free_mib": 2229},
                    {"id": "RPC1", "endpoint": "127.0.0.1:50053", "total_mib": 15880, "free_mib": 15880},
                ],
            },
        }
        with (
            mock.patch.object(server, "llama_status", return_value=status),
            mock.patch.object(server, "_probe_rpc_devices_cli") as probe,
        ):
            devices = server._list_rpc_devices("127.0.0.1:50053")
        probe.assert_not_called()
        self.assertEqual([row["endpoint"] for row in devices], ["127.0.0.1:50053", "127.0.0.1:50053"])
        self.assertEqual(devices[0]["total_mib"], 2294)

    def test_core_probe_combines_fresh_remote_and_active_local_devices(self):
        status = {
            "running": True,
            "orphan": False,
            "membership": {
                "endpoints": ["127.0.0.1:50053"],
                "devices": [
                    {"id": "RPC0", "endpoint": "127.0.0.1:50053", "total_mib": 2294, "free_mib": 2229},
                ],
            },
        }
        with (
            mock.patch.object(server, "llama_status", return_value=status),
            mock.patch.object(
                server,
                "_probe_rpc_devices_cli",
                return_value=[
                    {"id": "RPC0", "endpoint": "192.168.1.3:50052", "total_mib": 2047, "free_mib": 1605}
                ],
            ) as probe,
        ):
            devices = server._list_rpc_devices("192.168.1.3:50052,127.0.0.1:50053")
        probe.assert_called_once_with("192.168.1.3:50052", timeout=25)
        self.assertEqual([row["endpoint"] for row in devices], ["192.168.1.3:50052", "127.0.0.1:50053"])
        self.assertEqual([row["id"] for row in devices], ["RPC0", "RPC1"])


class LoadProfileOverrideTests(unittest.TestCase):
    def test_load_profile_override_accepts_known_profiles_only(self):
        self.assertIsNone(server.llama_load_profile({}))
        self.assertEqual(server.llama_load_profile({"profile": "server-only"}), "server-only")
        self.assertEqual(server.llama_load_profile({"profile": "CORE"}), "core")
        with self.assertRaises(ValueError):
            server.llama_load_profile({"profile": "phone-only"})
        with self.assertRaises(ValueError):
            server.llama_load_profile({"profile": 123})


class RoleUiContractTests(unittest.TestCase):
    def test_frontend_uses_verified_placement_not_predicted_share_for_serving(self):
        html = (Path(__file__).resolve().parent / "index.html").read_text(encoding="utf-8")
        self.assertIn("function servingEndpoints(data)", html)
        self.assertIn("verification==='runtime_mismatch'", html)
        self.assertNotIn("if(llama.running&&(state==='COMPUTING'||namedHit||share!=null))", html)
        self.assertIn("return {label:'CANDIDATE',cls:'discovered'};", html)
        self.assertIn("PRIVATELM: ONLINE · NOT RPC", html)


if __name__ == "__main__":
    unittest.main()
