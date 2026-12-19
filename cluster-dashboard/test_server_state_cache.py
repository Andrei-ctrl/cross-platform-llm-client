import unittest
from unittest import mock

import server


class StateCacheMetadataTests(unittest.TestCase):
    def setUp(self):
        self.original = {
            "state": server._cache.get("state"),
            "state_at": server._cache.get("state_at"),
            "state_refresh_error": server._cache.get("state_refresh_error"),
        }
        server._cache["state"] = {"llama": {"running": True}}
        server._cache["state_at"] = 100.0
        server._cache["state_refresh_error"] = None

    def tearDown(self):
        for key, value in self.original.items():
            server._cache[key] = value

    def test_snapshot_includes_age_and_freshness_fields(self):
        with mock.patch("server.time.time", return_value=100.5):
            snapshot = server._state_snapshot(server._cache["state"])

        self.assertEqual(snapshot["snapshot_timestamp"], "1970-01-01T00:01:40Z")
        self.assertEqual(snapshot["snapshot_age_ms"], 500.0)
        self.assertFalse(snapshot["telemetry_stale"])
        self.assertEqual(snapshot["telemetry"]["snapshot_age_ms"], 500.0)
        self.assertIn("llama", snapshot)

    def test_expired_snapshot_is_explicitly_stale(self):
        with mock.patch("server.time.time", return_value=103.0):
            snapshot = server._state_snapshot(server._cache["state"])

        self.assertTrue(snapshot["telemetry_stale"])
        self.assertTrue(snapshot["telemetry"]["stale"])

    def test_refresh_error_is_exposed_while_last_snapshot_survives(self):
        server._cache["state_refresh_error"] = "TimeoutError: worker probe timed out"
        with mock.patch("server.time.time", return_value=100.2):
            snapshot = server._state_snapshot(server._cache["state"])

        self.assertTrue(snapshot["telemetry_stale"])
        self.assertEqual(
            snapshot["last_refresh_error"], "TimeoutError: worker probe timed out"
        )

    def test_background_refresh_failure_keeps_cached_state(self):
        with mock.patch.object(server, "build_state", side_effect=RuntimeError("offline")):
            server._refresh_state_background()

        self.assertEqual(server._cache["state"], {"llama": {"running": True}})
        self.assertIn("RuntimeError: offline", server._cache["state_refresh_error"])
        self.assertFalse(server._state_refreshing)

    def test_cold_start_uses_core_snapshot_and_schedules_full_refresh(self):
        original = {
            "state": server._cache.get("state"),
            "state_at": server._cache.get("state_at"),
            "state_refresh_error": server._cache.get("state_refresh_error"),
        }
        try:
            server._cache["state"] = None
            server._cache["state_at"] = 0.0
            server._cache["state_refresh_error"] = None
            with (
                mock.patch.object(server, "build_state", return_value={"machines": []}) as build,
                mock.patch.object(server, "llama_status", return_value={"running": False}),
                mock.patch.object(server, "_schedule_state_refresh") as schedule,
            ):
                snapshot = server.current_state()
            build.assert_called_once_with(refresh_scope="core")
            schedule.assert_called_once_with()
            self.assertEqual(snapshot["machines"], [])
        finally:
            for key, value in original.items():
                server._cache[key] = value

    def test_running_job_keeps_cached_snapshot_without_blocking_probe(self):
        original_job = dict(server._job)
        original_state = server._cache.get("state")
        try:
            server._job.update(running=True, action="llama_load", model="fixture", message="Working")
            server._cache["state"] = {"machines": [{"name": "cached"}]}
            with (
                mock.patch.object(server, "build_state", side_effect=AssertionError("probe")),
                mock.patch.object(server, "llama_server_healthy", return_value=False),
            ):
                snapshot = server.current_state()
            self.assertEqual(snapshot["machines"][0]["name"], "cached")
            self.assertTrue(snapshot["job"]["running"])
            self.assertNotIn("llama", snapshot)
        finally:
            server._job.clear()
            server._job.update(original_job)
            server._cache["state"] = original_state

    def test_healthy_requested_model_completes_stale_load_job(self):
        original_job = dict(server._job)
        original_state = server._cache.get("state")
        try:
            server._job.update(
                running=True,
                action="llama_load",
                model="stories15M-q4_0",
                message="Working",
            )
            server._cache["state"] = {"machines": []}
            response = mock.MagicMock()
            response.read.return_value = b'{"data":[{"id":"stories15M-q4_0"}]}'
            response.__enter__.return_value = response
            with (
                mock.patch.object(server, "llama_server_healthy", return_value=True),
                mock.patch.object(server.urllib.request, "urlopen", return_value=response),
            ):
                snapshot = server.current_state()
            self.assertFalse(snapshot["job"]["running"])
            self.assertTrue(snapshot["job"]["ok"])
            self.assertIn("ready", snapshot["job"]["message"])
        finally:
            server._job.clear()
            server._job.update(original_job)
            server._cache["state"] = original_state


if __name__ == "__main__":
    unittest.main()
