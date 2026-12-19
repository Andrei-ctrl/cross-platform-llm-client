import time
import unittest
from unittest import mock

import server


class StateRefreshLivenessTests(unittest.TestCase):
    def setUp(self):
        self.original_state = server._cache.get("state")
        self.original_at = server._cache.get("state_at")
        self.original_error = server._cache.get("state_refresh_error")
        self.original_refreshing = server._state_refreshing
        self.original_started = server._cache.get("state_refresh_started_at")
        self.original_job = dict(server._job)
        server._job.clear()
        server._job.update(running=False, action="", ok=None, message="", model="")

    def tearDown(self):
        server._cache["state"] = self.original_state
        server._cache["state_at"] = self.original_at
        server._cache["state_refresh_error"] = self.original_error
        server._state_refreshing = self.original_refreshing
        server._cache["state_refresh_started_at"] = self.original_started
        server._job.clear()
        server._job.update(self.original_job)

    def test_cached_snapshot_overlays_live_llama_control_plane(self):
        server._cache["state"] = {"machines": [], "llama": {"running": False, "model": None}}
        server._cache["state_at"] = time.time()
        server._state_refreshing = False
        with mock.patch.object(
            server, "llama_status", return_value={"running": True, "ready": True, "healthy": True, "model": "stories15M Q4_0"}
        ):
            snapshot = server.current_state()
        self.assertTrue(snapshot["llama"]["running"])
        self.assertEqual(snapshot["llama"]["model"], "stories15M Q4_0")

    def test_timed_out_refresh_schedules_a_fresh_generation(self):
        server._cache["state"] = {"machines": [], "llama": {"running": False}}
        server._cache["state_at"] = 0.0
        server._state_refreshing = True
        server._cache["state_refresh_started_at"] = time.time() - server.STATE_REFRESH_TIMEOUT - 5.0
        with (
            mock.patch.object(server, "llama_status", return_value={"running": True, "model": "live"}),
            mock.patch.object(server, "_schedule_state_refresh") as schedule,
        ):
            snapshot = server.current_state()
        schedule.assert_called_once_with()
        self.assertTrue(snapshot["llama"]["running"])

    def test_refresh_builds_without_holding_state_lock(self):
        server._cache["state"] = {"machines": []}
        server._cache["state_at"] = 0.0
        server._state_refreshing = True
        server._cache["state_refresh_started_at"] = time.time()

        def fake_build_state():
            # A replacement generation must be able to run build_state while
            # an older generation is still marked refreshing.
            acquired = server._state_lock.acquire(blocking=False)
            self.assertTrue(acquired)
            if acquired:
                server._state_lock.release()
            return {"machines": [{"name": "fresh"}]}

        with mock.patch.object(server, "build_state", side_effect=fake_build_state):
            server._refresh_state_background(generation=server._state_refresh_generation)
        self.assertEqual(server._cache["state"]["machines"][0]["name"], "fresh")
        self.assertFalse(server._state_refreshing)

    def test_schedule_replaces_stuck_refresh_generation(self):
        server._state_refreshing = True
        server._cache["state_refresh_started_at"] = time.time() - server.STATE_REFRESH_TIMEOUT - 5.0
        original_generation = server._state_refresh_generation
        try:
            with mock.patch.object(server.threading, "Thread") as thread_cls:
                server._schedule_state_refresh()
            self.assertEqual(server._state_refresh_generation, original_generation + 1)
            self.assertIn("time budget", server._cache["state_refresh_error"])
            thread_cls.assert_called_once()
            self.assertEqual(thread_cls.call_args.kwargs["name"], "state-refresh")
            self.assertEqual(
                thread_cls.call_args.kwargs["args"], (server._state_refresh_generation,)
            )
        finally:
            server._state_refresh_generation = original_generation


if __name__ == "__main__":
    unittest.main()
