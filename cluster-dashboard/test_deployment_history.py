import json
import os
import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import deployment_history as dh


class DeploymentHistoryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "nested" / "deployments.sqlite3"
        self.history = dh.DeploymentHistory(self.db_path)

    def assertIsoUtc(self, value):
        self.assertIsInstance(value, str)
        self.assertTrue(value.endswith("Z"))
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        self.assertIsNotNone(parsed.tzinfo)

    def test_start_is_lazy_and_returns_stable_record_keys(self):
        self.assertFalse(self.db_path.parent.exists())
        self.assertEqual(self.history.recent(), [])
        self.assertFalse(self.db_path.parent.exists())

        record = self.history.start(
            "req-1",
            model="stories15M",
            mode="fastest",
            ctx=2048,
            fingerprint="fp-abc",
            started_at=100.0,
        )
        self.assertIsInstance(record, dict)
        self.assertEqual(
            set(record),
            {
                "request_id",
                "model",
                "mode",
                "ctx",
                "fingerprint",
                "status",
                "stage",
                "message",
                "error",
                "hint",
                "placement_verification",
                "worker",
                "profile",
                "layers",
                "started_at",
                "updated_at",
                "finished_at",
                "created_at",
            },
        )
        self.assertEqual(record["request_id"], "req-1")
        self.assertEqual(record["model"], "stories15M")
        self.assertEqual(record["mode"], "fastest")
        self.assertEqual(record["ctx"], 2048)
        self.assertEqual(record["fingerprint"], "fp-abc")
        self.assertEqual(record["status"], "queued")
        self.assertEqual(record["stage"], "QUEUED")
        self.assertIsNone(record["finished_at"])
        for key in ("started_at", "updated_at", "created_at"):
            self.assertIsoUtc(record[key])
        json.dumps(record)

    def test_persistence_update_finish_and_extra_metadata(self):
        started = self.history.start(
            "req-2", model="qwen", mode="balanced", ctx=4096, fingerprint="fp"
        )
        updated = self.history.update(
            "req-2",
            status="loading",
            stage="TRANSFERRING_WEIGHTS",
            message="transferring shards",
            worker="RPC0",
            profile={"name": "core", "phase": "load"},
            layers=[1, 5],
            placement_verification={"verification": "pending"},
            extra={"canary": {"ok": True}, "attempt": 1},
        )
        self.assertEqual(updated["status"], "loading")
        self.assertEqual(updated["stage"], "TRANSFERRING_WEIGHTS")
        self.assertEqual(updated["message"], "transferring shards")
        self.assertEqual(updated["worker"], "RPC0")
        self.assertEqual(updated["profile"], {"name": "core", "phase": "load"})
        self.assertEqual(updated["layers"], [1, 5])
        self.assertEqual(
            updated["placement_verification"], {"verification": "pending"}
        )
        self.assertEqual(updated["extra"], {"canary": {"ok": True}, "attempt": 1})

        # Extra metadata merges incrementally rather than dropping earlier keys.
        merged = self.history.update("req-2", extra={"attempt": 2, "note": "fine"})
        self.assertEqual(
            merged["extra"],
            {"canary": {"ok": True}, "attempt": 2, "note": "fine"},
        )

        finished = self.history.finish(
            "req-2",
            "completed",
            message="model ready",
            placement_verification="runtime_verified",
            extra={"completion_tokens": 2},
        )
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["stage"], "READY")
        self.assertEqual(finished["message"], "model ready")
        self.assertEqual(finished["placement_verification"], "runtime_verified")
        self.assertEqual(finished["extra"]["completion_tokens"], 2)
        self.assertEqual(finished["finished_at"], finished["updated_at"])
        self.assertIsoUtc(finished["finished_at"])
        self.assertEqual(finished["started_at"], started["started_at"])

        reopened = dh.DeploymentHistory(self.db_path)
        fetched = reopened.get("req-2")
        self.assertEqual(fetched, finished)
        self.assertEqual(reopened.recent(10), [finished])
        self.assertIsNone(reopened.get("missing"))

    def test_update_rejects_unknown_fields_and_missing_record_is_created(self):
        with self.assertRaises(ValueError):
            self.history.update("req-x", bogus="nope")
        with self.assertRaises(ValueError):
            self.history.update("req-x", extra="not-a-mapping")
        with self.assertRaises(ValueError):
            self.history.update("req-x", extra_json="{not json")
        with self.assertRaises(ValueError):
            self.history.update("req-x", ctx="not-an-int")
        with self.assertRaises(ValueError):
            self.history.update("  ", status="running")
        self.assertEqual(self.history.recent(), [])

        created = self.history.update("req-new", status="running", message="hi")
        self.assertEqual(created["request_id"], "req-new")
        self.assertEqual(created["status"], "running")
        self.assertEqual(created["message"], "hi")
        self.assertEqual(created["stage"], "QUEUED")
        self.assertIsNotNone(created["started_at"])
        self.assertIsNotNone(created["created_at"])

    def test_finish_terminal_stage_mapping_and_timestamps(self):
        cases = [
            ("completed", "READY"),
            ("ready", "READY"),
            ("failed", "FAILED"),
            ("error", "FAILED"),
            ("cancelled", "CANCELLED"),
            ("canceled", "CANCELLED"),
        ]
        for index, (status, stage) in enumerate(cases):
            rid = f"req-finish-{index}"
            self.history.start(rid, model="m", started_at=100.0 + index)
            record = self.history.finish(
                rid,
                status,
                error="boom" if stage == "FAILED" else None,
                hint="retry" if stage == "FAILED" else None,
                finished_at=200.5 + index,
            )
            self.assertEqual(record["status"], status)
            self.assertEqual(record["stage"], stage)
            self.assertEqual(record["updated_at"], record["finished_at"])
            parsed = datetime.fromisoformat(
                record["finished_at"].replace("Z", "+00:00")
            )
            self.assertAlmostEqual(parsed.timestamp(), 200.5 + index, places=3)
            if stage == "FAILED":
                self.assertEqual(record["error"], "boom")
                self.assertEqual(record["hint"], "retry")

        missing = self.history.finish("req-missing", "completed")
        self.assertEqual(missing["stage"], "READY")
        self.assertEqual(missing["status"], "completed")

    def test_recent_order_limit_clamping_and_restart_reset(self):
        self.history.start("old", model="m", started_at=100.0)
        self.history.start("middle", model="m", started_at=200.0)
        self.history.start("new", model="m", started_at=300.0)
        self.history.start("tie-a", model="m", started_at=200.0)
        self.history.start("tie-b", model="m", started_at=200.0)

        ordered = [item["request_id"] for item in self.history.recent(10)]
        self.assertEqual(ordered, ["new", "tie-b", "tie-a", "middle", "old"])
        self.assertEqual(
            [item["request_id"] for item in self.history.recent(2)],
            ["new", "tie-b"],
        )
        self.assertEqual(len(self.history.recent(0)), 1)
        self.assertEqual(len(self.history.recent(9999)), 5)

        first = self.history.get("new")
        self.history.finish("new", "failed", error="boom", message="bad")
        restarted = self.history.start(
            "new", model="m2", mode="balanced", ctx=1024, started_at=400.0
        )
        self.assertEqual(restarted["status"], "queued")
        self.assertEqual(restarted["stage"], "QUEUED")
        self.assertEqual(restarted["model"], "m2")
        self.assertIsNone(restarted["message"])
        self.assertIsNone(restarted["error"])
        self.assertIsNone(restarted["finished_at"])
        self.assertEqual(restarted["created_at"], first["created_at"])
        self.assertEqual(self.history.recent(1)[0]["request_id"], "new")

    def test_timestamp_accepts_iso_and_numeric_strings(self):
        history = dh.DeploymentHistory(self.tmp / "ts.sqlite3")
        record = history.start(
            "req-ts", model="m", started_at="2026-01-02T03:04:05Z"
        )
        parsed = datetime.fromisoformat(
            record["started_at"].replace("Z", "+00:00")
        )
        self.assertEqual(parsed.year, 2026)
        updated = history.update("req-ts", updated_at="2026-01-02T03:04:06+00:00")
        self.assertEqual(updated["updated_at"], "2026-01-02T03:04:06.000000Z")
        with self.assertRaises(ValueError):
            history.update("req-ts", finished_at="not-a-timestamp")

    def test_thread_safety_basic_parallel_lifecycle(self):
        errors = []

        def worker(index):
            rid = f"req-thread-{index}"
            try:
                self.history.start(rid, model=f"m-{index}", started_at=1000.0 + index)
                self.history.update(rid, status="loading", stage="CONNECTING_WORKERS")
                self.history.finish(rid, "completed", message="ok")
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(index,)) for index in range(12)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        self.assertEqual(errors, [])
        records = self.history.recent(100)
        self.assertEqual(len(records), 12)
        self.assertEqual(
            {record["request_id"] for record in records},
            {f"req-thread-{index}" for index in range(12)},
        )
        self.assertTrue(all(record["stage"] == "READY" for record in records))

    def test_corrupt_database_reads_degrade_but_writes_fail_closed(self):
        corrupt_path = self.tmp / "corrupt.sqlite3"
        corrupt_path.write_bytes(b"this is definitely not a sqlite database")
        history = dh.DeploymentHistory(corrupt_path)
        with self.assertLogs("deployment_history", level="WARNING"):
            self.assertEqual(history.recent(), [])
        with self.assertLogs("deployment_history", level="WARNING"):
            self.assertIsNone(history.get("req-1"))
        with self.assertRaises(Exception):
            history.start("req-1", model="m")
        with self.assertRaises(Exception):
            history.update("req-1", status="running")
        with self.assertRaises(Exception):
            history.finish("req-1", "completed")

    def test_unavailable_path_reads_are_empty_and_writes_raise(self):
        blocked = self.tmp / "blocked"
        blocked.write_text("file, not directory", encoding="utf-8")
        bad_path = blocked / "deployments.sqlite3"
        history = dh.DeploymentHistory(bad_path)
        self.assertEqual(history.recent(), [])
        self.assertIsNone(history.get("req-1"))
        with self.assertRaises(Exception):
            history.start("req-1", model="m")

    def test_mark_interrupted_fails_only_queued_or_running_records(self):
        self.history.start("req-queued", model="a")
        self.history.start("req-running", model="b")
        self.history.update("req-running", status="running", stage="PLANNING_ALLOCATION")
        self.history.start("req-done", model="c")
        self.history.finish("req-done", "completed", message="ready")

        changed = self.history.mark_interrupted(now=1234.0)

        self.assertEqual(changed, 2)
        self.assertEqual(self.history.get("req-queued")["status"], "failed")
        self.assertEqual(self.history.get("req-queued")["stage"], "FAILED")
        self.assertIn("restarted", self.history.get("req-queued")["error"])
        self.assertIsNotNone(self.history.get("req-queued")["finished_at"])
        self.assertEqual(self.history.get("req-running")["status"], "failed")
        self.assertEqual(self.history.get("req-running")["stage"], "FAILED")
        self.assertEqual(self.history.get("req-done")["status"], "completed")
        self.assertEqual(self.history.mark_interrupted(now=1235.0), 0)

    def test_env_default_path_is_resolved_without_creating_data(self):
        env_path = self.tmp / "env-history" / "deployments.sqlite3"
        with mock.patch.dict(os.environ, {"DEPLOYMENT_HISTORY_PATH": str(env_path)}):
            history = dh.DeploymentHistory()
            self.assertEqual(history.path, env_path)
            self.assertEqual(history.recent(), [])
            self.assertFalse(env_path.exists())
            self.assertFalse(env_path.parent.exists())
            history.start("req-env", model="m")
            self.assertTrue(env_path.exists())
        with mock.patch.dict(os.environ, {"DEPLOYMENT_HISTORY_PATH": ""}):
            default_history = dh.DeploymentHistory()
            self.assertEqual(
                default_history.path,
                Path(dh.__file__).resolve().parent
                / "data"
                / "deployments.sqlite3",
            )


if __name__ == "__main__":
    unittest.main()
