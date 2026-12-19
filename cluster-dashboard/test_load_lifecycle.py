import json
import unittest

import load_lifecycle as ll


class LifecycleTransitionTests(unittest.TestCase):
    def test_stage_list_matches_required_lifecycle(self):
        self.assertEqual(
            ll.STAGES,
            (
                "QUEUED",
                "VALIDATING_MODEL",
                "CHECKING_RESOURCES",
                "PLANNING_ALLOCATION",
                "CONNECTING_WORKERS",
                "ALLOCATING_BUFFERS",
                "TRANSFERRING_WEIGHTS",
                "INITIALIZING_CONTEXT",
                "VERIFYING_PLACEMENT",
                "RUNNING_CANARY",
                "READY",
                "FAILED",
                "CANCELLED",
            ),
        )
        self.assertEqual(
            set(ll.TERMINAL_STAGES), {"READY", "FAILED", "CANCELLED"}
        )

    def test_canonical_transitions_record_timestamps_and_elapsed(self):
        now = [1000.0]
        lifecycle = ll.LoadLifecycle(
            model="qwen", load_id="load-1", clock=lambda: now[0]
        )
        self.assertEqual(lifecycle.stage, ll.STAGE_QUEUED)
        for stage in ll.ACTIVE_STAGES[1:]:
            now[0] += 2.0
            lifecycle.transition(stage, reason=f"enter {stage}")
        now[0] += 3.0
        lifecycle.transition(ll.STAGE_READY)

        self.assertTrue(lifecycle.is_terminal)
        self.assertFalse(lifecycle.active)
        self.assertEqual(lifecycle.stage, ll.STAGE_READY)
        self.assertEqual(lifecycle.finished_at, 1021.0)
        self.assertEqual(len(lifecycle.transitions), len(ll.ACTIVE_STAGES) + 1)
        first = lifecycle.transitions[0]
        self.assertEqual(first["to"], ll.STAGE_QUEUED)
        self.assertEqual(first["at"], 1000.0)
        second = lifecycle.transitions[1]
        self.assertEqual(second["from"], ll.STAGE_QUEUED)
        self.assertEqual(second["to"], ll.STAGE_VALIDATING_MODEL)
        self.assertAlmostEqual(second["elapsed_s"], 2.0)
        self.assertAlmostEqual(second["stage_elapsed_s"], 2.0)
        final = lifecycle.transitions[-1]
        self.assertEqual(final["to"], ll.STAGE_READY)
        self.assertAlmostEqual(final["elapsed_s"], 21.0)
        self.assertAlmostEqual(final["stage_elapsed_s"], 3.0)

        projection = lifecycle.projection()
        self.assertEqual(projection["stage"], "READY")
        self.assertEqual(projection["elapsed_s"], 21.0)
        self.assertEqual(projection["progress"], 1.0)
        self.assertEqual(projection["progress_pct"], 100.0)
        self.assertTrue(projection["terminal"])

    def test_invalid_same_backward_unknown_and_terminal_transitions_raise(self):
        lifecycle = ll.LoadLifecycle(model="m", started_at=0.0, clock=lambda: 1.0)
        with self.assertRaises(ll.InvalidTransitionError):
            lifecycle.transition(ll.STAGE_QUEUED)
        with self.assertRaises(ll.LifecycleError):
            lifecycle.transition("NOT_A_STAGE")
        # Skipping ahead is rejected by default.
        with self.assertRaises(ll.InvalidTransitionError):
            lifecycle.transition(ll.STAGE_CONNECTING_WORKERS)
        # Explicit opt-in permits skipped observations.
        lifecycle.transition(ll.STAGE_CONNECTING_WORKERS, allow_skip=True)
        with self.assertRaises(ll.InvalidTransitionError):
            lifecycle.transition(ll.STAGE_VALIDATING_MODEL)
        lifecycle.request_cancel(now=2.0)
        lifecycle.acknowledge_cancel(now=3.0)
        with self.assertRaises(ll.InvalidTransitionError):
            lifecycle.transition(ll.STAGE_FAILED, now=4.0)

    def test_failure_metadata_is_actionable_and_stage_aware(self):
        lifecycle = ll.LoadLifecycle(model="m", started_at=0.0, clock=lambda: 5.0)
        lifecycle.transition(ll.STAGE_VALIDATING_MODEL, now=1.0)
        lifecycle.transition(ll.STAGE_CHECKING_RESOURCES, now=2.0)
        lifecycle.transition(ll.STAGE_PLANNING_ALLOCATION, now=3.0)
        metadata = lifecycle.fail(
            "no worker satisfies placement requirements",
            details={"workers": 2},
            now=4.0,
        )
        self.assertEqual(lifecycle.stage, ll.STAGE_FAILED)
        self.assertEqual(metadata["category"], "allocation_plan")
        self.assertEqual(metadata["stage"], "PLANNING_ALLOCATION")
        self.assertEqual(metadata["failed_stage"], "PLANNING_ALLOCATION")
        self.assertIn("placement", metadata["hint"].lower())
        self.assertEqual(metadata["actionable"], metadata["hint"])
        self.assertTrue(metadata["retryable"])
        self.assertEqual(metadata["details"], {"workers": 2})
        self.assertEqual(metadata["at"], 4.0)
        projection = lifecycle.projection()
        self.assertEqual(projection["failure"]["message"], metadata["message"])
        json.dumps(projection)

    def test_failure_accepts_explicit_category_hint_and_non_retryable(self):
        lifecycle = ll.LoadLifecycle(model="m", started_at=0.0)
        metadata = lifecycle.fail(
            "model file missing",
            category="model_validation",
            hint="Download the model first.",
            retryable=False,
            code="ENOENT",
            now=1.0,
        )
        self.assertEqual(metadata["category"], "model_validation")
        self.assertEqual(metadata["hint"], "Download the model first.")
        self.assertFalse(metadata["retryable"])
        self.assertEqual(metadata["code"], "ENOENT")


class LifecycleTimeoutTests(unittest.TestCase):
    def test_stage_timeout_detected_and_enforced_with_metadata(self):
        now = [100.0]
        lifecycle = ll.LoadLifecycle(
            model="m",
            clock=lambda: now[0],
            stage_timeouts={"VALIDATING_MODEL": 5.0},
            total_timeout_s=100.0,
        )
        lifecycle.transition(ll.STAGE_VALIDATING_MODEL, now=101.0)
        now[0] = 105.0
        self.assertIsNone(lifecycle.check_timeout())
        self.assertFalse(lifecycle.timed_out())
        now[0] = 106.1
        info = lifecycle.check_timeout()
        self.assertIsNotNone(info)
        self.assertEqual(info["kind"], "stage")
        self.assertEqual(info["stage"], "VALIDATING_MODEL")
        self.assertEqual(info["timeout_s"], 5.0)
        self.assertAlmostEqual(info["elapsed_s"], 5.1)
        self.assertTrue(lifecycle.timed_out())

        enforced = lifecycle.enforce_timeout()
        self.assertEqual(enforced["kind"], "stage")
        self.assertEqual(lifecycle.stage, ll.STAGE_FAILED)
        self.assertEqual(lifecycle.failure["category"], "timeout")
        self.assertIn("VALIDATING_MODEL", lifecycle.failure["message"])
        self.assertIn("timeout", lifecycle.failure["hint"].lower())
        self.assertEqual(lifecycle.failure["details"]["stage"], "VALIDATING_MODEL")
        # Once terminal, timeout checks stop firing.
        now[0] = 9999.0
        self.assertIsNone(lifecycle.check_timeout())
        self.assertIsNone(lifecycle.enforce_timeout())

    def test_total_timeout_is_bounded_across_stages(self):
        now = [50.0]
        lifecycle = ll.LoadLifecycle(
            model="m",
            clock=lambda: now[0],
            stage_timeouts={stage: None for stage in ll.STAGES},
            total_timeout_s=10.0,
        )
        lifecycle.transition(ll.STAGE_VALIDATING_MODEL, now=51.0)
        lifecycle.transition(ll.STAGE_CHECKING_RESOURCES, now=58.0)
        now[0] = 60.0
        info = lifecycle.check_timeout()
        self.assertIsNotNone(info)
        self.assertEqual(info["kind"], "total")
        self.assertEqual(info["timeout_s"], 10.0)
        self.assertEqual(info["overall_elapsed_s"], 10.0)
        self.assertEqual(info["stage"], "CHECKING_RESOURCES")
        lifecycle.enforce_timeout()
        self.assertEqual(lifecycle.stage, ll.STAGE_FAILED)
        self.assertEqual(lifecycle.failure["category"], "timeout")

    def test_disabled_stage_timeout_does_not_trigger(self):
        now = [1.0]
        lifecycle = ll.LoadLifecycle(
            model="m",
            clock=lambda: now[0],
            stage_timeouts={"QUEUED": None},
            total_timeout_s=None,
        )
        now[0] = 10000.0
        self.assertIsNone(lifecycle.check_timeout())
        self.assertFalse(lifecycle.timed_out())


class LifecycleCancellationTests(unittest.TestCase):
    def test_request_cancel_marks_intent_and_acknowledge_reaches_cancelled(self):
        now = [10.0]
        lifecycle = ll.LoadLifecycle(model="m", clock=lambda: now[0])
        lifecycle.transition(ll.STAGE_VALIDATING_MODEL, now=11.0)
        lifecycle.transition(ll.STAGE_CHECKING_RESOURCES, now=12.0)

        now[0] = 13.0
        self.assertTrue(lifecycle.request_cancel(reason="user pressed cancel"))
        self.assertEqual(lifecycle.stage, ll.STAGE_CHECKING_RESOURCES)
        self.assertTrue(lifecycle.cancel_requested)
        self.assertEqual(lifecycle.cancel_requested_at, 13.0)
        self.assertEqual(lifecycle.cancel_reason, "user pressed cancel")
        projection = lifecycle.projection(now=14.0)
        self.assertTrue(projection["cancel_requested"])
        self.assertFalse(projection["terminal"])
        self.assertEqual(projection["stage"], "CHECKING_RESOURCES")

        now[0] = 15.0
        self.assertTrue(lifecycle.acknowledge_cancel())
        self.assertEqual(lifecycle.stage, ll.STAGE_CANCELLED)
        self.assertTrue(lifecycle.is_terminal)
        self.assertEqual(lifecycle.finished_at, 15.0)
        final = lifecycle.projection(now=99.0)
        self.assertEqual(final["stage"], "CANCELLED")
        self.assertEqual(final["elapsed_s"], 5.0)
        self.assertIsNone(final["failure"])
        json.dumps(final)

    def test_cancel_convenience_and_terminal_noop(self):
        lifecycle = ll.LoadLifecycle(model="m", started_at=0.0)
        lifecycle.transition(ll.STAGE_VALIDATING_MODEL, now=1.0)
        self.assertTrue(lifecycle.cancel(now=2.0, reason="abort"))
        self.assertEqual(lifecycle.stage, ll.STAGE_CANCELLED)
        self.assertTrue(lifecycle.cancel_requested)
        self.assertEqual(lifecycle.cancel_reason, "abort")
        self.assertFalse(lifecycle.cancel(now=3.0))
        self.assertFalse(lifecycle.request_cancel(now=3.0))
        self.assertFalse(lifecycle.acknowledge_cancel(now=3.0))
        self.assertEqual(lifecycle.finished_at, 2.0)

    def test_cancel_after_ready_is_ignored(self):
        lifecycle = ll.LoadLifecycle(model="m", started_at=0.0)
        lifecycle.transition(ll.STAGE_READY, now=1.0, allow_skip=True)
        self.assertFalse(lifecycle.request_cancel(now=2.0))
        self.assertFalse(lifecycle.cancel(now=2.0))
        self.assertEqual(lifecycle.stage, ll.STAGE_READY)
        self.assertFalse(lifecycle.cancel_requested)

    def test_direct_cancel_transition_records_request(self):
        lifecycle = ll.LoadLifecycle(model="m", started_at=0.0)
        lifecycle.transition(
            ll.STAGE_CANCELLED, now=1.0, reason="operator aborted"
        )
        self.assertTrue(lifecycle.cancel_requested)
        self.assertEqual(lifecycle.cancel_requested_at, 1.0)
        self.assertEqual(lifecycle.project()["cancel_reason"], "operator aborted")


class LifecycleProjectionTests(unittest.TestCase):
    def test_projection_is_json_serializable_and_complete(self):
        lifecycle = ll.LoadLifecycle(
            model="qwen2.5",
            load_id="job-9",
            started_at=100.0,
            clock=lambda: 104.0,
            stage_timeouts={"CONNECTING_WORKERS": 12.0},
            total_timeout_s=500.0,
        )
        lifecycle.transition(ll.STAGE_VALIDATING_MODEL, now=101.0)
        lifecycle.transition(ll.STAGE_CHECKING_RESOURCES, now=102.0)
        lifecycle.transition(ll.STAGE_PLANNING_ALLOCATION, now=103.0)
        lifecycle.transition(ll.STAGE_CONNECTING_WORKERS, now=104.0)
        lifecycle.request_cancel(now=105.0, reason="operator")
        projection = lifecycle.to_dict(now=106.0)
        encoded = json.dumps(projection)
        decoded = json.loads(encoded)

        self.assertEqual(decoded["stage"], "CONNECTING_WORKERS")
        self.assertEqual(decoded["model"], "qwen2.5")
        self.assertEqual(decoded["load_id"], "job-9")
        self.assertFalse(decoded["terminal"])
        self.assertTrue(decoded["active"])
        self.assertEqual(decoded["elapsed_s"], 6.0)
        self.assertEqual(decoded["stage_elapsed_s"], 2.0)
        self.assertEqual(decoded["stage_timeout_s"], 12.0)
        self.assertEqual(decoded["total_timeout_s"], 500.0)
        self.assertFalse(decoded["timed_out"])
        self.assertTrue(decoded["cancel_requested"])
        self.assertEqual(decoded["cancel_requested_at"], 105.0)
        self.assertIsNone(decoded["failure"])
        self.assertEqual(len(decoded["transitions"]), 5)
        self.assertTrue(0.0 < decoded["progress"] < 1.0)
        self.assertIsInstance(decoded["transitions"][0]["at"], float)


class LifecycleInferenceTests(unittest.TestCase):
    def test_infer_stage_prefers_explicit_fields_and_synonyms(self):
        self.assertEqual(
            ll.infer_stage(job={"stage": "checking_resources", "running": True}),
            "CHECKING_RESOURCES",
        )
        self.assertEqual(
            ll.infer_stage(llama={"lifecycle_stage": "transferring-weights"}),
            "TRANSFERRING_WEIGHTS",
        )
        self.assertEqual(
            ll.infer_stage(status={"phase": "completed"}),
            "READY",
        )
        self.assertEqual(
            ll.infer_stage(status={"job": {"stage": "RUNNING_CANARY"}}),
            "RUNNING_CANARY",
        )

    def test_infer_stage_from_running_job_messages(self):
        self.assertEqual(
            ll.infer_stage(
                job={"running": True, "action": "llama_load", "message": "Validating GGUF file"}
            ),
            "VALIDATING_MODEL",
        )
        self.assertEqual(
            ll.infer_stage(
                job={
                    "running": True,
                    "action": "llama_load",
                    "message": "Planning allocation for 3 workers",
                }
            ),
            "PLANNING_ALLOCATION",
        )
        self.assertEqual(
            ll.infer_stage(
                job={
                    "running": True,
                    "action": "llama_load",
                    "message": "Connecting workers over RPC",
                }
            ),
            "CONNECTING_WORKERS",
        )
        self.assertEqual(
            ll.infer_stage(job={"running": True, "action": "llama_load", "message": "Working…"}),
            "QUEUED",
        )
        self.assertEqual(
            ll.infer_stage(job={"running": False, "action": "llama_load", "ok": None}),
            None,
        )

    def test_infer_stage_from_failure_and_cancellation(self):
        self.assertEqual(
            ll.infer_stage(
                job={
                    "running": False,
                    "action": "llama_load",
                    "ok": False,
                    "message": "GGUF file missing",
                }
            ),
            "FAILED",
        )
        self.assertEqual(
            ll.infer_stage(
                job={
                    "running": False,
                    "action": "llama_load",
                    "ok": None,
                    "cancelled": True,
                    "message": "Load cancelled by operator",
                },
                llama={"running": False},
            ),
            "CANCELLED",
        )
        self.assertEqual(
            ll.infer_stage(
                llama={
                    "running": False,
                    "error": "coordinator exited",
                }
            ),
            "FAILED",
        )
        self.assertEqual(
            ll.infer_stage(
                llama={
                    "running": False,
                    "deployment": {"state": "FAILED", "last_error": "boom"},
                }
            ),
            "FAILED",
        )

    def test_infer_stage_from_llama_runtime_state(self):
        self.assertEqual(
            ll.infer_stage(
                llama={
                    "running": True,
                    "healthy": True,
                    "ready": True,
                    "placement_verification": "runtime_verified",
                    "placement_match": True,
                }
            ),
            "READY",
        )
        self.assertEqual(
            ll.infer_stage(llama={"running": True, "healthy": True, "ready": True}),
            "RUNNING_CANARY",
        )
        self.assertEqual(
            ll.infer_stage(llama={"running": True, "healthy": False}),
            "VERIFYING_PLACEMENT",
        )
        self.assertEqual(
            ll.infer_stage(
                llama={
                    "running": True,
                    "healthy": True,
                    "placement_verification": "runtime_mismatch",
                }
            ),
            "FAILED",
        )
        self.assertIsNone(ll.infer_stage(job={}, llama={}, status={}))

    def test_infer_progress_projects_elapsed_error_and_hint(self):
        progress = ll.infer_progress(
            job={
                "running": True,
                "action": "llama_load",
                "stage": "ALLOCATING_BUFFERS",
                "model": "qwen",
                "elapsed_s": 12.5,
                "progress": 40,
            },
            now=1000.0,
        )
        self.assertEqual(progress["stage"], "ALLOCATING_BUFFERS")
        self.assertTrue(progress["active"])
        self.assertFalse(progress["terminal"])
        self.assertEqual(progress["elapsed_s"], 12.5)
        self.assertEqual(progress["progress_pct"], 40.0)
        self.assertEqual(progress["model"], "qwen")
        self.assertIsNone(progress["error"])
        json.dumps(progress)

        failed = ll.infer_progress(
            job={
                "running": False,
                "action": "llama_load",
                "ok": False,
                "stage": "FAILED",
                "message": "worker connection refused",
                "failure": {
                    "message": "worker connection refused",
                    "hint": "Check RPC workers.",
                    "actionable": "Check RPC workers.",
                },
            },
            now=1000.0,
        )
        self.assertEqual(failed["stage"], "FAILED")
        self.assertTrue(failed["terminal"])
        self.assertEqual(failed["error"], "worker connection refused")
        self.assertEqual(failed["hint"], "Check RPC workers.")
        json.dumps(failed)

        idle = ll.infer_progress(job={}, llama={}, status={}, now=1000.0)
        self.assertIsNone(idle["stage"])
        self.assertEqual(idle["source"], "idle")
        self.assertFalse(idle["active"])


if __name__ == "__main__":
    unittest.main()
