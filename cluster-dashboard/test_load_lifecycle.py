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


class InferProgressIntegrationTests(unittest.TestCase):
    def test_infer_progress_exposes_timing_progress_alias_and_failure(self):
        progress = ll.infer_progress(
            job={
                "running": True,
                "action": "llama_load",
                "stage": "RUNNING_CANARY",
                "model": "qwen",
                "progress": 50,
                "started_at": 1000.0,
                "stage_started_at": 1005.0,
                "updated_at": 1006.0,
                "stage_elapsed_s": 3.2,
                "stage_timeout_s": 180.0,
                "total_timeout_s": 900.0,
            },
            now=1010.0,
        )
        for key in (
            "stage_started_at",
            "updated_at",
            "progress",
            "progress_pct",
            "progress_percent",
            "stage_elapsed_s",
            "stage_timeout_s",
            "total_timeout_s",
            "failure",
            "hint",
            "layers",
            "loaded_layers",
            "canary",
        ):
            self.assertIn(key, progress)
        self.assertEqual(progress["stage"], "RUNNING_CANARY")
        self.assertEqual(progress["stage_started_at"], 1005.0)
        self.assertEqual(progress["updated_at"], 1006.0)
        self.assertEqual(progress["progress"], 0.5)
        self.assertEqual(progress["progress_pct"], 50.0)
        self.assertEqual(progress["progress_percent"], 50.0)
        self.assertEqual(progress["stage_elapsed_s"], 3.2)
        self.assertEqual(progress["stage_timeout_s"], 180.0)
        self.assertEqual(progress["total_timeout_s"], 900.0)
        self.assertFalse(progress["timed_out"])
        self.assertIsNone(progress["timeout"])
        json.dumps(progress)

        failed = ll.infer_progress(
            job={
                "running": False,
                "action": "llama_load",
                "ok": False,
                "stage": "FAILED",
                "message": "canary failed",
            },
            now=1010.0,
        )
        self.assertEqual(failed["stage"], "FAILED")
        self.assertIsInstance(failed["failure"], dict)
        self.assertEqual(failed["failure"]["message"], "canary failed")
        self.assertTrue(failed["hint"])

    def test_infer_progress_detects_stage_and_total_timeout_expiry(self):
        stage_timeout = ll.infer_progress(
            job={
                "running": True,
                "action": "llama_load",
                "stage": "VALIDATING_MODEL",
                "started_at": 1000.0,
                "stage_started_at": 1000.0,
            },
            now=1121.0,
        )
        self.assertTrue(stage_timeout["timed_out"])
        self.assertEqual(stage_timeout["timeout"]["kind"], "stage")
        self.assertEqual(stage_timeout["timeout"]["stage"], "VALIDATING_MODEL")
        self.assertEqual(stage_timeout["timeout"]["timeout_s"], 120.0)
        self.assertAlmostEqual(stage_timeout["stage_elapsed_s"], 121.0)

        total_timeout = ll.infer_progress(
            job={
                "running": True,
                "action": "llama_load",
                "stage": "CHECKING_RESOURCES",
                "started_at": 100.0,
                "stage_started_at": 118.0,
                "stage_timeout_s": 60.0,
                "total_timeout_s": 10.0,
            },
            now=120.0,
        )
        self.assertTrue(total_timeout["timed_out"])
        self.assertEqual(total_timeout["timeout"]["kind"], "total")
        self.assertEqual(total_timeout["timeout"]["timeout_s"], 10.0)

        not_expired = ll.infer_progress(
            job={
                "running": True,
                "action": "llama_load",
                "stage": "VALIDATING_MODEL",
                "started_at": 1000.0,
                "stage_started_at": 1000.0,
            },
            now=1050.0,
        )
        self.assertFalse(not_expired["timed_out"])
        self.assertIsNone(not_expired["timeout"])

    def test_infer_progress_cancel_and_canary_fields(self):
        cancelled = ll.infer_progress(
            job={
                "running": False,
                "action": "llama_load",
                "cancelled": True,
                "cancel_requested": True,
                "cancel_requested_at": 1002.0,
                "cancel_reason": "operator aborted",
                "stage": "CANCELLED",
                "started_at": 1000.0,
                "finished_at": 1003.0,
                "stage_started_at": 1000.0,
            },
            now=1010.0,
        )
        self.assertEqual(cancelled["stage"], "CANCELLED")
        self.assertTrue(cancelled["cancel_requested"])
        self.assertEqual(cancelled["cancel_requested_at"], 1002.0)
        self.assertEqual(cancelled["cancel_reason"], "operator aborted")
        self.assertEqual(cancelled["stage_elapsed_s"], 3.0)

        canary_payload = {
            "ok": True,
            "model": "qwen",
            "latency_ms": 12.5,
            "completion_tokens": 2,
            "detail": "canary completion received",
            "error": None,
            "http_status": 200,
        }
        progress = ll.infer_progress(
            job={
                "running": True,
                "action": "llama_load",
                "stage": "RUNNING_CANARY",
                "model": "qwen",
                "progress_unit": "ratio",
                "progress": 0.75,
                "canary": canary_payload,
                "started_at": 1000.0,
                "stage_started_at": 1005.0,
            },
            now=1006.0,
        )
        self.assertEqual(progress["stage"], "RUNNING_CANARY")
        self.assertEqual(progress["progress"], 0.75)
        self.assertEqual(progress["progress_percent"], 75.0)
        self.assertEqual(progress["canary"], canary_payload)
        self.assertTrue(progress["canary_ok"])
        self.assertEqual(progress["canary_completion_tokens"], 2)
        self.assertEqual(progress["canary_latency_ms"], 12.5)
        self.assertEqual(progress["canary_http_status"], 200)

        lifecycle_progress = ll.infer_progress(
            job={"running": True, "action": "llama_load", "stage": "RUNNING_CANARY"},
            llama={"canary_ok": True, "canary_detail": "flat fields"},
            now=1006.0,
        )
        self.assertTrue(lifecycle_progress["canary_ok"])
        self.assertEqual(lifecycle_progress["canary"]["detail"], "flat fields")

    def test_infer_progress_projects_loaded_layers(self):
        from_job = ll.infer_progress(
            job={
                "running": True,
                "action": "llama_load",
                "stage": "TRANSFERRING_WEIGHTS",
                "loaded_layers": 3,
                "layers": 6,
            },
            now=1010.0,
        )
        self.assertEqual(from_job["loaded_layers"], 3)
        self.assertEqual(from_job["layers"], 6)

        from_layers = ll.infer_progress(
            job={
                "running": True,
                "action": "llama_load",
                "stage": "TRANSFERRING_WEIGHTS",
                "layers": [2, 4],
            },
            now=1010.0,
        )
        self.assertEqual(from_layers["layers"], [2, 4])
        self.assertEqual(from_layers["loaded_layers"], [2, 4])

        from_placement = ll.infer_progress(
            job={
                "running": True,
                "action": "llama_load",
                "stage": "VERIFYING_PLACEMENT",
            },
            llama={
                "running": True,
                "actual": {
                    "devices": [
                        {"id": "RPC0", "layers": 2},
                        {"id": "RPC1", "layers": 4},
                    ]
                },
            },
            now=1010.0,
        )
        self.assertEqual(from_placement["layers"], 6)
        self.assertEqual(from_placement["loaded_layers"], 6)

    def test_load_lifecycle_projection_exposes_progress_percent_alias(self):
        lifecycle = ll.LoadLifecycle(model="m", started_at=0.0, clock=lambda: 4.0)
        lifecycle.transition(ll.STAGE_VALIDATING_MODEL, now=1.0)
        projection = lifecycle.projection()
        self.assertEqual(projection["progress_percent"], projection["progress_pct"])
        self.assertIn("stage_started_at", projection)
        self.assertIn("updated_at", projection)


if __name__ == "__main__":
    unittest.main()
