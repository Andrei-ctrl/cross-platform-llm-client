import unittest
from pathlib import Path
from unittest import mock

import distributed
import load_lifecycle
import worker_states


class _RunningProcess:
    pid = 4321

    def poll(self):
        return None


class RuntimeLifecycleIntegrationTests(unittest.TestCase):
    def setUp(self):
        worker_states.reset_worker_states_for_tests()
        self.plan = {
            "candidate": {
                "id": "fake",
                "name": "fake",
                "path": "fake.gguf",
                "ctx": 2048,
                "schedule_mode": "fastest",
                "endpoints": [],
                "rpc": "127.0.0.1:50052",
                "tensor_split": "1",
                "runtime_flags": {},
            },
            "membership": {
                "profile": "core",
                "endpoints": ["127.0.0.1:50052"],
                "devices": [{"id": "RPC0", "endpoint": "127.0.0.1:50052"}],
                "device_ids": ["RPC0"],
                "rpc": "127.0.0.1:50052",
            },
            "placement": {
                "ok": True,
                "mode": "fastest",
                "tensor_split": "1",
                "predicted_devices": [
                    {"id": "RPC0", "endpoint": "127.0.0.1:50052", "layers": 1}
                ],
                "devices": [
                    {"id": "RPC0", "endpoint": "127.0.0.1:50052", "layers": 1}
                ],
            },
            "tensor_split": "1",
            "rpc": "127.0.0.1:50052",
            "devices": [{"id": "RPC0", "endpoint": "127.0.0.1:50052", "layers": 1}],
            "meta": {"id": "fake", "name": "fake"},
            "path": Path("fake.gguf"),
            "mode": "fastest",
            "ctx": 2048,
        }

    def tearDown(self):
        worker_states.reset_worker_states_for_tests()

    def _run_load(self, *, canary_runner=None, stage_observer=None, cancel_check=None, poll=None):
        def start_process(*_args, **_kwargs):
            distributed._proc = _RunningProcess()
            distributed._loaded = {
                "id": "fake",
                "name": "fake",
                "path": "fake.gguf",
                "ctx": 2048,
                "endpoints": [],
            }

        actual = {
            "tensor_split": "1",
            "devices": [
                {
                    "id": "RPC0",
                    "endpoint": "127.0.0.1:50052",
                    "layers": 1,
                    "layer_range": [0, 1],
                }
            ],
            "source": "runtime_log",
            "verification": "runtime_verified",
            "device_observed": True,
        }
        with (
            mock.patch.object(distributed, "_capture_last_known_good", return_value=None),
            mock.patch.object(
                distributed,
                "resolve_model_path",
                return_value=(Path("fake.gguf"), {"id": "fake", "name": "fake"}),
            ),
            mock.patch.object(distributed, "prepare_launch_plan", return_value=self.plan),
            mock.patch.object(
                distributed, "_start_server_process", side_effect=start_process
            ),
            mock.patch.object(
                distributed,
                "_poll_health",
                side_effect=poll if poll is not None else (lambda *_a, **_k: True),
            ),
            mock.patch.object(distributed, "refresh_actual_allocation"),
            mock.patch.object(distributed, "_qualify_loaded_workers") as qualify,
            mock.patch.object(
                distributed, "runtime_process_allocation", return_value=actual
            ),
            mock.patch.object(distributed, "_persist_coordinator_state"),
            mock.patch.object(distributed, "_record_run", None),
            mock.patch.object(distributed, "_cleanup_incomplete_process") as cleanup,
            mock.patch.object(distributed, "_loaded", None),
            mock.patch.object(distributed, "_proc", None),
            mock.patch.object(distributed, "_ready", False),
            mock.patch.object(distributed, "_actual_allocation", None),
            mock.patch.object(distributed, "_placement", None),
            mock.patch.object(distributed, "_launch_membership", None),
            mock.patch.object(distributed, "server_healthy", return_value=False),
        ):
            try:
                message = distributed.load_model(
                    "fake",
                    2048,
                    rpc_targets=lambda: "",
                    refresh_rpc=lambda force=False: [],
                    phone_hosts=set(),
                    profile={"name": "core", "endpoints": ["127.0.0.1:50052"]},
                    max_retries=0,
                    stage_observer=stage_observer,
                    cancel_check=cancel_check,
                    canary_runner=canary_runner,
                )
            except Exception as exc:  # noqa: BLE001
                return exc, qualify, cleanup
            return message, qualify, cleanup

    def test_lifecycle_stages_and_canary_precede_ready(self):
        stages = []
        canary_calls = []

        def observe(stage, message=None):
            stages.append((stage, message))

        def canary(base_url, model, **kwargs):
            canary_calls.append((base_url, model, kwargs))
            return {"ok": True, "model": model, "latency_ms": 1.5, "completion_tokens": 1}

        message, qualify, cleanup = self._run_load(
            canary_runner=canary, stage_observer=observe
        )
        self.assertIsInstance(message, str)
        self.assertIn("is served", message)
        names = [stage for stage, _message in stages]
        self.assertEqual(names[0], load_lifecycle.STAGE_VALIDATING_MODEL)
        for expected in (
            load_lifecycle.STAGE_PLANNING_ALLOCATION,
            load_lifecycle.STAGE_CONNECTING_WORKERS,
            load_lifecycle.STAGE_ALLOCATING_BUFFERS,
            load_lifecycle.STAGE_VERIFYING_PLACEMENT,
            load_lifecycle.STAGE_RUNNING_CANARY,
            load_lifecycle.STAGE_READY,
        ):
            self.assertIn(expected, names)
        self.assertLess(names.index(load_lifecycle.STAGE_VERIFYING_PLACEMENT), names.index(load_lifecycle.STAGE_RUNNING_CANARY))
        self.assertLess(names.index(load_lifecycle.STAGE_RUNNING_CANARY), names.index(load_lifecycle.STAGE_READY))
        self.assertEqual(len(canary_calls), 1)
        self.assertTrue(canary_calls[0][0].startswith("http://"))
        qualify.assert_called_once()
        cleanup.assert_not_called()
        status = distributed.status_dict()
        self.assertEqual(status["canary"]["ok"], True)

    def test_canary_failure_blocks_qualification_and_raises(self):
        stages = []
        message, qualify, cleanup = self._run_load(
            canary_runner=lambda *_a, **_k: {
                "ok": False,
                "model": "fake",
                "error": "empty completion",
            },
            stage_observer=lambda stage, _m=None: stages.append(stage),
        )
        self.assertIsInstance(message, RuntimeError)
        self.assertIn("Inference canary failed", str(message))
        self.assertIn("empty completion", str(message))
        self.assertNotIn(load_lifecycle.STAGE_READY, stages)
        qualify.assert_not_called()
        cleanup.assert_called()

    def test_cancellation_aborts_before_qualification(self):
        stages = []

        def observe(stage, _message=None):
            stages.append(stage)
            if stage == load_lifecycle.STAGE_ALLOCATING_BUFFERS:
                distributed_condition["cancel"] = True

        distributed_condition = {"cancel": False}
        message, qualify, cleanup = self._run_load(
            stage_observer=observe,
            cancel_check=lambda: distributed_condition["cancel"],
            poll=lambda *_a, **_k: False,
        )
        self.assertIsInstance(message, distributed.LoadCancelled)
        self.assertNotIn(load_lifecycle.STAGE_READY, stages)
        qualify.assert_not_called()
        cleanup.assert_called()


if __name__ == "__main__":
    unittest.main()
