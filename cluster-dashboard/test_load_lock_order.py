import unittest
from pathlib import Path
from unittest import mock

import distributed
import worker_states


class _RunningProcess:
    pid = 1234

    def poll(self):
        return None


class LoadLockOrderTests(unittest.TestCase):
    def setUp(self):
        worker_states.reset_worker_states_for_tests()

    def tearDown(self):
        worker_states.reset_worker_states_for_tests()

    def test_runtime_process_allocation_is_called_without_holding_lock(self):
        plan = {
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
        lock_states = []

        def runtime_allocation(pid, placement):
            acquired = distributed._lock.acquire(blocking=False)
            lock_states.append(acquired)
            if acquired:
                distributed._lock.release()
            return {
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
            }

        def start_process(*_args, **_kwargs):
            distributed._proc = _RunningProcess()
            distributed._loaded = {
                "id": "fake",
                "name": "fake",
                "path": "fake.gguf",
                "ctx": 2048,
                "endpoints": [],
            }

        with (
            mock.patch.object(distributed, "_capture_last_known_good", return_value=None),
            mock.patch.object(
                distributed,
                "resolve_model_path",
                return_value=(Path("fake.gguf"), {"id": "fake", "name": "fake"}),
            ),
            mock.patch.object(distributed, "prepare_launch_plan", return_value=plan),
            mock.patch.object(
                distributed, "_start_server_process", side_effect=start_process
            ),
            mock.patch.object(distributed, "_poll_health", return_value=True),
            mock.patch.object(distributed, "refresh_actual_allocation"),
            mock.patch.object(distributed, "_qualify_loaded_workers"),
            mock.patch.object(
                distributed,
                "runtime_process_allocation",
                side_effect=runtime_allocation,
            ),
            mock.patch.object(distributed, "_persist_coordinator_state"),
            mock.patch.object(distributed, "_record_run", None),
            mock.patch.object(distributed, "_loaded", None),
            mock.patch.object(distributed, "_proc", None),
            mock.patch.object(distributed, "_ready", False),
            mock.patch.object(distributed, "_actual_allocation", None),
            mock.patch.object(distributed, "_placement", None),
            mock.patch.object(distributed, "_launch_membership", None),
        ):
            message = distributed.load_model(
                "fake",
                2048,
                rpc_targets=lambda: "",
                refresh_rpc=lambda force=False: [],
                phone_hosts=set(),
                profile={"name": "core", "endpoints": ["127.0.0.1:50052"]},
                max_retries=0,
            )

        self.assertTrue(lock_states)
        self.assertTrue(all(lock_states))
        self.assertIn("is served", message)
        self.assertEqual(distributed._actual_allocation["source"], "runtime_log")


if __name__ == "__main__":
    unittest.main()
