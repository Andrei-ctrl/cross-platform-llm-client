#!/usr/bin/env python3
"""Focused integration tests for launch_plan in the distributed launch path."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import distributed
import launch_plan as lp


def _device(endpoint: str, device_id: str, **extra) -> dict:
    row = {"id": device_id, "endpoint": endpoint}
    row.update(extra)
    return row


class _FakeStdout:
    def readline(self) -> str:
        return ""

    def close(self) -> None:
        return None


class _FakeProcess:
    pid = 4242

    def __init__(self) -> None:
        self.stdout = _FakeStdout()

    def poll(self) -> None:
        return None


class LaunchPlanCommandIntegrationTests(unittest.TestCase):
    def test_build_server_command_preserves_full_legacy_argv(self):
        devices = [
            _device("127.0.0.1:50052", "RPC0"),
            _device("andruserver:50052", "RPC1"),
        ]
        with (
            mock.patch.object(
                distributed, "_server_binary", return_value=Path("llama-server")
            ),
            mock.patch.object(
                distributed, "llama_debug_verbose_args", return_value=["-lv", "4"]
            ),
            mock.patch.object(
                distributed,
                "llama_runtime_args",
                return_value=["-fa", "auto", "--no-warmup"],
            ),
        ):
            command = distributed.build_server_command(
                Path("model.gguf"),
                "127.0.0.1:50052,andruserver:50052",
                2048,
                "2,1",
                devices=devices,
            )
        self.assertEqual(
            command,
            [
                "llama-server",
                "-m",
                "model.gguf",
                "--rpc",
                "127.0.0.1:50052,andruserver:50052",
                "--split-mode",
                "layer",
                "-ngl",
                "999",
                "-c",
                "2048",
                "-b",
                "128",
                "-ub",
                "64",
                "-np",
                "1",
                "--host",
                distributed.LLAMA_SERVER_HOST,
                "--port",
                str(distributed.LLAMA_SERVER_PORT),
                "--jinja",
                "--device",
                "RPC0,RPC1",
                "--tensor-split",
                "2,1",
                "-lv",
                "4",
                "-fa",
                "auto",
                "--no-warmup",
            ],
        )

    def test_build_server_command_subset_uses_complete_enumeration(self):
        enumeration = [
            _device("andruserver:50052", "RPC0", device_key="andruserver:50052|RPC0"),
            _device("andruserver:50052", "RPC1", device_key="andruserver:50052|RPC1"),
            _device("10.0.0.2:50052", "RPC2", device_key="10.0.0.2:50052|RPC2"),
            _device("10.0.0.2:50052", "RPC3", device_key="10.0.0.2:50052|RPC3"),
        ]
        selected = [
            _device("andruserver:50052", "RPC1", device_key="andruserver:50052|RPC1"),
            _device("10.0.0.2:50052", "RPC3", device_key="10.0.0.2:50052|RPC3"),
        ]
        with (
            mock.patch.object(
                distributed, "_server_binary", return_value=Path("llama-server")
            ),
            mock.patch.object(distributed, "llama_debug_verbose_args", return_value=[]),
            mock.patch.object(distributed, "llama_runtime_args", return_value=[]),
        ):
            first = distributed.build_server_command(
                Path("model.gguf"),
                "andruserver:50052,10.0.0.2:50052",
                2048,
                "1,106",
                devices=selected,
                device_enumeration=enumeration,
            )
            second = distributed.build_server_command(
                Path("model.gguf"),
                "andruserver:50052,10.0.0.2:50052",
                2048,
                "1,106",
                devices=selected,
                device_enumeration=enumeration,
            )
        self.assertEqual(first, second)
        self.assertEqual(
            first[first.index("--rpc") + 1],
            "andruserver:50052,10.0.0.2:50052",
        )
        self.assertEqual(first[first.index("--device") + 1], "RPC1,RPC3")
        self.assertEqual(first[first.index("--tensor-split") + 1], "1,106")

        plan, _split, persistent_ids, _rows = (
            distributed._prepare_launch_plan_rows(
                selected,
                ctx=2048,
                model_path=Path("model.gguf"),
                tensor_split="1,106",
                device_enumeration=enumeration,
            )
        )
        self.assertEqual(
            persistent_ids,
            ["andruserver:50052|RPC1", "10.0.0.2:50052|RPC3"],
        )
        self.assertEqual(
            [slot.backend_id for slot in plan.slots], persistent_ids
        )
        argv, command_plan = distributed._compile_launch_plan_command(
            plan,
            server_binary=Path("llama-server"),
            model_path=Path("model.gguf"),
            ctx=2048,
        )
        self.assertEqual(
            command_plan.runtime_to_device_key,
            {
                "RPC1": "andruserver:50052|RPC1",
                "RPC3": "10.0.0.2:50052|RPC3",
            },
        )
        self.assertEqual(argv[argv.index("--device") + 1], "RPC1,RPC3")

    def test_build_server_command_rejects_split_cardinality_mismatch(self):
        devices = [
            _device("127.0.0.1:50052", "RPC0"),
            _device("andruserver:50052", "RPC1"),
        ]
        with mock.patch.object(
            distributed, "_server_binary", return_value=Path("llama-server")
        ):
            with self.assertRaises(lp.PlanValidationError) as raised:
                distributed.build_server_command(
                    Path("model.gguf"),
                    "127.0.0.1:50052,andruserver:50052",
                    2048,
                    "1",
                    devices=devices,
                )
        self.assertIn("cardinality", str(raised.exception).lower())

    def test_build_server_command_rejects_duplicate_backend_mapping(self):
        devices = [
            _device(
                "127.0.0.1:50052",
                "RPC0",
                device_key="127.0.0.1:50052|shared",
            ),
            _device(
                "andruserver:50052",
                "RPC1",
                device_key="127.0.0.1:50052|shared",
            ),
        ]
        with mock.patch.object(
            distributed, "_server_binary", return_value=Path("llama-server")
        ):
            with self.assertRaises(lp.PlanValidationError) as raised:
                distributed.build_server_command(
                    Path("model.gguf"),
                    "127.0.0.1:50052,andruserver:50052",
                    2048,
                    "1,1",
                    devices=devices,
                    renumber_devices=True,
                )
        self.assertIn("duplicate", str(raised.exception).lower())


class LaunchPlanStartIntegrationTests(unittest.TestCase):
    def _start_mocks(self, stack: ExitStack):
        popen = stack.enter_context(
            mock.patch.object(
                distributed.subprocess,
                "Popen",
                return_value=_FakeProcess(),
            )
        )
        stack.enter_context(
            mock.patch.object(
                distributed, "_server_binary", return_value=Path("llama-server")
            )
        )
        stack.enter_context(
            mock.patch.object(distributed, "llama_debug_verbose_args", return_value=[])
        )
        stack.enter_context(
            mock.patch.object(distributed, "llama_runtime_args", return_value=[])
        )
        stack.enter_context(
            mock.patch.object(distributed, "_begin_diag_session", None)
        )
        for name, value in (
            ("_proc", None),
            ("_log_thread", None),
            ("_ready", False),
            ("_error", None),
            ("_loaded", None),
            ("_placement", None),
            ("_actual_allocation", None),
            ("_tensor_split", None),
            ("_rpc_used", None),
            ("_schedule_mode", None),
            ("_launch_membership", None),
            ("_diag_session", None),
        ):
            stack.enter_context(mock.patch.object(distributed, name, value))
        return popen

    def test_start_server_process_renumbers_subset_and_keeps_evidence_aligned(self):
        devices = [
            _device("10.0.0.2:50053", "RPC4"),
            _device("10.0.0.1:50052", "RPC1"),
        ]
        selected_rows = [
            {
                "id": "RPC4",
                "endpoint": "10.0.0.2:50053",
                "kind": "server-gpu",
                "free_mib": 10000,
                "usable_mib": 9000,
                "layers": 6,
                "layer_range": [0, 6],
                "split": 6,
                "sample_provenance": {"source": "measured", "free_mib": 10000, "measured": True},
            },
            {
                "id": "RPC1",
                "endpoint": "10.0.0.1:50052",
                "kind": "gpu",
                "free_mib": 8000,
                "usable_mib": 7000,
                "layers": 4,
                "layer_range": [6, 10],
                "split": 4,
                "sample_provenance": {"source": "measured", "free_mib": 8000, "measured": True},
            },
        ]
        unselected_row = {
            "id": "RPC9",
            "endpoint": "10.0.0.9:50052",
            "kind": "gpu",
            "free_mib": 8000,
            "usable_mib": 8000,
            "layers": 2,
            "layer_range": [10, 12],
            "split": 2,
        }
        placement = {
            "ok": True,
            "mode": "all_workers",
            "tensor_split": "6,4",
            "predicted_devices": [*selected_rows, unselected_row],
            "devices": [*selected_rows, unselected_row],
        }
        with ExitStack() as stack:
            popen = self._start_mocks(stack)
            distributed._start_server_process(
                Path("model.gguf"),
                "10.0.0.2:50053,10.0.0.1:50052",
                2048,
                "6,4",
                placement,
                {"id": "fixture", "name": "Fixture"},
                "all_workers",
                devices=devices,
                membership=None,
            )
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--rpc") + 1], "10.0.0.2:50053,10.0.0.1:50052")
            self.assertEqual(cmd[cmd.index("--device") + 1], "RPC0,RPC1")
            self.assertEqual(cmd[cmd.index("--tensor-split") + 1], "6,4")
            self.assertEqual(distributed._rpc_used, "10.0.0.2:50053,10.0.0.1:50052")
            self.assertEqual(distributed._tensor_split, "6,4")

            # Snapshot rows carry resolved runtime ids, placement indices and
            # preserved persistent device keys matching the exact command.
            launch_rows = placement["predicted_devices"]
            self.assertEqual(placement["devices"], launch_rows)
            self.assertEqual([row["id"] for row in launch_rows], ["RPC0", "RPC1"])
            self.assertEqual(
                [row["runtime_device_id"] for row in launch_rows],
                ["RPC0", "RPC1"],
            )
            self.assertEqual(
                [row["placement_index"] for row in launch_rows], [0, 1]
            )
            self.assertEqual(
                [row["device_key"] for row in launch_rows],
                ["10.0.0.2:50053|RPC4", "10.0.0.1:50052|RPC1"],
            )
            self.assertEqual(
                [row["endpoint"] for row in launch_rows],
                ["10.0.0.2:50053", "10.0.0.1:50052"],
            )
            self.assertEqual(placement["tensor_split"], "6,4")
            self.assertEqual(
                ",".join(row["id"] for row in launch_rows),
                cmd[cmd.index("--device") + 1],
            )
            self.assertEqual(
                placement["tensor_split"],
                cmd[cmd.index("--tensor-split") + 1],
            )

    def test_start_server_process_rejects_bad_split_cardinality_before_spawn(self):
        devices = [
            _device("10.0.0.1:50052", "RPC0"),
            _device("10.0.0.2:50053", "RPC1"),
        ]
        placement = {
            "ok": True,
            "tensor_split": "1",
            "predicted_devices": [{"id": "RPC0"}, {"id": "RPC1"}],
        }
        with ExitStack() as stack:
            popen = self._start_mocks(stack)
            with self.assertRaises(lp.PlanValidationError) as raised:
                distributed._start_server_process(
                    Path("model.gguf"),
                    "10.0.0.1:50052,10.0.0.2:50053",
                    2048,
                    "1",
                    placement,
                    {"id": "fixture"},
                    "fastest",
                    devices=devices,
                )
            self.assertIn("cardinality", str(raised.exception).lower())
            popen.assert_not_called()
            self.assertEqual(
                placement["predicted_devices"],
                [{"id": "RPC0"}, {"id": "RPC1"}],
            )

    def test_start_server_process_rejects_slot_split_mismatch_before_spawn(self):
        rows = [
            _device("10.0.0.1:50052", "RPC0", layers=2, split=2),
            _device("10.0.0.2:50053", "RPC1", layers=2, split=2),
        ]
        placement = {
            "ok": True,
            "tensor_split": "1,3",
            "predicted_devices": [dict(row) for row in rows],
        }
        with ExitStack() as stack:
            popen = self._start_mocks(stack)
            with self.assertRaises(lp.PlanValidationError) as raised:
                distributed._start_server_process(
                    Path("model.gguf"),
                    "10.0.0.1:50052,10.0.0.2:50053",
                    2048,
                    "1,3",
                    placement,
                    {"id": "fixture"},
                    "fastest",
                    devices=rows,
                )
            self.assertIn("split", str(raised.exception).lower())
            popen.assert_not_called()

    def test_start_server_process_rejects_duplicate_backend_mapping_before_spawn(self):
        devices = [
            _device("10.0.0.1:50052", "RPC0", backend_id="shared-gpu"),
            _device("10.0.0.2:50053", "RPC1", backend_id="shared-gpu"),
        ]
        placement = {
            "ok": True,
            "tensor_split": "1,1",
            "predicted_devices": [dict(row) for row in devices],
        }
        with ExitStack() as stack:
            popen = self._start_mocks(stack)
            with self.assertRaises(lp.PlanValidationError) as raised:
                distributed._start_server_process(
                    Path("model.gguf"),
                    "10.0.0.1:50052,10.0.0.2:50053",
                    2048,
                    "1,1",
                    placement,
                    {"id": "fixture"},
                    "fastest",
                    devices=devices,
                )
            self.assertIn("duplicate", str(raised.exception).lower())
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
