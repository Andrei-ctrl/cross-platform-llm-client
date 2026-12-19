#!/usr/bin/env python3
"""Integration tests: admission runs before Popen/load and fails closed."""

from __future__ import annotations

from contextlib import ExitStack
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import distributed
from memory_admission import AdmissionError, validate_launch_admission


def pack_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def pack_kv_string(key: str, value: str) -> bytes:
    return pack_string(key) + struct.pack("<I", 8) + pack_string(value)


def pack_kv_u32(key: str, value: int) -> bytes:
    return pack_string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def pack_tensor(name: str, dims: list[int], ggml_type: int, offset: int) -> bytes:
    body = pack_string(name)
    body += struct.pack("<I", len(dims))
    for dim in dims:
        body += struct.pack("<Q", dim)
    body += struct.pack("<I", ggml_type)
    body += struct.pack("<Q", offset)
    return body


def write_synthetic_gguf(path: Path, layer_dims: list[list[int]]) -> Path:
    kvs = (
        pack_kv_string("general.architecture", "llama")
        + pack_kv_u32("llama.block_count", len(layer_dims))
    )
    tensors: list[tuple[str, list[int], int]] = []
    for index, dims in enumerate(layer_dims):
        tensors.append((f"blk.{index}.attn_q.weight", dims, 0))  # F32
    tensors.append(("token_embd.weight", [8], 0))
    tensors.append(("output_norm.weight", [8], 0))
    tensors.append(("output.weight", [8], 0))
    entries = []
    offset = 0
    for name, dims, ggml_type in tensors:
        entries.append(pack_tensor(name, dims, ggml_type, offset))
        n_elem = 1
        for dim in dims:
            n_elem *= dim
        offset += n_elem * 4
    header = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", len(tensors))
        + struct.pack("<Q", 2)
        + kvs
        + b"".join(entries)
    )
    pad = (-len(header)) % 32
    path.write_bytes(header + b"\x00" * pad + b"\x00" * offset)
    return path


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


class AdmissionIntegrationTests(unittest.TestCase):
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
        stack.enter_context(mock.patch.object(distributed, "_begin_diag_session", None))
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
            ("_admission_evidence", None),
        ):
            stack.enter_context(mock.patch.object(distributed, name, value))
        return popen

    def _rows(self, free0: float = 900, free1: float = 1800):
        return [
            {
                "id": "RPC0",
                "endpoint": "10.0.0.1:50052",
                "kind": "extra-gpu",
                "total_mib": 2047,
                "free_mib": free0,
                "layers": 1,
                "split": 1,
                "layer_range": [0, 1],
            },
            {
                "id": "RPC1",
                "endpoint": "10.0.0.2:50052",
                "kind": "extra-cpu",
                "total_mib": 16269,
                "free_mib": free1,
                "layers": 1,
                "split": 1,
                "layer_range": [1, 2],
            },
        ]

    def _placement(self, rows):
        return {
            "ok": True,
            "mode": "fastest",
            "tensor_split": "1,1",
            "predicted_devices": [dict(row) for row in rows],
            "devices": [dict(row) for row in rows],
            "kv_mib": 0,
        }

    def test_valid_small_model_is_admitted_and_spawns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_synthetic_gguf(Path(tmp) / "small.gguf", [[16], [16]])
            rows = self._rows()
            placement = self._placement(rows)
            devices = [dict(row) for row in rows]
            with ExitStack() as stack:
                popen = self._start_mocks(stack)
                distributed._start_server_process(
                    path,
                    "10.0.0.1:50052,10.0.0.2:50052",
                    2048,
                    "1,1",
                    placement,
                    {"id": "small", "name": "Small"},
                    "fastest",
                    devices=devices,
                    membership=None,
                )
                cmd = popen.call_args.args[0]
                self.assertEqual(
                    cmd[cmd.index("--device") + 1], "RPC0,RPC1"
                )
                self.assertEqual(
                    cmd[cmd.index("--tensor-split") + 1], "1,1"
                )
                self.assertEqual(
                    placement["admission"]["code"], "admitted"
                )
                self.assertTrue(placement["admission"]["capacity_checked"])
                self.assertEqual(
                    distributed._admission_evidence["code"], "admitted"
                )

                with mock.patch.object(distributed, "server_healthy", return_value=False):
                    status = distributed.status_dict()
                self.assertEqual(status["admission"]["code"], "admitted")

    def test_qwen35_like_capacity_deficit_rejected_before_popen(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Large unquantized layer on the first device with only reserve
            # sized free memory: fail closed before any process spawn.
            path = write_synthetic_gguf(
                Path(tmp) / "deficit.gguf", [[400_000], [16]]
            )
            rows = self._rows(free0=700, free1=1800)
            placement = self._placement(rows)
            devices = [dict(row) for row in rows]
            with ExitStack() as stack:
                popen = self._start_mocks(stack)
                with self.assertRaises(AdmissionError) as raised:
                    distributed._start_server_process(
                        path,
                        "10.0.0.1:50052,10.0.0.2:50052",
                        2048,
                        "1,1",
                        placement,
                        {"id": "deficit", "name": "Deficit"},
                        "fastest",
                        devices=devices,
                        membership=None,
                    )
                popen.assert_not_called()
                exc = raised.exception
                self.assertEqual(exc.code, "capacity_deficit")
                self.assertIn("RPC0", str(exc))
                self.assertIn("10.0.0.1:50052", str(exc))
                self.assertIn("usable", str(exc))
                self.assertIn("requested", str(exc))
                self.assertIn("suggested reduction", str(exc))
                self.assertIn("Memory admission rejected", distributed._error or "")
                self.assertEqual(
                    distributed._admission_evidence["code"], "capacity_deficit"
                )
                # Rejected before placement mutation/diagnostic creation.
                self.assertNotIn("admission", placement)

    def test_malformed_gguf_rejected_before_popen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "malformed.gguf"
            path.write_bytes(b"GGUF" + struct.pack("<I", 3) + b"\x00" * 4)
            rows = self._rows()
            placement = self._placement(rows)
            with ExitStack() as stack:
                popen = self._start_mocks(stack)
                with self.assertRaises(AdmissionError) as raised:
                    distributed._start_server_process(
                        path,
                        "10.0.0.1:50052,10.0.0.2:50052",
                        2048,
                        "1,1",
                        placement,
                        {"id": "bad"},
                        "fastest",
                        devices=[dict(row) for row in rows],
                    )
                popen.assert_not_called()
                self.assertEqual(raised.exception.code, "invalid_gguf")
                self.assertIn("malformed", str(raised.exception).lower())

    def test_final_command_split_mismatch_rejected_before_popen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_synthetic_gguf(Path(tmp) / "small.gguf", [[16], [16]])
            rows = self._rows()
            placement = self._placement(rows)
            original_compile = distributed._compile_launch_plan_command

            def corrupt_split(*args, **kwargs):
                argv, command_plan = original_compile(*args, **kwargs)
                argv = list(argv)
                index = argv.index("--tensor-split")
                argv[index + 1] = "1"
                return argv, command_plan

            with ExitStack() as stack:
                popen = self._start_mocks(stack)
                stack.enter_context(
                    mock.patch.object(
                        distributed,
                        "_compile_launch_plan_command",
                        side_effect=corrupt_split,
                    )
                )
                with self.assertRaises(AdmissionError) as raised:
                    distributed._start_server_process(
                        path,
                        "10.0.0.1:50052,10.0.0.2:50052",
                        2048,
                        "1,1",
                        placement,
                        {"id": "small"},
                        "fastest",
                        devices=[dict(row) for row in rows],
                    )
                popen.assert_not_called()
                self.assertEqual(
                    raised.exception.code, "tensor_split_cardinality"
                )
                self.assertNotIn("admission", placement)

    def test_load_model_fails_fast_and_records_job_error_without_health_poll(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_synthetic_gguf(
                Path(tmp) / "load-deficit.gguf", [[400_000], [16]]
            )
            rows = self._rows(free0=700, free1=1800)
            placement = self._placement(rows)
            plan = {
                "profile": "core",
                "membership": {
                    "profile": "core",
                    "endpoints": ["10.0.0.1:50052", "10.0.0.2:50052"],
                    "device_ids": ["RPC0", "RPC1"],
                    "devices": [dict(row) for row in rows],
                },
                "placement": placement,
                "tensor_split": "1,1",
                "rpc": "10.0.0.1:50052,10.0.0.2:50052",
                "devices": [dict(row) for row in rows],
                "candidate": {"path": str(path)},
                "meta": {"id": "load-deficit", "name": "Load deficit"},
                "path": path,
                "mode": "fastest",
                "ctx": 2048,
            }
            popen = mock.Mock()
            poll = mock.Mock(return_value=True)
            with (
                mock.patch.object(distributed, "_capture_last_known_good", return_value=None),
                mock.patch.object(
                    distributed,
                    "resolve_model_path",
                    return_value=(path, {"id": "load-deficit", "name": "Load deficit"}),
                ),
                mock.patch.object(
                    distributed, "prepare_launch_plan", return_value=plan
                ),
                mock.patch.object(distributed.subprocess, "Popen", popen),
                mock.patch.object(distributed, "_poll_health", poll),
                mock.patch.object(distributed, "_proc", None),
                mock.patch.object(distributed, "_ready", False),
                mock.patch.object(distributed, "_loaded", None),
                mock.patch.object(distributed, "_placement", None),
                mock.patch.object(distributed, "_actual_allocation", None),
                mock.patch.object(distributed, "_error", None),
                mock.patch.object(distributed, "_admission_evidence", None),
            ):
                with self.assertRaises(AdmissionError) as raised:
                    distributed.load_model(
                        "load-deficit",
                        2048,
                        rpc_targets=lambda: "10.0.0.1:50052,10.0.0.2:50052",
                        refresh_rpc=lambda **_kwargs: [],
                        phone_hosts=set(),
                        joint_list_devices=lambda _rpc: [],
                        profile={
                            "name": "core",
                            "endpoints": ["10.0.0.1:50052", "10.0.0.2:50052"],
                        },
                        max_retries=2,
                    )
                self.assertEqual(raised.exception.code, "capacity_deficit")
                popen.assert_not_called()
                poll.assert_not_called()
                self.assertIn(
                    "Memory admission rejected", distributed._error or ""
                )
                self.assertEqual(
                    distributed._admission_evidence["code"], "capacity_deficit"
                )

    def test_build_server_command_output_passes_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_synthetic_gguf(Path(tmp) / "small.gguf", [[16], [16]])
            rows = self._rows()
            with (
                mock.patch.object(
                    distributed, "_server_binary", return_value=Path("llama-server")
                ),
                mock.patch.object(distributed, "llama_debug_verbose_args", return_value=[]),
                mock.patch.object(distributed, "llama_runtime_args", return_value=[]),
            ):
                cmd = distributed.build_server_command(
                    path,
                    "10.0.0.1:50052,10.0.0.2:50052",
                    2048,
                    "1,1",
                    devices=rows,
                )
            result = validate_launch_admission(
                argv=cmd,
                devices=rows,
                placement={"tensor_split": "1,1"},
                model_path=path,
                kv_mib=0,
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["command"]["device_ids"], ["RPC0", "RPC1"])
            self.assertEqual(
                result["command"]["rpc"],
                ["10.0.0.1:50052", "10.0.0.2:50052"],
            )


if __name__ == "__main__":
    unittest.main()
