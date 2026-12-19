#!/usr/bin/env python3
"""Focused tests for the fail-closed GGUF memory admission controller."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import memory_admission
from memory_admission import AdmissionError, validate_launch_admission


def _device(
    device_id: str,
    endpoint: str,
    *,
    total_mib: float,
    free_mib: float,
    kind: str = "gpu",
    **extra,
) -> dict:
    row = {
        "id": device_id,
        "endpoint": endpoint,
        "kind": kind,
        "total_mib": total_mib,
        "free_mib": free_mib,
    }
    row.update(extra)
    return row


def _argv(rpc: str, devices: str, split: str) -> list[str]:
    return [
        "llama-server",
        "--rpc",
        rpc,
        "--device",
        devices,
        "--tensor-split",
        split,
    ]


class MemoryAdmissionTests(unittest.TestCase):
    def test_valid_small_model_is_admitted_with_exact_per_device_bytes(self):
        rows = [
            _device("RPC0", "10.0.0.1:50052", total_mib=2047, free_mib=1600),
            _device("RPC1", "10.0.0.2:50052", total_mib=16000, free_mib=8000, kind="extra-cpu"),
        ]
        placement = {
            "tensor_split": "1,1",
            "predicted_devices": rows,
        }
        result = validate_launch_admission(
            argv=_argv(
                "10.0.0.1:50052,10.0.0.2:50052", "RPC0,RPC1", "1,1"
            ),
            devices=rows,
            placement=placement,
            layer_sizes_mib=[16, 16],
            embedding_bytes=2 * 1024 * 1024,
            output_bytes=3 * 1024 * 1024,
            norm_bytes=1 * 1024 * 1024,
            ctx=2048,
            kv_mib=32,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["code"], "admitted")
        first, second = result["devices"]
        # Embedding goes to the first slot, output/norm to the last slot.
        self.assertAlmostEqual(first["layer_requested_mib"], 16.0, places=2)
        self.assertAlmostEqual(first["non_layer_requested_mib"], 2.0, places=2)
        self.assertAlmostEqual(first["requested_mib"], 18.0, places=2)
        self.assertAlmostEqual(second["layer_requested_mib"], 16.0, places=2)
        self.assertAlmostEqual(second["non_layer_requested_mib"], 4.0, places=2)
        self.assertAlmostEqual(second["requested_mib"], 20.0, places=2)
        self.assertTrue(first["fits"])
        self.assertTrue(second["fits"])
        self.assertEqual(result["totals"]["model_bytes"], 38 * 1024 * 1024)
        self.assertEqual(result["kv_mib"], 32.0)

    def test_recorded_qwen35_like_deficit_rejected_with_structured_error(self):
        # GPU available 1605 MiB requested 4846 MiB; CPU available 8255 MiB
        # requested 10404 MiB (actual uneven layer bytes, not file-size average).
        layer_sizes = [1211.5] * 4 + [289.0] * 36
        rows = [
            _device(
                "RPC0",
                "192.168.1.3:50052",
                total_mib=2047,
                free_mib=1605,
                kind="extra-gpu",
                layers=4,
                split=4,
                layer_range=[0, 4],
            ),
            _device(
                "RPC1",
                "192.168.1.3:50052",
                total_mib=16269,
                free_mib=8255,
                kind="extra-cpu",
                layers=36,
                split=36,
                layer_range=[4, 40],
            ),
        ]
        placement = {"tensor_split": "4,36", "predicted_devices": rows}
        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv(
                    "192.168.1.3:50052", "RPC0,RPC1", "4,36"
                ),
                devices=rows,
                placement=placement,
                layer_sizes_mib=layer_sizes,
                kv_mib=64,
            )
        exc = raised.exception
        self.assertEqual(exc.code, "capacity_deficit")
        self.assertEqual(len(exc.deficits), 2)
        message = str(exc)
        for needle in (
            "RPC0",
            "RPC1",
            "192.168.1.3:50052",
            "1605",
            "4846",
            "8255",
            "10404",
            "usable",
            "deficit",
            "suggested reduction",
        ):
            self.assertIn(needle, message)
        gpu, cpu = exc.deficits
        self.assertEqual(gpu["device_id"], "RPC0")
        self.assertEqual(gpu["endpoint"], "192.168.1.3:50052")
        self.assertAlmostEqual(gpu["available_mib"], 1605.0, places=2)
        self.assertAlmostEqual(gpu["requested_mib"], 4846.0, places=2)
        self.assertGreater(gpu["deficit_mib"], 0)
        self.assertLess(gpu["usable_mib"], gpu["available_mib"])
        self.assertIn("suggested_reduction", gpu)
        self.assertIn("message", gpu["suggested_reduction"])
        self.assertEqual(cpu["device_id"], "RPC1")
        self.assertAlmostEqual(cpu["available_mib"], 8255.0, places=2)
        self.assertAlmostEqual(cpu["requested_mib"], 10404.0, places=2)
        self.assertGreater(cpu["deficit_mib"], 0)
        payload = exc.as_dict()
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["code"], "capacity_deficit")
        self.assertEqual(len(payload["deficits"]), 2)
        self.assertIn("devices", payload["evidence"])

    def test_uneven_moe_layers_use_actual_tensor_bytes_not_uniform_average(self):
        rows = [
            _device(
                "RPC0",
                "10.0.0.1:50052",
                total_mib=2047,
                free_mib=900,
                kind="extra-gpu",
                layers=1,
                split=1,
                layer_range=[0, 1],
            ),
            _device(
                "RPC1",
                "10.0.0.2:50052",
                total_mib=16269,
                free_mib=1800,
                kind="extra-cpu",
                layers=1,
                split=1,
                layer_range=[1, 2],
            ),
        ]
        placement = {"tensor_split": "1,1", "predicted_devices": rows}
        # GPU usable = 900 - 384 - 192 - 128 = 196 MiB.  Layer 0 is 100 MiB
        # (MoE-expert-light) and layer 1 is 900 MiB (expert-heavy): accepted.
        result = validate_launch_admission(
            argv=_argv("10.0.0.1:50052,10.0.0.2:50052", "RPC0,RPC1", "1,1"),
            devices=rows,
            placement=placement,
            layer_sizes_mib=[100, 900],
            kv_mib=0,
        )
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["devices"][0]["requested_mib"], 100.0, places=2)
        self.assertAlmostEqual(result["devices"][1]["requested_mib"], 900.0, places=2)

        # Reverse the uneven layers: GPU would need 900 MiB > 196 MiB usable,
        # even though the uniform total average is only 500 MiB per device.
        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv("10.0.0.1:50052,10.0.0.2:50052", "RPC0,RPC1", "1,1"),
                devices=rows,
                placement=placement,
                layer_sizes_mib=[900, 100],
                kv_mib=0,
            )
        self.assertEqual(raised.exception.code, "capacity_deficit")
        self.assertEqual(len(raised.exception.deficits), 1)
        self.assertEqual(raised.exception.deficits[0]["device_id"], "RPC0")
        self.assertIn("suggested_reduction", raised.exception.deficits[0])

    def test_command_device_and_split_mismatches_rejected(self):
        rows = [
            _device(
                "RPC0",
                "10.0.0.1:50052",
                total_mib=16000,
                free_mib=8000,
                layers=1,
                split=1,
                layer_range=[0, 1],
            ),
            _device(
                "RPC1",
                "10.0.0.2:50052",
                total_mib=16000,
                free_mib=8000,
                layers=1,
                split=1,
                layer_range=[1, 2],
            ),
        ]
        placement = {"tensor_split": "1,1", "predicted_devices": rows}
        common = dict(
            devices=rows,
            placement=placement,
            layer_sizes_mib=[10, 10],
            kv_mib=0,
        )

        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv("10.0.0.1:50052,10.0.0.2:50052", "RPC0,RPC1", "1"),
                **common,
            )
        self.assertEqual(raised.exception.code, "tensor_split_cardinality")

        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv("10.0.0.1:50052,10.0.0.2:50052", "RPC0,RPC1", "2,1"),
                **common,
            )
        self.assertEqual(raised.exception.code, "tensor_split_mismatch")

        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv("10.0.0.1:50052,10.0.0.2:50052", "RPC0,RPC2", "1,1"),
                **common,
            )
        self.assertEqual(raised.exception.code, "command_device_mismatch")

        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv("10.0.0.2:50052,10.0.0.1:50052", "RPC0,RPC1", "1,1"),
                **common,
            )
        self.assertEqual(raised.exception.code, "command_device_mismatch")

        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=["llama-server", "--rpc", "10.0.0.1:50052,10.0.0.2:50052",
                      "--device", "RPC0,RPC1"],
                **common,
            )
        self.assertEqual(raised.exception.code, "invalid_command")

        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv(
                    "10.0.0.1:50052,10.0.0.2:50052", "RPC0,RPC1,RPC2", "1,1,1"
                ),
                **common,
            )
        self.assertIn(
            raised.exception.code,
            {"command_device_mismatch", "tensor_split_cardinality"},
        )

    def test_layer_range_coverage_and_impossible_placement_rejected(self):
        rows = [
            _device(
                "RPC0",
                "10.0.0.1:50052",
                total_mib=16000,
                free_mib=8000,
                layer_range=[0, 2],
                layers=2,
                split=2,
            ),
        ]
        placement = {"tensor_split": "2", "predicted_devices": rows}
        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv("10.0.0.1:50052", "RPC0", "2"),
                devices=rows,
                placement=placement,
                layer_sizes_mib=[10, 10, 10],
                kv_mib=0,
            )
        self.assertEqual(raised.exception.code, "invalid_layer_placement")

        too_many = [
            _device(
                f"RPC{i}",
                f"10.0.0.{i + 1}:50052",
                total_mib=16000,
                free_mib=8000,
                layers=1,
                split=1,
                layer_range=[i, i + 1],
            )
            for i in range(2)
        ]
        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv(
                    "10.0.0.1:50052,10.0.0.2:50052", "RPC0,RPC1", "1,1"
                ),
                devices=too_many,
                placement={"tensor_split": "1,1", "predicted_devices": too_many},
                layer_sizes_mib=[20],
                kv_mib=0,
            )
        # Layer ranges [0,1],[1,2] cover 2 layers vs model 1 layer.
        self.assertEqual(raised.exception.code, "invalid_layer_placement")

    def test_shared_unified_memory_pool_counted_once(self):
        rows = [
            _device(
                "RPC0",
                "100.1.1.1:50052",
                total_mib=8000,
                free_mib=4000,
                kind="phone",
                shared_group="unified:100.1.1.1",
                layers=1,
                split=1,
                layer_range=[0, 1],
            ),
            _device(
                "RPC1",
                "100.1.1.1:50052",
                total_mib=8000,
                free_mib=4000,
                kind="phone",
                shared_group="unified:100.1.1.1",
                layers=1,
                split=1,
                layer_range=[1, 2],
            ),
        ]
        placement = {"tensor_split": "1,1", "predicted_devices": rows}
        argv = _argv("100.1.1.1:50052", "RPC0,RPC1", "1,1")
        # Each 1500 MiB allocation fits its individual budget, but together
        # 3000 MiB exceeds the single 4000 MiB shared pool after reserves
        # (safety 768 + 2*(192+128) = 1408 => 2592 MiB usable).
        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=argv,
                devices=rows,
                placement=placement,
                layer_sizes_mib=[1500, 1500],
                kv_mib=0,
            )
        self.assertTrue(raised.exception.deficits[0].get("shared_pool"))
        self.assertEqual(raised.exception.code, "capacity_deficit")

        # A smaller model fits both the shared pool and individual budgets.
        result = validate_launch_admission(
            argv=argv,
            devices=rows,
            placement=placement,
            layer_sizes_mib=[1000, 1000],
            kv_mib=0,
        )
        self.assertTrue(result["ok"])
        self.assertTrue(result["shared_groups"][0]["shared"])

    def test_malformed_and_missing_gguf_rejected_safely(self):
        rows = [
            _device(
                "RPC0",
                "10.0.0.1:50052",
                total_mib=16000,
                free_mib=8000,
                layers=1,
                split=1,
                layer_range=[0, 1],
            )
        ]
        placement = {"tensor_split": "1", "predicted_devices": rows}
        argv = _argv("10.0.0.1:50052", "RPC0", "1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            malformed = root / "bad.gguf"
            malformed.write_bytes(b"not a gguf file at all")
            with self.assertRaises(AdmissionError) as raised:
                validate_launch_admission(
                    argv=argv,
                    devices=rows,
                    placement=placement,
                    model_path=malformed,
                    kv_mib=0,
                )
            self.assertEqual(raised.exception.code, "invalid_gguf")
            self.assertIn("GGUF", str(raised.exception))

            missing = root / "missing.gguf"
            with self.assertRaises(AdmissionError) as raised:
                validate_launch_admission(
                    argv=argv,
                    devices=rows,
                    placement=placement,
                    model_path=missing,
                    kv_mib=0,
                )
            self.assertEqual(raised.exception.code, "model_unavailable")

        no_model = validate_launch_admission(
            argv=argv,
            devices=rows,
            placement=placement,
            ctx=2048,
            allow_missing_model=True,
        )
        self.assertTrue(no_model["ok"])
        self.assertFalse(no_model["capacity_checked"])
        self.assertEqual(no_model["code"], "admitted_structural_only")

    def test_explicit_tensor_table_and_placement_without_argv(self):
        rows = [
            _device(
                "RPC0",
                "10.0.0.1:50052",
                total_mib=16000,
                free_mib=8000,
                layers=1,
                split=1,
                layer_range=[0, 1],
            )
        ]
        placement = {"tensor_split": "1", "predicted_devices": rows}
        result = validate_launch_admission(
            devices=rows,
            placement=placement,
            tensor_sizes={
                "blk.0.attn_q.weight": 1024 * 1024,
                "blk.0.ffn_gate_exps.weight": 2 * 1024 * 1024,
                "token_embd.weight": 512 * 1024,
                "output.weight": 512 * 1024,
            },
            kv_mib=0,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["model"]["source"], "explicit_tensor_table")
        self.assertAlmostEqual(result["devices"][0]["requested_mib"], 4.0, places=3)

    def test_missing_memory_evidence_fails_closed(self):
        rows = [
            {
                "id": "RPC0",
                "endpoint": "10.0.0.1:50052",
                "kind": "gpu",
                "layers": 1,
                "split": 1,
                "layer_range": [0, 1],
            }
        ]
        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv("10.0.0.1:50052", "RPC0", "1"),
                devices=rows,
                placement={"tensor_split": "1", "predicted_devices": rows},
                layer_sizes_mib=[10],
                kv_mib=0,
            )
        self.assertEqual(raised.exception.code, "memory_evidence_missing")

    def test_kv_and_reserves_reduce_usable_budget(self):
        rows = [
            _device(
                "RPC0",
                "10.0.0.1:50052",
                total_mib=2047,
                free_mib=900,
                layers=1,
                split=1,
                layer_range=[0, 1],
            )
        ]
        placement = {"tensor_split": "1", "predicted_devices": rows}
        argv = _argv("10.0.0.1:50052", "RPC0", "1")
        # free 900 - safety 384 - compute 192 - rpc 128 - kv 100 = 96 MiB
        result = validate_launch_admission(
            argv=argv,
            devices=rows,
            placement=placement,
            layer_sizes_mib=[90],
            kv_mib=100,
        )
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["devices"][0]["usable_mib"], 96.0, places=2)
        with self.assertRaises(AdmissionError):
            validate_launch_admission(
                argv=argv,
                devices=rows,
                placement=placement,
                layer_sizes_mib=[100],
                kv_mib=100,
            )


if __name__ == "__main__":
    unittest.main()
