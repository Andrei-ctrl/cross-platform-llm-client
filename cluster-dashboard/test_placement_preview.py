#!/usr/bin/env python3
"""Deterministic tests for unified model metadata and placement preview."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import distributed
import gguf_inspect
from test_gguf_inspect import pack_kv_string, pack_kv_u32, write_gguf

REAL_QWEN35_PATH = Path(
    "/var/lib/compute-kombinat/models/Qwen_Qwen3.5-35B-A3B-Q3_K_M.gguf"
)


def _qwen35_tensors() -> list[tuple[str, list[int], int]]:
    """41 blocks (40 transformer + 1 nextn) with uneven MoE bytes."""
    tensors: list[tuple[str, list[int], int]] = []
    for index in range(41):
        if index == 40:
            # Prediction block tensors under blk.40.nextn.*
            tensors.append((f"blk.{index}.nextn.eh_proj.weight", [16], 0))
            tensors.append((f"blk.{index}.nextn.shared_head_norm.weight", [8], 0))
            continue
        # Uneven widths across blocks (F32 = width * 4 bytes).
        width = 8 + (index % 5) * 4
        tensors.append((f"blk.{index}.attn_qkv.weight", [width], 0))
        tensors.append((f"blk.{index}.attn_output.weight", [width], 0))
        if index % 4 == 0:
            tensors.append((f"blk.{index}.ffn_gate_exps.weight", [64], 8))  # Q8_0
    tensors.append(("token_embd.weight", [32], 0))
    tensors.append(("output_norm.weight", [16], 0))
    tensors.append(("output.weight", [32], 0))
    return tensors


def _write_qwen35_gguf(path: Path, *, extra_bytes: int = 0) -> tuple[Path, int]:
    kvs = (
        pack_kv_string("general.architecture", "qwen35moe")
        + pack_kv_u32("qwen35moe.block_count", 41)
        + pack_kv_u32("qwen35moe.context_length", 262144)
        + pack_kv_u32("qwen35moe.expert_count", 256)
        + pack_kv_u32("qwen35moe.expert_used_count", 8)
    )
    tensors = _qwen35_tensors()
    write_gguf(path, kvs=kvs, kv_count=5, tensors=tensors)
    if extra_bytes:
        with path.open("ab") as handle:
            handle.write(b"\x00" * extra_bytes)
    total = sum(gguf_inspect.tensor_nbytes(dims, gtype) for _, dims, gtype in tensors)
    return path, total


def _devices(free_mib: int = 12000, total_mib: int = 16000) -> list[dict]:
    return [
        {
            "id": "RPC0",
            "endpoint": "10.0.0.1:50052",
            "total_mib": total_mib,
            "free_mib": free_mib,
        },
        {
            "id": "RPC1",
            "endpoint": "10.0.0.2:50052",
            "total_mib": total_mib,
            "free_mib": free_mib,
        },
    ]


class PlacementPreviewTests(unittest.TestCase):
    def test_model_metadata_reports_exact_qwen_like_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, total_bytes = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            metadata = distributed.inspect_model_metadata(path)
            self.assertTrue(metadata["ok"], metadata.get("error"))
            self.assertTrue(metadata["available"])
            self.assertEqual(metadata["metadata_source"], "gguf")
            self.assertEqual(metadata["architecture"], "qwen35moe")
            self.assertEqual(metadata["n_layers"], 41)
            self.assertEqual(metadata["transformer_blocks"], 40)
            self.assertEqual(metadata["prediction_blocks"], 1)
            self.assertEqual(metadata["prediction_layers"], [40])
            self.assertEqual(metadata["tensor_weight_bytes"], total_bytes)
            self.assertEqual(metadata["file_size_bytes"], path.stat().st_size)
            self.assertEqual(metadata["context_length"], 262144)
            self.assertTrue(metadata["moe"])
            self.assertEqual(metadata["expert_count"], 256)

    def test_qwen_like_preview_uses_41_layers_and_exact_tensor_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Extra file bytes prove placement uses exact tensor bytes, not file size.
            path, total_bytes = _write_qwen35_gguf(
                Path(tmp) / "qwen35.gguf", extra_bytes=4096
            )
            preview = distributed.build_placement_preview(
                path, rpc_devices=_devices(), mode="fastest", ctx=2048
            )
            self.assertTrue(preview["ok"], preview.get("error"))
            self.assertTrue(preview["available"])
            self.assertEqual(preview["model"]["n_layers"], 41)
            self.assertEqual(preview["model"]["transformer_blocks"], 40)
            self.assertEqual(preview["model"]["prediction_blocks"], 1)
            self.assertEqual(preview["plan"]["n_layers"], 41)
            self.assertNotEqual(preview["plan"]["n_layers"], 1)
            self.assertNotEqual(preview["plan"]["n_layers"], 204)
            self.assertAlmostEqual(
                preview["plan"]["weight_mib"],
                total_bytes / (1024.0 * 1024.0),
                places=9,
            )
            self.assertNotAlmostEqual(
                preview["model"]["file_size_mib"],
                preview["model"]["tensor_weight_mib"],
                places=3,
            )
            self.assertEqual(
                sum(row["layers"] for row in preview["devices"]), 41
            )

    def test_fingerprint_changes_with_model_mode_ctx_and_device_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path_a, _ = _write_qwen35_gguf(root / "model-a.gguf")
            path_b, _ = _write_qwen35_gguf(root / "model-b.gguf")

            base = distributed.build_placement_preview(
                path_a, rpc_devices=_devices(free_mib=12000), mode="fastest", ctx=2048
            )
            self.assertTrue(base["ok"], base.get("error"))
            fingerprint = base["fingerprint"]
            self.assertEqual(len(fingerprint), 64)
            int(fingerprint, 16)

            changed_mode = distributed.build_placement_preview(
                path_a, rpc_devices=_devices(free_mib=12000), mode="balanced", ctx=2048
            )
            self.assertNotEqual(changed_mode["fingerprint"], fingerprint)

            changed_ctx = distributed.build_placement_preview(
                path_a, rpc_devices=_devices(free_mib=12000), mode="fastest", ctx=4096
            )
            self.assertNotEqual(changed_ctx["fingerprint"], fingerprint)

            changed_memory = distributed.build_placement_preview(
                path_a, rpc_devices=_devices(free_mib=10000), mode="fastest", ctx=2048
            )
            self.assertNotEqual(changed_memory["fingerprint"], fingerprint)

            changed_model = distributed.build_placement_preview(
                path_b, rpc_devices=_devices(free_mib=12000), mode="fastest", ctx=2048
            )
            self.assertNotEqual(changed_model["fingerprint"], fingerprint)

            # Repeating identical inputs is stable.
            repeated = distributed.build_placement_preview(
                path_a, rpc_devices=_devices(free_mib=12000), mode="fastest", ctx=2048
            )
            self.assertEqual(repeated["fingerprint"], fingerprint)

    def test_malformed_readable_gguf_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            malformed = root / "malformed.gguf"
            malformed.write_bytes(b"GGUF" + struct.pack("<I", 3) + b"\x00" * 4)
            metadata = distributed.inspect_model_metadata(malformed)
            self.assertFalse(metadata["ok"])
            self.assertFalse(metadata["available"])
            self.assertIn("malformed", (metadata["error"] or "").lower())

            preview = distributed.build_placement_preview(
                malformed, rpc_devices=_devices()
            )
            self.assertFalse(preview["ok"])
            self.assertFalse(preview["available"])
            self.assertIn("malformed", (preview["error"] or "").lower())
            self.assertEqual(preview["devices"], [])
            self.assertTrue(preview["fingerprint"])
            self.assertFalse(preview["capacity"]["sufficient"])

            truncated = root / "truncated.gguf"
            kvs = pack_kv_string("general.architecture", "llama") + pack_kv_u32(
                "llama.block_count", 1
            )
            write_gguf(
                truncated,
                kvs=kvs,
                kv_count=2,
                tensors=[("blk.0.attn_q.weight", [32], 0)],
                include_payload=True,
                payload_truncate=100,
            )
            truncated_preview = distributed.build_placement_preview(
                truncated, rpc_devices=_devices()
            )
            self.assertFalse(truncated_preview["ok"])
            self.assertFalse(truncated_preview["available"])
            self.assertIn("truncated", (truncated_preview["error"] or "").lower())

    def test_capacity_deficit_message_and_deficit_when_insufficient(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, total_bytes = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            preview = distributed.build_placement_preview(
                path,
                rpc_devices=[
                    {
                        "id": "RPC0",
                        "endpoint": "10.0.0.1:50052",
                        "total_mib": 2047,
                        "free_mib": 100,
                    },
                    {
                        "id": "RPC1",
                        "endpoint": "10.0.0.2:50052",
                        "total_mib": 2047,
                        "free_mib": 100,
                    },
                ],
            )
            self.assertFalse(preview["ok"])
            self.assertTrue(preview["available"])
            capacity = preview["capacity"]
            self.assertFalse(capacity["sufficient"])
            self.assertGreater(capacity["deficit_mib"], 0)
            self.assertAlmostEqual(
                capacity["deficit_mib"],
                max(0.0, capacity["need_mib"] - capacity["have_mib"]),
                places=6,
            )
            self.assertAlmostEqual(
                capacity["weight_mib"],
                total_bytes / (1024.0 * 1024.0),
                places=9,
            )
            self.assertEqual(capacity["allocatable_mib"], capacity["have_mib"])
            message = capacity["message"]
            self.assertIn("Insufficient capacity", message)
            self.assertIn("MiB", message)
            self.assertIn("free at least", message.lower())

    def test_preview_matches_estimate_placement_n_layers_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            devices = _devices(free_mib=9000)
            preview = distributed.build_placement_preview(
                path,
                rpc_devices=devices,
                mode="balanced",
                ctx=4096,
                min_devices=2,
            )
            self.assertTrue(preview["ok"], preview.get("error"))
            direct = distributed.estimate_placement(
                [dict(row) for row in devices],
                0.0,
                4096,
                preview["model"]["approx_params"],
                None,
                mode="balanced",
                model_path=path,
                min_devices=2,
            )
            self.assertTrue(direct["ok"], direct.get("error"))
            self.assertEqual(preview["plan"]["n_layers"], direct["n_layers"])
            self.assertEqual(preview["plan"]["n_layers"], 41)
            self.assertEqual(preview["plan"]["tensor_split"], direct["tensor_split"])
            self.assertEqual(
                preview["plan"]["predicted_devices"], direct["predicted_devices"]
            )
            self.assertEqual(preview["plan"]["weight_mib"], direct["weight_mib"])

    def test_no_online_devices_fails_without_fabricated_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            preview = distributed.build_placement_preview(
                path,
                rpc_devices=[
                    {
                        "id": "RPC0",
                        "endpoint": "10.0.0.1:50052",
                        "total_mib": 16000,
                        "free_mib": 12000,
                        "worker": "down",
                    }
                ],
            )
            self.assertFalse(preview["ok"])
            self.assertFalse(preview["available"])
            self.assertIn("online", (preview["error"] or "").lower())
            self.assertEqual(preview["devices"], [])
            self.assertIn("warnings", preview)
            self.assertIsInstance(preview["warnings"], list)
            self.assertIn("capacity", preview)
            self.assertIsInstance(preview["computed_at"], float)

    def test_fingerprint_helper_accepts_preview_and_keyword_components(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            devices = _devices()
            preview = distributed.build_placement_preview(
                path, rpc_devices=devices, mode="fastest", ctx=2048
            )
            metadata = distributed.inspect_model_metadata(path)
            self.assertEqual(
                distributed.placement_preview_fingerprint(preview),
                preview["fingerprint"],
            )
            direct = distributed.placement_preview_fingerprint(
                model=metadata,
                ctx=2048,
                mode="fastest",
                auto_distribute=True,
                devices=devices,
            )
            repeated = distributed.placement_preview_fingerprint(
                model=metadata,
                ctx=2048,
                mode="fastest",
                auto_distribute=True,
                devices=devices,
            )
            self.assertEqual(direct, repeated)
            self.assertEqual(len(direct), 64)
            changed = distributed.placement_preview_fingerprint(
                model=metadata,
                ctx=4096,
                mode="fastest",
                auto_distribute=True,
                devices=devices,
            )
            self.assertNotEqual(changed, direct)

    @unittest.skipUnless(
        REAL_QWEN35_PATH.is_file(), "production Qwen3.5 GGUF is not present"
    )
    def test_real_qwen35_gguf_metadata(self):
        metadata = distributed.inspect_model_metadata(str(REAL_QWEN35_PATH))
        self.assertTrue(metadata["ok"], metadata.get("error"))
        self.assertTrue(metadata["available"])
        self.assertEqual(metadata["metadata_source"], "gguf")
        self.assertEqual(metadata["architecture"], "qwen35moe")
        self.assertEqual(metadata["n_layers"], 41)
        self.assertEqual(metadata["transformer_blocks"], 40)
        self.assertEqual(metadata["prediction_blocks"], 1)
        self.assertEqual(metadata["prediction_layers"], [40])
        self.assertAlmostEqual(metadata["tensor_weight_mib"], 16314.5, delta=0.2)
        self.assertAlmostEqual(
            metadata["file_size_mib"],
            17_117_951_808 / (1024.0 * 1024.0),
            places=6,
        )
        self.assertAlmostEqual(metadata["file_size_mib"], 16325.9, delta=1.5)
        self.assertEqual(metadata["file_size_bytes"], 17_117_951_808)


if __name__ == "__main__":
    unittest.main()
