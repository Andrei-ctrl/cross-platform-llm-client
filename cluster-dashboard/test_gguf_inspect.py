#!/usr/bin/env python3
"""Tests for the pure GGUF metadata/tensor inspector."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import gguf_inspect


def pack_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def pack_kv_string(key: str, value: str) -> bytes:
    return pack_string(key) + struct.pack("<I", 8) + pack_string(value)


def pack_kv_u32(key: str, value: int) -> bytes:
    return pack_string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def pack_kv_u8_array(key: str, values: bytes) -> bytes:
    return (
        pack_string(key)
        + struct.pack("<I", 9)
        + struct.pack("<I", 0)
        + struct.pack("<Q", len(values))
        + bytes(values)
    )


def pack_tensor(name: str, dims: list[int], ggml_type: int, offset: int) -> bytes:
    body = pack_string(name)
    body += struct.pack("<I", len(dims))
    for dim in dims:
        body += struct.pack("<Q", dim)
    body += struct.pack("<I", ggml_type)
    body += struct.pack("<Q", offset)
    return body


def write_gguf(
    path: Path,
    *,
    version: int = 3,
    kvs: bytes = b"",
    kv_count: int = 0,
    tensors: list[tuple[str, list[int], int]] | None = None,
    include_payload: bool = True,
    payload_truncate: int = 0,
    alignment: int = 32,
) -> Path:
    tensors = tensors or []
    entries: list[bytes] = []
    offset = 0
    for name, dims, ggml_type in tensors:
        entries.append(pack_tensor(name, dims, ggml_type, offset))
        try:
            offset += gguf_inspect.tensor_nbytes(dims, ggml_type)
        except gguf_inspect.GGUFInspectError:
            offset += 4
    header = (
        b"GGUF"
        + struct.pack("<I", version)
        + struct.pack("<Q", len(tensors))
        + struct.pack("<Q", kv_count)
        + kvs
        + b"".join(entries)
    )
    if include_payload:
        pad = (-len(header)) % alignment
        payload_len = max(0, offset - payload_truncate)
        path.write_bytes(header + b"\x00" * pad + b"\x00" * payload_len)
    else:
        path.write_bytes(header)
    return path


class GGUFInspectTests(unittest.TestCase):
    def test_v3_inspects_layers_and_non_layer_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            kvs = (
                pack_kv_string("general.architecture", "llama")
                + pack_kv_u32("llama.block_count", 2)
                + pack_kv_u32("general.file_type", 0)
            )
            write_gguf(
                path,
                kvs=kvs,
                kv_count=3,
                tensors=[
                    ("blk.0.attn_q.weight", [8], 0),  # F32: 32 bytes
                    ("blk.0.ffn_down.weight", [4], 0),  # F32: 16 bytes
                    ("blk.1.attn_q.weight", [8], 0),  # F32: 32 bytes
                    ("token_embd.weight", [8], 0),  # 32 bytes
                    ("output_norm.weight", [8], 0),  # 32 bytes
                    ("output.weight", [8], 0),  # 32 bytes
                ],
            )
            info = gguf_inspect.inspect_gguf(path)
            self.assertTrue(info.ok, info.error)
            self.assertEqual(info.version, 3)
            self.assertEqual(info.architecture, "llama")
            self.assertEqual(info.quant, "F32")
            self.assertEqual(info.n_layers, 2)
            self.assertEqual(info.layer_bytes, (48, 32))
            self.assertEqual(info.embedding_bytes, 32)
            self.assertEqual(info.output_bytes, 32)
            self.assertEqual(info.norm_bytes, 32)
            self.assertEqual(info.other_bytes, 0)
            self.assertEqual(info.total_bytes, 48 + 32 + 32 + 32 + 32)
            self.assertFalse(info.data_truncated)
            self.assertEqual(
                [tensor.role for tensor in info.tensors[:2]], ["layer", "layer"]
            )

    def test_v2_is_supported_and_header_only_fixture_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v2.gguf"
            kvs = (
                pack_kv_string("general.architecture", "llama")
                + pack_kv_u32("llama.block_count", 1)
            )
            write_gguf(
                path,
                version=2,
                kvs=kvs,
                kv_count=2,
                tensors=[("blk.0.attn_q.weight", [32], 8)],  # Q8_0 34 bytes
                include_payload=False,
            )
            info = gguf_inspect.inspect_gguf(path)
            self.assertTrue(info.ok, info.error)
            self.assertEqual(info.version, 2)
            # Q8_0: 32 elements = 1 block of 34 bytes.
            self.assertEqual(info.layer_bytes, (34,))
            self.assertEqual(info.total_bytes, 34)
            self.assertFalse(info.data_truncated)

    def test_uneven_moe_expert_tensors_grouped_by_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qwen35moe.gguf"
            kvs = (
                pack_kv_string("general.architecture", "qwen35moe")
                + pack_kv_u32("qwen35moe.block_count", 3)
                + pack_kv_u32("qwen35moe.expert_count", 256)
                + pack_kv_u32("qwen35moe.expert_used_count", 8)
            )
            write_gguf(
                path,
                kvs=kvs,
                kv_count=4,
                tensors=[
                    # layer 0: 64 + 68 = 132
                    ("blk.0.attn_qkv.weight", [16], 0),
                    ("blk.0.ffn_gate_exps.weight", [64], 8),
                    # layer 1: 64 + 272 + 272 = 608
                    ("blk.1.attn_qkv.weight", [16], 0),
                    ("blk.1.ffn_gate_exps.weight", [256], 8),
                    ("blk.1.ffn_down_exps.weight", [256], 8),
                    # layer 2: 64
                    ("blk.2.attn_qkv.weight", [16], 0),
                    ("token_embd.weight", [8], 0),
                    ("output_norm.weight", [8], 0),
                    ("output.weight", [8], 0),
                ],
            )
            info = gguf_inspect.inspect_gguf(path)
            self.assertTrue(info.ok, info.error)
            self.assertTrue(info.moe)
            self.assertEqual(info.expert_count, 256)
            self.assertEqual(info.n_layers, 3)
            self.assertEqual(info.layer_bytes, (132, 608, 64))
            self.assertEqual(info.layer_expert_bytes, (68, 544, 0))
            self.assertEqual(info.embedding_bytes, 32)
            self.assertEqual(info.output_bytes, 32)
            self.assertEqual(info.norm_bytes, 32)
            table = info.size_table
            self.assertIsNotNone(table)
            self.assertEqual(table.layer_bytes, (132, 608, 64))
            self.assertEqual(table.total_bytes, 132 + 608 + 64 + 32 + 32 + 32)

    def test_metadata_array_is_skipped_and_tensor_metadata_still_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "array.gguf"
            kvs = (
                pack_kv_u8_array("tokenizer.ggml.tokens", b"abcdef")
                + pack_kv_string("general.architecture", "llama")
                + pack_kv_u32("llama.block_count", 1)
            )
            write_gguf(
                path,
                kvs=kvs,
                kv_count=3,
                tensors=[("blk.0.attn_q.weight", [4], 0)],
            )
            info = gguf_inspect.inspect_gguf(path)
            self.assertTrue(info.ok, info.error)
            self.assertEqual(info.layer_bytes, (16,))
            self.assertEqual(info.architecture, "llama")

    def test_endian_guard_rejects_byte_swapped_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "big-endian.gguf"
            path.write_bytes(b"GGUF" + struct.pack(">I", 3) + struct.pack(">Q", 0) * 2)
            info = gguf_inspect.inspect_gguf(path)
            self.assertFalse(info.ok)
            self.assertIn("version", info.error or "")

    def test_malformed_files_return_errors_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = {
                "magic.gguf": b"NOPE" + b"\x00" * 32,
                "version.gguf": b"GGUF" + struct.pack("<I", 1) + b"\x00" * 16,
                "truncated-header.gguf": b"GGUF" + struct.pack("<I", 3),
                "truncated-tensors.gguf": (
                    b"GGUF"
                    + struct.pack("<I", 3)
                    + struct.pack("<Q", 8)
                    + struct.pack("<Q", 0)
                ),
                "empty.gguf": b"",
            }
            for name, data in cases.items():
                path = root / name
                path.write_bytes(data)
                info = gguf_inspect.inspect_gguf(path)
                self.assertFalse(info.ok, name)
                self.assertTrue(info.error, name)
                with self.assertRaises(gguf_inspect.GGUFInspectError):
                    gguf_inspect.inspect_gguf_strict(path)
            self.assertFalse(gguf_inspect.inspect_gguf(root / "missing.gguf").ok)

    def test_unknown_ggml_type_rejected_not_guessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unknown-type.gguf"
            write_gguf(
                path,
                kvs=pack_kv_string("general.architecture", "llama"),
                kv_count=1,
                tensors=[("blk.0.attn_q.weight", [4], 4)],  # removed Q4_2 type id
            )
            info = gguf_inspect.inspect_gguf(path)
            self.assertFalse(info.ok)
            self.assertIn("unsupported", (info.error or "").lower())

    def test_partial_payload_truncation_is_flagged_and_strict_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated-payload.gguf"
            kvs = pack_kv_u32("llama.block_count", 1)
            write_gguf(
                path,
                kvs=kvs,
                kv_count=1,
                tensors=[("blk.0.attn_q.weight", [32], 0)],  # 128 bytes
                include_payload=True,
                payload_truncate=100,
            )
            info = gguf_inspect.inspect_gguf(path)
            self.assertTrue(info.ok, info.error)
            self.assertTrue(info.data_truncated)
            with self.assertRaises(gguf_inspect.GGUFInspectError):
                gguf_inspect.inspect_gguf_strict(path)

    def test_prediction_nextn_block_is_counted_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qwen35-nextn.gguf"
            kvs = (
                pack_kv_string("general.architecture", "qwen35moe")
                + pack_kv_u32("qwen35moe.block_count", 3)
                + pack_kv_u32("qwen35moe.expert_count", 256)
            )
            write_gguf(
                path,
                kvs=kvs,
                kv_count=3,
                tensors=[
                    ("blk.0.attn_qkv.weight", [8], 0),
                    ("blk.1.attn_qkv.weight", [8], 0),
                    ("blk.2.nextn.eh_proj.weight", [8], 0),
                    ("blk.2.nextn.shared_head_norm.weight", [8], 0),
                    ("token_embd.weight", [8], 0),
                    ("output.weight", [8], 0),
                ],
            )
            info = gguf_inspect.inspect_gguf(path)
            self.assertTrue(info.ok, info.error)
            self.assertEqual(info.n_layers, 3)
            self.assertEqual(info.prediction_layers, (2,))
            self.assertEqual(info.prediction_blocks, 1)
            self.assertEqual(info.transformer_blocks, 2)
            payload = info.as_dict()
            self.assertEqual(payload["prediction_layers"], [2])
            self.assertEqual(payload["prediction_blocks"], 1)
            self.assertEqual(payload["transformer_blocks"], 2)

    def test_explicit_layer_and_tensor_tables(self):
        table = gguf_inspect.size_table_from_explicit(
            layer_bytes=[100, 200],
            embedding_bytes=10,
            output_bytes=20,
            norm_bytes=5,
            other_bytes=1,
        )
        self.assertEqual(table.n_layers, 2)
        self.assertEqual(table.total_bytes, 336)

        mib = gguf_inspect.size_table_from_layer_mib(
            [1.5, 2.5], embedding_bytes=1024 * 1024
        )
        self.assertEqual(mib.layer_bytes, (int(1.5 * 1024 * 1024), int(2.5 * 1024 * 1024)))

        from_tensors = gguf_inspect.size_table_from_tensor_sizes(
            {
                "blk.0.attn_q.weight": 40,
                "blk.0.ffn_gate_exps.weight": 100,
                "blk.2.attn_q.weight": 60,
                "token_embd.weight": 12,
                "output_norm.weight": 4,
                "output.weight": 12,
            }
        )
        self.assertEqual(from_tensors.layer_bytes, (140, 0, 60))
        self.assertEqual(from_tensors.embedding_bytes, 12)
        self.assertEqual(from_tensors.output_bytes, 12)
        self.assertEqual(from_tensors.norm_bytes, 4)
        self.assertTrue(from_tensors.moe)
        self.assertEqual(from_tensors.expert_bytes, 100)

        with self.assertRaises(ValueError):
            gguf_inspect.size_table_from_explicit(layer_bytes=[1], layer_sizes_mib=[1.0])
        with self.assertRaises(ValueError):
            gguf_inspect.size_table_from_explicit(layer_bytes=[-1])


if __name__ == "__main__":
    unittest.main()
