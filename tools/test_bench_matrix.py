#!/usr/bin/env python3
"""Unit tests for Stage B bench_matrix harness (dry-run + mocked live)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from io import BytesIO, TextIOWrapper
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
DASHBOARD = ROOT / "cluster-dashboard"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(DASHBOARD))

import bench_matrix  # noqa: E402
import benchmark_db  # noqa: E402
import device_profiles  # noqa: E402

_TEMP_DB_DIR = None
_DEFAULT_DB_PATCH = None


def setUpModule():
    global _TEMP_DB_DIR, _DEFAULT_DB_PATCH
    _TEMP_DB_DIR = tempfile.TemporaryDirectory()
    _DEFAULT_DB_PATCH = patch.object(
        benchmark_db,
        "DEFAULT_DB_PATH",
        Path(_TEMP_DB_DIR.name) / "benchmarks.sqlite",
    )
    _DEFAULT_DB_PATCH.start()


def tearDownModule():
    global _TEMP_DB_DIR, _DEFAULT_DB_PATCH
    if _DEFAULT_DB_PATCH is not None:
        _DEFAULT_DB_PATCH.stop()
        _DEFAULT_DB_PATCH = None
    if _TEMP_DB_DIR is not None:
        _TEMP_DB_DIR.cleanup()
        _TEMP_DB_DIR = None


def operator_values(*cell_ids):
    return {
        cell_id: {
            "host": "mock-host",
            "binary": "mock-binary",
            "devices": ["mock-device"],
            "settings": {"mock": True},
        }
        for cell_id in cell_ids
    }


class MockPreparationAdapter:
    def __init__(self, observed_overrides=None, prepare_error=None, restore_error=None):
        self.observed_overrides = observed_overrides or {}
        self.prepare_error = prepare_error
        self.restore_error = restore_error
        self.events = []

    def snapshot(self, cfg, workload, cell):
        self.events.append(("snapshot", cfg.id, cell))
        return {"original": cfg.id}

    def prepare(self, cfg, workload, cell, original_state):
        self.events.append(("prepare", cfg.id, original_state))
        if self.prepare_error:
            raise RuntimeError(self.prepare_error)

    def observe(self, cfg, workload, cell):
        observation = {
            "configuration": {**cfg.runtime_config(), "operator": cell},
            "ready": True,
            "placement_match": True,
            "placement_verification": "runtime_verified",
            "actual_layer_alloc": {"mock-device": 1},
        }
        if cfg.use_rpc:
            observation["network_endpoints"] = ["127.0.0.1:50052"]
        observation.update(self.observed_overrides.get(cfg.id, {}))
        self.events.append(("observe", cfg.id))
        return observation

    def restore(self, cfg, workload, original_state):
        self.events.append(("restore", cfg.id, original_state))
        if self.restore_error:
            raise RuntimeError(self.restore_error)


class BenchMatrixTests(unittest.TestCase):
    def test_matrix_has_b1_through_b10(self):
        ids = [c.id for c in bench_matrix.MATRIX]
        self.assertEqual(ids, [f"B{i}" for i in range(1, 11)])
        self.assertEqual(len(bench_matrix.MATRIX_BY_ID), 10)

    def test_constants_match_plan(self):
        c = bench_matrix.MATRIX_CONSTANTS
        self.assertEqual(c["quant"], "Q4_K_M")
        self.assertEqual(c["ctx"], 2048)
        self.assertEqual(c["batch"], 128)
        self.assertEqual(c["ubatch"], 64)
        self.assertEqual(c["n_parallel"], 1)
        self.assertEqual(
            bench_matrix.EXPERIMENTAL_TOK_S_TARGETS, (2.0, 3.0, 5.0)
        )

    def test_dry_run_plan_no_db_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "b.sqlite"
            plan = bench_matrix.run_matrix(
                bench_matrix.resolve_configs(["B1", "B7"]),
                dry_run=True,
                db_path=db,
            )
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["status"], "dry_run")
            self.assertEqual(len(plan["cells"]), 2)
            self.assertEqual(plan["cells"][0]["id"], "B1")
            self.assertEqual(plan["cells"][1]["id"], "B7")
            self.assertEqual(plan["results"], [])
            self.assertFalse(db.is_file())

    def test_resolve_configs_unknown(self):
        with self.assertRaises(ValueError):
            bench_matrix.resolve_configs(["B99"])

    def test_mocked_one_config_stores_and_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "b.sqlite"
            execution_calls = []

            def executor(cfg, workload):
                execution_calls.append(cfg.id)
                return bench_matrix.RunMetrics(
                    load_time_s=12.0,
                    prefill_tok_s=40.0,
                    decode_tok_s=2.5,
                    ttft_ms=800.0 + (0 if cfg.id == "B1" else 200.0),
                    wall_s=50.0 if cfg.id == "B1" else 70.0,
                    e2e_s=50.0 if cfg.id == "B1" else 70.0,
                    output_tokens=128,
                    peak_ram_mib=9000.0,
                    peak_vram_mib=None,
                    network_rtt_ms=5.0,
                    temperature=None,
                    layer_split="48",
                    actual_layer_alloc={"CPU": 48},
                    restarts=0,
                    errors=[],
                    ok=True,
                    notes="mock",
                )

            adapter = MockPreparationAdapter()
            plan = bench_matrix.run_matrix(
                bench_matrix.resolve_configs(["B1", "B2"]),
                dry_run=False,
                output_tokens=128,
                warmup=1,
                reps=5,
                db_path=db,
                executor=executor,
                adapter=adapter,
                operator_config=operator_values("B1", "B2"),
                allow_config_mutations=True,
                allow_live_inference=True,
                model_hash="test-hash",
            )
            self.assertEqual(plan["status"], "completed")
            self.assertEqual(len(plan["results"]), 10)  # 2 configs × 5 reps
            self.assertEqual(len(execution_calls), 12)  # one warmup + five reps per cell
            import sqlite3

            connection = sqlite3.connect(str(db))
            try:
                status = connection.execute(
                    "SELECT status FROM benchmark_series WHERE series_id = ?",
                    (plan["benchmark_series_id"],),
                ).fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(status, "completed")
            self.assertEqual(
                [event[0] for event in adapter.events].count("restore"), 2
            )
            self.assertEqual(
                plan["results"][0]["observed_placement"]["actual_layer_alloc"],
                {"mock-device": 1},
            )

            rows = benchmark_db.list_matrix_runs("test-hash", db_path=db)
            self.assertEqual(len(rows), 10)
            sample = rows[0]
            self.assertIn(sample["matrix_id"], {"B1", "B2"})
            self.assertEqual(sample["batch"], 128)
            self.assertEqual(sample["ubatch"], 64)
            self.assertEqual(sample["n_parallel"], 1)
            self.assertEqual(sample["ctx"], 2048)
            self.assertEqual(sample["output_tokens"], 128)
            self.assertIsNone(sample["peak_vram_mib"])
            self.assertIsNone(sample["temperature"])

            e2e = plan["ranking_e2e"]
            self.assertEqual(e2e[0]["matrix_id"], "B1")
            self.assertEqual(e2e[0]["median_e2e_s"], 50.0)
            self.assertEqual(e2e[1]["matrix_id"], "B2")

            ttft = plan["ranking_ttft"]
            self.assertEqual(ttft[0]["matrix_id"], "B1")
            self.assertLess(ttft[0]["median_ttft_ms"], ttft[1]["median_ttft_ms"])

    def test_wrong_placement_rejected_before_measurement(self):
        calls = []

        def executor(cfg, workload):
            calls.append(cfg.id)
            return bench_matrix.RunMetrics(ok=True)

        cfg = bench_matrix.MATRIX_BY_ID["B1"]
        adapter = MockPreparationAdapter(
            observed_overrides={
                "B1": {
                    "configuration": bench_matrix.MATRIX_BY_ID["B2"].runtime_config()
                }
            }
        )
        result = bench_matrix.run_matrix(
            [cfg],
            dry_run=False,
            warmup=1,
            executor=executor,
            adapter=adapter,
            operator_config=operator_values("B1"),
            allow_config_mutations=True,
            allow_live_inference=True,
        )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(calls, [])
        self.assertEqual(result["results"][0]["phase"], "prepare")
        self.assertIn("placement mismatch", result["results"][0]["errors"][0])
        self.assertIn(("restore", "B1", {"original": "B1"}), adapter.events)

    def test_launch_verified_evidence_is_rejected_for_measurement(self):
        cfg = bench_matrix.MATRIX_BY_ID["B1"]
        observed = {
            "configuration": {**cfg.runtime_config(), "operator": operator_values("B1")["B1"]},
            "ready": True,
            "placement_match": True,
            "placement_verification": "launch_verified",
            "actual_layer_alloc": {"mock-device": 1},
        }
        with self.assertRaisesRegex(ValueError, "runtime_verified"):
            bench_matrix.verify_observed_placement(
                cfg, observed, operator_values("B1")["B1"]
            )

    def test_absent_operator_values_fail_before_adapter_or_measurement(self):
        adapter = MockPreparationAdapter()
        calls = []
        with self.assertRaisesRegex(ValueError, "no operator preparation values"):
            bench_matrix.run_matrix(
                [bench_matrix.MATRIX_BY_ID["B1"]],
                dry_run=False,
                executor=lambda *_: calls.append("execute"),
                adapter=adapter,
                operator_config={},
                allow_config_mutations=True,
                allow_live_inference=True,
            )
        self.assertEqual(adapter.events, [])
        self.assertEqual(calls, [])

    def test_operator_config_requires_host_binary_and_device_values(self):
        cfg = bench_matrix.MATRIX_BY_ID["B1"]
        for missing in ("host", "binary", "devices"):
            with self.subTest(missing=missing):
                cell = operator_values("B1")["B1"]
                del cell[missing]
                with self.assertRaisesRegex(ValueError, "must have exactly"):
                    bench_matrix.validate_operator_config(
                        {"schema_version": 1, "cells": {"B1": cell}}, [cfg]
                    )

    def test_absent_observed_configuration_fails_closed_and_restores(self):
        adapter = MockPreparationAdapter(observed_overrides={"B1": {"configuration": None}})
        calls = []
        result = bench_matrix.run_matrix(
            [bench_matrix.MATRIX_BY_ID["B1"]],
            dry_run=False,
            executor=lambda *_: calls.append("execute"),
            adapter=adapter,
            operator_config=operator_values("B1"),
            allow_config_mutations=True,
            allow_live_inference=True,
        )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["results"][0]["phase"], "prepare")
        self.assertEqual(calls, [])
        self.assertIn(("restore", "B1", {"original": "B1"}), adapter.events)

    def test_operator_value_mismatch_fails_before_measurement(self):
        requested = operator_values("B1")
        observed_config = {
            **bench_matrix.MATRIX_BY_ID["B1"].runtime_config(),
            "operator": {**requested["B1"], "host": "different-mock-host"},
        }
        adapter = MockPreparationAdapter(
            observed_overrides={"B1": {"configuration": observed_config}}
        )
        calls = []
        result = bench_matrix.run_matrix(
            [bench_matrix.MATRIX_BY_ID["B1"]],
            dry_run=False,
            executor=lambda *_: calls.append("execute"),
            adapter=adapter,
            operator_config=requested,
            allow_config_mutations=True,
            allow_live_inference=True,
        )
        self.assertEqual(result["results"][0]["phase"], "prepare")
        self.assertIn("placement mismatch", result["results"][0]["errors"][0])
        self.assertEqual(calls, [])
        self.assertIn(("restore", "B1", {"original": "B1"}), adapter.events)

    def test_readiness_and_placement_match_are_required(self):
        for override in (
            {"ready": False},
            {"placement_match": False},
        ):
            with self.subTest(override=override):
                adapter = MockPreparationAdapter(observed_overrides={"B1": override})
                calls = []
                result = bench_matrix.run_matrix(
                    [bench_matrix.MATRIX_BY_ID["B1"]],
                    dry_run=False,
                    executor=lambda *_: calls.append("execute"),
                    adapter=adapter,
                    operator_config=operator_values("B1"),
                    allow_config_mutations=True,
                    allow_live_inference=True,
                )
                self.assertEqual(result["results"][0]["phase"], "prepare")
                self.assertEqual(calls, [])
                self.assertIn(("restore", "B1", {"original": "B1"}), adapter.events)

    def test_prepare_failure_restores_original_state(self):
        adapter = MockPreparationAdapter(prepare_error="operator preparation failed")
        calls = []
        result = bench_matrix.run_matrix(
            [bench_matrix.MATRIX_BY_ID["B1"]],
            dry_run=False,
            executor=lambda *_: calls.append("execute"),
            adapter=adapter,
            operator_config=operator_values("B1"),
            allow_config_mutations=True,
            allow_live_inference=True,
        )
        self.assertEqual(result["results"][0]["phase"], "prepare")
        self.assertEqual(calls, [])
        self.assertIn(("restore", "B1", {"original": "B1"}), adapter.events)

    def test_measurement_exception_still_restores_original_state(self):
        adapter = MockPreparationAdapter()

        def fail_execution(*_):
            raise RuntimeError("mock measurement failure")

        with self.assertRaisesRegex(RuntimeError, "mock measurement failure"):
            bench_matrix.run_matrix(
                [bench_matrix.MATRIX_BY_ID["B1"]],
                dry_run=False,
                executor=fail_execution,
                adapter=adapter,
                operator_config=operator_values("B1"),
                allow_config_mutations=True,
                allow_live_inference=True,
            )
        self.assertIn(("restore", "B1", {"original": "B1"}), adapter.events)

    def test_live_requires_both_explicit_opt_ins(self):
        adapter = MockPreparationAdapter()
        with self.assertRaisesRegex(ValueError, "configuration-mutation opt-in"):
            bench_matrix.run_matrix(
                [bench_matrix.MATRIX_BY_ID["B1"]],
                dry_run=False,
                adapter=adapter,
                operator_config=operator_values("B1"),
                allow_live_inference=True,
            )
        self.assertEqual(adapter.events, [])
        with self.assertRaisesRegex(ValueError, "live-inference opt-in"):
            bench_matrix.run_matrix(
                [bench_matrix.MATRIX_BY_ID["B1"]],
                dry_run=False,
                adapter=adapter,
                operator_config=operator_values("B1"),
                allow_config_mutations=True,
            )
        self.assertEqual(adapter.events, [])

    def test_restore_failure_marks_run_failed(self):
        adapter = MockPreparationAdapter(restore_error="restore failed")
        executor_calls = []

        def executor(cfg, workload):
            executor_calls.append(cfg.id)
            return bench_matrix.RunMetrics(
                ok=True,
                errors=[],
                e2e_s=10.0,
                wall_s=10.0,
                ttft_ms=100.0,
                output_tokens=128,
                layer_split="48",
            )

        configs = bench_matrix.resolve_configs(["B1", "B2"])
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "benchmarks.sqlite"
            result = bench_matrix.run_matrix(
                configs,
                dry_run=False,
                executor=executor,
                adapter=adapter,
                operator_config=operator_values("B1", "B2"),
                allow_config_mutations=True,
                allow_live_inference=True,
                db_path=db,
                model_hash="restore-failure-model",
            )
            import sqlite3

            connection = sqlite3.connect(str(db))
            try:
                status = connection.execute(
                    "SELECT status FROM benchmark_series WHERE series_id = ?",
                    (result["benchmark_series_id"],),
                ).fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(status, "failed")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["results"][-1]["phase"], "restore")
        self.assertIn("restore failed", result["results"][-1]["errors"][0])
        self.assertEqual(executor_calls, ["B1"] * (bench_matrix.DEFAULT_REPS + 1))
        self.assertNotIn(("prepare", "B2", {"original": "B2"}), adapter.events)

    def test_observed_allocation_is_required(self):
        adapter = MockPreparationAdapter(
            observed_overrides={"B1": {"actual_layer_alloc": None}}
        )
        calls = []
        result = bench_matrix.run_matrix(
            [bench_matrix.MATRIX_BY_ID["B1"]],
            dry_run=False,
            executor=lambda *_: calls.append("execute"),
            adapter=adapter,
            operator_config=operator_values("B1"),
            allow_config_mutations=True,
            allow_live_inference=True,
        )
        self.assertEqual(result["results"][0]["phase"], "prepare")
        self.assertEqual(calls, [])
        self.assertIn(("restore", "B1", {"original": "B1"}), adapter.events)

    def test_rpc_observation_requires_active_network_endpoints(self):
        cfg = bench_matrix.MATRIX_BY_ID["B7"]
        operator = operator_values("B7")["B7"]
        observed = {
            "configuration": {**cfg.runtime_config(), "operator": operator},
            "ready": True,
            "placement_match": True,
            "placement_verification": "runtime_verified",
            "actual_layer_alloc": {"RPC0": 16},
        }
        with self.assertRaisesRegex(ValueError, "network_endpoints"):
            bench_matrix.verify_observed_placement(cfg, observed, operator)

        observed["network_endpoints"] = ["10.0.0.1:50052", "10.0.0.2:50053"]
        self.assertIs(bench_matrix.verify_observed_placement(cfg, observed, operator), observed)

    def test_streaming_ttft_is_captured_before_response_end(self):
        clock = {"now": 10.0}

        def lines():
            clock["now"] = 10.1
            yield b'data: {"choices":[{"delta":{"content":" "}}]}\n'
            clock["now"] = 10.3
            yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n'
            clock["now"] = 20.0
            yield b"data: [DONE]\n"

        chunks = list(
            bench_matrix.iter_sse_chunks(
                lines(), 10.0, clock=lambda: clock["now"]
            )
        )
        self.assertEqual(len(chunks), 2)
        self.assertIsNone(chunks[0][1])
        self.assertAlmostEqual(chunks[1][1], 300.0)
        self.assertEqual(clock["now"], 20.0)

    def test_live_executor_records_server_runtime_version(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def __iter__(self):
                return iter(
                    [
                        b'data: {"choices":[{"delta":{"content":"hello"}}],'
                        b'"usage":{"completion_tokens":1},"timings":{}}\n',
                        b"data: [DONE]\n",
                    ]
                )

        with (
            patch(
                "bench_matrix._http_json",
                side_effect=[
                    (200, {"status": "ok"}, 0.0),
                    (200, {"version": "b5000"}, 0.0),
                ],
            ),
            patch("bench_matrix.urllib.request.urlopen", return_value=FakeResponse()),
        ):
            metrics = bench_matrix.default_live_executor(
                bench_matrix.MATRIX_BY_ID["B1"],
                {"base_url": "http://127.0.0.1:8080", "output_tokens": 1},
            )

        self.assertTrue(metrics.ok)
        self.assertEqual(metrics.engine_version, "b5000")

    def test_cli_dry_run_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plan.json"
            rc = bench_matrix.main(
                ["--dry-run", "--only", "B5", "--json-out", str(out)]
            )
            self.assertEqual(rc, 0)
            plan = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(plan["dry_run"])
            self.assertEqual(len(plan["cells"]), 1)
            self.assertEqual(plan["cells"][0]["id"], "B5")
            self.assertTrue(plan["cells"][0]["loopback_rpc"])

    def test_cli_refuses_full_live(self):
        rc = bench_matrix.main([])
        self.assertEqual(rc, 2)

    def test_cli_refusal_is_safe_for_cp1252_console(self):
        output = BytesIO()
        console = TextIOWrapper(output, encoding="cp1252", errors="strict")
        with patch("sys.stderr", console):
            rc = bench_matrix.main([])
            console.flush()
        self.assertEqual(rc, 2)
        self.assertIn("B1-B10", output.getvalue().decode("cp1252"))

    def test_cli_refuses_live_without_explicit_mutation_and_inference_opt_in(self):
        rc = bench_matrix.main(["--only", "B1"])
        self.assertEqual(rc, 2)

    def test_cli_prints_adapter_schema_without_live_actions(self):
        output = BytesIO()
        console = TextIOWrapper(output, encoding="utf-8")
        with patch("sys.stdout", console):
            rc = bench_matrix.main(["--print-adapter-schema"])
            console.flush()
        self.assertEqual(rc, 0)
        schema = json.loads(output.getvalue().decode("utf-8"))
        self.assertIn("cells", schema["properties"])
        self.assertEqual(
            schema["properties"]["cells"]["additionalProperties"]["required"],
            ["host", "binary", "devices", "settings"],
        )

    def test_cli_requires_operator_config_before_live_adapter(self):
        output = BytesIO()
        console = TextIOWrapper(output, encoding="utf-8")
        with patch("sys.stderr", console):
            rc = bench_matrix.main(
                [
                    "--only",
                    "B1",
                    "--prepare-adapter",
                    "missing:factory",
                    "--allow-config-mutations",
                    "--allow-live-inference",
                ]
            )
            console.flush()
        self.assertEqual(rc, 2)
        self.assertIn("operator host/binary/device values", output.getvalue().decode("utf-8"))


class BenchmarkDbMatrixTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "benchmarks.sqlite"
        benchmark_db.init_db(self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_migration_adds_matrix_columns(self):
        # Fresh DB should expose matrix columns via PRAGMA.
        import sqlite3

        conn = sqlite3.connect(str(self.db))
        cols = {r[1] for r in conn.execute("PRAGMA table_info(runs)").fetchall()}
        conn.close()
        for name, _ in benchmark_db._MATRIX_COLUMNS:
            self.assertIn(name, cols)

    def test_rank_skips_mismatched_output_length(self):
        workers = [{"id": "x", "endpoint": "e"}]
        benchmark_db.record_run(
            "m",
            workers,
            matrix_id="B1",
            matrix_label="PC CPU",
            e2e_s=10.0,
            output_tokens=128,
            ttft_ms=100.0,
            db_path=self.db,
        )
        benchmark_db.record_run(
            "m",
            workers,
            matrix_id="B1",
            e2e_s=99.0,
            output_tokens=256,
            ttft_ms=900.0,
            db_path=self.db,
        )
        ranked = benchmark_db.rank_by_median_e2e("m", output_tokens=128, db_path=self.db)
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["median_e2e_s"], 10.0)
        ttft = benchmark_db.rank_by_median_ttft("m", output_tokens=128, db_path=self.db)
        self.assertEqual(ttft[0]["median_ttft_ms"], 100.0)

    def test_rank_uses_wall_when_e2e_missing(self):
        workers = ["w"]
        benchmark_db.record_run(
            "m",
            workers,
            matrix_id="B3",
            wall_s=33.0,
            e2e_s=None,
            output_tokens=64,
            db_path=self.db,
        )
        ranked = benchmark_db.rank_by_median_e2e("m", output_tokens=64, db_path=self.db)
        self.assertEqual(ranked[0]["median_e2e_s"], 33.0)

    def test_store_metrics_persists_observed_workers_and_network_key(self):
        cfg = bench_matrix.MATRIX_BY_ID["B1"]
        devices = [
            {"id": "RPC0", "endpoint": "10.0.0.1:50052"},
            {"id": "RPC1", "endpoint": "10.0.0.2:50053"},
        ]
        metrics = bench_matrix.RunMetrics(
            actual_layer_alloc={"devices": devices},
            engine_version="b5000",
            e2e_s=10.0,
            ttft_ms=100.0,
            output_tokens=128,
        )
        stored = bench_matrix.store_metrics(
            cfg,
            metrics,
            model_hash=bench_matrix.model_hash_for_constants(),
            db_path=self.db,
        )

        self.assertEqual(
            stored["device_config_key"],
            benchmark_db.make_device_config_key(devices),
        )
        rows = bench_matrix.stage_f_profiles.read_benchmark_runs(self.db)
        self.assertEqual(
            rows[0]["network_key"],
            bench_matrix.stage_f_profiles.network_key_for_endpoints(
                ["10.0.0.1:50052", "10.0.0.2:50053"]
            ),
        )

    def test_legacy_record_run_still_works(self):
        row = benchmark_db.record_run(
            "legacy",
            ["a"],
            layer_split="1,1",
            decode_tok_s=1.5,
            db_path=self.db,
        )
        self.assertIsNone(row.get("matrix_id") or None)
        best = benchmark_db.best_cached_split(
            "legacy",
            benchmark_db.make_device_config_key(["a"]),
            db_path=self.db,
        )
        self.assertEqual(best["decode_tok_s"], 1.5)


class DeviceProfilesInvalidateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "device_profiles.json"

    def tearDown(self):
        self._tmp.cleanup()

    def test_invalidate_clears_measured_not_identity(self):
        device_profiles.upsert_backend(
            "10.0.0.1:50052",
            {
                "cpu_id": "pc",
                "gpu_id": "1050",
                "ram_mib": 32000,
                "layer_ms": 4.0,
                "decode_tok_s": 3.0,
                "rtt_ms": 7.0,
                "last_benchmark_at": "2026-01-01T00:00:00+00:00",
            },
            path=self.path,
        )
        n = device_profiles.invalidate_measured(
            "10.0.0.1:50052",
            path=self.path,
            reason="model/ctx change",
        )
        self.assertEqual(n, 1)
        row = device_profiles.load_profiles(self.path)["backends"]["10.0.0.1:50052"]
        self.assertEqual(row["cpu_id"], "pc")
        self.assertEqual(row["ram_mib"], 32000)
        self.assertIsNone(row["layer_ms"])
        self.assertIsNone(row["decode_tok_s"])
        self.assertIsNone(row["rtt_ms"])
        self.assertIsNone(row["last_benchmark_at"])
        self.assertEqual(row["invalidate_reason"], "model/ctx change")
        self.assertEqual(device_profiles.get_layer_ms_map(self.path), {})

    def test_invalidate_all(self):
        device_profiles.upsert_backend("a:1", {"layer_ms": 1.0}, path=self.path)
        device_profiles.upsert_backend("b:1", {"layer_ms": 2.0}, path=self.path)
        n = device_profiles.invalidate_all_measured(path=self.path, reason="hw")
        self.assertEqual(n, 2)
        self.assertEqual(device_profiles.get_layer_ms_map(self.path), {})


if __name__ == "__main__":
    unittest.main()
