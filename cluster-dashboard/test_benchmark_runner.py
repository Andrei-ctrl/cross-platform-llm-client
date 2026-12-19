#!/usr/bin/env python3
"""Tests for the thread-safe live benchmark runner."""

from __future__ import annotations

import copy
import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

import benchmark_db
import benchmark_runner as br
import schedule_profiles


WORKERS = [
    {"id": "pc", "endpoint": "10.0.0.1:50052"},
    {"id": "phone", "endpoint": "10.0.0.2:50053"},
]
ENDPOINTS = ["10.0.0.1:50052", "10.0.0.2:50053"]
MODEL_HASH = benchmark_db.model_hash_for_config(
    model_id="m1",
    quant="Q4_0",
    ctx=2048,
    batch=128,
    ubatch=64,
    n_parallel=1,
)
NETWORK_KEY = schedule_profiles.network_key_for_endpoints(ENDPOINTS)
HARDWARE_KEY = benchmark_db.make_device_config_key(WORKERS)


def make_status(**overrides):
    status = {
        "running": True,
        "ready": True,
        "healthy": True,
        "orphan": False,
        "placement_match": True,
        "placement_verification": "runtime_verified",
        "runtime_version": "b5000",
        "actual_allocation": {
            "tensor_split": "4,4",
            "devices": [
                {"id": "RPC0", "layers": 16},
                {"id": "RPC1", "layers": 16},
            ],
            "source": "log",
            "device_observed": True,
        },
        "model_info": {
            "id": "m1",
            "quant": "Q4_0",
            "ctx": 2048,
            "batch": 128,
            "ubatch": 64,
            "n_parallel": 1,
        },
        "membership": {
            "endpoints": list(ENDPOINTS),
            "devices": copy.deepcopy(WORKERS),
            "profile": "balanced",
        },
    }
    status.update(overrides)
    return status


def make_config(**overrides):
    cfg = {
        "base_url": "http://llama.test:8080",
        "model_id": "m1",
        "quant": "Q4_0",
        "ctx": 2048,
        "batch": 128,
        "ubatch": 64,
        "n_parallel": 1,
        "device_config": copy.deepcopy(WORKERS),
        "layer_split": "4,4",
        "engine_version": "b5000",
        "prompt": "benchmark prompt",
        "max_tokens": 8,
        "timeout_s": 10.0,
    }
    cfg.update(overrides)
    return cfg


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += float(seconds)


def scripted_transport(script, captured=None):
    def transport(request, *, cancel_event, timeout_s, sleeper):
        if captured is not None:
            captured.append(
                {"request": request, "timeout_s": timeout_s}
            )
        for delay, raw in script:
            if delay:
                sleeper(delay)
            if cancel_event.is_set():
                return
            yield raw

    return transport


class BenchmarkRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "benchmarks.sqlite"
        self.clock = FakeClock()
        self.captured = []

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _runner(self, transport):
        return br.BenchmarkRunner(
            db_path=self.db,
            transport=transport,
            clock=self.clock,
            sleeper=self.clock.sleep,
        )

    def _chat_success_script(self):
        return [
            (0.1, b'data: {"choices":[{"delta":{"content":" "}}]}\n'),
            (0.2, b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n'),
            (
                0.7,
                b'data: {"choices":[{"delta":{"content":" world"}}],'
                b'"usage":{"prompt_tokens":12,"completion_tokens":5},'
                b'"timings":{"prompt_n":12,"prompt_ms":400,'
                b'"prompt_per_second":30.0,"predicted_n":5,'
                b'"predicted_ms":2000,"predicted_per_second":2.5}}\n',
            ),
            (0.0, b"data: [DONE]\n"),
        ]

    def _db_rows(self):
        connection = sqlite3.connect(str(self.db))
        connection.row_factory = sqlite3.Row
        try:
            return [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM runs ORDER BY id"
                ).fetchall()
            ]
        finally:
            connection.close()

    def test_successful_streaming_measurement_records_metrics(self):
        cfg = make_config(load_time_s=12.5, peak_ram_mib=1500.5, peak_vram_mib=512.0)
        runner = self._runner(
            scripted_transport(self._chat_success_script(), self.captured)
        )
        started = runner.start("m1", cfg, placement_status=make_status())
        self.assertIsNotNone(started["job_id"])
        status = runner.wait(5)
        self.assertEqual(status["state"], "completed", status)
        self.assertIsNone(status["error"])
        self.assertIsNotNone(status["run_id"])

        metrics = status["result"]["metrics"]
        self.assertTrue(metrics["ok"])
        self.assertAlmostEqual(metrics["ttft_ms"], 300.0)
        self.assertAlmostEqual(metrics["prefill_tok_s"], 30.0)
        self.assertAlmostEqual(metrics["decode_tok_s"], 2.5)
        self.assertAlmostEqual(metrics["e2e_s"], 1.0)
        self.assertAlmostEqual(metrics["wall_s"], 1.0)
        self.assertEqual(metrics["prompt_tokens"], 12)
        self.assertEqual(metrics["output_tokens"], 5)
        self.assertEqual(metrics["decode_tokens"], 5)
        self.assertAlmostEqual(metrics["load_time_s"], 12.5)
        self.assertAlmostEqual(metrics["peak_ram_mib"], 1500.5)
        self.assertAlmostEqual(metrics["peak_vram_mib"], 512.0)
        self.assertEqual(metrics["engine_version"], "b5000")
        self.assertEqual(metrics["model_hash"], MODEL_HASH)
        self.assertEqual(metrics["network_key"], NETWORK_KEY)
        self.assertEqual(status["result"]["device_config_key"], HARDWARE_KEY)
        self.assertEqual(metrics["ctx"], 2048)
        self.assertEqual(metrics["layer_split"], "4,4")

        self.assertEqual(len(self.captured), 1)
        request = self.captured[0]["request"]
        self.assertEqual(request.url, "http://llama.test:8080/v1/chat/completions")
        self.assertEqual(request.model, "m1")
        self.assertEqual(request.max_tokens, 8)
        self.assertEqual(request.timeout_s, 10.0)

        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["model_hash"], MODEL_HASH)
        self.assertEqual(row["device_config_key"], HARDWARE_KEY)
        self.assertEqual(row["layer_split"], "4,4")
        self.assertEqual(row["ctx"], 2048)
        self.assertAlmostEqual(row["ttft_ms"], 300.0)
        self.assertAlmostEqual(row["prefill_tok_s"], 30.0)
        self.assertAlmostEqual(row["decode_tok_s"], 2.5)
        self.assertAlmostEqual(row["e2e_s"], 1.0)
        self.assertAlmostEqual(row["load_time_s"], 12.5)
        self.assertAlmostEqual(row["peak_ram_mib"], 1500.5)
        self.assertAlmostEqual(row["peak_vram_mib"], 512.0)
        self.assertEqual(row["output_tokens"], 5)
        self.assertEqual(row["engine_version"], "b5000")
        self.assertEqual(row["network_key"], NETWORK_KEY)
        self.assertEqual(row["batch"], 128)
        self.assertEqual(row["ubatch"], 64)
        self.assertEqual(row["n_parallel"], 1)
        self.assertFalse(benchmark_db.has_run_errors(row["errors_json"]))
        allocation = json.loads(row["actual_layer_alloc"])
        self.assertEqual(allocation["tensor_split"], "4,4")
        self.assertEqual(allocation["source"], "log")
        notes = json.loads(row["notes"])
        self.assertEqual(notes["kind"], "benchmark_measurement")
        self.assertEqual(notes["category"], "live")
        self.assertEqual(notes["prompt_tokens"], 12)
        self.assertEqual(notes["job_id"], status["job_id"])

    def test_completion_endpoint_streams_and_derives_timings(self):
        script = [
            (0.25, b'data: {"content":"Hi"}\n'),
            (
                0.5,
                b'data: {"content":"","stop":true,"tokens_evaluated":9,'
                b'"tokens_predicted":3,"timings":{"prompt_n":9,'
                b'"prompt_ms":300,"predicted_n":3,"predicted_ms":1500}}\n',
            ),
            (0.0, b"data: [DONE]\n"),
        ]
        runner = self._runner(scripted_transport(script, self.captured))
        runner.start(
            "m1",
            make_config(endpoint="/completion", max_tokens=4),
            placement_status=make_status(),
        )
        status = runner.wait(5)
        self.assertEqual(status["state"], "completed", status)
        metrics = status["result"]["metrics"]
        self.assertAlmostEqual(metrics["ttft_ms"], 250.0)
        self.assertAlmostEqual(metrics["prefill_tok_s"], 30.0)
        self.assertAlmostEqual(metrics["decode_tok_s"], 2.0)
        self.assertAlmostEqual(metrics["e2e_s"], 0.75)
        self.assertEqual(metrics["prompt_tokens"], 9)
        self.assertEqual(metrics["output_tokens"], 3)
        request = self.captured[0]["request"]
        payload = br.build_request_payload(request)
        self.assertEqual(payload["prompt"], "benchmark prompt")
        self.assertEqual(payload["n_predict"], 4)
        self.assertTrue(payload["stream"])
        self.assertNotIn("messages", payload)

    def test_failure_records_errors_without_inventing_metrics(self):
        def failing_transport(request, *, cancel_event, timeout_s, sleeper):
            sleeper(0.2)
            yield b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n'
            raise ConnectionError("socket dropped")

        runner = self._runner(failing_transport)
        runner.start("m1", make_config(), placement_status=make_status())
        status = runner.wait(5)
        self.assertEqual(status["state"], "failed", status)
        self.assertIn("socket dropped", status["error"])
        metrics = status["result"]["metrics"]
        self.assertFalse(metrics["ok"])
        self.assertAlmostEqual(metrics["ttft_ms"], 200.0)
        self.assertIsNone(metrics["prefill_tok_s"])
        self.assertIsNone(metrics["decode_tok_s"])
        self.assertIsNone(metrics["prompt_tokens"])
        self.assertIsNone(metrics["output_tokens"])

        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertTrue(benchmark_db.has_run_errors(row["errors_json"]))
        self.assertIn("socket dropped", row["errors_json"])
        self.assertIsNone(row["prefill_tok_s"])
        self.assertIsNone(row["decode_tok_s"])
        self.assertIsNone(row["output_tokens"])
        self.assertAlmostEqual(row["ttft_ms"], 200.0)
        self.assertEqual(json.loads(row["notes"])["kind"], "benchmark_failure")

        history = runner.history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["kind"], "failed")
        self.assertFalse(history[0]["measured"])
        self.assertFalse(history[0]["load_only"])
        self.assertEqual(history[0]["status"], "failed")
        self.assertTrue(history[0]["errors"])

    def test_cancel_via_event_stops_job_and_does_not_record(self):
        begun = threading.Event()

        def cancel_transport(request, *, cancel_event, timeout_s, sleeper):
            yield b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n'
            begun.set()
            cancel_event.wait(5)
            return

        runner = self._runner(cancel_transport)
        runner.start("m1", make_config(timeout_s=30.0), placement_status=make_status())
        self.assertTrue(begun.wait(2))
        cancelled = runner.cancel()
        self.assertTrue(cancelled["cancel_requested"])
        status = runner.wait(5)
        self.assertEqual(status["state"], "cancelled", status)
        self.assertEqual(status["error"], "benchmark cancelled")
        self.assertEqual(status["errors"], ["benchmark cancelled"])
        self.assertEqual(runner.history(), [])
        self.assertFalse(self.db.exists())

    def test_concurrent_start_rejected(self):
        def blocking_transport(request, *, cancel_event, timeout_s, sleeper):
            cancel_event.wait(5)
            if False:  # pragma: no cover - keeps this a generator
                yield b""

        runner = self._runner(blocking_transport)
        first = runner.start("m1", make_config(), placement_status=make_status())
        with self.assertRaises(br.BenchmarkJobAlreadyRunningError):
            runner.start("m1", make_config(), placement_status=make_status())
        self.assertEqual(runner.status()["job_id"], first["job_id"])
        self.assertEqual(runner.status()["state"], "running")
        runner.cancel()
        self.assertEqual(runner.wait(5)["state"], "cancelled")

    def test_unverified_placement_refused_without_starting_or_recording(self):
        runner = self._runner(scripted_transport(self._chat_success_script()))
        bad_status = make_status(
            placement_verification="health_verified",
            placement_match=False,
        )
        with self.assertRaises(br.PlacementVerificationError) as ctx:
            runner.start("m1", make_config(), placement_status=bad_status)
        self.assertIn("runtime_verified", str(ctx.exception))
        self.assertIn("placement_match", str(ctx.exception))
        self.assertTrue(
            any("placement_verification" in reason for reason in ctx.exception.reasons)
        )
        self.assertEqual(runner.status()["state"], "idle")
        self.assertEqual(runner.history(), [])
        self.assertFalse(self.db.exists())

        mismatch = make_config(model_hash="wrong-model-hash")
        with self.assertRaises(br.PlacementVerificationError) as ctx:
            runner.start("m1", mismatch, placement_status=make_status())
        self.assertIn("model_hash", str(ctx.exception))
        self.assertEqual(runner.status()["state"], "idle")
        self.assertEqual(runner.history(), [])

        wrong_ctx = make_config(ctx=4096)
        with self.assertRaises(br.PlacementVerificationError) as ctx:
            runner.start("m1", wrong_ctx, placement_status=make_status())
        self.assertIn("ctx", str(ctx.exception))
        self.assertEqual(runner.status()["state"], "idle")

    def test_load_only_records_not_counted_as_measured_and_not_overwritten(self):
        runner = self._runner(scripted_transport(self._chat_success_script()))
        load_record = runner.record_load_event(
            MODEL_HASH,
            WORKERS,
            layer_split="4,4",
            ctx=2048,
            engine_version="b5000",
            load_time_s=12.5,
            note="startup load",
            created_at="2026-12-16T09:00:00+00:00",
        )
        legacy_load = benchmark_db.record_run(
            MODEL_HASH,
            WORKERS,
            layer_split="4,4",
            ctx=2048,
            engine_version="b5000",
            notes="schedule_mode=balanced;profile=balanced;placement_match=True",
            created_at="2026-12-16T09:30:00+00:00",
            db_path=self.db,
        )
        runner.start("m1", make_config(), placement_status=make_status())
        status = runner.wait(5)
        self.assertEqual(status["state"], "completed", status)

        history = runner.history()
        self.assertEqual(len(history), 3)
        by_id = {entry["run_id"]: entry for entry in history}
        measured_entry = by_id[status["run_id"]]
        self.assertEqual(measured_entry["kind"], "measured")
        self.assertTrue(measured_entry["measured"])
        self.assertFalse(measured_entry["load_only"])
        self.assertEqual(measured_entry["status"], "completed")
        for load_id in (load_record["id"], legacy_load["id"]):
            entry = by_id[load_id]
            self.assertEqual(entry["kind"], "load_only")
            self.assertFalse(entry["measured"])
            self.assertTrue(entry["load_only"])
            self.assertEqual(entry["status"], "load_only")
            for field_name in ("ttft_ms", "prefill_tok_s", "decode_tok_s", "e2e_s"):
                self.assertIsNone(entry[field_name])
        self.assertAlmostEqual(by_id[load_record["id"]]["load_time_s"], 12.5)
        self.assertEqual(
            sum(1 for entry in history if entry["measured"]), 1
        )
        self.assertEqual(
            sum(1 for entry in history if entry["load_only"]), 2
        )

        rows = {row["id"]: row for row in self._db_rows()}
        self.assertEqual(
            rows[load_record["id"]]["notes"],
            json.dumps(
                {
                    "category": "model_load",
                    "kind": "load_only",
                    "note": "startup load",
                    "state": "load_only",
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
        self.assertIsNone(rows[load_record["id"]]["ttft_ms"])
        self.assertIsNone(rows[load_record["id"]]["decode_tok_s"])
        self.assertEqual(
            rows[legacy_load["id"]]["notes"],
            "schedule_mode=balanced;profile=balanced;placement_match=True",
        )
        self.assertIsNone(rows[legacy_load["id"]]["decode_tok_s"])

        best = benchmark_db.best_cached_split(
            MODEL_HASH, HARDWARE_KEY, db_path=self.db
        )
        self.assertIsNotNone(best)
        self.assertEqual(best["id"], status["run_id"])

    def test_timeout_is_bounded_and_records_failure(self):
        script = [
            (0.5, b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n'),
            (5.0, b'data: {"choices":[{"delta":{"content":" late"}}]}\n'),
            (0.0, b"data: [DONE]\n"),
        ]
        runner = self._runner(scripted_transport(script))
        runner.start(
            "m1",
            make_config(timeout_s=2.0),
            placement_status=make_status(),
        )
        status = runner.wait(5)
        self.assertEqual(status["state"], "failed", status)
        self.assertIn("timeout after 2", status["error"])
        self.assertEqual(status["timeout_s"], 2.0)
        metrics = status["result"]["metrics"]
        self.assertAlmostEqual(metrics["ttft_ms"], 500.0)
        self.assertIsNone(metrics["prefill_tok_s"])
        self.assertIsNone(metrics["decode_tok_s"])

        # timeout is clamped to a hard upper bound
        runner2 = self._runner(scripted_transport(self._chat_success_script()))
        started = runner2.start(
            "m1",
            make_config(timeout_s=999999),
            placement_status=make_status(),
        )
        self.assertEqual(started["timeout_s"], br.MAX_TIMEOUT_S)
        self.assertEqual(runner2.wait(5)["state"], "completed")
        with self.assertRaises(ValueError):
            runner2.start(
                "m1",
                make_config(timeout_s=0),
                placement_status=make_status(),
            )

    def test_missing_metrics_stay_none(self):
        script = [
            (0.25, b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n'),
            (0.0, b"data: [DONE]\n"),
        ]
        runner = self._runner(scripted_transport(script))
        runner.start("m1", make_config(), placement_status=make_status())
        status = runner.wait(5)
        self.assertEqual(status["state"], "completed", status)
        metrics = status["result"]["metrics"]
        self.assertAlmostEqual(metrics["ttft_ms"], 250.0)
        self.assertAlmostEqual(metrics["e2e_s"], 0.25)
        self.assertIsNone(metrics["prefill_tok_s"])
        self.assertIsNone(metrics["decode_tok_s"])
        self.assertIsNone(metrics["prompt_tokens"])
        self.assertIsNone(metrics["output_tokens"])
        self.assertIsNone(metrics["decode_tokens"])
        self.assertIsNone(metrics["load_time_s"])
        self.assertIsNone(metrics["peak_ram_mib"])
        self.assertIsNone(metrics["peak_vram_mib"])
        row = self._db_rows()[0]
        self.assertIsNone(row["prefill_tok_s"])
        self.assertIsNone(row["decode_tok_s"])
        self.assertIsNone(row["output_tokens"])
        self.assertIsNone(row["load_time_s"])
        self.assertIsNone(row["peak_ram_mib"])
        self.assertIsNone(row["peak_vram_mib"])
        history = runner.history()
        self.assertEqual(history[0]["kind"], "measured")
        self.assertTrue(history[0]["measured"])
        self.assertIsNone(history[0]["prefill_tok_s"])
        self.assertIsNone(history[0]["decode_tok_s"])

        whitespace_runner = self._runner(
            scripted_transport(
                [
                    (0.1, b'data: {"choices":[{"delta":{"content":"   "}}]}\n'),
                    (0.0, b"data: [DONE]\n"),
                ]
            )
        )
        whitespace_runner.start(
            "m1", make_config(), placement_status=make_status()
        )
        ws_status = whitespace_runner.wait(5)
        self.assertEqual(ws_status["state"], "failed", ws_status)
        self.assertIn("no visible text", ws_status["error"])
        self.assertIsNone(ws_status["result"]["metrics"]["ttft_ms"])
        self.assertIsNone(ws_status["result"]["metrics"]["decode_tok_s"])

    def test_history_ordering_and_api_compatible_fields(self):
        benchmark_db.record_run(
            MODEL_HASH,
            WORKERS,
            layer_split="4,4",
            ctx=2048,
            notes="schedule_mode=balanced;profile=balanced;placement_match=True",
            created_at="2026-12-16T10:00:00+00:00",
            db_path=self.db,
        )
        t2 = benchmark_db.record_run(
            MODEL_HASH,
            WORKERS,
            layer_split="4,4",
            ctx=2048,
            ttft_ms=100.0,
            prefill_tok_s=5.0,
            decode_tok_s=2.0,
            e2e_s=4.0,
            output_tokens=10,
            engine_version="b5000",
            created_at="2026-12-16T11:00:00+00:00",
            db_path=self.db,
        )
        t3 = br.record_load_event(
            MODEL_HASH,
            WORKERS,
            layer_split="4,4",
            ctx=2048,
            load_time_s=5.0,
            created_at="2026-12-16T12:00:00+00:00",
            db_path=self.db,
        )
        t4 = benchmark_db.record_run(
            MODEL_HASH,
            WORKERS,
            layer_split="4,4",
            ctx=2048,
            ttft_ms=90.0,
            prefill_tok_s=6.0,
            decode_tok_s=3.0,
            e2e_s=3.0,
            output_tokens=11,
            matrix_id="B7",
            matrix_label="Current hetero",
            engine_version="b5000",
            notes=json.dumps(
                {
                    "kind": "benchmark_measurement",
                    "category": "matrix",
                    "state": "completed",
                }
            ),
            created_at="2026-12-16T13:00:00+00:00",
            db_path=self.db,
        )
        runner = self._runner(scripted_transport([]))
        history = runner.history(limit=10)
        self.assertEqual(
            [entry["run_id"] for entry in history],
            [t4["id"], t3["id"], t2["id"], 1],
        )
        self.assertEqual(
            [entry["kind"] for entry in history],
            ["measured", "load_only", "measured", "load_only"],
        )
        required_fields = {
            "created_at",
            "config_id",
            "ttft_ms",
            "prefill_tok_s",
            "decode_tok_s",
            "e2e_s",
            "kind",
            "measured",
            "load_only",
            "status",
        }
        for entry in history:
            self.assertTrue(required_fields <= set(entry))
        self.assertEqual(history[0]["config_id"], "B7")
        self.assertEqual(history[0]["category"], "matrix")
        self.assertEqual(history[2]["config_id"], HARDWARE_KEY)
        self.assertEqual(history[2]["ttft_ms"], 100.0)
        self.assertEqual(history[2]["decode_tok_s"], 2.0)
        self.assertEqual(history[2]["e2e_s"], 4.0)
        self.assertEqual(
            [entry["run_id"] for entry in runner.history(limit=2)],
            [t4["id"], t3["id"]],
        )

    def test_history_missing_db_and_provider_reverification_refusal(self):
        runner = self._runner(scripted_transport([]))
        self.assertEqual(runner.history(), [])

        statuses = [make_status(), make_status(placement_verification="health_verified")]
        calls = {"n": 0}

        def provider():
            index = min(calls["n"], len(statuses) - 1)
            calls["n"] += 1
            return statuses[index]

        provider_runner = self._runner(
            scripted_transport(self._chat_success_script())
        )
        provider_runner._status_provider = provider
        provider_runner.start("m1", make_config())
        status = provider_runner.wait(5)
        self.assertEqual(status["state"], "failed", status)
        self.assertIn("no longer verified", status["error"])
        self.assertIsNone(status["run_id"])
        self.assertEqual(provider_runner.history(), [])
        self.assertFalse(self.db.exists())


if __name__ == "__main__":
    unittest.main()
