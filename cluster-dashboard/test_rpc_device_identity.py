#!/usr/bin/env python3
"""Regression tests for global RPC device identity mapping (no local renumbering)."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core_profile
import distributed
import launch_plan as lp
import memory_admission
import placement_evidence
import server


WIN = "192.168.1.3:50052"
LINUX = "127.0.0.1:50053"
PHONE = "192.168.1.16:50052"


def _enum_row(endpoint: str, rid: str, kind: str, key: str | None = None) -> dict:
    return {
        "id": rid,
        "probe_id": rid,
        "runtime_device_id": rid,
        "device_key": key or f"{endpoint}|{rid}",
        "backend_id": key or f"{endpoint}|{rid}",
        "endpoint": endpoint,
        "kind": kind,
        "total_mib": 16000,
        "free_mib": 8000,
    }


def qwen_enumeration() -> list[dict]:
    return [
        _enum_row(WIN, "RPC0", "gpu"),
        _enum_row(WIN, "RPC1", "cpu"),
        _enum_row(LINUX, "RPC2", "gpu"),
        _enum_row(LINUX, "RPC3", "cpu"),
    ]


def qwen_selected_rows() -> list[dict]:
    specs = [
        (WIN, "RPC1", "cpu", 8, [0, 8], 8),
        (LINUX, "RPC2", "gpu", 2, [8, 10], 2),
        (LINUX, "RPC3", "cpu", 31, [10, 41], 31),
    ]
    rows = []
    for endpoint, rid, kind, layers, layer_range, split in specs:
        key = f"{endpoint}|{rid}"
        rows.append(
            {
                "id": rid,
                "probe_id": rid,
                "device_key": key,
                "backend_id": key,
                "endpoint": endpoint,
                "kind": kind,
                "total_mib": 16000,
                "free_mib": 8000,
                "usable_mib": 8000,
                "layers": layers,
                "layer_range": layer_range,
                "split": split,
                "sample_provenance": {
                    "source": "measured",
                    "free_mib": 8000,
                    "measured": True,
                },
            }
        )
    return rows


def qwen_placement(*, with_enumeration: bool = True) -> dict:
    rows = qwen_selected_rows()
    placement = {
        "ok": True,
        "mode": "all_workers",
        "n_layers": 41,
        "tensor_split": "8,2,31",
        "predicted_devices": [dict(row) for row in rows],
        "devices": [dict(row) for row in rows],
    }
    if with_enumeration:
        placement["device_enumeration"] = qwen_enumeration()
        placement["rpc_endpoints"] = [WIN, LINUX]
        placement["runtime_device_ids"] = ["RPC1", "RPC2", "RPC3"]
        placement["device_keys"] = [
            f"{WIN}|RPC1",
            f"{LINUX}|RPC2",
            f"{LINUX}|RPC3",
        ]
        placement["placement_indices"] = [0, 1, 2]
    return placement


def qwen_request():
    return lp.PlacementRequest(
        model_path="/models/qwen35.gguf",
        model_id="qwen35",
        quant="Q3_K_M",
        ctx=2048,
        schedule_mode="all_workers",
    )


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


class RpcIdentityResolverTests(unittest.TestCase):
    def test_qwen35_selected_subset_resolves_real_global_ids(self):
        enum = qwen_enumeration()
        selected = qwen_selected_rows()
        resolution = lp.resolve_rpc_device_ids(selected, enum, [WIN, LINUX])
        self.assertEqual(resolution.runtime_device_ids, ("RPC1", "RPC2", "RPC3"))
        self.assertEqual(
            resolution.device_keys,
            (f"{WIN}|RPC1", f"{LINUX}|RPC2", f"{LINUX}|RPC3"),
        )
        self.assertEqual(resolution.placement_indices, (0, 1, 2))
        self.assertEqual(
            resolution.local_to_backend,
            {
                "RPC1": f"{WIN}|RPC1",
                "RPC2": f"{LINUX}|RPC2",
                "RPC3": f"{LINUX}|RPC3",
            },
        )
        # Complete enumeration includes the unselected Windows GPU at RPC0.
        self.assertEqual(
            [(row["runtime_device_id"], row["device_key"]) for row in resolution.enumeration],
            [
                ("RPC0", f"{WIN}|RPC0"),
                ("RPC1", f"{WIN}|RPC1"),
                ("RPC2", f"{LINUX}|RPC2"),
                ("RPC3", f"{LINUX}|RPC3"),
            ],
        )

    def test_resolver_all_four_first_middle_noncontiguous_and_single_endpoint(self):
        enum = qwen_enumeration()
        all_rows = [
            _enum_row(WIN, "RPC0", "gpu"),
            _enum_row(WIN, "RPC1", "cpu"),
            _enum_row(LINUX, "RPC2", "gpu"),
            _enum_row(LINUX, "RPC3", "cpu"),
        ]
        all_res = lp.resolve_rpc_device_ids(all_rows, enum, [WIN, LINUX])
        self.assertEqual(
            all_res.runtime_device_ids, ("RPC0", "RPC1", "RPC2", "RPC3")
        )
        # First device excluded.
        first_excluded = lp.resolve_rpc_device_ids(
            qwen_selected_rows(), enum, [WIN, LINUX]
        )
        self.assertEqual(first_excluded.runtime_device_ids, ("RPC1", "RPC2", "RPC3"))
        # Middle device excluded (Linux GPU) -> non-contiguous RPC0,RPC3.
        middle_excluded = [
            _enum_row(WIN, "RPC0", "gpu"),
            _enum_row(LINUX, "RPC3", "cpu"),
        ]
        middle_res = lp.resolve_rpc_device_ids(middle_excluded, enum, [WIN, LINUX])
        self.assertEqual(middle_res.runtime_device_ids, ("RPC0", "RPC3"))
        self.assertEqual(middle_res.placement_indices, (0, 1))
        # Two devices on one endpoint selecting only the second is RPC1.
        single_endpoint = lp.resolve_rpc_device_ids(
            [_enum_row(WIN, "RPC1", "cpu")],
            [_enum_row(WIN, "RPC0", "gpu"), _enum_row(WIN, "RPC1", "cpu")],
            [WIN],
        )
        self.assertEqual(single_endpoint.runtime_device_ids, ("RPC1",))

    def test_reordered_endpoints_recompute_global_ids(self):
        enum = qwen_enumeration()
        selected = qwen_selected_rows()
        reordered = lp.resolve_rpc_device_ids(selected, enum, [LINUX, WIN])
        # Flatten LINUX first: GPU RPC0, CPU RPC1; WIN: GPU RPC2, CPU RPC3.
        self.assertEqual(reordered.runtime_device_ids, ("RPC3", "RPC0", "RPC1"))
        self.assertEqual(
            reordered.device_keys,
            (f"{WIN}|RPC1", f"{LINUX}|RPC2", f"{LINUX}|RPC3"),
        )

    def test_excluded_endpoints_and_phone_joining_enumeration(self):
        enum = qwen_enumeration()
        linux_only = [_enum_row(LINUX, "RPC2", "gpu"), _enum_row(LINUX, "RPC3", "cpu")]
        # LINUX only emitted -> local enumeration starts at RPC0/RPC1.
        res = lp.resolve_rpc_device_ids(linux_only, enum, [LINUX])
        self.assertEqual(res.runtime_device_ids, ("RPC0", "RPC1"))
        with self.assertRaises(lp.PlanValidationError):
            lp.resolve_rpc_device_ids(
                [_enum_row(WIN, "RPC1", "cpu")], enum, [LINUX]
            )
        # Phone joins complete enumeration; included endpoint order shifts ids.
        phone_enum = [
            _enum_row(WIN, "RPC0", "gpu"),
            _enum_row(WIN, "RPC1", "cpu"),
            _enum_row(PHONE, "RPC2", "phone"),
            _enum_row(PHONE, "RPC3", "phone"),
            _enum_row(LINUX, "RPC4", "gpu"),
            _enum_row(LINUX, "RPC5", "cpu"),
        ]
        selected_with_phone = [
            _enum_row(WIN, "RPC1", "cpu"),
            _enum_row(LINUX, "RPC4", "gpu"),
            _enum_row(LINUX, "RPC5", "cpu"),
        ]
        joined = lp.resolve_rpc_device_ids(
            selected_with_phone, phone_enum, [WIN, PHONE, LINUX]
        )
        # WIN GPU/CPU = RPC0/1, PHONE two = RPC2/3, LINUX GPU/CPU = RPC4/5.
        self.assertEqual(joined.runtime_device_ids, ("RPC1", "RPC4", "RPC5"))
        # Phone endpoint excluded from emitted list does not shift selected ids.
        phone_excluded = lp.resolve_rpc_device_ids(
            selected_with_phone, phone_enum, [WIN, LINUX]
        )
        self.assertEqual(
            phone_excluded.runtime_device_ids, ("RPC1", "RPC2", "RPC3")
        )
        # Worker/device leaving removes its slot and recomputes subsequent ids.
        reduced_enum = [
            _enum_row(WIN, "RPC1", "cpu"),
            _enum_row(LINUX, "RPC2", "gpu"),
            _enum_row(LINUX, "RPC3", "cpu"),
        ]
        after_leave = lp.resolve_rpc_device_ids(
            qwen_selected_rows(), reduced_enum, [WIN, LINUX]
        )
        self.assertEqual(after_leave.runtime_device_ids, ("RPC0", "RPC1", "RPC2"))

    def test_resolver_fails_closed_on_invalid_mappings(self):
        enum = qwen_enumeration()
        selected = qwen_selected_rows()
        cases = [
            # unresolved persistent key
            (selected + [{"endpoint": WIN, "device_key": "missing"}], enum, [WIN, LINUX]),
            # duplicate persistent keys in enumeration
            (selected, enum + [_enum_row(WIN, "RPC1", "cpu")], [WIN, LINUX]),
            # incomplete enumeration for an included endpoint
            (selected, enum[:2], [WIN, LINUX]),
            # endpoint mismatch for persistent key
            (
                [{"endpoint": LINUX, "device_key": f"{WIN}|RPC1"}],
                enum,
                [WIN, LINUX],
            ),
            # ambiguous duplicate selected key
            (selected + [selected[0]], enum, [WIN, LINUX]),
            # duplicate explicit runtime ids in enumeration
            (
                selected,
                [dict(row) for row in enum],
                [WIN, LINUX],
            ),
            # empty / duplicate endpoints
            (selected, enum, []),
            (selected, enum, [WIN, WIN]),
        ]
        # Give duplicate explicit runtime ids to the sixth case.
        bad_runtime_enum = [dict(row) for row in enum]
        bad_runtime_enum[1]["runtime_device_id"] = "RPC0"
        cases[5] = (selected, bad_runtime_enum, [WIN, LINUX])
        for selected_case, enum_case, endpoints in cases:
            with self.subTest(endpoints=endpoints, keys=selected_case):
                with self.assertRaises(lp.PlanValidationError):
                    lp.resolve_rpc_device_ids(selected_case, enum_case, endpoints)

    def test_plan_placement_keeps_complete_enumeration_and_compiles_real_ids(self):
        observations = []
        for row in qwen_enumeration():
            key = row["device_key"]
            observations.append(
                lp.PlacementObservation(
                    backend_id=key,
                    endpoint_id=f"ep:{row['endpoint']}",
                    endpoint=row["endpoint"],
                    kind=row["kind"],
                    free_mib=8000.0,
                    total_mib=16000.0,
                    metadata={"probe_id": row["id"]},
                )
            )
        request = lp.PlacementRequest(
            model_path="/models/qwen35.gguf",
            ctx=2048,
            schedule_mode="all_workers",
        )
        plan = lp.plan_placement(
            request,
            observations,
            model_weight_mib=820.0,
            n_layers=41,
            candidate_backend_ids=(f"{WIN}|RPC1", f"{LINUX}|RPC2", f"{LINUX}|RPC3"),
        )
        # Deterministic planner order sorts endpoint addresses (127 before 192).
        self.assertEqual(
            [slot.backend_id for slot in plan.slots],
            [f"{LINUX}|RPC2", f"{LINUX}|RPC3", f"{WIN}|RPC1"],
        )
        command = lp.compile_rpc_command(
            plan,
            server_binary="/opt/llama-server",
            host="127.0.0.1",
            port=8080,
            ctx=2048,
        )
        # LINUX endpoint first: GPU RPC0, CPU RPC1; WIN GPU RPC2 (unselected),
        # WIN CPU RPC3. Selected order yields RPC0,RPC1,RPC3.
        self.assertEqual(command.runtime_device_ids, ("RPC0", "RPC1", "RPC3"))
        self.assertEqual(command.placement_indices, (0, 1, 2))
        self.assertEqual(command.device_keys, (f"{LINUX}|RPC2", f"{LINUX}|RPC3", f"{WIN}|RPC1"))
        self.assertEqual(
            command.argv[command.argv.index("--device") + 1], "RPC0,RPC1,RPC3"
        )
        self.assertEqual(
            command.argv[command.argv.index("--rpc") + 1], f"{LINUX},{WIN}"
        )
        self.assertEqual(
            command.argv[command.argv.index("--tensor-split") + 1],
            plan.tensor_split,
        )
        self.assertEqual(lp.validate_rpc_command_plan(command, plan), command)
        fingerprint = lp.expected_placement_fingerprint(plan)
        self.assertEqual(fingerprint["placement_indices"], [0, 1, 2])
        self.assertEqual(fingerprint["runtime_device_ids"], ["RPC0", "RPC1", "RPC3"])
        self.assertEqual(fingerprint["persistent_device_keys"], [f"{LINUX}|RPC2", f"{LINUX}|RPC3", f"{WIN}|RPC1"])
        self.assertEqual(fingerprint["rpc_endpoints"], [LINUX, WIN])

    def test_compile_and_validator_accept_noncontiguous_and_reject_tampering(self):
        plan = lp.placement_plan_from_dict(
            qwen_placement(), qwen_request()
        )
        command = lp.compile_rpc_command(plan, server_binary="/opt/llama-server")
        device_idx = command.argv.index("--device")
        self.assertEqual(command.argv[device_idx + 1], "RPC1,RPC2,RPC3")
        self.assertEqual(
            command.argv[command.argv.index("--tensor-split") + 1], "8,2,31"
        )
        # Tampered --device (with old or recomputed hash) is rejected.
        tampered_argv = list(command.argv)
        tampered_argv[device_idx + 1] = "RPC0,RPC1,RPC2"
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_rpc_command_plan(
                lp.RpcCommandPlan(
                    plan_id=command.plan_id,
                    argv=tuple(tampered_argv),
                    rpc_endpoints=command.rpc_endpoints,
                    local_device_ids=("RPC0", "RPC1", "RPC2"),
                    local_to_backend={
                        "RPC0": f"{WIN}|RPC1",
                        "RPC1": f"{LINUX}|RPC2",
                        "RPC2": f"{LINUX}|RPC3",
                    },
                    tensor_split=command.tensor_split,
                    expected_fingerprint=command.expected_fingerprint,
                    command_hash=lp._command_hash(tampered_argv),
                ),
                plan,
            )
        tampered_rpc = list(command.argv)
        tampered_rpc[tampered_rpc.index("--rpc") + 1] = f"{LINUX},{WIN}"
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_rpc_command_plan(
                lp.RpcCommandPlan(
                    plan_id=command.plan_id,
                    argv=tuple(tampered_rpc),
                    rpc_endpoints=(LINUX, WIN),
                    local_device_ids=command.runtime_device_ids,
                    local_to_backend=command.local_to_backend,
                    tensor_split=command.tensor_split,
                    expected_fingerprint=command.expected_fingerprint,
                    command_hash=lp._command_hash(tampered_rpc),
                ),
                plan,
            )
        tampered_split = list(command.argv)
        tampered_split[tampered_split.index("--tensor-split") + 1] = "8,31,2"
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_rpc_command_plan(
                lp.RpcCommandPlan(
                    plan_id=command.plan_id,
                    argv=tuple(tampered_split),
                    rpc_endpoints=command.rpc_endpoints,
                    local_device_ids=command.runtime_device_ids,
                    local_to_backend=command.local_to_backend,
                    tensor_split="8,31,2",
                    expected_fingerprint=command.expected_fingerprint,
                    command_hash=lp._command_hash(tampered_split),
                ),
                plan,
            )
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_rpc_command_plan(
                lp.RpcCommandPlan(
                    plan_id=command.plan_id,
                    argv=command.argv,
                    rpc_endpoints=command.rpc_endpoints,
                    local_device_ids=command.runtime_device_ids,
                    local_to_backend=command.local_to_backend,
                    tensor_split=command.tensor_split,
                    expected_fingerprint={"tampered": True},
                    command_hash=command.command_hash,
                ),
                plan,
            )

    def test_reordered_endpoint_plan_compiles_valid_noncontiguous_device_order(self):
        placement = qwen_placement()
        placement["rpc_endpoints"] = [LINUX, WIN]
        plan = lp.placement_plan_from_dict(placement, qwen_request())
        command = lp.compile_rpc_command(plan, server_binary="/opt/llama-server")
        self.assertEqual(command.runtime_device_ids, ("RPC3", "RPC0", "RPC1"))
        self.assertEqual(
            command.argv[command.argv.index("--rpc") + 1], f"{LINUX},{WIN}"
        )
        self.assertEqual(
            command.argv[command.argv.index("--device") + 1], "RPC3,RPC0,RPC1"
        )


class RpcIdentityLaunchIntegrationTests(unittest.TestCase):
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

    def test_start_process_emits_real_global_ids_and_preserves_persistent_keys(self):
        placement = qwen_placement()
        devices = qwen_selected_rows()
        with ExitStack() as stack:
            popen = self._start_mocks(stack)
            distributed._start_server_process(
                Path("model.gguf"),
                f"{WIN},{LINUX}",
                2048,
                "8,2,31",
                placement,
                {"id": "qwen35", "name": "Qwen35"},
                "all_workers",
                devices=devices,
                membership=None,
            )
            cmd = popen.call_args.args[0]
            self.assertEqual(
                cmd[cmd.index("--rpc") + 1], f"{WIN},{LINUX}"
            )
            self.assertEqual(
                cmd[cmd.index("--device") + 1], "RPC1,RPC2,RPC3"
            )
            self.assertEqual(cmd[cmd.index("--tensor-split") + 1], "8,2,31")
            rows = placement["predicted_devices"]
            self.assertEqual([row["runtime_device_id"] for row in rows], ["RPC1", "RPC2", "RPC3"])
            self.assertEqual([row["placement_index"] for row in rows], [0, 1, 2])
            self.assertEqual(
                [row["device_key"] for row in rows],
                [f"{WIN}|RPC1", f"{LINUX}|RPC2", f"{LINUX}|RPC3"],
            )
            self.assertEqual([row["id"] for row in rows], ["RPC1", "RPC2", "RPC3"])
            self.assertEqual(placement["runtime_device_ids"], ["RPC1", "RPC2", "RPC3"])
            self.assertEqual(placement["rpc_endpoints"], [WIN, LINUX])
            self.assertTrue(placement["admission"]["ok"])
            self.assertEqual(
                placement["admission"]["command"]["device_ids"],
                ["RPC1", "RPC2", "RPC3"],
            )
            self.assertEqual(
                placement["admission"]["command"]["device_keys"],
                [f"{WIN}|RPC1", f"{LINUX}|RPC2", f"{LINUX}|RPC3"],
            )
            # Complete enumeration (including unselected Windows GPU) is retained.
            self.assertEqual(
                [row["runtime_device_id"] for row in placement["device_enumeration"]],
                ["RPC0", "RPC1", "RPC2", "RPC3"],
            )

    def test_start_process_rejects_tampered_mapping_conflict_before_spawn(self):
        placement = qwen_placement()
        devices = qwen_selected_rows()
        devices[0] = dict(devices[0])
        devices[0]["backend_id"] = "different-key"
        with ExitStack() as stack:
            popen = self._start_mocks(stack)
            with self.assertRaises(lp.PlanValidationError):
                distributed._start_server_process(
                    Path("model.gguf"),
                    f"{WIN},{LINUX}",
                    2048,
                    "8,2,31",
                    placement,
                    {"id": "qwen35"},
                    "all_workers",
                    devices=devices,
                )
            popen.assert_not_called()
            self.assertNotIn("admission", placement)


class RpcIdentityOffloadBuildTests(unittest.TestCase):
    def test_offload_device_csv_uses_explicit_rpc_and_complete_enumeration(self):
        csv = distributed.offload_device_csv(
            f"{WIN},{LINUX}",
            qwen_selected_rows(),
            device_enumeration=qwen_enumeration(),
        )
        self.assertEqual(csv, "RPC1,RPC2,RPC3")
        # Selecting only the second device on one endpoint yields RPC1.
        single_csv = distributed.offload_device_csv(
            WIN,
            [_enum_row(WIN, "RPC1", "cpu")],
            device_enumeration=[
                _enum_row(WIN, "RPC0", "gpu"),
                _enum_row(WIN, "RPC1", "cpu"),
            ],
        )
        self.assertEqual(single_csv, "RPC1")
        # Excluded/unresolved mappings fail closed rather than synthesizing ids.
        with self.assertRaises(lp.PlanValidationError):
            distributed.offload_device_csv(
                WIN,
                qwen_selected_rows(),
                device_enumeration=qwen_enumeration(),
            )

    def test_build_server_command_and_freeze_membership_use_resolver(self):
        with (
            mock.patch.object(
                distributed, "_server_binary", return_value=Path("llama-server")
            ),
            mock.patch.object(distributed, "llama_debug_verbose_args", return_value=[]),
            mock.patch.object(distributed, "llama_runtime_args", return_value=[]),
        ):
            cmd = distributed.build_server_command(
                Path("model.gguf"),
                f"{WIN},{LINUX}",
                2048,
                "8,2,31",
                devices=qwen_selected_rows(),
                device_enumeration=qwen_enumeration(),
            )
        self.assertEqual(cmd[cmd.index("--rpc") + 1], f"{WIN},{LINUX}")
        self.assertEqual(cmd[cmd.index("--device") + 1], "RPC1,RPC2,RPC3")
        self.assertEqual(cmd[cmd.index("--tensor-split") + 1], "8,2,31")

        profile = core_profile.get_core_profile(
            pc_endpoint=WIN, server_endpoint=LINUX
        )
        membership = distributed.freeze_launch_membership(
            qwen_enumeration(), profile=profile, joint_ok=True
        )
        self.assertEqual(membership["device_ids"], ["RPC0", "RPC1", "RPC2", "RPC3"])
        self.assertEqual(
            membership["device_keys"],
            [f"{WIN}|RPC0", f"{WIN}|RPC1", f"{LINUX}|RPC2", f"{LINUX}|RPC3"],
        )
        self.assertEqual(membership["device_csv"], "RPC0,RPC1,RPC2,RPC3")

    def test_order_devices_dedupes_by_endpoint_identity_and_keeps_intra_endpoint_order(self):
        rows = [
            {"id": "RPC0", "endpoint": LINUX},
            {"id": "RPC0", "endpoint": WIN},
            {"id": "RPC1", "endpoint": WIN},
            {"id": "RPC0", "endpoint": WIN},  # duplicate endpoint+identity
        ]
        ordered = core_profile.order_devices_by_endpoints(rows, [WIN, LINUX])
        self.assertEqual(
            [(row["endpoint"], row["id"]) for row in ordered],
            [(WIN, "RPC0"), (WIN, "RPC1"), (LINUX, "RPC0")],
        )
        self.assertEqual(
            [row["device_key"] for row in ordered],
            [f"{WIN}|RPC0", f"{WIN}|RPC1", f"{LINUX}|RPC0"],
        )


class RpcIdentityAdmissionTests(unittest.TestCase):
    def _admission_kwargs(self, argv, rows=None, placement=None):
        return {
            "argv": argv,
            "devices": rows or qwen_selected_rows(),
            "placement": placement or qwen_placement(),
            "layer_sizes_mib": [10.0] * 41,
            "kv_mib": 0,
        }

    def test_admission_accepts_real_global_mapping_and_rejects_local_renumber(self):
        argv = [
            "llama-server",
            "--rpc",
            f"{WIN},{LINUX}",
            "--device",
            "RPC1,RPC2,RPC3",
            "--tensor-split",
            "8,2,31",
        ]
        result = memory_admission.validate_launch_admission(
            **self._admission_kwargs(argv)
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["command"]["device_ids"], ["RPC1", "RPC2", "RPC3"])
        self.assertFalse(result["command"]["renumbered"])
        with self.assertRaises(memory_admission.AdmissionError) as raised:
            memory_admission.validate_launch_admission(
                **self._admission_kwargs(
                    [
                        "llama-server",
                        "--rpc",
                        f"{WIN},{LINUX}",
                        "--device",
                        "RPC0,RPC1,RPC2",
                        "--tensor-split",
                        "8,2,31",
                    ]
                )
            )
        self.assertEqual(raised.exception.code, "command_device_mismatch")
        with self.assertRaises(memory_admission.AdmissionError) as raised:
            memory_admission.validate_launch_admission(
                **self._admission_kwargs(
                    [
                        "llama-server",
                        "--rpc",
                        f"{LINUX},{WIN}",
                        "--device",
                        "RPC1,RPC2,RPC3",
                        "--tensor-split",
                        "8,2,31",
                    ]
                )
            )
        self.assertEqual(raised.exception.code, "command_device_mismatch")
        with self.assertRaises(memory_admission.AdmissionError) as raised:
            memory_admission.validate_launch_admission(
                **self._admission_kwargs(
                    [
                        "llama-server",
                        "--rpc",
                        f"{WIN},{LINUX}",
                        "--device",
                        "RPC1,RPC2,RPC3",
                        "--tensor-split",
                        "8,31,2",
                    ]
                )
            )
        self.assertEqual(raised.exception.code, "tensor_split_mismatch")

    def test_admission_rejects_rows_with_fabricated_identity(self):
        rows = qwen_selected_rows()
        fabricated = []
        for index, row in enumerate(rows):
            item = dict(row)
            item["id"] = f"RPC{index}"
            item["runtime_device_id"] = f"RPC{index}"
            fabricated.append(item)
        placement = qwen_placement()
        placement["runtime_device_ids"] = ["RPC0", "RPC1", "RPC2"]
        placement["predicted_devices"] = fabricated
        placement["devices"] = fabricated
        argv = [
            "llama-server",
            "--rpc",
            f"{WIN},{LINUX}",
            "--device",
            "RPC0,RPC1,RPC2",
            "--tensor-split",
            "8,2,31",
        ]
        with self.assertRaises(memory_admission.AdmissionError):
            memory_admission.validate_launch_admission(
                argv=argv,
                devices=fabricated,
                placement=placement,
                layer_sizes_mib=[10.0] * 41,
                kv_mib=0,
            )

    def test_admission_allocation_failure_remains_fail_closed(self):
        rows = qwen_selected_rows()
        for row in rows:
            row["free_mib"] = 100
            row["usable_mib"] = 100
        placement = qwen_placement()
        placement["predicted_devices"] = [dict(row) for row in rows]
        placement["devices"] = [dict(row) for row in rows]
        argv = [
            "llama-server",
            "--rpc",
            f"{WIN},{LINUX}",
            "--device",
            "RPC1,RPC2,RPC3",
            "--tensor-split",
            "8,2,31",
        ]
        with self.assertRaises(memory_admission.AdmissionError) as raised:
            memory_admission.validate_launch_admission(
                argv=argv,
                devices=rows,
                placement=placement,
                layer_sizes_mib=[500.0] * 41,
                kv_mib=0,
            )
        self.assertEqual(raised.exception.code, "capacity_deficit")


class RpcRuntimeEvidenceTests(unittest.TestCase):
    def _qwen_launch_placement(self) -> dict:
        placement = qwen_placement()
        # Simulate resolved launch snapshot rows.
        rows = []
        resolved_ids = ["RPC1", "RPC2", "RPC3"]
        for index, (row, runtime_id) in enumerate(
            zip(qwen_selected_rows(), resolved_ids)
        ):
            item = dict(row)
            item["id"] = runtime_id
            item["runtime_device_id"] = runtime_id
            item["placement_index"] = index
            rows.append(item)
        placement["predicted_devices"] = rows
        placement["devices"] = [dict(row) for row in rows]
        placement["device_enumeration"] = [
            {
                **row,
                "runtime_device_id": f"RPC{i}",
            }
            for i, row in enumerate(qwen_enumeration())
        ]
        return placement

    def test_parse_actual_allocation_maps_endpoint_local_buffer_indices(self):
        placement = self._qwen_launch_placement()
        lines = [
            "load_tensors: tensor_split = 8,2,31",
            "assigning layers 0-7 to RPC1[192.168.1.3:50052]",
            "assigning layers 8-9 to RPC0[127.0.0.1:50053]",
            "assigning layers 10-40 to RPC1[127.0.0.1:50053]",
        ]
        actual = placement_evidence.parse_actual_allocation(
            lines, placement=placement
        )
        self.assertIsNotNone(actual)
        self.assertEqual(
            [row["runtime_device_id"] for row in actual["devices"]],
            ["RPC1", "RPC2", "RPC3"],
        )
        self.assertEqual(
            [row["device_key"] for row in actual["devices"]],
            [f"{WIN}|RPC1", f"{LINUX}|RPC2", f"{LINUX}|RPC3"],
        )
        self.assertEqual([row["placement_index"] for row in actual["devices"]], [0, 1, 2])
        self.assertEqual([row["layers"] for row in actual["devices"]], [8, 2, 31])
        self.assertTrue(placement_evidence.placement_match(placement, actual))
        self.assertEqual(
            placement_evidence.placement_verification(actual, True),
            "runtime_verified",
        )

    def test_parse_full_log_using_global_ids_plus_endpoint_local_buffers(self):
        placement = self._qwen_launch_placement()
        lines = [
            "llama-server --rpc 192.168.1.3:50052,127.0.0.1:50053 "
            "--device RPC1,RPC2,RPC3 --tensor-split 8,2,31",
            f"using device RPC1 ({WIN}) - 5944 MiB free",
            f"using device RPC2 ({LINUX}) - 2227 MiB free",
            f"using device RPC3 ({LINUX}) - 15880 MiB free",
            f"load_tensors: RPC1[{WIN}] model buffer size = 3400.53 MiB",
            f"load_tensors: RPC0[{LINUX}] model buffer size = 745.36 MiB",
            f"load_tensors: RPC1[{LINUX}] model buffer size = 11103.82 MiB",
            f"llama_kv_cache: RPC1[{WIN}] KV buffer size = 8.00 MiB",
            f"llama_kv_cache: RPC1[{LINUX}] KV buffer size = 32.00 MiB",
            f"sched_reserve: RPC1[{WIN}] compute buffer size = 17.51 MiB",
            f"sched_reserve: RPC0[{LINUX}] compute buffer size = 10.13 MiB",
            f"sched_reserve: RPC1[{LINUX}] compute buffer size = 17.51 MiB",
        ]
        actual = placement_evidence.parse_actual_allocation(
            lines, placement=placement
        )
        self.assertIsNotNone(actual)
        self.assertIsNone(actual["mapping_error"])
        self.assertEqual(
            [row["runtime_device_id"] for row in actual["devices"]],
            ["RPC1", "RPC2", "RPC3"],
        )
        self.assertEqual(
            [row["device_key"] for row in actual["devices"]],
            [f"{WIN}|RPC1", f"{LINUX}|RPC2", f"{LINUX}|RPC3"],
        )
        self.assertEqual(
            [row["observed_model_mib"] for row in actual["devices"]],
            [3400.53, 745.36, 11103.82],
        )
        self.assertEqual(
            [row.get("observed_kv_mib") for row in actual["devices"]],
            [8.0, None, 32.0],
        )
        self.assertEqual(
            [row["observed_compute_mib"] for row in actual["devices"]],
            [17.51, 10.13, 17.51],
        )
        self.assertEqual(
            [row["observed_layers"] for row in actual["devices"]],
            [None, None, None],
        )
        self.assertTrue(actual["memory_observed"])
        self.assertFalse(actual["layers_observed"])
        match = placement_evidence.placement_match(placement, actual)
        self.assertIsNone(match)
        self.assertEqual(
            placement_evidence.placement_verification(actual, match),
            "runtime_memory_observed",
        )
        self.assertNotEqual(
            placement_evidence.placement_verification(actual, match),
            "runtime_verified",
        )

    def test_using_device_global_id_endpoint_mismatch_fails_closed(self):
        placement = self._qwen_launch_placement()
        lines = [
            "using device RPC1 (127.0.0.1:50053) - 2227 MiB free",
            f"load_tensors: RPC1[{WIN}] model buffer size = 3400.53 MiB",
            f"load_tensors: RPC0[{LINUX}] model buffer size = 745.36 MiB",
            f"load_tensors: RPC1[{LINUX}] model buffer size = 11103.82 MiB",
        ]
        actual = placement_evidence.parse_actual_allocation(
            lines, placement=placement
        )
        self.assertIsNone(actual)

    def test_duplicate_literal_rpc0_from_two_endpoints_maps_unambiguously(self):
        enum = qwen_enumeration()
        predicted = {
            "tensor_split": "4,4",
            "rpc_endpoints": [WIN, LINUX],
            "device_enumeration": enum,
            "predicted_devices": [
                {
                    "id": "RPC0",
                    "runtime_device_id": "RPC0",
                    "device_key": f"{WIN}|RPC0",
                    "endpoint": WIN,
                    "placement_index": 0,
                    "layers": 4,
                },
                {
                    "id": "RPC2",
                    "runtime_device_id": "RPC2",
                    "device_key": f"{LINUX}|RPC2",
                    "endpoint": LINUX,
                    "placement_index": 1,
                    "layers": 4,
                },
            ],
        }
        actual = placement_evidence.parse_actual_allocation(
            [
                "tensor_split = 4,4",
                "assigning layers 0-3 to RPC0[192.168.1.3:50052]",
                "assigning layers 4-7 to RPC0[127.0.0.1:50053]",
            ],
            placement=predicted,
        )
        self.assertIsNotNone(actual)
        self.assertEqual(
            [(row["device_key"], row["endpoint"]) for row in actual["devices"]],
            [(f"{WIN}|RPC0", WIN), (f"{LINUX}|RPC2", LINUX)],
        )
        self.assertEqual(
            [row["runtime_device_id"] for row in actual["devices"]],
            ["RPC0", "RPC2"],
        )
        self.assertTrue(placement_evidence.placement_match(predicted, actual))

    def test_runtime_process_allocation_maps_qwen_buffer_lines_by_endpoint_index(self):
        placement = self._qwen_launch_placement()
        command = (
            f"llama-server --rpc {WIN},{LINUX} "
            "--device RPC1,RPC2,RPC3 --tensor-split 8,2,31"
        )
        command_bytes = command.replace(" ", "\x00").encode() + b"\x00"
        with (
            mock.patch.object(
                distributed.subprocess,
                "run",
                return_value=mock.Mock(stdout=command + "\n"),
            ),
            mock.patch.object(
                distributed.Path,
                "read_bytes",
                return_value=command_bytes,
            ),
            mock.patch.object(
                distributed,
                "_allocation_lines",
                [
                    f"load_tensors: RPC1[{WIN}] model buffer size = 332 MiB",
                    f"load_tensors: RPC0[{LINUX}] model buffer size = 166 MiB",
                    f"load_tensors: RPC1[{LINUX}] model buffer size = 400 MiB",
                ],
            ),
        ):
            actual = distributed.runtime_process_allocation(1234, placement)
        self.assertIsNotNone(actual)
        self.assertEqual(
            [row["runtime_device_id"] for row in actual["devices"]],
            ["RPC1", "RPC2", "RPC3"],
        )
        self.assertEqual(
            [row["device_key"] for row in actual["devices"]],
            [f"{WIN}|RPC1", f"{LINUX}|RPC2", f"{LINUX}|RPC3"],
        )
        # Tensor-split weights are planned configuration, not observed layers.
        self.assertFalse(actual["layers_observed"])
        self.assertEqual(
            [row["observed_layers"] for row in actual["devices"]], [None, None, None]
        )
        self.assertEqual(
            [row["planned_split"] for row in actual["devices"]], [8, 2, 31]
        )
        self.assertEqual(
            [row["observed_model_mib"] for row in actual["devices"]],
            [332.0, 166.0, 400.0],
        )
        self.assertEqual([row["placement_index"] for row in actual["devices"]], [0, 1, 2])
        match = distributed.placement_match(placement, actual)
        self.assertIsNone(match)
        self.assertEqual(
            distributed.placement_verification(actual, match),
            "runtime_memory_observed",
        )
        self.assertNotEqual(
            distributed.placement_verification(actual, match), "runtime_verified"
        )

    def test_runtime_process_with_explicit_layers_reaches_runtime_verified(self):
        placement = self._qwen_launch_placement()
        command = (
            f"llama-server --rpc {WIN},{LINUX} "
            "--device RPC1,RPC2,RPC3 --tensor-split 8,2,31"
        )
        command_bytes = command.replace(" ", "\x00").encode() + b"\x00"
        layer_lines = [
            "tensor_split = 8,2,31",
            "assigning layers 0-7 to RPC1[192.168.1.3:50052]",
            "assigning layers 8-9 to RPC0[127.0.0.1:50053]",
            "assigning layers 10-40 to RPC1[127.0.0.1:50053]",
        ]
        buffer_lines = [
            f"load_tensors: RPC1[{WIN}] model buffer size = 332 MiB",
            f"load_tensors: RPC0[{LINUX}] model buffer size = 166 MiB",
            f"load_tensors: RPC1[{LINUX}] model buffer size = 400 MiB",
        ]
        with (
            mock.patch.object(
                distributed.subprocess,
                "run",
                return_value=mock.Mock(stdout=command + "\n"),
            ),
            mock.patch.object(
                distributed.Path,
                "read_bytes",
                return_value=command_bytes,
            ),
            mock.patch.object(distributed, "_allocation_lines", buffer_lines),
            mock.patch.object(distributed, "_log_lines", layer_lines),
        ):
            actual = distributed.runtime_process_allocation(1234, placement)
        self.assertIsNotNone(actual)
        self.assertTrue(actual["layers_observed"])
        self.assertEqual(
            [row["observed_layers"] for row in actual["devices"]], [8, 2, 31]
        )
        match = distributed.placement_match(placement, actual)
        self.assertTrue(match)
        self.assertEqual(
            distributed.placement_verification(actual, match), "runtime_verified"
        )

    def test_buffer_only_logs_keep_layers_unobserved_and_memory_fields_separate(self):
        placement = self._qwen_launch_placement()
        actual = placement_evidence.parse_actual_allocation(
            [
                "tensor_split = 8,2,31",
                f"load_tensors: RPC1[{WIN}] model buffer size = 332 MiB",
                f"llama_kv_cache: RPC1[{WIN}] KV buffer size = 12 MiB",
                f"sched_reserve: RPC1[{WIN}] compute buffer size = 34 MiB",
                f"load_tensors: RPC0[{LINUX}] model buffer size = 166 MiB",
                f"load_tensors: RPC1[{LINUX}] model buffer size = 400 MiB",
            ],
            placement=placement,
        )
        self.assertIsNotNone(actual)
        self.assertTrue(actual["device_observed"])
        self.assertFalse(actual["layers_observed"])
        self.assertTrue(actual["memory_observed"])
        self.assertEqual(
            [row["observed_layers"] for row in actual["devices"]],
            [None, None, None],
        )
        self.assertEqual(
            [row["layers_observed"] for row in actual["devices"]],
            [False, False, False],
        )
        self.assertEqual(
            [row["planned_split"] for row in actual["devices"]], [8, 2, 31]
        )
        first = actual["devices"][0]
        self.assertEqual(first["observed_model_mib"], 332.0)
        self.assertEqual(first["observed_kv_mib"], 12.0)
        self.assertEqual(first["observed_compute_mib"], 34.0)
        self.assertNotIn("split", first)
        match = placement_evidence.placement_match(placement, actual)
        self.assertIsNone(match)
        verification = placement_evidence.placement_verification(actual, match)
        self.assertEqual(verification, "runtime_memory_observed")
        self.assertNotEqual(verification, "runtime_verified")

    def test_buffer_only_missing_device_or_wrong_split_is_not_verified(self):
        placement = self._qwen_launch_placement()
        # Missing one selected device observation rejects.
        self.assertIsNone(
            placement_evidence.parse_actual_allocation(
                [
                    "tensor_split = 8,2,31",
                    f"load_tensors: RPC1[{WIN}] model buffer size = 332 MiB",
                    f"load_tensors: RPC0[{LINUX}] model buffer size = 166 MiB",
                ],
                placement=placement,
            )
        )
        # Wrong intended split is a mismatch even with valid device buffers.
        wrong_split = placement_evidence.parse_actual_allocation(
            [
                "tensor_split = 8,31,2",
                f"load_tensors: RPC1[{WIN}] model buffer size = 332 MiB",
                f"load_tensors: RPC0[{LINUX}] model buffer size = 166 MiB",
                f"load_tensors: RPC1[{LINUX}] model buffer size = 400 MiB",
            ],
            placement=placement,
        )
        self.assertIsNotNone(wrong_split)
        match = placement_evidence.placement_match(placement, wrong_split)
        self.assertFalse(match)
        self.assertEqual(
            placement_evidence.placement_verification(wrong_split, match),
            "runtime_mismatch",
        )
        self.assertNotEqual(
            placement_evidence.placement_verification(wrong_split, match),
            "runtime_verified",
        )

    def test_wrong_observed_layers_cannot_be_runtime_verified(self):
        placement = self._qwen_launch_placement()
        actual = placement_evidence.parse_actual_allocation(
            [
                "tensor_split = 8,2,31",
                f"load_tensors: RPC1[{WIN}] model buffer size = 332 MiB",
                f"load_tensors: RPC0[{LINUX}] model buffer size = 166 MiB",
                f"load_tensors: RPC1[{LINUX}] model buffer size = 400 MiB",
                "assigning layers 0-6 to RPC1[192.168.1.3:50052]",
                "assigning layers 7-9 to RPC0[127.0.0.1:50053]",
                "assigning layers 10-40 to RPC1[127.0.0.1:50053]",
            ],
            placement=placement,
        )
        self.assertIsNotNone(actual)
        match = placement_evidence.placement_match(placement, actual)
        self.assertFalse(match)
        self.assertEqual(
            placement_evidence.placement_verification(actual, match),
            "runtime_mismatch",
        )
        self.assertNotEqual(
            placement_evidence.placement_verification(actual, match),
            "runtime_verified",
        )

    def test_runtime_process_allocation_rejects_tampered_or_ambiguous_evidence(self):
        placement = self._qwen_launch_placement()

        def run(command: str, lines: list[str]):
            with (
                mock.patch.object(
                    distributed.subprocess,
                    "run",
                    return_value=mock.Mock(stdout=command + "\n"),
                ),
                mock.patch.object(
                    distributed.Path,
                    "read_bytes",
                    return_value=command.replace(" ", "\x00").encode() + b"\x00",
                ),
                mock.patch.object(distributed, "_allocation_lines", lines),
            ):
                return distributed.runtime_process_allocation(1234, placement)

        good_lines = [
            f"load_tensors: RPC1[{WIN}] model buffer size = 332 MiB",
            f"load_tensors: RPC0[{LINUX}] model buffer size = 166 MiB",
            f"load_tensors: RPC1[{LINUX}] model buffer size = 400 MiB",
        ]
        # Local RPC0.. command --device is rejected even if buffers exist.
        self.assertIsNone(
            run(
                f"llama-server --rpc {WIN},{LINUX} --device RPC0,RPC1,RPC2 --tensor-split 8,2,31",
                good_lines,
            )
        )
        # Tampered --rpc endpoint order rejects.
        self.assertIsNone(
            run(
                f"llama-server --rpc {LINUX},{WIN} --device RPC1,RPC2,RPC3 --tensor-split 8,2,31",
                good_lines,
            )
        )
        # Missing one selected buffer rejects.
        self.assertIsNone(
            run(
                f"llama-server --rpc {WIN},{LINUX} --device RPC1,RPC2,RPC3 --tensor-split 8,2,31",
                good_lines[:2],
            )
        )
        # Extra unselected device buffer (Windows GPU local RPC0) rejects.
        self.assertIsNone(
            run(
                f"llama-server --rpc {WIN},{LINUX} --device RPC1,RPC2,RPC3 --tensor-split 8,2,31",
                [
                    f"load_tensors: RPC0[{WIN}] model buffer size = 100 MiB",
                    *good_lines,
                ],
            )
        )
        # Conflicting duplicate observation for the same persistent device rejects.
        self.assertIsNone(
            run(
                f"llama-server --rpc {WIN},{LINUX} --device RPC1,RPC2,RPC3 --tensor-split 8,2,31",
                [
                    *good_lines,
                    f"load_tensors: RPC1[{WIN}] model buffer size = 999 MiB",
                ],
            )
        )

    def test_parse_and_match_reject_mismatched_mapping_and_split_only_logs(self):
        placement = self._qwen_launch_placement()
        # Tensor-split-only logs never invent device rows.
        split_only = placement_evidence.parse_actual_allocation(
            ["load_tensors: tensor_split = 8,2,31"], placement=placement
        )
        self.assertIsNotNone(split_only)
        self.assertEqual(split_only["devices"], [])
        self.assertFalse(split_only["device_observed"])
        self.assertEqual(
            placement_evidence.placement_verification(split_only, True),
            "runtime_split_only",
        )
        # Selecting Windows GPU local RPC0 instead of planned Windows CPU local RPC1.
        mismatched = placement_evidence.parse_actual_allocation(
            [
                "tensor_split = 8,2,31",
                "assigning layers 0-7 to RPC0[192.168.1.3:50052]",
                "assigning layers 8-9 to RPC0[127.0.0.1:50053]",
                "assigning layers 10-40 to RPC1[127.0.0.1:50053]",
            ],
            placement=placement,
        )
        if mismatched is not None:
            match = placement_evidence.placement_match(placement, mismatched)
            self.assertFalse(match)
            self.assertNotEqual(
                placement_evidence.placement_verification(mismatched, match),
                "runtime_verified",
            )
        # Unresolved endpoint-local index rejects parsing.
        self.assertIsNone(
            placement_evidence.parse_actual_allocation(
                [
                    "tensor_split = 8,2,31",
                    "assigning layers 0-7 to RPC9[192.168.1.3:50052]",
                ],
                placement=placement,
            )
        )


class RpcProbeHelperTests(unittest.TestCase):
    def test_merge_covered_device_rows_preserves_keys_and_requested_order(self):
        endpoints = [WIN, LINUX]
        covered = {
            WIN: [
                {
                    "id": "RPC0",
                    "endpoint": WIN,
                    "device_key": f"{WIN}|RPC0",
                },
                {
                    "id": "RPC1",
                    "endpoint": WIN,
                    "device_key": f"{WIN}|RPC1",
                },
            ]
        }
        probed = [
            {
                "id": "RPC0",
                "endpoint": LINUX,
                "device_key": f"{LINUX}|RPC0",
            },
        ]
        merged = server._merge_covered_device_rows(endpoints, covered, probed)
        self.assertEqual(
            [row["id"] for row in merged], ["RPC0", "RPC1", "RPC2"]
        )
        self.assertEqual(
            [row["endpoint"] for row in merged], [WIN, WIN, LINUX]
        )
        self.assertEqual(
            [row["device_key"] for row in merged],
            [f"{WIN}|RPC0", f"{WIN}|RPC1", f"{LINUX}|RPC0"],
        )

    def test_merge_does_not_collapse_duplicate_literal_rpc0_across_endpoints(self):
        merged = server._merge_covered_device_rows(
            [WIN, LINUX],
            {},
            [
                {"id": "RPC0", "endpoint": LINUX},
                {"id": "RPC0", "endpoint": WIN},
            ],
        )
        self.assertEqual([row["endpoint"] for row in merged], [WIN, LINUX])
        self.assertEqual([row["id"] for row in merged], ["RPC0", "RPC1"])
        self.assertEqual(
            [row["device_key"] for row in merged],
            [f"{WIN}|RPC0", f"{LINUX}|RPC0"],
        )

    def test_list_rpc_devices_merges_active_covered_and_probed_requested_order(self):
        active = {
            LINUX: [
                {
                    "id": "RPC0",
                    "endpoint": LINUX,
                    "device_key": f"{LINUX}|RPC5",
                    "total_mib": 8000,
                    "free_mib": 4000,
                }
            ]
        }
        with (
            mock.patch.object(
                server, "_active_coordinator_devices_by_endpoint", return_value=active
            ),
            mock.patch.object(
                server,
                "_probe_rpc_devices_cli",
                return_value=[
                    {
                        "id": "RPC0",
                        "endpoint": WIN,
                        "device_key": f"{WIN}|RPC0",
                        "total_mib": 8000,
                        "free_mib": 4000,
                    }
                ],
            ) as probe,
        ):
            rows = server._list_rpc_devices(f"{WIN},{LINUX}")
        probe.assert_called_once_with(WIN, timeout=25)
        self.assertEqual([row["endpoint"] for row in rows], [WIN, LINUX])
        self.assertEqual([row["id"] for row in rows], ["RPC0", "RPC1"])
        self.assertEqual(
            [row["device_key"] for row in rows],
            [f"{WIN}|RPC0", f"{LINUX}|RPC5"],
        )

    def test_list_rpc_devices_resilient_per_endpoint_ids_are_requested_order(self):
        calls = []

        def per_endpoint_listing(targets: str, *, timeout: float = 25):
            calls.append(targets)
            if "," in targets:
                return []  # force per-endpoint fallback
            endpoint = targets
            return [
                {
                    "id": "RPC0",
                    "endpoint": endpoint,
                    "total_mib": 8000,
                    "free_mib": 4000,
                }
            ]

        with (
            mock.patch.object(server, "port_open", return_value=True),
            mock.patch.object(
                server, "_list_rpc_devices", side_effect=per_endpoint_listing
            ),
        ):
            rows = server._list_rpc_devices_resilient(
                f"{WIN},{LINUX}", timeout=5, active_devices={}
            )
        self.assertIn(f"{WIN},{LINUX}", calls)
        self.assertEqual([row["endpoint"] for row in rows], [WIN, LINUX])
        self.assertEqual([row["id"] for row in rows], ["RPC0", "RPC1"])
        self.assertEqual(
            [row["device_key"] for row in rows],
            [f"{WIN}|RPC0", f"{LINUX}|RPC0"],
        )


if __name__ == "__main__":
    unittest.main()
