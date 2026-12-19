#!/usr/bin/env python3
"""Focused unit tests for launch_plan pure placement/compiler contract."""

from __future__ import annotations

from dataclasses import replace
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import launch_plan as lp


def make_request(**overrides):
    values = {
        "model_path": "/models/test-7b-q4.gguf",
        "model_id": "test-7b-q4",
        "quant": "Q4_K_M",
        "ctx": 4096,
        "schedule_mode": "fastest",
    }
    values.update(overrides)
    return lp.PlacementRequest(**values)


def make_observation(backend_id, endpoint, *, endpoint_id=None, **overrides):
    values = {
        "backend_id": backend_id,
        "endpoint_id": endpoint_id or f"ep:{endpoint}",
        "endpoint": endpoint,
        "transport": "lan",
        "kind": "gpu",
        "free_mib": 8000.0,
        "total_mib": 16000.0,
        "sample_id": f"sample-{backend_id}",
        "observed_at": "2026-12-19T00:00:00Z",
        "sample_source": "measured",
    }
    values.update(overrides)
    return lp.PlacementObservation(**values)


def manual_slot(
    backend_id,
    endpoint,
    layers,
    layer_range,
    split,
    *,
    endpoint_id=None,
    transport="lan",
    kind="gpu",
    budget_mib=4000.0,
    free_mib=4000.0,
    measured=True,
    assumptions=(),
):
    return lp.PlannedSlot(
        backend_id=backend_id,
        endpoint_id=endpoint_id or f"ep:{endpoint}",
        endpoint=endpoint,
        transport=transport,
        kind=kind,
        layers=layers,
        layer_range=layer_range,
        split=split,
        budget_mib=budget_mib,
        sample_provenance={
            "source": "probe" if measured else "policy_assumption",
            "free_mib": free_mib,
            "measured": measured,
        },
        assumptions=assumptions,
    )


def manual_plan(slots, tensor_split, *, request=None, **overrides):
    request = request or make_request()
    values = {
        "plan_id": "plan-manual",
        "request": request,
        "slots": tuple(slots),
        "tensor_split": tensor_split,
        "n_layers": max((slot.layer_range[1] for slot in slots), default=0),
        "budget_mib": sum(float(slot.budget_mib or 0) for slot in slots),
        "sample_provenance": {},
        "assumptions": (),
        "promotion_eligible": True,
        "serving_eligible": True,
    }
    values.update(overrides)
    return lp.PlacementPlan(**values)


class LaunchPlanPlacementTests(unittest.TestCase):
    def _three_backend_observations(self):
        return [
            make_observation(
                "a:gpu",
                "10.0.0.1:50052",
                endpoint_id="ep-a",
                kind="gpu",
                free_mib=8000.0,
                total_mib=16000.0,
            ),
            make_observation(
                "a:cpu",
                "10.0.0.1:50052",
                endpoint_id="ep-a",
                kind="cpu",
                free_mib=6000.0,
                total_mib=32000.0,
            ),
            make_observation(
                "b:gpu",
                "10.0.0.2:50053",
                endpoint_id="ep-b",
                kind="server-gpu",
                free_mib=10000.0,
                total_mib=16000.0,
            ),
        ]

    def test_reordered_probe_results_are_deterministic(self):
        request = make_request()
        observations = self._three_backend_observations()
        first = lp.plan_placement(
            request,
            observations,
            model_weight_mib=900.0,
            n_layers=9,
        )
        reordered = lp.plan_placement(
            request,
            [observations[2], observations[0], observations[1]],
            model_weight_mib=900.0,
            n_layers=9,
        )

        self.assertEqual(
            [slot.backend_id for slot in first.slots],
            ["a:cpu", "a:gpu", "b:gpu"],
        )
        self.assertEqual(first.plan_id, reordered.plan_id)
        self.assertEqual(first.slots, reordered.slots)
        self.assertEqual(first.tensor_split, reordered.tensor_split)
        self.assertEqual(first.n_layers, 9)
        self.assertEqual(sum(slot.layers for slot in first.slots), 9)
        self.assertTrue(first.promotion_eligible)
        self.assertTrue(first.serving_eligible)
        self.assertEqual(
            lp.expected_placement_fingerprint(first),
            lp.expected_placement_fingerprint(reordered),
        )

        args = dict(
            server_binary="/opt/llama-server",
            model_path="/models/test-7b-q4.gguf",
            host="127.0.0.1",
            port=9090,
            ctx=4096,
        )
        command_a = lp.compile_rpc_command(first, **args)
        command_b = lp.compile_rpc_command(reordered, **args)
        self.assertEqual(command_a.argv, command_b.argv)
        self.assertEqual(command_a.command_hash, command_b.command_hash)
        self.assertEqual(command_a.command_hash, lp._command_hash(command_a.argv))
        self.assertEqual(len(command_a.command_hash), 64)
        self.assertEqual(command_a.args, command_a.argv[1:])
        self.assertEqual(lp.validate_rpc_command_plan(command_a, first), command_a)

    def test_duplicate_probe_observation_is_rejected(self):
        observations = self._three_backend_observations()
        with self.assertRaises(lp.PlacementPlanningError):
            lp.plan_placement(
                make_request(),
                observations + [observations[0]],
                model_weight_mib=900.0,
                n_layers=9,
            )

    def test_required_and_pinned_backends_must_be_selected(self):
        extra = make_observation(
            "c:gpu",
            "10.0.0.3:50054",
            endpoint_id="ep-c",
            kind="gpu",
            free_mib=20000.0,
        )
        request = make_request(
            required_backend_ids=("b:gpu",),
            pinned_backend_ids=("c:gpu",),
        )
        plan = lp.plan_placement(
            request,
            self._three_backend_observations() + [extra],
            model_weight_mib=900.0,
            n_layers=9,
            max_devices=2,
        )
        self.assertEqual(
            [slot.backend_id for slot in plan.slots], ["b:gpu", "c:gpu"]
        )
        self.assertEqual(plan.slots[0].endpoint, "10.0.0.2:50053")

    def test_missing_required_backend_is_rejected(self):
        with self.assertRaises(lp.PlacementPlanningError):
            lp.plan_placement(
                make_request(required_backend_ids=("missing:gpu",)),
                self._three_backend_observations(),
                model_weight_mib=900.0,
                n_layers=9,
            )

    def test_subset_launch_renumbers_local_rpc_ids_deterministically(self):
        observations = [
            make_observation(
                "pc-gpu",
                "10.0.0.1:50052",
                endpoint_id="ep-pc",
                kind="gpu",
                free_mib=8000.0,
                metadata={"probe_id": "RPC2"},
            ),
            make_observation(
                "srv-gpu",
                "10.0.0.2:50053",
                endpoint_id="ep-srv",
                kind="server-gpu",
                free_mib=10000.0,
                metadata={"probe_id": "RPC3"},
            ),
            make_observation(
                "unused-gpu",
                "10.0.0.3:50054",
                endpoint_id="ep-unused",
                kind="extra-gpu",
                free_mib=20000.0,
                metadata={"probe_id": "RPC4"},
            ),
        ]
        request = make_request(schedule_mode="all_workers")
        plan = lp.plan_placement(
            request,
            observations,
            model_weight_mib=900.0,
            n_layers=10,
            candidate_backend_ids=("pc-gpu", "srv-gpu"),
        )
        self.assertEqual([slot.backend_id for slot in plan.slots], ["pc-gpu", "srv-gpu"])
        command = lp.compile_rpc_command(
            plan,
            server_binary="/opt/llama-server",
            host="127.0.0.1",
            port=8080,
            ctx=4096,
        )
        self.assertEqual(command.local_device_ids, ("RPC0", "RPC1"))
        self.assertEqual(
            command.local_to_backend, {"RPC0": "pc-gpu", "RPC1": "srv-gpu"}
        )
        self.assertEqual(command.rpc_endpoints, ("10.0.0.1:50052", "10.0.0.2:50053"))
        self.assertIn("--rpc", command.argv)
        self.assertEqual(
            command.argv[command.argv.index("--rpc") + 1],
            "10.0.0.1:50052,10.0.0.2:50053",
        )
        self.assertEqual(command.argv[command.argv.index("--device") + 1], "RPC0,RPC1")
        self.assertEqual(
            command.argv[command.argv.index("--tensor-split") + 1],
            plan.tensor_split,
        )
        self.assertEqual(len(lp._parse_split_text(plan.tensor_split)), 2)

    def test_adapter_subset_placement_uses_selected_rows_only(self):
        observations = [
            make_observation(
                "srv-gpu",
                "10.0.0.2:50053",
                endpoint_id="ep-srv",
                kind="server-gpu",
                free_mib=10000.0,
                metadata={"probe_id": "RPC3"},
            ),
            make_observation(
                "pc-gpu",
                "10.0.0.1:50052",
                endpoint_id="ep-pc",
                kind="gpu",
                free_mib=8000.0,
                metadata={"probe_id": "RPC2"},
            ),
            make_observation(
                "unused-gpu",
                "10.0.0.3:50054",
                endpoint_id="ep-unused",
                kind="extra-gpu",
                free_mib=20000.0,
                metadata={"probe_id": "RPC4"},
            ),
        ]
        placement = {
            "ok": True,
            "n_layers": 10,
            "tensor_split": "6,4",
            "predicted_devices": [
                {
                    "id": "RPC3",
                    "endpoint": "10.0.0.2:50053",
                    "kind": "server-gpu",
                    "free_mib": 10000.0,
                    "usable_mib": 10000.0,
                    "layers": 6,
                    "layer_range": [0, 6],
                    "split": 6,
                },
                {
                    "id": "RPC2",
                    "endpoint": "10.0.0.1:50052",
                    "kind": "gpu",
                    "free_mib": 8000.0,
                    "usable_mib": 8000.0,
                    "layers": 4,
                    "layer_range": [6, 10],
                    "split": 4,
                },
            ],
        }
        plan = lp.placement_plan_from_dict(
            placement, make_request(), observations=observations
        )
        self.assertEqual([slot.backend_id for slot in plan.slots], ["srv-gpu", "pc-gpu"])
        self.assertEqual(
            [slot.endpoint_id for slot in plan.slots], ["ep-srv", "ep-pc"]
        )
        fingerprint = lp.expected_placement_fingerprint(plan)
        self.assertEqual(fingerprint["local_device_ids"], ["RPC0", "RPC1"])
        self.assertEqual(
            fingerprint["local_to_backend"], {"RPC0": "srv-gpu", "RPC1": "pc-gpu"}
        )
        self.assertEqual(
            fingerprint["rpc_endpoints"], ["10.0.0.2:50053", "10.0.0.1:50052"]
        )
        command = lp.compile_rpc_command(plan, server_binary="/opt/llama-server")
        self.assertEqual(
            command.argv[command.argv.index("--device") + 1], "RPC0,RPC1"
        )
        self.assertEqual(
            command.argv[command.argv.index("--rpc") + 1],
            "10.0.0.2:50053,10.0.0.1:50052",
        )
        self.assertEqual(
            command.argv[command.argv.index("--tensor-split") + 1], "6,4"
        )
        self.assertEqual(command.expected_fingerprint, fingerprint)

    def test_multi_backend_host_round_trip(self):
        observations = [
            make_observation(
                "b:gpu",
                "10.0.0.2:50053",
                endpoint_id="ep-b",
                kind="server-gpu",
                free_mib=10000.0,
            ),
            make_observation(
                "a:cpu",
                "10.0.0.1:50052",
                endpoint_id="ep-a",
                kind="cpu",
                free_mib=4000.0,
            ),
            make_observation(
                "a:gpu",
                "10.0.0.1:50052",
                endpoint_id="ep-a",
                kind="gpu",
                free_mib=12000.0,
            ),
        ]
        plan = lp.plan_placement(
            make_request(),
            observations,
            model_weight_mib=900.0,
            n_layers=12,
        )
        self.assertEqual(
            [slot.backend_id for slot in plan.slots], ["a:cpu", "a:gpu", "b:gpu"]
        )
        self.assertEqual(
            [slot.endpoint for slot in plan.slots],
            ["10.0.0.1:50052", "10.0.0.1:50052", "10.0.0.2:50053"],
        )
        self.assertEqual(plan.slots[0].endpoint_id, plan.slots[1].endpoint_id)
        command = lp.compile_rpc_command(plan, server_binary="/opt/llama-server")
        self.assertEqual(
            command.rpc_endpoints, ("10.0.0.1:50052", "10.0.0.2:50053")
        )
        self.assertEqual(command.local_device_ids, ("RPC0", "RPC1", "RPC2"))
        self.assertEqual(
            command.local_to_backend,
            {"RPC0": "a:cpu", "RPC1": "a:gpu", "RPC2": "b:gpu"},
        )
        self.assertEqual(
            command.argv[command.argv.index("--rpc") + 1],
            "10.0.0.1:50052,10.0.0.2:50053",
        )
        self.assertEqual(
            command.argv[command.argv.index("--device") + 1], "RPC0,RPC1,RPC2"
        )
        self.assertEqual(len(lp._parse_split_text(command.tensor_split)), 3)
        selftest = lp.validate_rpc_command_plan(command, plan)
        self.assertEqual(selftest, command)

        reordered = lp.plan_placement(
            make_request(),
            [observations[1], observations[2], observations[0]],
            model_weight_mib=900.0,
            n_layers=12,
        )
        self.assertEqual(plan.slots, reordered.slots)
        self.assertEqual(plan.plan_id, reordered.plan_id)

    def test_non_contiguous_same_endpoint_slots_rejected(self):
        slots = [
            manual_slot("a1", "10.0.0.1:50052", 1, (0, 1), 1, endpoint_id="ep-a"),
            manual_slot("b1", "10.0.0.2:50053", 1, (1, 2), 1, endpoint_id="ep-b"),
            manual_slot("a2", "10.0.0.1:50052", 1, (2, 3), 1, endpoint_id="ep-a"),
        ]
        plan = manual_plan(slots, "1,1,1")
        with self.assertRaises(lp.PlanValidationError) as ctx:
            lp.validate_plan(plan)
        self.assertIn("contiguous", str(ctx.exception).lower())

    def test_missing_or_invalid_memory_evidence_is_rejected_or_marked(self):
        observations = [
            make_observation(
                "a:gpu",
                "10.0.0.1:50052",
                endpoint_id="ep-a",
                free_mib=None,
            ),
            make_observation(
                "b:gpu",
                "10.0.0.2:50053",
                endpoint_id="ep-b",
                free_mib=8000.0,
            ),
        ]
        with self.assertRaises(lp.PlanValidationError):
            lp.plan_placement(
                make_request(),
                observations,
                model_weight_mib=900.0,
                n_layers=6,
                max_devices=1,
            )

        unmeasured_flag = [
            make_observation(
                "a:gpu",
                "10.0.0.1:50052",
                endpoint_id="ep-a",
                free_mib=8000.0,
                measured=False,
            ),
            make_observation(
                "b:gpu",
                "10.0.0.2:50053",
                endpoint_id="ep-b",
                free_mib=8000.0,
            ),
        ]
        with self.assertRaises(lp.PlanValidationError):
            lp.plan_placement(
                make_request(),
                unmeasured_flag,
                model_weight_mib=900.0,
                n_layers=6,
                max_devices=1,
                candidate_backend_ids=("a:gpu",),
            )

        request = make_request(
            policy_flags={
                lp.POLICY_ALLOW_MISSING_MEMORY_EVIDENCE: True,
                lp.POLICY_ASSUMED_FREE_MIB: {
                    "a:gpu": 8000.0,
                    "b:gpu": 8000.0,
                },
            }
        )
        plan = lp.plan_placement(
            request,
            observations,
            model_weight_mib=900.0,
            n_layers=6,
        )
        self.assertIn(lp.POLICY_ASSUMPTION_MEMORY_EVIDENCE, plan.assumptions)
        self.assertFalse(plan.promotion_eligible)
        self.assertFalse(plan.serving_eligible)
        self.assertIn(
            lp.POLICY_ASSUMPTION_MEMORY_EVIDENCE, plan.slots[0].assumptions
        )
        self.assertEqual(plan.slots[0].sample_provenance["measured"], False)
        self.assertEqual(lp.validate_plan(plan), plan)
        self.assertFalse(lp.expected_placement_fingerprint(plan)["serving_eligible"])

        # A policy-assumption plan must never be re-marked eligible.
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_plan(
                replace(plan, promotion_eligible=True, serving_eligible=True)
            )

        # Missing evidence without the assumption marker is rejected even if
        # the request flag was supplied.
        bad_slots = [
            manual_slot(
                "a:gpu",
                "10.0.0.1:50052",
                3,
                (0, 3),
                3,
                budget_mib=4000.0,
                free_mib=None,
                measured=False,
            ),
            manual_slot(
                "b:gpu",
                "10.0.0.2:50053",
                3,
                (3, 6),
                3,
                budget_mib=4000.0,
            ),
        ]
        bad_plan = manual_plan(
            bad_slots,
            "3,3",
            request=request,
            promotion_eligible=False,
            serving_eligible=False,
        )
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_plan(bad_plan)

        # Adapter path: a placement dict row with missing free memory rejects
        # unless explicitly marked by policy.
        placement = {
            "ok": True,
            "n_layers": 4,
            "tensor_split": "2,2",
            "predicted_devices": [
                {
                    "id": "RPC0",
                    "endpoint": "10.0.0.1:50052",
                    "kind": "gpu",
                    "free_mib": None,
                    "usable_mib": 4000.0,
                    "layers": 2,
                    "layer_range": [0, 2],
                    "split": 2,
                },
                {
                    "id": "RPC1",
                    "endpoint": "10.0.0.2:50053",
                    "kind": "gpu",
                    "free_mib": 8000.0,
                    "usable_mib": 8000.0,
                    "layers": 2,
                    "layer_range": [2, 4],
                    "split": 2,
                },
            ],
        }
        with self.assertRaises(lp.PlanValidationError):
            lp.placement_plan_from_dict(placement, make_request())
        adapted = lp.placement_plan_from_dict(
            placement,
            make_request(
                policy_flags={lp.POLICY_ALLOW_MISSING_MEMORY_EVIDENCE: True}
            ),
        )
        self.assertFalse(adapted.promotion_eligible)
        self.assertFalse(adapted.serving_eligible)

    def test_lan_only_rpc_data_transport_rejection(self):
        tailscale_obs = [
            make_observation(
                "ts:gpu",
                "100.64.0.5:50052",
                endpoint_id="ep-ts",
                transport="tailscale",
                free_mib=8000.0,
            )
        ]
        with self.assertRaises(lp.PlanValidationError) as ctx:
            lp.plan_placement(
                make_request(),
                tailscale_obs,
                model_weight_mib=900.0,
                n_layers=4,
            )
        self.assertIn("LAN-only", str(ctx.exception))

        slots = [
            manual_slot(
                "ts:gpu",
                "100.64.0.5:50052",
                4,
                (0, 4),
                4,
                endpoint_id="ep-ts",
                transport="tailscale",
            )
        ]
        with self.assertRaises(lp.PlanValidationError) as ctx:
            lp.validate_plan(manual_plan(slots, "4"))
        self.assertIn("LAN-only", str(ctx.exception))

        placement = {
            "ok": True,
            "n_layers": 4,
            "tensor_split": "4",
            "predicted_devices": [
                {
                    "id": "RPC0",
                    "endpoint": "100.64.0.5:50052",
                    "kind": "gpu",
                    "free_mib": 8000.0,
                    "usable_mib": 8000.0,
                    "layers": 4,
                    "layer_range": [0, 4],
                    "split": 4,
                    "transport": "tailscale",
                }
            ],
        }
        with self.assertRaises(lp.PlanValidationError):
            lp.placement_plan_from_dict(placement, make_request())

        # An explicit policy override is possible, but never the default.
        allowed_request = make_request(
            policy_flags={lp.POLICY_RPC_DATA_TRANSPORTS: ("lan", "tailscale")}
        )
        plan = lp.plan_placement(
            allowed_request,
            tailscale_obs,
            model_weight_mib=900.0,
            n_layers=4,
        )
        self.assertEqual(plan.slots[0].transport, "tailscale")

        auto_obs = [
            make_observation(
                "auto:gpu",
                "10.0.0.1:50052",
                endpoint_id="ep-auto",
                transport="auto",
                free_mib=8000.0,
            )
        ]
        with self.assertRaises(lp.PlanValidationError):
            lp.plan_placement(
                make_request(),
                auto_obs,
                model_weight_mib=900.0,
                n_layers=4,
            )

    def test_deterministic_command_hash_and_tamper_checks(self):
        plan = lp.plan_placement(
            make_request(),
            self._three_backend_observations(),
            model_weight_mib=900.0,
            n_layers=9,
        )
        params = dict(
            server_binary="/opt/llama-server",
            model_path="/models/test-7b-q4.gguf",
            host="127.0.0.1",
            port=8080,
            ctx=4096,
        )
        first = lp.compile_rpc_command(plan, **params)
        second = lp.compile_rpc_command(plan, **params)
        self.assertEqual(first.command_hash, second.command_hash)
        self.assertEqual(first.argv, second.argv)
        self.assertEqual(lp.argv_from_plan(plan, **params), list(first.argv))
        self.assertIn("--jinja", first.argv)
        self.assertEqual(first.argv[first.argv.index("--host") + 1], "127.0.0.1")
        self.assertEqual(first.argv[first.argv.index("--port") + 1], "8080")
        self.assertEqual(first.argv[first.argv.index("-c") + 1], "4096")

        changed_host = lp.compile_rpc_command(plan, **{**params, "host": "0.0.0.0"})
        self.assertNotEqual(first.command_hash, changed_host.command_hash)
        changed_extra = lp.compile_rpc_command(
            plan, **{**params, "extra_args": ["-fa", "auto"]}
        )
        self.assertNotEqual(first.command_hash, changed_extra.command_hash)
        self.assertEqual(changed_extra.argv[-2:], ("-fa", "auto"))

        with self.assertRaises(lp.PlanValidationError):
            lp.validate_rpc_command_plan(replace(first, command_hash="0" * 64), plan)
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_rpc_command_plan(
                replace(first, expected_fingerprint={"tampered": True}), plan
            )
        wrong_argv = list(first.argv)
        wrong_argv[wrong_argv.index("--device") + 1] = "RPC0"
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_rpc_command_plan(
                replace(first, argv=tuple(wrong_argv)), plan
            )
        # Duplicate persistent backend mapping is ambiguous.
        ambiguous = replace(
            first,
            local_to_backend={"RPC0": "a:cpu", "RPC1": "a:cpu", "RPC2": "b:gpu"},
        )
        with self.assertRaises(lp.PlanValidationError) as ctx:
            lp.validate_rpc_command_plan(ambiguous, plan)
        self.assertIn("ambiguous", str(ctx.exception).lower())

    def test_cardinality_split_and_structural_validation(self):
        slots = [
            manual_slot("a:gpu", "10.0.0.1:50052", 4, (0, 4), 4),
            manual_slot("b:gpu", "10.0.0.2:50053", 6, (4, 10), 6),
        ]
        with self.assertRaises(lp.PlanValidationError) as ctx:
            lp.validate_plan(manual_plan(slots, "4"))
        self.assertIn("cardinality", str(ctx.exception).lower())
        with self.assertRaises(lp.PlanValidationError) as ctx:
            lp.validate_plan(manual_plan(slots, "4,6,1"))
        self.assertIn("cardinality", str(ctx.exception).lower())
        with self.assertRaises(lp.PlanValidationError) as ctx:
            lp.validate_plan(manual_plan(slots, "4,5"))
        self.assertIn("split", str(ctx.exception).lower())

        # Empty slots and duplicate persistent backend ids.
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_plan(manual_plan([], ""))
        duplicate_slots = [
            manual_slot("a:gpu", "10.0.0.1:50052", 4, (0, 4), 4),
            manual_slot("a:gpu", "10.0.0.2:50053", 6, (4, 10), 6),
        ]
        with self.assertRaises(lp.PlanValidationError) as ctx:
            lp.validate_plan(manual_plan(duplicate_slots, "4,6"))
        self.assertIn("duplicate", str(ctx.exception).lower())

        # Layer range mismatch/non-contiguity.
        bad_range_slots = [
            manual_slot("a:gpu", "10.0.0.1:50052", 4, (0, 4), 4),
            manual_slot("b:gpu", "10.0.0.2:50053", 6, (5, 11), 6),
        ]
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_plan(manual_plan(bad_range_slots, "4,6"))
        bad_layers = [
            manual_slot("a:gpu", "10.0.0.1:50052", 4, (0, 5), 4),
            manual_slot("b:gpu", "10.0.0.2:50053", 5, (5, 10), 5),
        ]
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_plan(manual_plan(bad_layers, "4,5"))

        # Required backend missing from plan.
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_plan(
                manual_plan(
                    slots,
                    "4,6",
                    request=make_request(required_backend_ids=("c:gpu",)),
                )
            )

        # Context budget is enforced by request and compile override.
        with self.assertRaises(lp.PlanValidationError):
            lp.plan_placement(
                make_request(ctx=8192, context_budget=4096),
                self._three_backend_observations(),
                model_weight_mib=900.0,
                n_layers=9,
            )
        valid_plan = manual_plan(
            slots, "4,6", request=make_request(ctx=4096, context_budget=4096)
        )
        with self.assertRaises(lp.PlanValidationError):
            lp.compile_rpc_command(valid_plan, ctx=8192)

        # Command plan local ids must be RPC0..n-1 and map exactly.
        valid_command = lp.compile_rpc_command(valid_plan)
        bad_local = replace(
            valid_command,
            local_device_ids=("RPC1", "RPC2"),
            local_to_backend={"RPC1": "a:gpu", "RPC2": "b:gpu"},
            command_hash=valid_command.command_hash,
        )
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_rpc_command_plan(bad_local, valid_plan)
        bad_keys = replace(
            valid_command,
            local_to_backend={"RPC0": "a:gpu", "RPC9": "b:gpu"},
        )
        with self.assertRaises(lp.PlanValidationError):
            lp.validate_rpc_command_plan(bad_keys, valid_plan)

    def test_schedule_layers_placement_dict_adapter(self):
        placement = {
            "ok": True,
            "mode": "fastest",
            "n_layers": 8,
            "tensor_split": "3,5",
            "weight_mib": 900.0,
            "kv_mib": 64.0,
            "predicted_devices": [
                {
                    "id": "RPC0",
                    "device_key": "10.0.0.1:50052|RPC0",
                    "endpoint": "10.0.0.1:50052",
                    "kind": "gpu",
                    "total_mib": 16000,
                    "free_mib": 8000,
                    "usable_mib": 7500.0,
                    "layers": 3,
                    "layer_range": [0, 3],
                    "split": 3,
                    "predicted": True,
                },
                {
                    "id": "RPC1",
                    "device_key": "10.0.0.2:50053|RPC1",
                    "endpoint": "10.0.0.2:50053",
                    "kind": "server-gpu",
                    "total_mib": 16000,
                    "free_mib": 9000,
                    "usable_mib": 8500.0,
                    "layers": 5,
                    "layer_range": [3, 8],
                    "split": 5,
                    "predicted": True,
                },
            ],
        }
        request = make_request()
        plan = lp.from_placement_dict(placement, request)
        self.assertEqual(len(plan.slots), 2)
        self.assertEqual(
            [slot.backend_id for slot in plan.slots],
            ["10.0.0.1:50052|RPC0", "10.0.0.2:50053|RPC1"],
        )
        self.assertEqual(plan.tensor_split, "3,5")
        self.assertEqual(plan.n_layers, 8)
        self.assertTrue(plan.promotion_eligible)
        command = lp.compile_rpc_command(plan)
        self.assertEqual(command.tensor_split, "3,5")
        self.assertEqual(
            command.argv[command.argv.index("--rpc") + 1],
            "10.0.0.1:50052,10.0.0.2:50053",
        )
        fingerprint = lp.placement_fingerprint(plan)
        self.assertEqual(fingerprint["tensor_split"], "3,5")
        self.assertEqual(fingerprint["n_layers"], 8)
        self.assertEqual(len(fingerprint["devices"]), 2)
        digest = lp.placement_fingerprint_digest(plan)
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        mutated_request = make_request(ctx=8192)
        mutated_plan = lp.from_placement_dict(placement, mutated_request)
        self.assertNotEqual(digest, lp.placement_fingerprint_digest(mutated_plan))

        with self.assertRaises(lp.PlacementPlanningError):
            lp.placement_plan_from_dict(
                {"ok": False, "error": "insufficient memory"}, request
            )
        with self.assertRaises(lp.PlanValidationError):
            lp.placement_plan_from_dict(
                {**placement, "tensor_split": "3"}, request
            )


if __name__ == "__main__":
    unittest.main()
