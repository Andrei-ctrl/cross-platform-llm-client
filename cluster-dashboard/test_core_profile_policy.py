#!/usr/bin/env python3
"""Unit tests for capability-driven membership policy wiring in core_profile."""

from __future__ import annotations

from dataclasses import replace
import unittest
from unittest import mock

import core_profile
import membership_policy as mp


NOW = 1000.0


def _candidate(
    device_id: str,
    endpoint: str,
    backend_id: str = "rpc0",
    *,
    platform: str = "linux",
    transport: str = "lan",
    endpoint_observed_at: float | None = NOW - 10.0,
    endpoint_stale: bool = False,
    total_mib: float | None = 16000.0,
    available_mib: float | None = 12000.0,
    provenance: str = "measured",
    quality: str = "measured",
    memory_observed_at: float | None = NOW - 10.0,
    memory_stale: bool = False,
    rpc_compatible: bool = True,
    mobile: bool = False,
    backends: tuple[str, ...] = ("cuda",),
    state: str = "InferenceQualified",
    serving: bool = True,
    reliability: float = 0.9,
    pinned: bool = False,
) -> mp.MembershipCandidate:
    return mp.MembershipCandidate(
        device_id=device_id,
        backend_id=backend_id,
        name=device_id,
        platform=platform,
        endpoint_observation=mp.TransportObservation(
            endpoint=endpoint,
            transport=transport,
            observed_at=endpoint_observed_at,
            stale=endpoint_stale,
        ),
        memory=mp.MemoryMeasurement(
            total_mib=total_mib,
            available_mib=available_mib,
            provenance=provenance,
            quality=quality,
            observed_at=memory_observed_at,
            stale=memory_stale,
        ),
        capabilities=mp.Capabilities(
            rpc_compatible=rpc_compatible,
            mobile=mobile,
            backends=backends,
        ),
        qualification=mp.QualificationEvidence(state=state, serving=serving),
        reliability=reliability,
        pinned=pinned,
    )


def _reasons(decision: mp.MembershipDecision) -> dict[str, str]:
    return {
        f"{row.device_id}|{row.backend_id}": row.reason for row in decision.excluded
    }


class ProfilePolicyMigrationTests(unittest.TestCase):
    def test_core_launch_profile_migration_preserves_order_and_evaluation(self):
        profile = core_profile.get_core_profile(
            pc_endpoint="192.168.1.3:50052",
            server_endpoint="192.168.1.14:50053",
        )
        policy = core_profile.core_membership_policy(profile=profile)
        self.assertEqual(policy.name, "core")
        self.assertEqual(
            [selector.selector_id for selector in policy.selectors],
            ["pc", "andruserver"],
        )
        self.assertEqual(
            tuple(endpoint for selector in policy.selectors for endpoint in selector.match_endpoints),
            profile.endpoints,
        )

        candidates = [
            _candidate("server-device", "192.168.1.14:50053"),
            _candidate("pc-device", "192.168.1.3:50052", platform="windows"),
        ]
        decision = core_profile.evaluate_profile(
            policy, candidates, now_seconds=NOW
        )
        self.assertTrue(decision.ok)
        self.assertEqual(decision.endpoints, profile.endpoints)
        self.assertEqual(decision.rpc_csv, profile.rpc_csv())

        derived = core_profile.profile_from_policy(
            policy, candidates, now_seconds=NOW
        )
        self.assertEqual(derived.name, "core")
        self.assertEqual(derived.endpoints, profile.endpoints)
        self.assertEqual(derived.rpc_csv(), profile.rpc_csv())
        self.assertEqual(derived.members, ("pc", "andruserver"))

    def test_server_only_launch_profile_migration_preserves_order_and_evaluation(self):
        profile = core_profile.get_server_only_profile(
            server_endpoint="192.168.1.14:50053"
        )
        policy = core_profile.server_only_membership_policy(profile=profile)
        self.assertEqual(policy.name, "server-only")
        self.assertEqual(
            [selector.selector_id for selector in policy.selectors],
            ["andruserver"],
        )
        self.assertEqual(policy.selectors[0].match_endpoints, profile.endpoints)

        candidates = [
            _candidate("server-device", "192.168.1.14:50053"),
            _candidate("pc-device", "192.168.1.3:50052", platform="windows"),
        ]
        derived = core_profile.profile_from_policy(
            policy, candidates, now_seconds=NOW
        )
        self.assertEqual(derived.endpoints, profile.endpoints)
        self.assertEqual(derived.rpc_csv(), profile.rpc_csv())
        self.assertEqual(derived.members, ("andruserver",))

    def test_env_and_config_migration_matches_legacy_profiles(self):
        env_values = {
            "PC_ENDPOINT": "192.168.1.3:50052",
            "SERVER_ENDPOINT": "192.168.1.14:50053",
        }
        with mock.patch(
            "core_profile.env",
            side_effect=lambda key, default="": env_values.get(key, default),
        ):
            core_profile_legacy = core_profile.get_core_profile()
            core_policy = core_profile.core_membership_policy()
            server_profile_legacy = core_profile.get_server_only_profile()
            server_policy = core_profile.server_only_membership_policy()

            config_core = core_profile.migrate_profile_config(
                {"LAUNCH_PROFILE": "core"}
            )
            config_server = core_profile.migrate_profile_config(
                {"LAUNCH_PROFILE": "server-only"}
            )

        candidates = [
            _candidate("server-device", "192.168.1.14:50053"),
            _candidate("pc-device", "192.168.1.3:50052", platform="windows"),
        ]
        core_decision = core_profile.evaluate_profile(
            core_policy, candidates, now_seconds=NOW
        )
        self.assertTrue(core_decision.ok)
        self.assertEqual(core_decision.endpoints, core_profile_legacy.endpoints)
        self.assertEqual(core_decision.rpc_csv, core_profile_legacy.rpc_csv())

        config_decision = core_profile.evaluate_profile(
            config_core, candidates, now_seconds=NOW
        )
        self.assertEqual(config_decision.endpoints, core_profile_legacy.endpoints)

        server_decision = core_profile.evaluate_profile(
            server_policy, candidates, now_seconds=NOW
        )
        self.assertTrue(server_decision.ok)
        self.assertEqual(server_decision.endpoints, server_profile_legacy.endpoints)
        self.assertEqual(
            core_profile.profile_from_policy(
                config_server, candidates, now_seconds=NOW
            ).rpc_csv(),
            server_profile_legacy.rpc_csv(),
        )

    def test_config_migration_preserves_server_only_fallback(self):
        policy = core_profile.migrate_profile_config(
            {
                "LAUNCH_PROFILE": "core",
                "PC_ENDPOINT": "192.168.1.3:50052",
                "SERVER_ENDPOINT": "192.168.1.14:50053",
                "server_only_fallback": True,
            }
        )
        self.assertIsNotNone(policy.fallback)
        self.assertEqual(policy.fallback.name, "server-only")

        server_only = _candidate("server-device", "192.168.1.14:50053")
        decision = core_profile.evaluate_profile(
            policy, [server_only], now_seconds=NOW
        )
        self.assertTrue(decision.ok)
        self.assertTrue(decision.fallback_used)
        self.assertEqual(decision.policy_name, "server-only")
        self.assertEqual(decision.endpoints, ("192.168.1.14:50053",))
        self.assertIn("missing selectors: pc", decision.fallback_reason)

        # Explicit fallback flag on core_membership_policy builder too.
        built = core_profile.core_membership_policy(
            pc_endpoint="192.168.1.3:50052",
            server_endpoint="192.168.1.14:50053",
            server_only_fallback=True,
        )
        built_decision = core_profile.evaluate_profile(
            built, [server_only], now_seconds=NOW
        )
        self.assertTrue(built_decision.fallback_used)
        self.assertEqual(built_decision.endpoints, ("192.168.1.14:50053",))

    def test_evaluation_helpers_do_not_read_environment(self):
        policy = core_profile.core_membership_policy(
            pc_endpoint="192.168.1.3:50052",
            server_endpoint="192.168.1.14:50053",
        )
        candidates = [
            _candidate("pc-device", "192.168.1.3:50052"),
            _candidate("server-device", "192.168.1.14:50053"),
        ]
        with mock.patch(
            "core_profile.env", side_effect=AssertionError("env read during evaluation")
        ):
            decision = core_profile.evaluate_profile(
                policy, candidates, now_seconds=NOW
            )
            self.assertTrue(decision.ok)
            derived = core_profile.profile_from_policy(
                policy, candidates, now_seconds=NOW
            )
            self.assertEqual(derived.endpoints, policy.selectors[0].match_endpoints + policy.selectors[1].match_endpoints)


class PolicyDrivenMembershipTests(unittest.TestCase):
    def test_new_device_added_via_capability_without_editing_core_profile(self):
        base = core_profile.core_membership_policy(
            pc_endpoint="192.168.1.3:50052",
            server_endpoint="192.168.1.14:50053",
        )
        extended = replace(
            base,
            name="core+rocm",
            selectors=base.selectors
            + (
                mp.MemberSelector(
                    selector_id="rocm-worker",
                    required=False,
                    count=1,
                    match_platforms=("linux",),
                    match_backends=("rocm",),
                ),
            ),
        )
        candidates = [
            _candidate("server-device", "192.168.1.14:50053"),
            _candidate("pc-device", "192.168.1.3:50052", platform="windows"),
            _candidate(
                "new-rocm-box",
                "192.168.1.60:50052",
                backends=("rocm",),
            ),
        ]
        decision = core_profile.evaluate_profile(
            extended, candidates, now_seconds=NOW
        )
        self.assertTrue(decision.ok)
        self.assertEqual(
            decision.endpoints,
            ("192.168.1.3:50052", "192.168.1.14:50053", "192.168.1.60:50052"),
        )
        self.assertEqual(
            decision.rpc_csv,
            "192.168.1.3:50052,192.168.1.14:50053,192.168.1.60:50052",
        )

        # The migrated core policy itself remains unchanged.
        core_decision = core_profile.evaluate_profile(
            base, candidates, now_seconds=NOW
        )
        self.assertTrue(core_decision.ok)
        self.assertEqual(
            core_decision.endpoints,
            ("192.168.1.3:50052", "192.168.1.14:50053"),
        )
        self.assertEqual(
            _reasons(core_decision)["new-rocm-box|rpc0"],
            "not_selected_by_policy",
        )

    def test_new_device_added_via_operator_pin_without_editing_core_profile(self):
        pinned = core_profile.core_membership_policy(
            pc_endpoint="192.168.1.3:50052",
            server_endpoint="192.168.1.14:50053",
            operator_pins=("new-pinned-device",),
        )
        candidates = [
            _candidate("new-pinned-device", "192.168.1.70:50052"),
            _candidate("server-device", "192.168.1.14:50053"),
            _candidate("pc-device", "192.168.1.3:50052", platform="windows"),
        ]
        decision = core_profile.evaluate_profile(
            pinned, candidates, now_seconds=NOW
        )
        self.assertTrue(decision.ok)
        self.assertEqual(
            decision.endpoints,
            ("192.168.1.3:50052", "192.168.1.14:50053", "192.168.1.70:50052"),
        )
        self.assertTrue(decision.selected[-1].pinned)
        self.assertEqual(decision.selected[-1].selector_id, "pin:new-pinned-device")

    def test_exclusions_for_unqualified_stale_mobile_and_assumed_memory(self):
        policy = core_profile.core_membership_policy(
            pc_endpoint="192.168.1.3:50052",
            server_endpoint="192.168.1.14:50053",
        )
        candidates = [
            _candidate("pc-device", "192.168.1.3:50052", platform="windows"),
            _candidate("server-device", "192.168.1.14:50053"),
            _candidate(
                "unqualified-device",
                "192.168.1.40:50052",
                state="Reachable",
            ),
            _candidate(
                "stale-device",
                "192.168.1.41:50052",
                endpoint_stale=True,
            ),
            _candidate(
                "old-stale-device",
                "192.168.1.42:50052",
                endpoint_observed_at=NOW - 9999.0,
            ),
            _candidate(
                "mobile-device",
                "192.168.1.43:50052",
                platform="android",
                mobile=True,
                rpc_compatible=True,
            ),
            _candidate(
                "assumed-memory-device",
                "192.168.1.44:50052",
                provenance="assumed",
                quality="measured",
            ),
        ]
        decision = core_profile.evaluate_profile(
            policy, candidates, now_seconds=NOW
        )
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("pc-device", "server-device"))
        self.assertEqual(
            decision.endpoints,
            ("192.168.1.3:50052", "192.168.1.14:50053"),
        )
        reasons = _reasons(decision)
        self.assertEqual(reasons["unqualified-device|rpc0"], "unqualified")
        self.assertEqual(reasons["stale-device|rpc0"], "endpoint_stale")
        self.assertEqual(reasons["old-stale-device|rpc0"], "endpoint_stale")
        self.assertEqual(reasons["mobile-device|rpc0"], "mobile_not_allowed")
        self.assertEqual(reasons["assumed-memory-device|rpc0"], "memory_assumed")
        # Every non-selected candidate is accounted for with an explicit reason.
        self.assertEqual(len(decision.selected) + len(decision.excluded), len(candidates))

    def test_deterministic_order_independent_of_candidate_input_order(self):
        policy = core_profile.core_membership_policy(
            pc_endpoint="192.168.1.3:50052",
            server_endpoint="192.168.1.14:50053",
        )
        pc = _candidate("pc-device", "192.168.1.3:50052", platform="windows")
        server = _candidate("server-device", "192.168.1.14:50053")
        extra = _candidate("extra-device", "192.168.1.90:50052")

        first = core_profile.evaluate_profile(
            policy, [server, extra, pc], now_seconds=NOW
        )
        second = core_profile.evaluate_profile(
            policy, [pc, server, extra], now_seconds=NOW
        )
        self.assertEqual(first.endpoints, ("192.168.1.3:50052", "192.168.1.14:50053"))
        self.assertEqual(first.endpoints, second.endpoints)
        self.assertEqual(first.device_ids, ("pc-device", "server-device"))
        self.assertEqual(first.device_ids, second.device_ids)
        self.assertEqual(first.rpc_csv, second.rpc_csv)
        self.assertEqual(
            [item.to_dict() for item in first.excluded],
            [item.to_dict() for item in second.excluded],
        )


if __name__ == "__main__":
    unittest.main()
