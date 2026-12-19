#!/usr/bin/env python3
"""Unit tests for capability-driven membership/onboarding policy."""

from __future__ import annotations

import itertools
import json
import types
import unittest

import membership_policy as mp


NOW = 1000.0


def _candidate(
    device_id: str,
    backend_id: str = "rpc0",
    *,
    name: str = "",
    platform: str = "linux",
    endpoint: str = "192.168.1.3:50052",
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
        name=name or device_id,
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


def _request(**overrides) -> mp.MembershipRequest:
    values = {"now_seconds": NOW}
    values.update(overrides)
    return mp.MembershipRequest(**values)


def _reasons(decision: mp.MembershipDecision) -> dict[str, str]:
    return {
        f"{row.device_id}|{row.backend_id}": row.reason for row in decision.excluded
    }


def _all_candidates_accounted(
    test: unittest.TestCase,
    decision: mp.MembershipDecision,
    candidates: list[mp.MembershipCandidate],
) -> None:
    selected = {f"{m.device_id}|{m.backend_id}" for m in decision.selected}
    excluded = {f"{e.device_id}|{e.backend_id}" for e in decision.excluded}
    expected = {f"{c.device_id}|{c.backend_id}" for c in candidates}
    test.assertFalse(selected & excluded)
    test.assertEqual(selected | excluded, expected)
    for item in decision.excluded:
        test.assertTrue(item.reason)
        test.assertTrue(item.detail)


class MigrationAndSerializationTests(unittest.TestCase):
    def test_existing_core_profile_migrates_without_host_kind_branches(self):
        legacy = {
            "name": "core",
            "endpoints": ["192.168.1.3:50052", "192.168.1.14:50053"],
            "members": ["pc", "andruserver"],
        }
        policy = mp.migrate_legacy_profile(legacy)
        self.assertEqual(policy.name, "core")
        self.assertEqual(
            [selector.selector_id for selector in policy.selectors],
            ["pc", "andruserver"],
        )
        self.assertTrue(all(selector.required for selector in policy.selectors))
        self.assertTrue(all(selector.count == 1 for selector in policy.selectors))
        self.assertEqual(policy.allowed_transports, ("lan",))
        self.assertFalse(policy.allow_mobile)
        # Policy data itself names no host-kind branch; it is ordered selectors.
        encoded = mp.serialize_policy(policy)
        self.assertNotIn("if platform", encoded)
        self.assertEqual(mp.deserialize_policy(encoded), policy)
        self.assertEqual(
            mp.deserialize_policy(policy.to_json()), policy
        )

    def test_launch_profile_object_contract_migrates(self):
        profile = types.SimpleNamespace(
            name="server-only",
            endpoints=("192.168.1.14:50053",),
            members=("andruserver",),
        )
        policy = mp.migrate_legacy_profile(profile)
        self.assertEqual(policy.name, "server-only")
        self.assertEqual(policy.selectors[0].match_endpoints, ("192.168.1.14:50053",))

    def test_core_migration_evaluates_pc_then_server_in_profile_order(self):
        policy = mp.migrate_core_profile(
            pc_endpoint="192.168.1.3:50052",
            server_endpoint="192.168.1.14:50053",
        )
        candidates = [
            _candidate(
                "server-uuid",
                "rpc-server",
                endpoint="192.168.1.14:50053",
                platform="linux",
            ),
            _candidate(
                "pc-uuid",
                "rpc-pc",
                endpoint="192.168.1.3:50052",
                platform="windows",
            ),
            _candidate(
                "phone-only",
                "rpc-phone",
                endpoint="192.168.1.16:50052",
                platform="android",
                mobile=True,
                rpc_compatible=False,
                state="Reachable",
            ),
            _candidate(
                "tailnet-box",
                "rpc-tailnet",
                endpoint="100.64.0.9:50052",
                transport="tailscale",
            ),
        ]
        decision = mp.evaluate_membership(policy, candidates, _request())
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("pc-uuid", "server-uuid"))
        self.assertEqual(
            decision.endpoints,
            ("192.168.1.3:50052", "192.168.1.14:50053"),
        )
        reasons = _reasons(decision)
        self.assertEqual(reasons["phone-only|rpc-phone"], "phone_not_rpc_compatible")
        self.assertEqual(reasons["tailnet-box|rpc-tailnet"], "transport_not_allowed")
        _all_candidates_accounted(self, decision, candidates)

    def test_core_and_server_only_config_migration_with_fallback(self):
        config = {
            "LAUNCH_PROFILE": "core",
            "PC_ENDPOINT": "192.168.1.3:50052",
            "SERVER_ENDPOINT": "192.168.1.14:50053",
            "server_only_fallback": True,
        }
        policy = mp.migrate_config(config)
        self.assertIsNotNone(policy.fallback)
        self.assertEqual(policy.fallback.name, "server-only")

        # PC is absent; primary core fails and explicit server-only fallback wins.
        server_only = _candidate(
            "server-uuid",
            "rpc-server",
            endpoint="192.168.1.14:50053",
        )
        decision = mp.evaluate_membership(policy, [server_only], _request())
        self.assertTrue(decision.ok)
        self.assertTrue(decision.fallback_used)
        self.assertEqual(decision.policy_name, "server-only")
        self.assertIn("missing selectors: pc", decision.fallback_reason)
        self.assertEqual(decision.device_ids, ("server-uuid",))

        # Serialized policies preserve the fallback chain.
        restored = mp.deserialize_policy(mp.serialize_policy(policy))
        self.assertEqual(restored, policy)

    def test_server_only_profile_migration_excludes_pc_and_phones(self):
        policy = mp.migrate_server_only_profile(
            server_endpoint="192.168.1.14:50053"
        )
        candidates = [
            _candidate("server-uuid", endpoint="192.168.1.14:50053"),
            _candidate("pc-uuid", endpoint="192.168.1.3:50052"),
            _candidate(
                "phone",
                "rpc-phone",
                endpoint="192.168.1.16:50052",
                platform="android",
                mobile=True,
                rpc_compatible=True,
                state="InferenceQualified",
            ),
        ]
        decision = mp.evaluate_membership(policy, candidates, _request())
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("server-uuid",))
        reasons = _reasons(decision)
        self.assertEqual(reasons["pc-uuid|rpc0"], "not_selected_by_policy")
        self.assertEqual(reasons["phone|rpc-phone"], "mobile_not_allowed")
        _all_candidates_accounted(self, decision, candidates)

    def test_policy_from_dict_rejects_unknown_schema_version(self):
        with self.assertRaises(ValueError):
            mp.MembershipPolicy.from_dict({"name": "future", "schema_version": 99})


class OnboardingTests(unittest.TestCase):
    def test_brand_new_device_of_each_platform_joins_by_capability_and_qualification(self):
        policy = mp.MembershipPolicy(
            name="onboard-any-qualified-backend",
            allow_mobile=True,
            required_backends=("vulkan", "cuda", "metal", "cpu"),
            selectors=(
                mp.MemberSelector(
                    selector_id="quake-worker",
                    required=True,
                    count=None,
                    match_platforms=("android", "ios", "windows", "linux"),
                    match_backends=("vulkan", "cuda", "metal", "cpu"),
                ),
            ),
        )
        candidates = [
            _candidate(
                "android-new",
                "vk0",
                platform="android",
                mobile=True,
                backends=("vulkan",),
                endpoint="192.168.1.31:50052",
            ),
            _candidate(
                "ios-new",
                "mtl0",
                platform="ios",
                mobile=True,
                backends=("metal",),
                endpoint="192.168.1.32:50052",
            ),
            _candidate(
                "windows-new",
                "cuda0",
                platform="windows",
                backends=("cuda",),
                endpoint="192.168.1.33:50052",
            ),
            _candidate(
                "linux-new",
                "cpu0",
                platform="linux",
                backends=("cpu",),
                endpoint="192.168.1.34:50052",
            ),
        ]
        decision = mp.evaluate_membership(policy, candidates, _request())
        self.assertTrue(decision.ok)
        self.assertEqual(
            decision.device_ids,
            ("android-new", "ios-new", "linux-new", "windows-new"),
        )
        self.assertEqual(decision.excluded, ())
        # Same policy object works for any single platform without source edits.
        for one in candidates:
            single = mp.evaluate_membership(policy, [one], _request())
            self.assertTrue(single.ok, one.device_id)
            self.assertEqual(single.device_ids, (one.device_id,))

    def test_new_device_joins_via_operator_pin_without_selector_match(self):
        base_selector = mp.MemberSelector(
            selector_id="pc",
            required=True,
            count=1,
            match_device_ids=("pc-uuid",),
        )
        policy = mp.MembershipPolicy(
            name="core-plus-pinned",
            allow_mobile=True,
            selectors=(base_selector,),
            operator_pins=("new-android-uuid",),
            pins_required=True,
        )
        candidates = [
            _candidate("pc-uuid", endpoint="192.168.1.3:50052"),
            _candidate(
                "new-android-uuid",
                "rpc-android",
                platform="android",
                mobile=True,
                backends=("vulkan",),
                endpoint="192.168.1.50:50052",
            ),
        ]
        decision = mp.evaluate_membership(policy, candidates, _request())
        self.assertTrue(decision.ok)
        self.assertEqual(
            decision.device_ids, ("pc-uuid", "new-android-uuid")
        )
        self.assertEqual(decision.selected[1].selector_id, "pin:new-android-uuid")
        self.assertTrue(decision.selected[1].pinned)

    def test_candidate_pin_auto_includes_but_never_bypasses_phone_gates(self):
        policy = mp.MembershipPolicy(
            name="pinned-candidates",
            allow_mobile=True,
            selectors=(
                mp.MemberSelector(
                    selector_id="pc",
                    required=True,
                    match_device_ids=("pc-uuid",),
                ),
            ),
        )
        candidates = [
            _candidate("pc-uuid", endpoint="192.168.1.3:50052"),
            _candidate(
                "pinned-rpc-ios",
                "rpc-ios",
                platform="ios",
                mobile=True,
                rpc_compatible=True,
                endpoint="192.168.1.60:50052",
                pinned=True,
            ),
            _candidate(
                "pinned-unqualified-phone",
                "rpc-phone",
                platform="android",
                mobile=True,
                rpc_compatible=False,
                state="Reachable",
                serving=False,
                endpoint="192.168.1.61:50052",
                pinned=True,
            ),
        ]
        decision = mp.evaluate_membership(policy, candidates, _request())
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("pc-uuid", "pinned-rpc-ios"))
        reasons = _reasons(decision)
        self.assertEqual(
            reasons["pinned-unqualified-phone|rpc-phone"],
            "phone_not_rpc_compatible",
        )
        self.assertTrue(decision.selected[1].pinned)

    def test_missing_required_pin_fails_closed(self):
        policy = mp.MembershipPolicy(
            name="pinned",
            selectors=(
                mp.MemberSelector(selector_id="pc", match_device_ids=("pc-uuid",)),
            ),
            operator_pins=("never-registered",),
        )
        decision = mp.evaluate_membership(
            policy, [_candidate("pc-uuid")], _request()
        )
        self.assertFalse(decision.ok)
        self.assertEqual(decision.missing_required_pins, ("never-registered",))

    def test_capability_filter_rejects_unsupported_backend(self):
        policy = mp.MembershipPolicy(
            name="cuda-only",
            required_backends=("cuda",),
            selectors=(
                mp.MemberSelector(selector_id="worker", count=None),
            ),
        )
        decision = mp.evaluate_membership(
            policy,
            [_candidate("cpu-box", backends=("cpu",))],
            _request(),
        )
        self.assertFalse(decision.ok)
        self.assertEqual(_reasons(decision)["cpu-box|rpc0"], "backend_not_supported")


class IdentityAndSelectionTests(unittest.TestCase):
    def test_duplicate_names_and_moved_address_resolve_by_stable_id(self):
        policy = mp.MembershipPolicy(
            name="stable-id-policy",
            selectors=(
                mp.MemberSelector(
                    selector_id="primary",
                    required=True,
                    match_device_ids=("workstation-stable",),
                ),
            ),
        )
        candidates = [
            # Old address now belongs to a different machine using the same name.
            _candidate(
                "impostor-stable",
                name="workstation",
                endpoint="192.168.1.3:50052",
                reliability=0.99,
            ),
            # The real device moved to a new address; stable id wins.
            _candidate(
                "workstation-stable",
                name="workstation",
                endpoint="192.168.1.99:50052",
                reliability=0.5,
            ),
        ]
        decision = mp.evaluate_membership(policy, candidates, _request())
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("workstation-stable",))
        self.assertEqual(decision.endpoints, ("192.168.1.99:50052",))
        self.assertEqual(
            _reasons(decision)["impostor-stable|rpc0"], "not_selected_by_policy"
        )

    def test_moved_address_matches_migrated_core_member_id_without_endpoint(self):
        policy = mp.migrate_legacy_profile(
            {
                "name": "core",
                "endpoints": ["192.168.1.3:50052"],
                "members": ["pc"],
            }
        )
        moved = _candidate(
            "pc",
            endpoint="192.168.1.77:50052",
            platform="windows",
        )
        decision = mp.evaluate_membership(policy, [moved], _request())
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("pc",))

    def test_duplicate_stable_ids_fail_closed(self):
        policy = mp.MembershipPolicy(
            name="dups",
            selectors=(mp.MemberSelector(selector_id="all", count=None),),
        )
        candidates = [
            _candidate("same", "rpc0", endpoint="192.168.1.3:50052"),
            _candidate("same", "rpc0", endpoint="192.168.1.4:50052"),
        ]
        decision = mp.evaluate_membership(policy, candidates, _request())
        self.assertFalse(decision.ok)
        self.assertEqual(decision.selected, ())
        self.assertEqual(
            {row.reason for row in decision.excluded}, {"duplicate_stable_id"}
        )

    def test_deterministic_ordering_across_input_permutations(self):
        policy = mp.MembershipPolicy(
            name="deterministic",
            selectors=(
                mp.MemberSelector(
                    selector_id="pc-slot",
                    required=True,
                    match_device_ids=("pc-stable",),
                ),
                mp.MemberSelector(
                    selector_id="server-slot",
                    required=True,
                    match_device_ids=("server-stable",),
                ),
                mp.MemberSelector(
                    selector_id="extra-slots",
                    required=False,
                    count=2,
                    match_device_ids=(
                        "extra-b",
                        "extra-a",
                        "extra-c",
                    ),
                ),
            ),
        )
        candidates = [
            _candidate("server-stable", reliability=0.99),
            _candidate("extra-c", reliability=0.8),
            _candidate("extra-a", reliability=0.95),
            _candidate("pc-stable", reliability=0.1),
            _candidate("extra-b", reliability=0.95),
        ]
        # Ties between extra-a and extra-b break by stable device_id.
        baseline = mp.evaluate_membership(policy, candidates, _request()).as_dict()
        self.assertEqual(
            [row["device_id"] for row in baseline["selected"]],
            ["pc-stable", "server-stable", "extra-a", "extra-b"],
        )
        for permutation in itertools.permutations(candidates):
            result = mp.evaluate_membership(
                policy, list(permutation), _request()
            ).as_dict()
            self.assertEqual(result, baseline)


class FailClosedGateTests(unittest.TestCase):
    def _broad_policy(self, **overrides) -> mp.MembershipPolicy:
        values = {
            "name": "broad",
            "allow_mobile": True,
            "selectors": (
                mp.MemberSelector(selector_id="any", required=False, count=None),
            ),
        }
        values.update(overrides)
        return mp.MembershipPolicy(**values)

    def test_stale_unqualified_and_phone_only_candidates_are_rejected(self):
        policy = self._broad_policy()
        candidates = [
            _candidate("ok", endpoint="192.168.1.3:50052"),
            _candidate(
                "stale-endpoint",
                endpoint="192.168.1.4:50052",
                endpoint_observed_at=NOW - 9999.0,
            ),
            _candidate(
                "stale-memory",
                endpoint="192.168.1.5:50052",
                memory_observed_at=NOW - 9999.0,
            ),
            _candidate(
                "assumed-memory",
                endpoint="192.168.1.6:50052",
                provenance="assumed",
                quality="assumed",
            ),
            _candidate(
                "assumed-quality",
                endpoint="192.168.1.7:50052",
                provenance="measured",
                quality="estimated",
            ),
            _candidate(
                "no-memory",
                endpoint="192.168.1.8:50052",
                available_mib=None,
            ),
            _candidate(
                "reachable-only",
                endpoint="192.168.1.9:50052",
                state="Reachable",
                serving=False,
            ),
            _candidate(
                "quarantined",
                endpoint="192.168.1.10:50052",
                state="Quarantined",
                serving=False,
            ),
            _candidate(
                "phone-no-rpc",
                "rpc-phone",
                endpoint="192.168.1.11:50052",
                platform="android",
                mobile=True,
                rpc_compatible=False,
                state="Reachable",
            ),
            _candidate(
                "phone-reachable",
                "rpc-phone2",
                endpoint="192.168.1.12:50052",
                platform="ios",
                mobile=True,
                rpc_compatible=True,
                state="Reachable",
                serving=False,
            ),
        ]
        decision = mp.evaluate_membership(policy, candidates, _request())
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("ok",))
        reasons = _reasons(decision)
        self.assertEqual(reasons["stale-endpoint|rpc0"], "endpoint_stale")
        self.assertEqual(reasons["stale-memory|rpc0"], "memory_stale")
        self.assertEqual(reasons["assumed-memory|rpc0"], "memory_assumed")
        self.assertEqual(reasons["assumed-quality|rpc0"], "memory_assumed")
        self.assertEqual(reasons["no-memory|rpc0"], "memory_unavailable")
        self.assertEqual(reasons["reachable-only|rpc0"], "unqualified")
        self.assertEqual(reasons["quarantined|rpc0"], "quarantined")
        self.assertEqual(
            reasons["phone-no-rpc|rpc-phone"], "phone_not_rpc_compatible"
        )
        self.assertEqual(
            reasons["phone-reachable|rpc-phone2"], "unqualified"
        )
        _all_candidates_accounted(self, decision, candidates)

    def test_phone_requires_policy_mobile_permission_and_qualification(self):
        unqualified = _candidate(
            "phone",
            "rpc-phone",
            platform="android",
            mobile=True,
            rpc_compatible=True,
            state="Reachable",
            serving=False,
        )
        qualified = _candidate(
            "phone",
            "rpc-phone",
            platform="android",
            mobile=True,
            rpc_compatible=True,
            state="InferenceQualified",
        )
        default_policy = self._broad_policy(name="default", allow_mobile=False)
        decision = mp.evaluate_membership(
            default_policy, [qualified], _request()
        )
        self.assertFalse(decision.ok)
        self.assertEqual(_reasons(decision)["phone|rpc-phone"], "mobile_not_allowed")

        allowed_policy = self._broad_policy(name="allowed", allow_mobile=True)
        decision = mp.evaluate_membership(
            allowed_policy, [unqualified], _request()
        )
        self.assertFalse(decision.ok)
        self.assertEqual(_reasons(decision)["phone|rpc-phone"], "unqualified")

    def test_stale_flag_and_missing_timestamp_rejected(self):
        policy = self._broad_policy()
        candidates = [
            _candidate(
                "flag-stale",
                endpoint="192.168.1.3:50052",
                memory_stale=True,
            ),
            _candidate(
                "no-time",
                endpoint="192.168.1.4:50052",
                memory_observed_at=None,
            ),
            _candidate(
                "endpoint-flag-stale",
                endpoint="192.168.1.5:50052",
                endpoint_stale=True,
            ),
        ]
        decision = mp.evaluate_membership(policy, candidates, _request())
        reasons = _reasons(decision)
        self.assertEqual(reasons["flag-stale|rpc0"], "memory_stale")
        self.assertEqual(reasons["no-time|rpc0"], "memory_stale")
        self.assertEqual(reasons["endpoint-flag-stale|rpc0"], "endpoint_stale")

    def test_tailscale_rejected_by_default_but_allowed_by_explicit_policy(self):
        candidate = _candidate(
            "tailnet",
            endpoint="100.64.0.10:50052",
            transport="tailscale",
        )
        default = mp.evaluate_membership(
            self._broad_policy(), [candidate], _request()
        )
        self.assertFalse(default.ok)
        self.assertEqual(_reasons(default)["tailnet|rpc0"], "transport_not_allowed")
        explicit = mp.evaluate_membership(
            self._broad_policy(allowed_transports=("lan", "tailscale")),
            [candidate],
            _request(),
        )
        self.assertTrue(explicit.ok)
        self.assertEqual(explicit.device_ids, ("tailnet",))

    def test_input_dict_contract_and_dict_request_supported(self):
        policy = {
            "name": "dict-policy",
            "allow_mobile": True,
            "selectors": [{"selector_id": "any", "count": None}],
        }
        candidate = {
            "device_id": "dev",
            "backend_id": "rpc0",
            "platform": "linux",
            "endpoint": "192.168.1.3:50052",
            "transport": "lan",
            "observed_at": NOW - 1,
            "memory_total_mib": 8000,
            "memory_available_mib": 4000,
            "memory_provenance": "measured",
            "memory_quality": "measured",
            "memory_observed_at": NOW - 1,
            "rpc_compatible": True,
            "backends": ["cpu"],
            "qualification_state": "InferenceQualified",
            "reliability": 0.8,
        }
        decision = mp.evaluate_membership(
            policy, [candidate], {"now_seconds": NOW}
        )
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("dev",))


class CapacityTests(unittest.TestCase):
    def test_capacity_exclusion_reasons_per_member_and_selector(self):
        policy = mp.MembershipPolicy(
            name="capacity",
            allow_mobile=True,
            selectors=(
                mp.MemberSelector(
                    selector_id="workers",
                    required=True,
                    count=None,
                    min_available_mib=4000.0,
                ),
            ),
        )
        candidates = [
            _candidate(
                "enough",
                endpoint="192.168.1.3:50052",
                available_mib=8000.0,
            ),
            _candidate(
                "too-small",
                endpoint="192.168.1.4:50052",
                available_mib=2000.0,
            ),
            _candidate(
                "unavailable",
                endpoint="192.168.1.5:50052",
                available_mib=0.0,
            ),
        ]
        decision = mp.evaluate_membership(policy, candidates, _request())
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("enough",))
        reasons = _reasons(decision)
        self.assertEqual(reasons["too-small|rpc0"], "insufficient_memory")
        self.assertEqual(reasons["unavailable|rpc0"], "memory_unavailable")
        small = next(row for row in decision.excluded if row.device_id == "too-small")
        self.assertEqual(small.selector_id, "workers")
        self.assertIn("4000.0", small.detail)

    def test_request_required_available_mib_filters_each_member(self):
        policy = mp.MembershipPolicy(
            name="request-min",
            allow_mobile=True,
            selectors=(mp.MemberSelector(selector_id="all", count=None),),
        )
        decision = mp.evaluate_membership(
            policy,
            [
                _candidate("big", available_mib=10000.0),
                _candidate("small", available_mib=1000.0),
            ],
            _request(required_available_mib=5000.0),
        )
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("big",))
        self.assertEqual(_reasons(decision)["small|rpc0"], "insufficient_memory")

    def test_aggregate_capacity_shortfall_explained_and_fails_closed(self):
        policy = mp.MembershipPolicy(
            name="aggregate",
            allow_mobile=True,
            selectors=(mp.MemberSelector(selector_id="all", count=None),),
        )
        decision = mp.evaluate_membership(
            policy,
            [
                _candidate("a", available_mib=3000.0),
                _candidate("b", available_mib=2000.0),
            ],
            _request(required_capacity_mib=9000.0),
        )
        self.assertFalse(decision.ok)
        self.assertEqual(decision.capacity_selected_mib, 5000.0)
        self.assertEqual(decision.capacity_shortfall_mib, 4000.0)
        self.assertIn("9000.0", decision.capacity_reason)
        self.assertIn("shortfall 4000.0", decision.capacity_reason)
        self.assertEqual(decision.device_ids, ("a", "b"))

    def test_member_limit_excludes_extra_with_reason(self):
        policy = mp.MembershipPolicy(
            name="limited",
            allow_mobile=True,
            max_members=1,
            selectors=(mp.MemberSelector(selector_id="all", count=None),),
        )
        decision = mp.evaluate_membership(
            policy,
            [
                _candidate("a", reliability=0.9),
                _candidate("b", reliability=0.8),
            ],
            _request(),
        )
        self.assertTrue(decision.ok)
        self.assertEqual(decision.device_ids, ("a",))
        self.assertEqual(_reasons(decision)["b|rpc0"], "member_limit")

    def test_missing_required_selector_is_reported(self):
        policy = mp.MembershipPolicy(
            name="required",
            selectors=(
                mp.MemberSelector(
                    selector_id="gpu",
                    required=True,
                    match_backends=("cuda",),
                ),
            ),
        )
        decision = mp.evaluate_membership(
            policy,
            [_candidate("cpu", backends=("cpu",))],
            _request(),
        )
        self.assertFalse(decision.ok)
        self.assertEqual(decision.missing_required_selectors, ("gpu",))
        # The candidate is still explained even though it did not match the slot.
        self.assertEqual(_reasons(decision)["cpu|rpc0"], "not_selected_by_policy")
        payload = json.loads(json.dumps(decision.as_dict()))
        self.assertEqual(payload["missing_required_selectors"], ["gpu"])


if __name__ == "__main__":
    unittest.main()
