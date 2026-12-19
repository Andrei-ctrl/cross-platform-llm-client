import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import runtime_session as rs


def make_plan(plan_id="plan-happy"):
    return {
        "plan_id": plan_id,
        "model": {
            "id": "stories15M-q4_0",
            "path": "/models/stories15M-q4_0.gguf",
            "sha256": "deadbeef",
        },
        "runtime_config": {
            "ctx": 2048,
            "batch": 128,
            "ubatch": 64,
            "parallel": 1,
            "ngl": 999,
            "split_mode": "layer",
            "flash_attn": False,
        },
        "path_class": "local-ssd",
        "planned_slots": [
            {
                "backend_id": "pc|RPC0",
                "endpoint": "192.168.1.3:50052",
                "id": "RPC0",
                "layers": 8,
                "layer_range": [0, 8],
                "model_mib": 512.0,
            },
            {
                "backend_id": "server|RPC1",
                "endpoint": "192.168.1.14:50053",
                "id": "RPC1",
                "layers": 8,
                "layer_range": [8, 16],
                "model_mib": 512.0,
            },
        ],
        "tensor_split": "8,8",
    }


def matching_actual():
    return {
        "source": "runtime_log",
        "device_observed": True,
        "tensor_split": "8,8",
        "devices": [
            {
                "backend_id": "pc|RPC0",
                "endpoint": "192.168.1.3:50052",
                "id": "RPC0",
                "layers": 8,
                "layer_range": [0, 8],
                "model_mib": 512.0,
            },
            {
                "backend_id": "server|RPC1",
                "endpoint": "192.168.1.14:50053",
                "id": "RPC1",
                "layers": 8,
                "layer_range": [8, 16],
                "model_mib": 512.0,
            },
        ],
    }


def launch_evidence():
    return {
        "source": "launch_command",
        "argv": [
            "llama-server",
            "-m",
            "/models/stories15M-q4_0.gguf",
            "--rpc",
            "192.168.1.3:50052,192.168.1.14:50053",
            "--device",
            "RPC0,RPC1",
            "--tensor-split",
            "8,8",
            "--split-mode",
            "layer",
            "-c",
            "2048",
        ],
        "raw_ref": "diag/launch-argv.txt",
    }


def make_healthy_session(store, *, base=1000.0, plan=None, ttl_seconds=None, session_id=None):
    create_kwargs = {
        "plan_id": "plan-healthy",
        "plan": plan or make_plan(),
        "created_at": base,
        "now": base,
    }
    if session_id is not None:
        create_kwargs["session_id"] = session_id
    if ttl_seconds is not None:
        create_kwargs["ttl_seconds"] = ttl_seconds
    created = store.create_session(**create_kwargs)
    sid = created["session_id"]
    store.session(sid).validate(now=base + 1)
    store.apply_launch_evidence(launch_evidence(), session_id=sid, now=base + 2)
    store.apply_health_observation(
        {
            "source": "health_poll",
            "healthy": True,
            "ready": True,
            "raw_ref": "health/1.json",
        },
        session_id=sid,
        now=base + 3,
    )
    return sid


def make_verified_store(path=None, *, base=1000.0, plan=None, expires_at=None):
    store = rs.SessionStore(path)
    create_kwargs = {
        "plan_id": "plan-healthy",
        "plan": plan or make_plan(),
        "created_at": base,
        "now": base,
    }
    if expires_at is not None:
        create_kwargs["expires_at"] = expires_at
    created = store.create_session(**create_kwargs)
    sid = created["session_id"]
    store.session(sid).validate(now=base + 1)
    store.apply_launch_evidence(launch_evidence(), session_id=sid, now=base + 2)
    store.apply_health_observation(
        {"source": "health_poll", "healthy": True, "ready": True, "raw_ref": "health/1.json"},
        session_id=sid,
        now=base + 3,
    )
    store.apply_actual_observation(
        {**matching_actual(), "raw_ref": "logs/llama.log"},
        session_id=sid,
        now=base + 4,
    )
    return store, sid


class RuntimeSessionHappyPathTests(unittest.TestCase):
    def test_full_happy_path_and_json_projections(self):
        plan = make_plan()
        store = rs.SessionStore()
        created = store.create_session(plan_id="plan-1", plan=plan, now=1000.0)
        sid = created["session_id"]
        self.assertEqual(created["state"], rs.PLANNED)
        self.assertEqual(created["created_at"], 1000.0)
        self.assertEqual(created["planned_slots"][0]["backend_id"], "pc|RPC0")
        self.assertEqual(created["actual_slots"], [])
        self.assertEqual(created["plan_id"], "plan-1")

        store.record_device_capability(
            "pc|RPC0",
            qualified=True,
            capabilities={"rpc": True, "backends": ["cpu"]},
            evidence_ref="caps/pc.json",
            source="capability_probe",
            endpoint="192.168.1.3:50052",
            now=1000.5,
        )
        before_projection = store.qualification_projection(now=1000.5)
        self.assertEqual(before_projection["serving_members"], [])
        self.assertEqual(before_projection["standby_members"], ["pc|RPC0"])
        self.assertEqual(before_projection["members"]["pc|RPC0"]["state"], "standby")
        self.assertTrue(before_projection["device_capabilities"]["pc|RPC0"]["qualified"])

        store.session(sid).validate(now=1001.0)
        validated = store.get_session(sid)
        self.assertEqual(validated["state"], rs.VALIDATED)
        self.assertEqual(validated["validated_at"], 1001.0)

        launched = store.apply_launch_evidence(launch_evidence(), now=1002.0)
        self.assertEqual(launched["state"], rs.LAUNCHING)
        self.assertEqual(launched["launching_at"], 1002.0)
        self.assertEqual(launched["actual_slots"], [])
        self.assertTrue(launched["launch_evidence"][0]["intent_only"])
        self.assertIsInstance(launched["launch_fingerprint"]["digest"], str)
        fingerprint = copy.deepcopy(launched["launch_fingerprint"])

        healthy = store.apply_health_observation(
            {
                "source": "health_poll",
                "healthy": True,
                "ready": True,
                "raw_ref": "health/1.json",
            },
            now=1003.0,
        )
        self.assertEqual(healthy["state"], rs.HEALTHY)
        self.assertEqual(healthy["healthy_at"], 1003.0)
        self.assertEqual(len(healthy["health_observations"]), 1)
        self.assertEqual(healthy["placement_observations"], [])
        self.assertEqual(healthy["actual_slots"], [])
        self.assertEqual(healthy["placement_observations"], [])
        self.assertEqual(
            store.qualification_projection(now=1003.0)["serving_members"], []
        )
        self.assertEqual(
            store.qualification_projection(now=1003.0)["exact_config_qualifications"],
            {},
        )

        verified = store.apply_actual_observation(
            {**matching_actual(), "raw_ref": "logs/llama.log"},
            now=1004.0,
        )
        self.assertEqual(verified["state"], rs.PLACEMENT_VERIFIED)
        self.assertEqual(verified["placement_verified_at"], 1004.0)
        self.assertEqual([s["backend_id"] for s in verified["actual_slots"]], ["pc|RPC0", "server|RPC1"])
        self.assertEqual(verified["launch_fingerprint"], fingerprint)
        self.assertEqual(verified["last_reconciliation"]["status"], rs.MATCH)
        self.assertTrue(verified["last_reconciliation"]["match"])
        self.assertEqual(verified["last_reconciliation"]["reasons"], [])
        self.assertEqual(verified["last_reconciliation"]["missing_evidence"], [])
        self.assertEqual(len(verified["placement_observations"]), 1)
        self.assertEqual(
            verified["placement_observations"][0]["classification"], "runtime_placement"
        )
        self.assertTrue(verified["placement_observations"][0]["accepted"])
        self.assertEqual(
            [ref["layer"] for ref in verified["raw_evidence_refs"]],
            ["launch", "health", "placement"],
        )
        self.assertEqual(verified["planned_slots"][0]["backend_id"], "pc|RPC0")

        projection = store.qualification_projection(now=1004.0)
        self.assertEqual(projection["serving_members"], ["pc|RPC0", "server|RPC1"])
        self.assertEqual(projection["standby_members"], [])
        self.assertEqual(projection["serving"]["session_id"], sid)
        self.assertEqual(projection["current_verified_session"]["state"], rs.PLACEMENT_VERIFIED)
        for backend_id in ("pc|RPC0", "server|RPC1"):
            member = projection["members"][backend_id]
            self.assertEqual(member["state"], "serving")
            self.assertTrue(member["serving"])
            self.assertFalse(member["standby"])
            self.assertTrue(member["exact_config_placement_qualified"])
        self.assertTrue(projection["members"]["pc|RPC0"]["device_capability_qualified"])
        self.assertFalse(projection["members"]["server|RPC1"]["device_capability_qualified"])
        self.assertEqual(len(projection["exact_config_qualifications"]), 1)
        qualification = next(iter(projection["exact_config_qualifications"].values()))
        self.assertTrue(qualification["active"])
        self.assertEqual(qualification["model"], plan["model"])
        self.assertEqual(qualification["runtime_config"], plan["runtime_config"])
        self.assertEqual(qualification["backend_set"], ["pc|RPC0", "server|RPC1"])
        self.assertEqual(qualification["path_class"], "local-ssd")
        self.assertEqual(qualification["config_key"], verified["config_key"])
        json.dumps(verified)
        json.dumps(projection)

        # Endpoint + local-id observations uniquely resolve stable identities
        # without synthesizing allocation values.
        actual_without_ids = matching_actual()
        for device in actual_without_ids["devices"]:
            device.pop("backend_id")
        reconciled = rs.reconcile_placement(plan, actual_without_ids)
        self.assertEqual(reconciled["status"], rs.MATCH)
        self.assertEqual(
            [slot["mapped_by"] for slot in reconciled["actual_slots"]],
            ["endpoint+local_id", "endpoint+local_id"],
        )

    def test_exact_config_key_covers_model_runtime_backends_and_path_class(self):
        base = make_plan()
        base_key = rs.configuration_key(base)
        self.assertEqual(base_key, rs.configuration_key(copy.deepcopy(base)))
        mutations = []
        model_changed = copy.deepcopy(base)
        model_changed["model"]["id"] = "other-model"
        mutations.append(model_changed)
        runtime_changed = copy.deepcopy(base)
        runtime_changed["runtime_config"]["ctx"] = 4096
        mutations.append(runtime_changed)
        class_changed = copy.deepcopy(base)
        class_changed["path_class"] = "network-share"
        mutations.append(class_changed)
        backend_changed = copy.deepcopy(base)
        backend_changed["planned_slots"][0]["backend_id"] = "pc2|RPC0"
        mutations.append(backend_changed)
        for mutated in mutations:
            self.assertNotEqual(rs.configuration_key(mutated), base_key)

    def test_reconciliation_compares_all_runtime_facts(self):
        plan = make_plan()
        for mutate, expected_reason in (
            (
                lambda actual: actual["devices"][0].update({"layers": 7, "layer_range": [0, 7]}),
                "layer mismatch",
            ),
            (
                lambda actual: actual["devices"][0].update({"endpoint": "192.168.1.99:50052"}),
                "endpoint mismatch",
            ),
            (
                lambda actual: actual["devices"][0].update({"model_mib": 256.0}),
                "model buffer mismatch",
            ),
            (
                lambda actual: actual["devices"][0].update({"backend_id": "pc|RPC9"}),
                "planned backend pc|RPC0 was not observed",
            ),
        ):
            actual = matching_actual()
            mutate(actual)
            result = rs.reconcile_placement(plan, actual)
            self.assertEqual(result["status"], rs.MISMATCH)
            self.assertFalse(result["match"])
            self.assertFalse(result["promotable"])
            self.assertTrue(
                any(expected_reason in reason for reason in result["reasons"]),
                result["reasons"],
            )


class RuntimeSessionEvidenceGateTests(unittest.TestCase):
    def test_health_only_never_qualifies(self):
        store = rs.SessionStore()
        sid = make_healthy_session(store, base=2000.0)
        self.assertEqual(store.get_session(sid)["state"], rs.HEALTHY)

        health_as_actual = {
            "source": "health_verified",
            "tensor_split": "8,8",
            "devices": copy.deepcopy(matching_actual()["devices"]),
            "raw_ref": "health/readiness.json",
        }
        result = store.apply_actual_observation(
            health_as_actual, session_id=sid, now=2004.0
        )
        self.assertEqual(result["state"], rs.HEALTHY)
        self.assertEqual(result["actual_slots"], [])
        self.assertIsNone(result["exact_config_qualification"])
        self.assertEqual(result["last_reconciliation"]["status"], rs.UNAVAILABLE)
        self.assertFalse(result["last_reconciliation"]["promotable"])
        self.assertEqual(
            result["last_reconciliation"]["classification"], "health_only"
        )
        self.assertIn(
            "runtime_placement_observation",
            result["last_reconciliation"]["missing_evidence"],
        )
        observation = result["placement_observations"][-1]
        self.assertEqual(observation["classification"], "health_only")
        self.assertFalse(observation["accepted"])
        self.assertEqual(
            store.qualification_projection(now=2004.0)["serving_members"], []
        )

        # A second readiness observation stays in the health layer and cannot
        # promote the session either.
        again = store.apply_health_observation(
            {"healthy": True, "ready": True, "source": "health_poll"},
            session_id=sid,
            now=2005.0,
        )
        self.assertEqual(again["state"], rs.HEALTHY)
        self.assertEqual(len(again["health_observations"]), 2)
        self.assertEqual(len(again["placement_observations"]), 1)
        self.assertEqual(again["actual_slots"], [])
        self.assertFalse(again["serving"])

    def test_argv_only_never_qualifies(self):
        store = rs.SessionStore()
        created = store.create_session(
            plan_id="plan-argv",
            plan=make_plan("plan-argv"),
            now=3000.0,
        )
        sid = created["session_id"]
        store.session(sid).validate(now=3001.0)
        launched = store.apply_launch_evidence(launch_evidence(), now=3002.0)
        self.assertEqual(launched["state"], rs.LAUNCHING)
        self.assertEqual(launched["actual_slots"], [])
        self.assertTrue(launched["launch_evidence"][0]["intent_only"])

        argv_as_actual = {
            "source": "runtime_probe",
            "device_observed": True,
            "tensor_split": "8,8",
            "devices": copy.deepcopy(matching_actual()["devices"]),
            "raw_ref": "proc/cmdline",
        }
        rejected = store.apply_actual_observation(
            argv_as_actual, session_id=sid, now=3003.0
        )
        self.assertEqual(rejected["state"], rs.LAUNCHING)
        self.assertEqual(rejected["actual_slots"], [])
        self.assertEqual(rejected["last_reconciliation"]["status"], rs.UNAVAILABLE)
        self.assertEqual(
            rejected["last_reconciliation"]["classification"], "launch_intent"
        )
        self.assertFalse(rejected["last_reconciliation"]["promotable"])

        store.apply_health_observation(
            {"healthy": True, "ready": True}, session_id=sid, now=3004.0
        )
        final = store.apply_actual_observation(
            {**argv_as_actual, "source": "launch_verified"},
            session_id=sid,
            now=3005.0,
        )
        self.assertEqual(final["state"], rs.HEALTHY)
        self.assertEqual(final["actual_slots"], [])
        self.assertIsNone(final["exact_config_qualification"])
        self.assertEqual(
            store.qualification_projection(now=3005.0)["serving_members"], []
        )
        self.assertNotEqual(
            rs.build_launch_fingerprint(launch_evidence())["digest"],
            rs.build_launch_fingerprint(
                {**launch_evidence(), "argv": launch_evidence()["argv"] + ["--no-warmup"]}
            )["digest"],
        )

    def test_unobservable_recorded_honestly(self):
        store = rs.SessionStore()
        sid = make_healthy_session(store, base=4000.0)
        observation = {
            "source": "llama_log",
            "observability": "unobservable",
            "reason": "b13501 build omits per-device model buffer lines",
            "missing_facts": ["per_backend_layers", "model_buffers"],
            "raw_ref": "logs/llama-b13501.log",
            "devices": copy.deepcopy(matching_actual()["devices"]),
        }
        result = store.apply_actual_observation(
            observation, session_id=sid, now=4004.0
        )
        self.assertEqual(result["state"], rs.HEALTHY)
        self.assertEqual(result["actual_slots"], [])
        self.assertEqual(result["placement_evidence_status"], rs.UNOBSERVABLE)
        self.assertIsNone(result["exact_config_qualification"])
        record = result["placement_observations"][-1]
        self.assertEqual(record["classification"], "unobservable")
        self.assertEqual(record["observability"], "unobservable")
        self.assertFalse(record["accepted"])
        self.assertEqual(record["status"], rs.UNAVAILABLE)
        reconciliation = result["last_reconciliation"]
        self.assertEqual(reconciliation["status"], rs.UNAVAILABLE)
        self.assertEqual(reconciliation["classification"], "unobservable")
        self.assertIsNone(reconciliation["actual_slots"])
        self.assertIn("per_backend_layers", reconciliation["missing_evidence"])
        self.assertIn("model_buffers", reconciliation["missing_evidence"])
        self.assertTrue(
            any("b13501 build omits" in reason for reason in reconciliation["reasons"])
        )
        self.assertTrue(
            any(ref["layer"] == "placement" for ref in result["raw_evidence_refs"])
        )
        projection = store.qualification_projection(now=4004.0)
        self.assertEqual(projection["serving_members"], [])
        self.assertEqual(projection["exact_config_qualifications"], {})
        json.dumps(result)
        json.dumps(projection)

    def test_mismatch_blocks_qualification(self):
        cases = (
            lambda actual: actual["devices"][0].update(
                {"layers": 7, "layer_range": [0, 7]}
            ),
            lambda actual: actual["devices"][0].update(
                {"endpoint": "192.168.1.99:50052"}
            ),
            lambda actual: actual["devices"][0].update({"model_mib": 256.0}),
            lambda actual: actual["devices"][0].update({"backend_id": "pc|RPC9"}),
            lambda actual: actual["devices"].pop(),
        )
        for mutate in cases:
            store = rs.SessionStore()
            sid = make_healthy_session(store, base=5000.0)
            actual = matching_actual()
            mutate(actual)
            result = store.apply_actual_observation(
                {**actual, "raw_ref": "logs/mismatch.log"},
                session_id=sid,
                now=5004.0,
            )
            self.assertEqual(result["state"], rs.HEALTHY)
            self.assertNotEqual(result["state"], rs.PLACEMENT_VERIFIED)
            self.assertFalse(result["serving"])
            self.assertIsNone(result["exact_config_qualification"])
            self.assertEqual(result["last_reconciliation"]["status"], rs.MISMATCH)
            self.assertFalse(result["last_reconciliation"]["match"])
            self.assertFalse(result["last_reconciliation"]["promotable"])
            self.assertTrue(result["last_reconciliation"]["reasons"])
            self.assertTrue(result["actual_slots"])
            projection = store.qualification_projection(now=5004.0)
            self.assertEqual(projection["serving_members"], [])
            self.assertEqual(projection["exact_config_qualifications"], {})

    def test_incomplete_and_ambiguous_mapping_rejected(self):
        store = rs.SessionStore()
        sid = make_healthy_session(store, base=6000.0)

        incomplete = matching_actual()
        incomplete["devices"][1].pop("model_mib")
        result = store.apply_actual_observation(
            incomplete, session_id=sid, now=6004.0
        )
        self.assertEqual(result["state"], rs.HEALTHY)
        self.assertEqual(result["actual_slots"], [])
        self.assertEqual(result["last_reconciliation"]["status"], rs.UNAVAILABLE)
        self.assertEqual(
            result["last_reconciliation"]["classification"], "incomplete_mapping"
        )
        self.assertIn(
            "model_buffer:server|RPC1",
            result["last_reconciliation"]["missing_evidence"],
        )
        self.assertFalse(result["placement_observations"][-1]["accepted"])

        ambiguous = matching_actual()
        ambiguous["devices"][1]["backend_id"] = "pc|RPC0"
        result = store.apply_actual_observation(
            ambiguous, session_id=sid, now=6005.0
        )
        self.assertEqual(result["state"], rs.HEALTHY)
        self.assertEqual(result["actual_slots"], [])
        self.assertEqual(result["last_reconciliation"]["status"], rs.UNAVAILABLE)
        self.assertEqual(
            result["last_reconciliation"]["classification"], "ambiguous_mapping"
        )
        self.assertTrue(result["last_reconciliation"]["reasons"])
        self.assertNotEqual(result["state"], rs.PLACEMENT_VERIFIED)

        unmapped = matching_actual()
        unmapped["devices"][0].pop("backend_id")
        unmapped["devices"][0].pop("endpoint")
        result = store.apply_actual_observation(unmapped, session_id=sid, now=6006.0)
        self.assertEqual(result["last_reconciliation"]["status"], rs.UNAVAILABLE)
        self.assertEqual(result["state"], rs.HEALTHY)
        self.assertEqual(result["actual_slots"], [])


class RuntimeSessionLifecycleTests(unittest.TestCase):
    def test_mismatch_after_verification_revokes_serving(self):
        store, sid = make_verified_store(base=7000.0)
        self.assertEqual(
            store.qualification_projection(now=7004.0)["serving_members"],
            ["pc|RPC0", "server|RPC1"],
        )
        mismatch = matching_actual()
        mismatch["devices"][0]["layers"] = 7
        result = store.apply_actual_observation(
            mismatch, session_id=sid, now=7006.0
        )
        self.assertEqual(result["state"], rs.FAILED)
        self.assertIn("placement mismatch", result["failure_reason"])
        self.assertFalse(result["serving"])
        projection = store.qualification_projection(now=7006.0)
        self.assertEqual(projection["serving_members"], [])
        self.assertEqual(projection["standby_members"], ["pc|RPC0", "server|RPC1"])
        for member in projection["members"].values():
            self.assertEqual(member["state"], "standby")
            self.assertFalse(member["serving"])

        # Receiving fresh matching evidence without explicit revalidation must
        # not resurrect a failed session.
        later = store.apply_actual_observation(
            matching_actual(), session_id=sid, now=7007.0
        )
        self.assertEqual(later["state"], rs.FAILED)
        self.assertFalse(later["serving"])
        self.assertEqual(
            store.qualification_projection(now=7007.0)["serving_members"], []
        )

    def test_restart_does_not_resurrect_active_membership(self):
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "sessions.json"
            store1, sid = make_verified_store(path=path, base=8000.0)
            store1.record_device_capability(
                "pc|RPC0", qualified=True, now=8004.5
            )
            self.assertEqual(
                store1.qualification_projection(now=8004.5)["serving_members"],
                ["pc|RPC0", "server|RPC1"],
            )
            self.assertTrue(path.is_file())

            store2 = rs.SessionStore(path, now=8100.0)
            restored = store2.get_session(sid)
            self.assertIsNotNone(restored)
            self.assertEqual(restored["state"], rs.ORPHANED)
            self.assertEqual(restored["restored_from_state"], rs.PLACEMENT_VERIFIED)
            self.assertEqual(restored["orphaned_at"], 8100.0)
            self.assertFalse(restored["serving"])
            self.assertFalse(restored["placement_match_current"])
            projection = store2.qualification_projection(now=8100.0)
            self.assertEqual(projection["serving_members"], [])
            self.assertEqual(projection["standby_members"], ["pc|RPC0", "server|RPC1"])
            self.assertEqual(projection["current_session"]["state"], rs.ORPHANED)
            exact = next(iter(projection["exact_config_qualifications"].values()))
            self.assertFalse(exact["active"])
            self.assertEqual(projection["serving"]["members"], [])

            # Old/fresh evidence applied without explicit revalidation does not
            # accidentally activate an orphaned session.
            store2.apply_health_observation(
                {"healthy": True, "ready": True}, session_id=sid, now=8101.0
            )
            still_orphaned = store2.apply_actual_observation(
                matching_actual(), session_id=sid, now=8102.0
            )
            self.assertEqual(still_orphaned["state"], rs.ORPHANED)
            self.assertFalse(still_orphaned["serving"])
            self.assertEqual(
                store2.qualification_projection(now=8102.0)["serving_members"], []
            )

            # A second restart keeps the orphaned marker persisted.
            store3 = rs.SessionStore(path, now=8200.0)
            self.assertEqual(store3.get_session(sid)["state"], rs.ORPHANED)
            self.assertEqual(
                store3.qualification_projection(now=8200.0)["serving_members"], []
            )

            # Explicit revalidation restarts at validated and requires a full
            # fresh launch/health/placement cycle before serving resumes.
            revalidated = store3.revalidate(sid, now=8300.0)
            self.assertEqual(revalidated["state"], rs.VALIDATED)
            self.assertEqual(revalidated["actual_slots"], [])
            self.assertFalse(revalidated["serving"])
            store3.apply_launch_evidence(launch_evidence(), session_id=sid, now=8301.0)
            store3.apply_health_observation(
                {"healthy": True, "ready": True}, session_id=sid, now=8302.0
            )
            final = store3.apply_actual_observation(
                matching_actual(), session_id=sid, now=8303.0
            )
            self.assertEqual(final["state"], rs.PLACEMENT_VERIFIED)
            self.assertEqual(
                store3.qualification_projection(now=8303.0)["serving_members"],
                ["pc|RPC0", "server|RPC1"],
            )

    def test_expired_due_session_is_marked_expired_on_restore(self):
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "sessions.json"
            store1, sid = make_verified_store(
                path=path, base=9000.0, expires_at=9010.0
            )
            self.assertEqual(
                store1.qualification_projection(now=9004.0)["serving_members"],
                ["pc|RPC0", "server|RPC1"],
            )
            store2 = rs.SessionStore(path, now=9020.0)
            restored = store2.get_session(sid)
            self.assertEqual(restored["state"], rs.EXPIRED)
            self.assertEqual(restored["restored_from_state"], rs.PLACEMENT_VERIFIED)
            self.assertFalse(restored["serving"])
            projection = store2.qualification_projection(now=9020.0)
            self.assertEqual(projection["serving_members"], [])
            self.assertEqual(projection["standby_members"], ["pc|RPC0", "server|RPC1"])

    def test_unload_moves_members_to_standby(self):
        store, sid = make_verified_store(base=10000.0)
        store.record_device_capability("pc|RPC0", qualified=True, now=10004.5)
        unloaded = store.apply_unload("operator unload", session_id=sid, now=10005.0)
        self.assertEqual(unloaded["state"], rs.STOPPED)
        self.assertEqual(unloaded["stopped_at"], 10005.0)
        self.assertFalse(unloaded["serving"])
        self.assertEqual(unloaded["serving_members"], [])
        projection = store.qualification_projection(now=10005.0)
        self.assertEqual(projection["serving_members"], [])
        self.assertEqual(projection["serving"]["backend_ids"], [])
        self.assertEqual(projection["standby_members"], ["pc|RPC0", "server|RPC1"])
        self.assertEqual(projection["unqualified_members"], [])
        for backend_id in ("pc|RPC0", "server|RPC1"):
            member = projection["members"][backend_id]
            self.assertEqual(member["state"], "standby")
            self.assertEqual(member["membership"], "standby")
            self.assertFalse(member["serving"])
            self.assertTrue(member["standby"])
            self.assertTrue(member["qualified"])
        self.assertTrue(projection["members"]["pc|RPC0"]["device_capability_qualified"])
        self.assertTrue(projection["members"]["server|RPC1"]["exact_config_placement_qualified"])
        exact = next(iter(projection["exact_config_qualifications"].values()))
        self.assertFalse(exact["active"])

    def test_default_is_serving_honors_expiry_and_sourceless_actual_is_rejected(self):
        store = rs.SessionStore()
        created = store.create_session(
            plan_id="plan-expiry-default",
            plan=make_plan("plan-expiry-default"),
            now=15000.0,
            expires_at=15010.0,
        )
        sid = created["session_id"]
        store.session(sid).validate(now=15001.0)
        store.apply_launch_evidence(launch_evidence(), session_id=sid, now=15002.0)
        store.apply_health_observation(
            {"source": "health_poll", "healthy": True, "ready": True},
            session_id=sid,
            now=15003.0,
        )
        store.apply_actual_observation(matching_actual(), session_id=sid, now=15004.0)
        with mock.patch("runtime_session.time.time", return_value=15005.0):
            current = store.get_session(sid)
            self.assertTrue(current["serving"])
        with mock.patch("runtime_session.time.time", return_value=15011.0):
            expired = store.get_session(sid)
            self.assertFalse(expired["serving"])
            self.assertEqual(expired["serving_members"], [])

        sourceless = copy.deepcopy(matching_actual())
        sourceless.pop("source", None)
        result = rs.reconcile_placement(make_plan(), sourceless)
        self.assertEqual(result["status"], rs.UNAVAILABLE)
        self.assertFalse(result["promotable"])
        self.assertEqual(result["classification"], "unavailable")

    def test_expiry_revokes_serving(self):
        store = rs.SessionStore()
        created = store.create_session(
            plan_id="plan-expiry",
            plan=make_plan("plan-expiry"),
            ttl_seconds=10,
            created_at=11000.0,
            now=11000.0,
        )
        sid = created["session_id"]
        self.assertEqual(created["expires_at"], 11010.0)
        store.session(sid).validate(now=11001.0)
        store.apply_launch_evidence(launch_evidence(), session_id=sid, now=11002.0)
        store.apply_health_observation(
            {"healthy": True, "ready": True}, session_id=sid, now=11003.0
        )
        store.apply_actual_observation(matching_actual(), session_id=sid, now=11004.0)
        self.assertEqual(
            store.qualification_projection(now=11009.0)["serving_members"],
            ["pc|RPC0", "server|RPC1"],
        )
        self.assertEqual(store.apply_expiry(now=11009.0), [])
        self.assertEqual(
            store.qualification_projection(now=11009.0)["serving_members"],
            ["pc|RPC0", "server|RPC1"],
        )
        expired = store.apply_expiry(now=11010.0)
        self.assertEqual(len(expired), 1)
        self.assertEqual(expired[0]["state"], rs.EXPIRED)
        self.assertEqual(expired[0]["expired_at"], 11010.0)
        self.assertFalse(expired[0]["serving"])
        projection = store.qualification_projection(now=11010.0)
        self.assertEqual(projection["serving_members"], [])
        self.assertEqual(projection["standby_members"], ["pc|RPC0", "server|RPC1"])
        for backend_id in ("pc|RPC0", "server|RPC1"):
            self.assertEqual(projection["members"][backend_id]["state"], "standby")
            self.assertFalse(projection["members"][backend_id]["serving"])
        exact = next(iter(projection["exact_config_qualifications"].values()))
        self.assertFalse(exact["active"])

        # Explicit forced expiry is also supported for a named active session.
        store2, sid2 = make_verified_store(base=12000.0)
        forced = store2.apply_expiry(sid2, now=12005.0, reason="operator revoked")
        self.assertEqual(forced["state"], rs.EXPIRED)
        self.assertEqual(forced["expired_reason"], "operator revoked")
        self.assertEqual(
            store2.qualification_projection(now=12005.0)["serving_members"], []
        )


if __name__ == "__main__":
    unittest.main()
