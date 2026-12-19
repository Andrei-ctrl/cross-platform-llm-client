import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import distributed


class DistributedTests(unittest.TestCase):
    @staticmethod
    def _last_known_good():
        return distributed.LastKnownGoodSnapshot(
            path=r"D:\models\known-good.gguf",
            model_id="known-good",
            ctx=4096,
            profile={
                "profile": "core",
                "endpoints": ["127.0.0.1:50052", "andruserver:50052"],
                "devices": [
                    {"id": "RPC0", "endpoint": "127.0.0.1:50052"},
                    {"id": "RPC1", "endpoint": "andruserver:50052"},
                ],
            },
            loaded={
                "id": "known-good",
                "path": r"D:\models\known-good.gguf",
                "ctx": 4096,
                "schedule_mode": "balanced",
            },
            placement={"ok": True, "tensor_split": "0.5,0.5"},
            actual_allocation={
                "tensor_split": "0.5,0.5",
                "devices": [{"id": "RPC0"}, {"id": "RPC1"}],
            },
        )

    def test_resolve_catalog_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "stories15M-q4_0.gguf"
            path.write_bytes(b"x" * 1024)
            distributed.MODELS_DIR = root
            resolved, meta = distributed.resolve_model_path("stories15M-q4_0")
            self.assertEqual(resolved, path)
            self.assertEqual(meta["id"], "stories15M-q4_0")

    def test_scan_local_ggufs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "custom.gguf").write_bytes(b"ab")
            rows = distributed.scan_local_ggufs(root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["filename"], "custom.gguf")
        self.assertTrue(rows[0]["ready"])

    def test_model_catalog_exposes_ready_and_present_consistently(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Qwen2.5-14B-Instruct-Q4_K_M.gguf").write_bytes(b"x" * 12)
            previous = distributed.MODELS_DIR
            try:
                distributed.MODELS_DIR = root
                rows = distributed.list_gguf_models()
            finally:
                distributed.MODELS_DIR = previous
        qwen = next(row for row in rows if row["id"] == "qwen2.5-14b-instruct-q4_k_m")
        self.assertTrue(qwen["present"])
        self.assertTrue(qwen["ready"])
        self.assertEqual(qwen["size_bytes"], 12)

    def test_placement_fits_tiny_model(self):
        devices = [
            {"id": "RPC0", "endpoint": "127.0.0.1:50052", "total_mib": 7000, "free_mib": 7000},
        ]
        placement = distributed.estimate_placement(devices, 18.0, 2048, 15_000_000, set())
        self.assertTrue(placement["ok"])
        self.assertIn("tensor_split", placement)
        self.assertTrue(placement["tensor_split"])
        self.assertIn("predicted_devices", placement)
        self.assertEqual(placement["mode"], "fastest")

    def test_placement_rejects_huge_need(self):
        devices = [
            {"id": "RPC0", "endpoint": "127.0.0.1:50052", "total_mib": 100, "free_mib": 100},
        ]
        placement = distributed.estimate_placement(devices, 50_000, 2048, 7_000_000_000, set())
        self.assertFalse(placement["ok"])

    def test_placement_excludes_offline_workers(self):
        devices = [
            {
                "id": "RPC0",
                "endpoint": "10.0.0.1:50052",
                "total_mib": 16000,
                "free_mib": 8000,
                "online": True,
            },
            {
                "id": "RPC1",
                "endpoint": "10.0.0.2:50052",
                "total_mib": 16000,
                "free_mib": 8000,
                "worker": "down",
            },
        ]
        placement = distributed.estimate_placement(
            devices,
            500.0,
            2048,
            100_000_000,
            set(),
            mode="fastest",
            n_layers=10,
            kv_mib=64,
            min_devices=1,
        )
        self.assertTrue(placement["ok"], placement.get("error"))
        self.assertTrue(placement.get("tensor_split"))
        endpoints = [d["endpoint"] for d in placement["predicted_devices"]]
        self.assertIn("10.0.0.1:50052", endpoints)
        self.assertNotIn("10.0.0.2:50052", endpoints)
        self.assertTrue(
            any(e.get("endpoint") == "10.0.0.2:50052" for e in placement["excluded"])
        )

    def test_placement_two_online_devices_have_tensor_split(self):
        devices = [
            {"id": "RPC0", "endpoint": "10.0.0.1:1", "total_mib": 16000, "free_mib": 6000},
            {"id": "RPC1", "endpoint": "10.0.0.2:1", "total_mib": 16000, "free_mib": 6000},
        ]
        placement = distributed.estimate_placement(
            devices,
            800.0,
            2048,
            500_000_000,
            set(),
            n_layers=16,
            kv_mib=32,
            mode="fastest",
        )
        self.assertTrue(placement["ok"], placement.get("error"))
        self.assertIn(",", placement["tensor_split"])
        self.assertGreaterEqual(len(placement["predicted_devices"]), 2)

    def test_parse_actual_allocation_from_logs(self):
        lines = [
            "load_tensors: tensor_split = 8,8",
            "assigning layers 0-7 to RPC0",
            "assigning layers 8-15 to RPC1",
        ]
        actual = distributed.parse_actual_allocation(lines)
        self.assertIsNotNone(actual)
        self.assertEqual(actual["tensor_split"], "8,8")
        ids = {d["id"] for d in actual["devices"]}
        self.assertIn("RPC0", ids)
        self.assertIn("RPC1", ids)
        self.assertEqual(distributed.placement_verification(actual, True), "runtime_verified")

    def test_runtime_process_allocation_verifies_live_command(self):
        endpoints = ["127.0.0.1:50052", "192.168.1.14:50053"]
        enumeration = [
            {
                "id": "RPC0",
                "endpoint": endpoints[0],
                "device_key": f"{endpoints[0]}|RPC0",
            },
            {
                "id": "RPC1",
                "endpoint": endpoints[1],
                "device_key": f"{endpoints[1]}|RPC1",
            },
        ]
        predicted = {
            "tensor_split": "1,3",
            "rpc_endpoints": endpoints,
            "device_enumeration": enumeration,
            "predicted_devices": [
                {
                    "id": "RPC0",
                    "runtime_device_id": "RPC0",
                    "device_key": f"{endpoints[0]}|RPC0",
                    "endpoint": endpoints[0],
                    "placement_index": 0,
                },
                {
                    "id": "RPC1",
                    "runtime_device_id": "RPC1",
                    "device_key": f"{endpoints[1]}|RPC1",
                    "endpoint": endpoints[1],
                    "placement_index": 1,
                },
            ],
        }
        command_bytes = (
            b"llama-server\x00--rpc\x00"
            b"127.0.0.1:50052,192.168.1.14:50053\x00--device\x00RPC0,RPC1\x00"
            b"--tensor-split\x001,3\x00"
        )
        with (
            mock.patch.object(
                distributed.subprocess,
                "run",
                return_value=mock.Mock(stdout="llama-server --rpc 127.0.0.1:50052,192.168.1.14:50053 --device RPC0,RPC1 --tensor-split 1,3\n"),
            ),
            mock.patch.object(
                distributed.Path,
                "read_bytes",
                return_value=command_bytes,
            ),
        ):
            with mock.patch.object(distributed, "_allocation_lines", [
                "load_tensors: RPC0[127.0.0.1:50052] model buffer size = 332 MiB",
                "load_tensors: RPC0[192.168.1.14:50053] model buffer size = 166 MiB",
            ]):
                actual = distributed.runtime_process_allocation(1234, predicted)
        self.assertIsNotNone(actual)
        self.assertEqual(actual["source"], "runtime_log")
        self.assertEqual(
            [row["device_key"] for row in actual["devices"]],
            [f"{endpoints[0]}|RPC0", f"{endpoints[1]}|RPC1"],
        )
        # Command line + buffer observations verify device/memory identity but
        # cannot certify exact layer placement without explicit layer logs.
        self.assertFalse(actual["layers_observed"])
        self.assertEqual(
            [row["observed_layers"] for row in actual["devices"]], [None, None]
        )
        self.assertEqual(
            [row["observed_model_mib"] for row in actual["devices"]],
            [332.0, 166.0],
        )
        self.assertEqual(distributed.placement_verification(actual, True), "runtime_memory_observed")
        self.assertNotEqual(distributed.placement_verification(actual, True), "runtime_verified")

    def test_runtime_flags_fingerprint_tracks_optional_launch_flags(self):
        with mock.patch.object(
            distributed,
            "runtime_flags_snapshot",
            return_value={"flash_attn": "off", "no_warmup": True},
        ):
            flags = distributed.runtime_flags_fingerprint(2048)
        self.assertEqual(flags["flash_attn"], "off")
        self.assertTrue(flags["no_warmup"])

    def test_prepare_plan_can_apply_explicit_safe_tensor_split(self):
        # This exercises the measured four-device diagnostic path without
        # probing a worker or starting a coordinator.
        devices = [
            {"id": f"RPC{i}", "endpoint": "10.0.0.1:50052", "total_mib": 20000, "free_mib": 19000}
            for i in range(4)
        ]
        with (
            mock.patch.object(distributed, "get_core_profile", return_value={"name": "core", "endpoints": ("10.0.0.1:50052",)}),
            mock.patch.object(distributed, "safe_tensor_split_override", return_value="4,10,4,30"),
            mock.patch.object(distributed, "model_file_mib", return_value=8566.0),
            mock.patch.object(distributed, "estimate_placement", return_value={
                "ok": True,
                "predicted_devices": devices,
                "devices": devices,
                "tensor_split": "1,1,1,45",
                "n_layers": 48,
            }),
            mock.patch.object(distributed, "order_devices_by_endpoints", side_effect=lambda rows, _eps: rows),
        ):
            plan = distributed.prepare_launch_plan(
                Path("model.gguf"),
                {"approx_params": 14_000_000_000},
                2048,
                "all_workers",
                rpc_targets=lambda: "10.0.0.1:50052",
                refresh_rpc=lambda **_kwargs: devices,
                phone_hosts=set(),
                joint_list_devices=lambda _rpc: devices,
            )
        self.assertEqual(plan["tensor_split"], "4,10,4,30")
        self.assertTrue(plan["placement"]["safe_tensor_split_override"])

    def test_prepare_plan_ignores_safe_split_for_different_layer_count(self):
        devices = [
            {"id": f"RPC{i}", "endpoint": "10.0.0.1:50052", "total_mib": 20000, "free_mib": 19000}
            for i in range(2)
        ]
        with (
            mock.patch.object(distributed, "get_core_profile", return_value={"name": "core", "endpoints": ("10.0.0.1:50052",)}),
            mock.patch.object(distributed, "safe_tensor_split_override", return_value="12,29"),
            mock.patch.object(distributed, "model_file_mib", return_value=18.2),
            mock.patch.object(distributed, "estimate_placement", return_value={
                "ok": True,
                "predicted_devices": devices,
                "devices": devices,
                "tensor_split": "1,5",
                "n_layers": 6,
            }),
            mock.patch.object(distributed, "order_devices_by_endpoints", side_effect=lambda rows, _eps: rows),
        ):
            plan = distributed.prepare_launch_plan(
                Path("model.gguf"),
                {"approx_params": 15_000_000},
                2048,
                "fastest",
                rpc_targets=lambda: "10.0.0.1:50052",
                refresh_rpc=lambda **_kwargs: devices,
                phone_hosts=set(),
                joint_list_devices=lambda _rpc: devices,
            )
        self.assertEqual(plan["tensor_split"], "1,5")
        self.assertFalse(plan["placement"].get("safe_tensor_split_override"))

    def test_build_server_command_adds_optional_runtime_flags(self):
        with (
            mock.patch.object(distributed, "_server_binary", return_value=Path("llama-server")),
            mock.patch.object(distributed, "llama_debug_verbose_args", return_value=[]),
            mock.patch.object(
                distributed,
                "llama_runtime_args",
                return_value=["-fa", "auto", "--no-warmup"],
            ),
        ):
            command = distributed.build_server_command(
                Path("model.gguf"),
                "127.0.0.1:50052",
                2048,
                "1",
                devices=[{"id": "RPC0", "endpoint": "127.0.0.1:50052"}],
            )
        self.assertEqual(command[-3:], ["-fa", "auto", "--no-warmup"])

    def test_placement_verification_distinguishes_launch_plan(self):
        self.assertEqual(
            distributed.placement_verification(
                {"source": "launch_verified", "tensor_split": "8,8"}, True
            ),
            "launch_verified",
        )
        self.assertEqual(distributed.placement_verification(None, None), "unavailable")

    def test_tensor_split_only_log_is_not_runtime_verified(self):
        actual = distributed.parse_actual_allocation(["load_tensors: tensor_split = 8,8"])
        self.assertEqual(distributed.placement_verification(actual, True), "runtime_split_only")

    def test_placement_match_rejects_different_device_identity(self):
        predicted = {"predicted_devices": [{"id": "RPC0", "layers": 4}]}
        actual = {"devices": [{"id": "RPC9", "layers": 4}]}
        self.assertFalse(distributed.placement_match(predicted, actual))

    def test_placement_match_scale_invariant(self):
        predicted = {"tensor_split": "1,1"}
        actual = {"tensor_split": "8,8"}
        self.assertTrue(distributed.placement_match(predicted, actual))
        self.assertFalse(
            distributed.placement_match({"tensor_split": "3,1"}, {"tensor_split": "1,1"})
        )
        self.assertIsNone(distributed.placement_match(predicted, None))

    def test_resolve_schedule_mode(self):
        self.assertEqual(distributed.resolve_schedule_mode("balanced"), "balanced")
        self.assertEqual(distributed.resolve_schedule_mode("nope"), "fastest")

    def test_readiness_and_allocation_parsers(self):
        self.assertTrue(distributed.parse_readiness_line("HTTP server is listening on 8080"))
        self.assertTrue(distributed.parse_allocation_line("tensor split across RPC0"))

    def test_openai_sse_to_ndjson(self):
        sse = (
            b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        lines = list(distributed.openai_sse_to_ndjson_lines([sse]))
        self.assertEqual(len(lines), 2)
        first = json.loads(lines[0])
        self.assertEqual(first["message"]["content"], "Hi")
        self.assertFalse(first["done"])

    def test_load_model_accepts_schedule_mode_kwarg(self):
        """load_model exposes schedule_mode; failure path needs no real llama-server."""
        profile = {
            "name": "core",
            "endpoints": ["127.0.0.1:50052", "andruserver:50052"],
        }
        with mock.patch.object(distributed, "resolve_model_path") as resolve:
            resolve.return_value = (
                Path("fake.gguf"),
                {"id": "fake", "name": "fake", "approx_params": 1_000_000},
            )
            with mock.patch.object(distributed, "model_file_mib", return_value=100.0):
                with self.assertRaises(RuntimeError) as ctx:
                    distributed.load_model(
                        "fake",
                        2048,
                        rpc_targets=lambda: "",
                        refresh_rpc=lambda force=False: [],
                        phone_hosts=set(),
                        schedule_mode="fastest",
                        joint_list_devices=lambda _rpc: [],
                        profile=profile,
                    )
                self.assertIn("Joint", str(ctx.exception))

    def test_offload_device_csv_no_four_slot_guess(self):
        self.assertIsNone(distributed.offload_device_csv("127.0.0.1:50052", None))
        csv = distributed.offload_device_csv(
            "a:1,b:1",
            [
                {
                    "id": "RPC2",
                    "endpoint": "a:1",
                    "device_key": "a:1|RPC2",
                },
                {
                    "id": "RPC5",
                    "endpoint": "b:1",
                    "device_key": "b:1|RPC5",
                },
            ],
        )
        self.assertEqual(csv, "RPC0,RPC1")

    def test_reuse_requires_workers_and_flags(self):
        base = distributed.reuse_fingerprint(
            path="m.gguf",
            ctx=2048,
            schedule_mode="fastest",
            membership={
                "profile": "core",
                "endpoints": ["127.0.0.1:50052", "andruserver:50052"],
                "device_ids": ["RPC0", "RPC1"],
            },
            tensor_split="1,1",
        )
        other = dict(base)
        other["runtime_flags"] = dict(base["runtime_flags"])
        other["runtime_flags"]["batch"] = 256
        self.assertFalse(distributed.model_reuse_compatible(base, other, ready=True))

    def test_chat_worker_loss_uses_shared_bounded_recovery(self):
        import recovery
        import worker_states
        from core_profile import LaunchProfile

        recovery.reset_recovery_for_tests()
        worker_states.reset_worker_states_for_tests()
        distributed.reset_deployment_for_tests()
        profile = LaunchProfile(
            name="core",
            endpoints=("127.0.0.1:50052", "andruserver:50052"),
            members=("pc", "server"),
        )
        membership = {
            "profile": "core",
            "endpoints": list(profile.endpoints),
            "devices": [
                {"id": "RPC0", "endpoint": profile.endpoints[0]},
                {"id": "RPC1", "endpoint": profile.endpoints[1]},
            ],
        }

        deps = recovery.RecoveryDeps(
            capture_diagnostics=lambda **_kwargs: {"ok": True},
            check_capacity=lambda **_kwargs: {"ok": True},
            recalculate_placement=lambda **_kwargs: {
                "ok": True,
                "tensor_split": "1",
                "predicted_devices": [{"endpoint": profile.endpoints[0]}],
            },
            reload_coordinator=lambda **_kwargs: {"ok": True},
            run_canary=lambda **_kwargs: {"ok": True, "detail": "mock canary"},
            health_check=lambda: True,
            verify_placement=lambda _placement: True,
        )

        with mock.patch.object(distributed, "_loaded", {
            "id": "fake-model",
            "path": "fake.gguf",
            "ctx": 2048,
        }), mock.patch.object(distributed, "_launch_membership", membership), mock.patch.object(
            distributed, "get_core_profile", return_value=profile
        ):
            result = distributed.recover_worker_loss(
                failed_endpoint=profile.endpoints[1],
                loss_phase=recovery.LOSS_MID_GENERATION,
                generation_active=True,
                conversation_messages=[{"role": "user", "content": "question"}],
                partial_assistant_text="partial answer",
                deps=deps,
            )
            self.assertTrue(result["accepting_requests"])
            self.assertTrue(result["conversation_handoff"]["incomplete"])
            self.assertFalse(result["conversation_handoff"]["auto_replay"])
            self.assertEqual(
                result["conversation_handoff"]["partial_assistant_text"],
                "partial answer",
            )
            self.assertEqual(distributed.deployment_status()["state"], "HEALTHY")
            self.assertEqual(worker_states.get_worker(profile.endpoints[1])["recovery_attempts"], 1)

            repeated = distributed.recover_worker_loss(
                failed_endpoint=profile.endpoints[1],
                loss_phase=recovery.LOSS_LOAD_TIME,
                deps=deps,
            )
            self.assertFalse(repeated["accepting_requests"])
            self.assertIn("recovery attempts exhausted", repeated["reason"])
            self.assertTrue(worker_states.is_quarantined(profile.endpoints[1]))
            self.assertEqual(distributed.deployment_status()["state"], "FAILED")
        worker_states.reset_worker_states_for_tests()
        recovery.reset_recovery_for_tests()
        distributed.reset_deployment_for_tests()


    def test_load_failure_recovers_only_exactly_one_observed_core_endpoint(self):
        import recovery
        import worker_states

        snapshot = self._last_known_good()
        endpoints = tuple(snapshot.profile["endpoints"])
        observation = distributed.LoadFailureObservation(
            source=distributed.LOAD_FAILURE_OBSERVATION_SOURCE,
            core_endpoints=endpoints,
            endpoint_reachability=((endpoints[0], True), (endpoints[1], False)),
        )
        failure = OSError("mock candidate start failed")
        reload = mock.Mock(return_value={"ok": True, "message": "restored"})
        deps = recovery.RecoveryDeps(
            check_capacity=lambda **_kwargs: {"ok": True},
            recalculate_placement=lambda **_kwargs: {
                "ok": True,
                "tensor_split": "1",
                "predicted_devices": [{"endpoint": endpoints[0]}],
            },
            reload_coordinator=reload,
            run_canary=lambda **_kwargs: {"ok": True, "detail": "mock canary"},
            health_check=lambda: True,
            verify_placement=lambda _placement: True,
        )
        recovery.reset_recovery_for_tests()
        worker_states.reset_worker_states_for_tests()
        distributed.reset_deployment_for_tests()
        self.addCleanup(recovery.reset_recovery_for_tests)
        self.addCleanup(worker_states.reset_worker_states_for_tests)
        self.addCleanup(distributed.reset_deployment_for_tests)
        observer = mock.Mock(return_value=observation)
        events = []
        candidate_path = Path("candidate.gguf")
        plan = {
            "candidate": {"path": str(candidate_path)},
            "membership": snapshot.profile,
            "placement": {"ok": True, "tensor_split": "1"},
            "tensor_split": "1",
            "rpc": ",".join(endpoints),
            "devices": snapshot.profile["devices"],
            "meta": {"id": "candidate", "name": "candidate"},
            "path": candidate_path,
            "mode": "fastest",
            "ctx": 2048,
        }

        class RunningProcess:
            def poll(self):
                return None

        def capture_lkg():
            events.append("capture")
            return snapshot

        def unload_candidate_state():
            events.append("unload")
            distributed._proc = None
            distributed._loaded = None
            distributed._launch_membership = None
            return "unloaded"

        with (
            mock.patch.object(
                distributed, "_capture_last_known_good", side_effect=capture_lkg
            ),
            mock.patch.object(
                distributed,
                "resolve_model_path",
                return_value=(
                    Path("candidate.gguf"),
                    {"id": "candidate", "name": "candidate"},
                ),
            ),
            mock.patch.object(distributed, "prepare_launch_plan", return_value=plan),
            mock.patch.object(distributed, "_proc", RunningProcess()),
            mock.patch.object(distributed, "_ready", True),
            mock.patch.object(distributed, "_loaded", snapshot.loaded),
            mock.patch.object(distributed, "_launch_membership", snapshot.profile),
            mock.patch.object(distributed, "_actual_allocation", None),
            mock.patch.object(
                distributed, "unload", side_effect=unload_candidate_state
            ) as unload,
            mock.patch.object(
                distributed, "_start_server_process", side_effect=failure
            ),
            mock.patch.object(distributed, "_cleanup_incomplete_process"),
            mock.patch.object(
                distributed, "build_recovery_deps", return_value=deps
            ) as build_deps,
        ):
            with self.assertRaises(distributed.LoadRecoveryError) as raised:
                distributed.load_model(
                    "candidate",
                    2048,
                    rpc_targets=lambda: ",".join(endpoints),
                    refresh_rpc=lambda **_kwargs: [],
                    phone_hosts=set(),
                    joint_list_devices=lambda _rpc: [],
                    profile={"name": "core", "endpoints": list(endpoints)},
                    load_failure_observer=observer,
                    max_retries=0,
                )

        observer.assert_called_once_with(list(endpoints))
        unload.assert_called_once()
        self.assertEqual(events, ["capture", "unload"])
        build_deps.assert_called_once_with(snapshot)
        reload.assert_called_once()
        self.assertTrue(raised.exception.recovery_result["accepting_requests"])
        self.assertIn("requested load was not applied", str(raised.exception))
        self.assertEqual(
            worker_states.get_worker(endpoints[1])["recovery_attempts"],
            1,
        )
        self.assertTrue(worker_states.is_quarantined(endpoints[1]))
        self.assertEqual(recovery.recovery_status()["reload_count_session"], 1)

    def test_ambiguous_observation_or_missing_snapshot_never_recovers(self):
        snapshot = self._last_known_good()
        endpoints = tuple(snapshot.profile["endpoints"])
        observations = (
            (
                snapshot,
                distributed.LoadFailureObservation(
                    source=distributed.LOAD_FAILURE_OBSERVATION_SOURCE,
                    core_endpoints=endpoints,
                    endpoint_reachability=((endpoints[0], True), (endpoints[1], None)),
                ),
            ),
            (
                snapshot,
                distributed.LoadFailureObservation(
                    source=distributed.LOAD_FAILURE_OBSERVATION_SOURCE,
                    core_endpoints=endpoints,
                    endpoint_reachability=((endpoints[0], False), (endpoints[1], False)),
                ),
            ),
            (
                snapshot,
                distributed.LoadFailureObservation(
                    source=distributed.LOAD_FAILURE_OBSERVATION_SOURCE,
                    core_endpoints=endpoints,
                    endpoint_reachability=((endpoints[0], True), (endpoints[1], True)),
                ),
            ),
            (
                None,
                distributed.LoadFailureObservation(
                    source=distributed.LOAD_FAILURE_OBSERVATION_SOURCE,
                    core_endpoints=endpoints,
                    endpoint_reachability=((endpoints[0], True), (endpoints[1], False)),
                ),
            ),
        )

        for last_good, observation in observations:
            with self.subTest(has_snapshot=last_good is not None):
                observer = mock.Mock(return_value=observation)
                with (
                    mock.patch.object(
                        distributed,
                        "_capture_last_known_good",
                        return_value=last_good,
                    ),
                    mock.patch.object(
                        distributed,
                        "resolve_model_path",
                        return_value=(Path("candidate.gguf"), {"id": "candidate"}),
                    ),
                    mock.patch.object(
                        distributed,
                        "prepare_launch_plan",
                        side_effect=RuntimeError("joint probe failed"),
                    ),
                    mock.patch.object(
                        distributed, "recover_worker_loss"
                    ) as recover,
                ):
                    with self.assertRaisesRegex(RuntimeError, "joint probe failed"):
                        distributed.load_model(
                            "candidate",
                            2048,
                            rpc_targets=lambda: ",".join(endpoints),
                            refresh_rpc=lambda **_kwargs: [],
                            phone_hosts=set(),
                            joint_list_devices=lambda _rpc: [],
                            profile={"name": "core", "endpoints": list(endpoints)},
                            load_failure_observer=observer,
                        )
                recover.assert_not_called()
                if last_good is None:
                    observer.assert_not_called()

    def test_recovery_dependencies_use_explicit_last_good_snapshot(self):
        snapshot = self._last_known_good()
        current_candidate = {
            "id": "failed-candidate",
            "path": "failed-candidate.gguf",
            "ctx": 2048,
        }
        rpc_devices = snapshot.profile["devices"]
        refresh_rpc = mock.Mock(return_value=rpc_devices)
        joint_probe = mock.Mock(return_value=rpc_devices)
        with (
            mock.patch.object(distributed, "_loaded", current_candidate),
            mock.patch.object(distributed, "_launch_membership", {"profile": "wrong"}),
            mock.patch.object(distributed, "_placement", {"weight_mib": 1}),
            mock.patch.object(distributed, "_refresh_rpc_cb", refresh_rpc),
            mock.patch.object(distributed, "_joint_list_devices_cb", joint_probe),
            mock.patch.object(distributed, "model_file_mib", return_value=100.0) as weight,
            mock.patch.object(
                distributed, "_meta_for_path", return_value={"approx_params": 1}
            ),
            mock.patch.object(
                distributed,
                "estimate_placement",
                return_value={"ok": True, "tensor_split": "1"},
            ) as estimate,
            mock.patch.object(distributed, "unload", return_value="unloaded"),
            mock.patch.object(distributed, "load_model", return_value="reloaded") as load,
        ):
            deps = distributed.build_recovery_deps(snapshot)
            capacity = deps.check_capacity(endpoints=[snapshot.profile["endpoints"][0]])
            self.assertTrue(capacity["ok"])
            weight.assert_called_once_with(Path(snapshot.path))
            self.assertEqual(estimate.call_args.args[2], snapshot.ctx)

            result = deps.reload_coordinator(
                endpoints=[snapshot.profile["endpoints"][0]],
                placement={"ok": True},
                ctx=snapshot.ctx,
            )
            self.assertTrue(result["ok"])
            load.assert_called_once()
            self.assertEqual(load.call_args.args[0], snapshot.path)
            self.assertEqual(load.call_args.args[1], snapshot.ctx)
            self.assertEqual(load.call_args.kwargs["schedule_mode"], "balanced")
            self.assertEqual(
                load.call_args.kwargs["profile"],
                {
                    "name": "core",
                    "endpoints": [snapshot.profile["endpoints"][0]],
                },
            )

    def test_last_known_good_capture_requires_ready_validated_placement(self):
        class RunningProcess:
            def poll(self):
                return None

        actual = {
            "tensor_split": "1",
            "devices": [{"id": "RPC0", "layers": 10}],
        }
        loaded = {
            "id": "known-good",
            "path": r"D:\models\known-good.gguf",
            "ctx": 4096,
            "actual_placement": distributed.actual_placement_fingerprint(actual),
        }
        profile = {
            "profile": "core",
            "endpoints": ["127.0.0.1:50052"],
            "devices": [{"id": "RPC0", "endpoint": "127.0.0.1:50052"}],
        }
        placement = {"ok": True, "tensor_split": "1"}
        with (
            mock.patch.object(distributed, "_proc", RunningProcess()),
            mock.patch.object(distributed, "_ready", True),
            mock.patch.object(distributed, "_loaded", loaded),
            mock.patch.object(distributed, "_launch_membership", profile),
            mock.patch.object(distributed, "_placement", placement),
            mock.patch.object(distributed, "_actual_allocation", actual),
        ):
            snapshot = distributed._capture_last_known_good()
            self.assertIsNotNone(snapshot)
            self.assertEqual(snapshot.path, loaded["path"])
            self.assertEqual(snapshot.model_id, loaded["id"])
            self.assertEqual(snapshot.ctx, loaded["ctx"])
            self.assertEqual(snapshot.profile["endpoints"], profile["endpoints"])

            placement["tensor_split"] = "0.5,0.5"
            self.assertIsNone(distributed._capture_last_known_good())

    def test_coordinator_state_round_trips_for_dashboard_restart(self):
        loaded = {"id": "known-good", "path": r"D:\models\known-good.gguf", "ctx": 2048}
        placement = {"ok": True, "predicted_devices": [{"id": "RPC0", "layers": 12}]}
        actual = {"source": "runtime", "devices": [{"id": "RPC0", "layers": 12}]}
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "coordinator.json"
            with (
                mock.patch.object(distributed, "COORDINATOR_STATE_PATH", state_path),
                mock.patch.object(distributed, "_loaded", loaded),
                mock.patch.object(distributed, "_placement", placement),
                mock.patch.object(distributed, "_actual_allocation", actual),
                mock.patch.object(distributed, "_launch_membership", {"profile": "core"}),
                mock.patch.object(distributed, "_tensor_split", "1"),
                mock.patch.object(distributed, "_rpc_used", "RPC0"),
                mock.patch.object(distributed, "_schedule_mode", "fastest"),
            ):
                distributed._persist_coordinator_state()
                self.assertTrue(state_path.is_file())
                with mock.patch.object(distributed, "_loaded", None), mock.patch.object(
                    distributed, "_placement", None
                ), mock.patch.object(distributed, "_actual_allocation", None):
                    distributed._restore_coordinator_state()
                    self.assertEqual(distributed._loaded["id"], "known-good")
                    self.assertEqual(distributed._actual_allocation["source"], "runtime")

    def test_coordinator_state_ignores_invalid_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "coordinator.json"
            state_path.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
            with mock.patch.object(distributed, "COORDINATOR_STATE_PATH", state_path):
                with mock.patch.object(distributed, "_loaded", None):
                    distributed._restore_coordinator_state()
                    self.assertIsNone(distributed._loaded)


if __name__ == "__main__":
    unittest.main()
