import unittest
from unittest import mock

import server
from server import (
    SCHEDULE_MODES,
    attach_layer_allocation,
    cluster_memory_summary,
    layer_note,
    machine_free_bytes,
    normalize_schedule_mode,
)


class ScheduleModeTests(unittest.TestCase):
    def test_known_modes(self):
        for mode in SCHEDULE_MODES:
            self.assertEqual(normalize_schedule_mode(mode), mode)

    def test_aliases_and_default(self):
        self.assertEqual(normalize_schedule_mode("fast"), "fastest")
        self.assertEqual(normalize_schedule_mode("max-capacity"), "max_capacity")
        self.assertEqual(normalize_schedule_mode("ALL"), "all_workers")
        self.assertEqual(normalize_schedule_mode("nope"), "fastest")
        self.assertEqual(normalize_schedule_mode(None), "fastest")


class MemorySummaryTests(unittest.TestCase):
    def test_mobile_unified_memory_counted_once(self):
        phone = {
            "online": True,
            "worker": "up",
            "mobile": True,
            "ram_free": 4_000_000_000,
            "gpus": [{"name": "Adreno", "free": 4_000_000_000, "total": 8_000_000_000}],
        }
        self.assertEqual(machine_free_bytes(phone), 4_000_000_000)
        summary = cluster_memory_summary([phone], available_for_model_bytes=None)
        self.assertEqual(summary["memory_total_free_bytes"], 4_000_000_000)
        self.assertEqual(summary["memory_online_workers_bytes"], 4_000_000_000)
        self.assertIsNone(summary["memory_available_for_model_bytes"])

    def test_discrete_gpu_added_for_non_mobile(self):
        pc = {
            "online": True,
            "worker": "up",
            "mobile": False,
            "ram_free": 8_000_000_000,
            "gpus": [{"name": "GTX", "free": 1_500_000_000, "total": 2_000_000_000}],
        }
        self.assertEqual(machine_free_bytes(pc), 9_500_000_000)

    def test_offline_worker_excluded_from_online_total(self):
        machines = [
            {
                "online": True,
                "worker": "up",
                "ram_free": 2_000_000_000,
                "gpus": [],
            },
            {
                "online": True,
                "worker": "down",
                "ram_free": 6_000_000_000,
                "gpus": [],
            },
        ]
        summary = cluster_memory_summary(machines)
        self.assertEqual(summary["memory_total_free_bytes"], 8_000_000_000)
        self.assertEqual(summary["memory_online_workers_bytes"], 2_000_000_000)

    def test_gpu_only_not_double_counted(self):
        unit = {
            "online": True,
            "worker": "up",
            "gpu_only": True,
            "ram_free": 3_000_000_000,
            "gpus": [{"name": "GPU", "free": 3_000_000_000, "total": 4_000_000_000}],
        }
        self.assertEqual(machine_free_bytes(unit), 3_000_000_000)


class LayerAttachTests(unittest.TestCase):
    def test_offline_worker_gets_no_predicted_share(self):
        item = {"worker": "down", "name": "dead", "ip": "10.0.0.9"}
        parts = [{"endpoint": "10.0.0.9:1", "kind": "gpu", "share": 0.4, "layers": 8}]
        attach_layer_allocation(item, parts)
        self.assertIsNone(item["layer_share"])
        self.assertIsNone(item["layer_predicted"])
        self.assertEqual(item["layer_parts"], [])

    def test_online_worker_keeps_predicted_and_actual(self):
        item = {"worker": "up", "name": "pc", "ip": "10.0.0.1"}
        parts = [{"endpoint": "10.0.0.1:1", "kind": "gpu", "share": 0.6, "layers": 12}]
        actual = {"10.0.0.1:1": {"share": 0.55, "layers": 11, "name": "GTX 1050"}}
        attach_layer_allocation(item, parts, actual_by_endpoint=actual)
        self.assertAlmostEqual(item["layer_predicted"], 0.6)
        self.assertAlmostEqual(item["layer_actual"], 0.55)
        self.assertTrue(item["layer_parts"][0]["predicted"])
        self.assertFalse(item["layer_actual_parts"][0]["predicted"])

    def test_layer_note_has_no_gpu_boost_claim(self):
        note = layer_note(
            [{"worker": "up", "name": "pc", "layer_share": 0.5, "layer_parts": []}],
            mode="fastest",
        )
        self.assertNotIn("three times", note.lower())
        self.assertIn("Predicted", note)


class BackendCompatibilityTests(unittest.TestCase):
    def test_configured_lan_peers_are_inventory_only_and_probe_worker_port(self):
        with (
            mock.patch.object(server, "LAN_PEERS", "phone,192.168.1.8,ios;pc,192.168.1.3,windows"),
            mock.patch.object(
                server,
                "port_open",
                side_effect=lambda host, port, timeout=1.0: host == "192.168.1.8",
            ),
        ):
            peers = server.configured_lan_peers()

        self.assertEqual([peer["name"] for peer in peers], ["phone", "pc"])
        self.assertTrue(peers[0]["lan_online"])
        self.assertFalse(peers[1]["lan_online"])
        self.assertEqual(peers[0]["transport"], "lan")

    def test_lan_linux_peer_uses_server_rpc_port(self):
        with (
            mock.patch.object(server, "LAN_PEERS", "andruserver,192.168.1.14,linux"),
            mock.patch.object(server, "SERVER_NAME", "andruserver"),
            mock.patch.object(server, "port_open", return_value=True) as probe,
        ):
            server.configured_lan_peers()
        self.assertEqual(probe.call_args.args, ("192.168.1.14", server.SERVER_PROBE_PORT))

    def test_cluster_peers_prefers_lan_address_in_lan_mode(self):
        with (
            mock.patch.object(server, "TRANSPORT_MODE", "lan"),
            mock.patch.object(
                server,
                "tailscale_peers",
                return_value=[
                    {"name": "pc", "ip": "100.96.224.9", "os": "windows", "online": False}
                ],
            ),
            mock.patch.object(
                server,
                "configured_lan_peers",
                return_value=[
                    {
                        "name": "pc",
                        "ip": "192.168.1.3",
                        "os": "windows",
                        "online": True,
                        "lan_online": True,
                        "tailscale_online": False,
                        "status": "LAN RPC online",
                    }
                ],
            ),
        ):
            peer = server.cluster_peers()[0]

        self.assertEqual(peer["ip"], "192.168.1.3")
        self.assertEqual(peer["tailscale_ip"], "100.96.224.9")
        self.assertTrue(peer["online"])
        self.assertTrue(peer["lan_online"])

    def test_lan_probe_uses_server_loopback_endpoint(self):
        peer = {"name": "andruserver", "ip": "192.168.1.14", "os": "linux"}
        with (
            mock.patch.object(server, "SERVER_NAME", "andruserver"),
            mock.patch.object(server, "SERVER_ENDPOINT", "127.0.0.1:50053"),
            mock.patch.object(server, "port_open", return_value=True),
            mock.patch.object(server.os, "name", "posix"),
        ):
            row = server._probe_worker((peer, "127.0.0.1", 50053))
        self.assertEqual(row["endpoint"], "127.0.0.1:50053")

    def test_lan_probe_keeps_remote_peer_address(self):
        peer = {"name": "galaxy-s23", "ip": "192.168.1.16", "os": "android"}
        with mock.patch.object(server, "port_open", return_value=True):
            row = server._probe_worker((peer, "192.168.1.16", 50052))
        self.assertEqual(row["endpoint"], "192.168.1.16:50052")

    def test_linux_server_stats_uses_local_probe_without_ssh_host(self):
        completed = mock.Mock(
            returncode=0,
            stdout="8\n16384000 8192000\n100000000 90000000\n0.0.0.0:50053\n__NVIDIA__\n",
            stderr="",
        )
        with (
            mock.patch.object(server, "SSH_HOST", ""),
            mock.patch.object(server.os, "name", "posix"),
            mock.patch.object(server, "run", return_value=completed) as run_mock,
        ):
            stats = server.server_stats()

        self.assertTrue(stats["ok"])
        self.assertEqual(stats["cores"], 8)
        self.assertEqual(stats["listeners"], ["0.0.0.0:50053"])
        self.assertEqual(run_mock.call_args.args[0][:2], ["sh", "-c"])

    def test_linux_server_stats_prefers_local_probe_over_stale_tailscale_ssh(self):
        local = mock.Mock(
            returncode=0,
            stdout="8\n16384000 8192000\n100000000 90000000\n0.0.0.0:50053\n__NVIDIA__\n",
            stderr="",
        )
        with (
            mock.patch.object(server, "SSH_HOST", "cursor@100.119.147.60"),
            mock.patch.object(server.os, "name", "posix"),
            mock.patch.object(server, "run", return_value=local) as run_mock,
        ):
            stats = server.server_stats()

        self.assertTrue(stats["ok"])
        self.assertEqual(stats["free"], 8192000 * 1024)
        self.assertEqual(run_mock.call_count, 1)
        self.assertEqual(run_mock.call_args[0][0][:2], ["sh", "-c"])

    def test_linux_server_stats_uses_ssh_only_when_local_probe_fails(self):
        failed = mock.Mock(returncode=1, stdout="", stderr="local probe failed")
        remote = mock.Mock(
            returncode=0,
            stdout="8\n16384000 8192000\n100000000 90000000\n0.0.0.0:50053\n__NVIDIA__\n",
            stderr="",
        )
        with (
            mock.patch.object(server, "SSH_HOST", "cursor@100.119.147.60"),
            mock.patch.object(server.os, "name", "posix"),
            mock.patch.object(server, "run", side_effect=[failed, remote]) as run_mock,
        ):
            stats = server.server_stats()

        self.assertTrue(stats["ok"])
        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(run_mock.call_args_list[1].args[0][0], "ssh")


    def test_backend_info_reports_loaded_and_current_source_metadata(self):
        source = mock.Mock()
        source.stat.return_value = mock.Mock(st_mtime_ns=123)
        source.read_bytes.return_value = b""
        with (
            mock.patch("server._SOURCE_PATH", source),
            mock.patch("server._LOADED_SOURCE_MTIME_NS", 123),
            mock.patch("server._LOADED_SOURCE_ERROR", None),
            mock.patch("server._BACKEND_STARTED_AT", "2026-12-16T09:00:00+00:00"),
        ):
            payload = server.backend_info_payload()

        self.assertEqual(payload["api_schema_version"], 2)
        self.assertFalse(payload["source_stale"])
        self.assertEqual(payload["loaded_source_mtime_ns"], 123)
        self.assertEqual(payload["current_source_mtime_ns"], 123)
        self.assertEqual(payload["started_at"], "2026-12-16T09:00:00+00:00")
        self.assertIsNone(payload["source_error"])
        self.assertTrue(
            {
                "api_schema_version",
                "source_stale",
                "loaded_source_mtime_ns",
                "current_source_mtime_ns",
                "started_at",
                "source_error",
                "transport_mode",
                "transport_config_error",
                "git_revision",
                "source_build_timestamp",
                "runtime_version",
            }.issubset(set(payload))
        )
        self.assertEqual(payload["git_revision"], server._GIT_REVISION)
        self.assertEqual(payload["source_build_timestamp"], server._SOURCE_BUILD_TIMESTAMP)
        self.assertEqual(payload["runtime_version"], server._BACKEND_RUNTIME_VERSION)

    def test_backend_info_reports_invalid_transport_without_crashing(self):
        with mock.patch("server.TRANSPORT_MODE", "invalid"):
            payload = server.backend_info_payload()
        self.assertEqual(payload["transport_mode"], "tailscale")
        self.assertIn("unsupported transport mode", payload["transport_config_error"])

    def test_backend_info_marks_changed_source_stale(self):
        source = mock.Mock()
        source.stat.return_value = mock.Mock(st_mtime_ns=456)
        source.read_bytes.return_value = b""
        with (
            mock.patch("server._SOURCE_PATH", source),
            mock.patch("server._LOADED_SOURCE_MTIME_NS", 123),
            mock.patch("server._LOADED_SOURCE_ERROR", None),
        ):
            payload = server.backend_info_payload()

        self.assertTrue(payload["source_stale"])
        self.assertEqual(payload["current_source_mtime_ns"], 456)
        self.assertIsNone(payload["source_error"])

    def test_backend_info_exposes_stat_and_read_failures(self):
        stat_failure = mock.Mock()
        stat_failure.stat.side_effect = PermissionError("stat blocked")
        with (
            mock.patch("server._SOURCE_PATH", stat_failure),
            mock.patch("server._LOADED_SOURCE_MTIME_NS", 123),
            mock.patch("server._LOADED_SOURCE_ERROR", None),
        ):
            stat_payload = server.backend_info_payload()
        self.assertTrue(stat_payload["source_stale"])
        self.assertEqual(stat_payload["current_source_mtime_ns"], -1)
        self.assertIn("stat failed: PermissionError", stat_payload["source_error"])
        stat_failure.read_bytes.assert_not_called()

        read_failure = mock.Mock()
        read_failure.stat.return_value = mock.Mock(st_mtime_ns=123)
        read_failure.read_bytes.side_effect = OSError("read blocked")
        with (
            mock.patch("server._SOURCE_PATH", read_failure),
            mock.patch("server._LOADED_SOURCE_MTIME_NS", 123),
            mock.patch("server._LOADED_SOURCE_ERROR", None),
        ):
            read_payload = server.backend_info_payload()
        self.assertTrue(read_payload["source_stale"])
        self.assertEqual(read_payload["current_source_mtime_ns"], 123)
        self.assertIn("read failed: OSError", read_payload["source_error"])

    def test_local_rpc_failure_keeps_tailscale_status_separate(self):
        status = server.local_pc_worker_status(
            tailscale_online=True,
            endpoint="127.0.0.1:50052",
            endpoint_reachable=False,
            discovered_worker=False,
        )

        self.assertTrue(status["online"])
        self.assertTrue(status["tailscale_online"])
        self.assertEqual(status["worker"], "down")
        self.assertEqual(status["worker_diagnostic"]["status"], "endpoint_unreachable")
        self.assertEqual(status["worker_diagnostic"]["endpoint"], "127.0.0.1:50052")
        self.assertIn("Tailscale peer is online", status["worker_diagnostic"]["detail"])


class AdaptiveStateApiTests(unittest.TestCase):
    def test_api_state_exposes_stable_benchmark_and_profile_shapes(self):
        state = {"schedule_mode": "fastest"}
        handler = object.__new__(server.Handler)
        handler.path = "/api/state?fresh=1"
        handler._send = mock.Mock()
        backend_info = {
            "api_schema_version": 2,
            "source_stale": False,
            "loaded_source_mtime_ns": 10,
            "current_source_mtime_ns": 10,
            "started_at": "2026-12-16T09:00:00+00:00",
            "source_error": None,
        }
        with (
            mock.patch("server.current_state", return_value=state),
            mock.patch("server.backend_info_payload", return_value=backend_info),
            mock.patch(
                "server.adaptive_schedule_profiles.read_benchmark_runs",
                return_value=[
                    {
                        "id": 5,
                        "created_at": "2026-12-16T10:00:00+00:00",
                        "device_config_key": "config-1",
                        "ttft_ms": None,
                        "prefill_tok_s": None,
                        "decode_tok_s": None,
                        "e2e_s": None,
                    }
                ],
            ),
            mock.patch(
                "server.adaptive_schedule_profiles.device_profiles.load_profiles",
                return_value={"backends": {}},
            ),
        ):
            state.update(server.adaptive_scheduler_state("fastest", {}))
            handler.do_GET()

        handler._send.assert_called_once()
        call = handler._send.call_args.args
        self.assertEqual(call[0], 200)
        self.assertEqual(call[2], "application/json")
        payload = call[1]
        self.assertEqual(payload["backend_info"], backend_info)
        self.assertEqual(payload["schedule_mode"], "fastest")
        self.assertIn("auth", payload)
        self.assertTrue(payload["auth"]["viewer"])
        benchmark_history = state["benchmark_history"]
        self.assertIsInstance(benchmark_history, list)
        self.assertEqual(len(benchmark_history), 1)
        for row in benchmark_history:
            self.assertEqual(
                set(row),
                {"created_at", "config_id", "ttft_ms", "prefill_tok_s", "decode_tok_s", "e2e_s"},
            )
        self.assertEqual(benchmark_history[0]["config_id"], "config-1")
        self.assertIsNone(benchmark_history[0]["decode_tok_s"])
        profiles = state["schedule_profiles"]
        self.assertEqual(set(profiles), {"selected", "profiles"})
        self.assertEqual(profiles["selected"], "express")
        self.assertEqual(
            [profile["id"] for profile in profiles["profiles"]],
            ["express", "balanced", "maximum_capacity"],
        )
        for profile in profiles["profiles"]:
            self.assertEqual(
                set(profile),
                {"id", "label", "available", "selected", "reason", "metrics"},
            )
            self.assertFalse(profile["available"])
            self.assertIsNotNone(profile["reason"])
            self.assertIsNone(profile["metrics"]["ttft_ms"])
            self.assertIsNone(profile["metrics"]["temperature"])
            self.assertIsNone(profile["metrics"]["network_rtt_ms"])

    def test_api_state_exposes_fingerprint_for_verified_coordinator(self):
        status = {
            "running": True,
            "ready": True,
            "healthy": True,
            "orphan": False,
            "placement_match": True,
            "placement_verification": "runtime_verified",
            "actual_allocation": {"devices": [{"id": "RPC0"}, {"id": "RPC1"}]},
            "model_info": {
                "id": "qwen2.5-14b-instruct-q4_k_m",
                "quant": "Q4_K_M",
                "ctx": 2048,
                "batch": 128,
                "ubatch": 64,
                "n_parallel": 1,
            },
            "membership": {
                "endpoints": ["10.0.0.8:50052", "10.0.0.1:50053"],
                "devices": [
                    {"id": "RPC0", "endpoint": "10.0.0.8:50052"},
                    {"id": "RPC1", "endpoint": "10.0.0.1:50053"},
                ],
            },
        }
        with (
            mock.patch(
                "server._llama_runtime_version",
                return_value=("b5000", None),
            ),
            mock.patch(
                "server.adaptive_schedule_profiles.read_benchmark_runs",
                return_value=[],
            ),
            mock.patch(
                "server.adaptive_schedule_profiles.device_profiles.load_profiles",
                return_value={"backends": {}},
            ),
        ):
            state = server.adaptive_scheduler_state("fastest", status)

        self.assertEqual(state["schedule_fingerprint"]["runtime_version"], "b5000")
        self.assertEqual(
            state["schedule_fingerprint"]["network_key"],
            server.adaptive_schedule_profiles.network_key_for_endpoints(
                status["membership"]["endpoints"]
            ),
        )


if __name__ == "__main__":
    unittest.main()
