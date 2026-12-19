#!/usr/bin/env python3
"""Unit tests for named core profile + launch membership freeze."""

from __future__ import annotations

import unittest
import json
from pathlib import Path
from unittest import mock

import core_profile
import distributed


def _dev(endpoint: str, device_id: str, *, free_mib: int = 8000, **extra) -> dict:
    row = {
        "id": device_id,
        "endpoint": endpoint,
        "total_mib": free_mib,
        "free_mib": free_mib,
    }
    row.update(extra)
    return row


class CoreProfileTests(unittest.TestCase):
    def test_server_only_profile_uses_configured_server_endpoint(self):
        profile = core_profile.get_server_only_profile(
            server_endpoint="linux.example:50053"
        )
        self.assertEqual(profile.name, "server-only")
        self.assertEqual(profile.endpoints, ("linux.example:50053",))
        self.assertEqual(profile.members, (core_profile.SERVER_MEMBER,))
        self.assertEqual(
            profile.as_dict(),
            {
                "name": "server-only",
                "endpoints": ["linux.example:50053"],
                "members": [core_profile.SERVER_MEMBER],
            },
        )
        json.dumps(profile.as_dict())

    def test_server_only_profile_reads_server_endpoint_configuration(self):
        with mock.patch("core_profile.env", side_effect=lambda key, default="": {
            "SERVER_ENDPOINT": "192.168.1.14:50053",
        }.get(key, default)):
            profile = core_profile.get_server_only_profile()
        self.assertEqual(profile.endpoints, ("192.168.1.14:50053",))

    def test_server_only_filter_excludes_pc_and_mobile_devices(self):
        profile = core_profile.get_server_only_profile(
            server_endpoint="192.168.1.14:50053"
        )
        devices = [
            _dev("192.168.1.14:50053", "RPC0"),
            _dev("192.168.1.3:50052", "RPC1"),
            _dev("192.168.1.16:50052", "RPC2", mobile=True),
            _dev("192.168.1.8:50052", "RPC3", phone=True),
        ]
        kept = core_profile.filter_to_server_only_devices(devices, profile)
        self.assertEqual([device["id"] for device in kept], ["RPC0"])

    def test_server_only_membership_freezes_only_server_endpoint(self):
        profile = core_profile.get_server_only_profile(
            server_endpoint="192.168.1.14:50053"
        )
        devices = [
            _dev("192.168.1.3:50052", "RPC0"),
            _dev("192.168.1.14:50053", "RPC1"),
            _dev("192.168.1.16:50052", "RPC2", mobile=True),
        ]
        membership = distributed.freeze_launch_membership(
            devices,
            profile=profile,
            joint_ok=True,
        )
        self.assertEqual(membership["profile"], "server-only")
        self.assertEqual(membership["endpoints"], ["192.168.1.14:50053"])
        self.assertEqual(membership["device_ids"], ["RPC0"])
        self.assertEqual(
            membership["device_keys"], ["192.168.1.14:50053|RPC1"]
        )

    def test_existing_core_profile_is_unchanged(self):
        profile = core_profile.get_core_profile(
            pc_endpoint="192.168.1.3:50052",
            server_endpoint="192.168.1.14:50053",
        )
        self.assertEqual(profile.name, "core")
        self.assertEqual(profile.members, (core_profile.PC_MEMBER, core_profile.SERVER_MEMBER))
        self.assertEqual(
            profile.endpoints,
            ("192.168.1.3:50052", "192.168.1.14:50053"),
        )

    def test_core_endpoints_from_env_defaults(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            with mock.patch("core_profile.env", side_effect=lambda k, d="": d):
                endpoints = core_profile.core_endpoints()
        self.assertEqual(
            endpoints,
            [core_profile.DEFAULT_PC_ENDPOINT, core_profile.DEFAULT_SERVER_ENDPOINT],
        )
        profile = core_profile.get_core_profile(
            pc_endpoint="127.0.0.1:50052",
            server_endpoint="andruserver:50052",
        )
        self.assertEqual(profile.name, "core")
        self.assertEqual(profile.members, ("pc", "andruserver"))

    def test_core_endpoints_from_overrides(self):
        endpoints = core_profile.core_endpoints(
            pc_endpoint="10.0.0.1:50052",
            server_endpoint="10.0.0.2:50053",
        )
        self.assertEqual(endpoints, ["10.0.0.1:50052", "10.0.0.2:50053"])

    def test_phone_during_refresh_excluded(self):
        profile = core_profile.get_core_profile(
            pc_endpoint="127.0.0.1:50052",
            server_endpoint="andruserver:50052",
        )
        devices = [
            _dev("127.0.0.1:50052", "RPC0"),
            _dev("andruserver:50052", "RPC1"),
            _dev("phone.example:50052", "RPC2", mobile=True),
            _dev("s23.tailnet:50052", "RPC3"),
        ]
        kept = core_profile.filter_to_core_devices(devices, profile)
        endpoints = [d["endpoint"] for d in kept]
        self.assertEqual(endpoints, ["127.0.0.1:50052", "andruserver:50052"])
        self.assertNotIn("phone.example:50052", endpoints)
        self.assertNotIn("s23.tailnet:50052", endpoints)

        membership = distributed.freeze_launch_membership(
            devices,
            profile=profile,
            joint_ok=True,
        )
        self.assertEqual(membership["endpoints"], ["127.0.0.1:50052", "andruserver:50052"])
        self.assertEqual(membership["device_ids"], ["RPC0", "RPC1"])

    def test_missing_required_server(self):
        profile = core_profile.get_core_profile(
            pc_endpoint="127.0.0.1:50052",
            server_endpoint="andruserver:50052",
        )
        devices = [_dev("127.0.0.1:50052", "RPC0")]
        with self.assertRaises(RuntimeError) as ctx:
            distributed.freeze_launch_membership(devices, profile=profile, joint_ok=True)
        self.assertIn("andruserver:50052", str(ctx.exception))

    def test_endpoint_membership_requires_matching_port(self):
        required = ["node.example:50052"]
        wrong_port = [_dev("node.example:50053", "RPC0")]

        self.assertFalse(core_profile.is_core_endpoint(wrong_port[0]["endpoint"], required))
        self.assertEqual(core_profile.filter_to_core_devices(wrong_port, required), [])
        self.assertEqual(core_profile.order_devices_by_endpoints(wrong_port, required), [])
        self.assertEqual(
            core_profile.missing_required_endpoints(wrong_port, required),
            required,
        )

    def test_individual_ok_joint_fail(self):
        profile = core_profile.get_core_profile(
            pc_endpoint="127.0.0.1:50052",
            server_endpoint="andruserver:50052",
        )
        # Per-peer diagnostic answers exist, but joint probe failed.
        with self.assertRaises(RuntimeError) as ctx:
            distributed.freeze_launch_membership(
                [
                    _dev("127.0.0.1:50052", "RPC0"),
                    _dev("andruserver:50052", "RPC1"),
                ],
                profile=profile,
                joint_ok=False,
            )
        self.assertIn("Joint", str(ctx.exception))
        self.assertIn("diagnostic", str(ctx.exception).lower())

    def test_reorder_ids_follow_frozen_endpoints(self):
        profile = core_profile.get_core_profile(
            pc_endpoint="127.0.0.1:50052",
            server_endpoint="andruserver:50052",
        )
        # Probe returns server before PC; freeze must restore profile order.
        devices = [
            _dev("andruserver:50052", "RPC7"),
            _dev("127.0.0.1:50052", "RPC3"),
        ]
        membership = distributed.freeze_launch_membership(
            devices,
            profile=profile,
            joint_ok=True,
        )
        self.assertEqual(membership["endpoints"], ["127.0.0.1:50052", "andruserver:50052"])
        self.assertEqual(membership["device_ids"], ["RPC0", "RPC1"])
        self.assertEqual(
            membership["device_keys"],
            ["127.0.0.1:50052|RPC3", "andruserver:50052|RPC7"],
        )
        self.assertEqual(membership["device_csv"], "RPC0,RPC1")
        self.assertEqual(membership["rpc"], "127.0.0.1:50052,andruserver:50052")

        with mock.patch.object(distributed, "_server_binary", return_value=Path("llama-server.exe")):
            with mock.patch.object(distributed, "llama_debug_verbose_args", return_value=[]):
                cmd = distributed.build_server_command(
                    Path("model.gguf"),
                    membership["rpc"],
                    2048,
                    "1,1",
                    devices=membership["devices"],
                )
        rpc_idx = cmd.index("--rpc")
        device_idx = cmd.index("--device")
        split_idx = cmd.index("--tensor-split")
        self.assertEqual(cmd[rpc_idx + 1], "127.0.0.1:50052,andruserver:50052")
        self.assertEqual(cmd[device_idx + 1], "RPC0,RPC1")
        self.assertEqual(cmd[split_idx + 1], "1,1")

    def test_reject_missing_and_duplicate_ids(self):
        with self.assertRaises(ValueError):
            distributed.validate_device_ids([{"endpoint": "a:1", "id": ""}])
        with self.assertRaises(ValueError):
            distributed.validate_device_ids(
                [
                    {"endpoint": "a:1", "id": "RPC0"},
                    {"endpoint": "b:1", "id": "RPC0"},
                ]
            )

    def test_no_guessed_four_slot_device_map(self):
        self.assertIsNone(distributed.offload_device_csv("127.0.0.1:50052,andruserver:50052", None))
        self.assertIsNone(distributed.offload_device_csv("127.0.0.1:50052", []))

    def test_profile_change_blocks_reuse(self):
        membership_core = {
            "profile": "core",
            "endpoints": ["127.0.0.1:50052", "andruserver:50052"],
            "device_ids": ["RPC0", "RPC1"],
        }
        loaded = distributed.reuse_fingerprint(
            path=r"D:\models\qwen.gguf",
            ctx=2048,
            schedule_mode="fastest",
            membership=membership_core,
            tensor_split="1,1",
            actual={"tensor_split": "1,1", "devices": [{"id": "RPC0", "layers": 8}, {"id": "RPC1", "layers": 8}]},
        )
        candidate_same = dict(loaded)
        self.assertTrue(
            distributed.model_reuse_compatible(loaded, candidate_same, ready=True)
        )

        candidate_profile = dict(loaded)
        candidate_profile["profile"] = "core+phone"
        candidate_profile["endpoints"] = [
            "127.0.0.1:50052",
            "andruserver:50052",
            "phone:50052",
        ]
        candidate_profile["device_ids"] = ["RPC0", "RPC1", "RPC2"]
        self.assertFalse(
            distributed.model_reuse_compatible(loaded, candidate_profile, ready=True)
        )

        candidate_order = dict(loaded)
        candidate_order["device_ids"] = ["RPC1", "RPC0"]
        candidate_order["endpoints"] = ["andruserver:50052", "127.0.0.1:50052"]
        self.assertFalse(
            distributed.model_reuse_compatible(loaded, candidate_order, ready=True)
        )

        candidate_split = dict(loaded)
        candidate_split["tensor_split"] = "3,1"
        self.assertFalse(
            distributed.model_reuse_compatible(loaded, candidate_split, ready=True)
        )

    def test_preserve_working_server_when_validation_fails(self):
        distributed.reset_deployment_for_tests()
        fake_proc = mock.Mock()
        fake_proc.poll.return_value = None
        fake_proc.pid = 4242
        loaded = distributed.reuse_fingerprint(
            path=r"D:\models\qwen.gguf",
            ctx=2048,
            schedule_mode="fastest",
            membership={
                "profile": "core",
                "endpoints": ["127.0.0.1:50052", "andruserver:50052"],
                "device_ids": ["RPC0", "RPC1"],
            },
            tensor_split="1,1",
        )
        loaded.update({"id": "qwen", "name": "Qwen"})
        with distributed._lock:
            distributed._proc = fake_proc
            distributed._ready = True
            distributed._loaded = loaded
            distributed._schedule_mode = "fastest"
            distributed._tensor_split = "1,1"
            distributed._rpc_used = "127.0.0.1:50052,andruserver:50052"

        profile = core_profile.get_core_profile(
            pc_endpoint="127.0.0.1:50052",
            server_endpoint="andruserver:50052",
        )
        with mock.patch.object(distributed, "resolve_model_path") as resolve:
            resolve.return_value = (
                Path(r"D:\models\other.gguf"),
                {"id": "other", "name": "Other", "approx_params": 1_000_000},
            )
            with self.assertRaises(RuntimeError):
                distributed.load_model(
                    "other",
                    2048,
                    rpc_targets=lambda: "127.0.0.1:50052,andruserver:50052",
                    refresh_rpc=lambda force=False: [],
                    phone_hosts=set(),
                    joint_list_devices=lambda _rpc: [],  # joint fail
                    profile=profile,
                )

        with distributed._lock:
            self.assertIs(distributed._proc, fake_proc)
            self.assertTrue(distributed._ready)
            self.assertEqual(distributed._loaded.get("path"), loaded["path"])
            distributed._proc = None
            distributed._ready = False
            distributed._loaded = None


class DistributedCommandTests(unittest.TestCase):
    def test_build_server_command_uses_snapshot_device_order(self):
        devices = [
            _dev("127.0.0.1:50052", "RPC0"),
            _dev("andruserver:50052", "RPC1"),
        ]
        with mock.patch.object(distributed, "_server_binary", return_value=Path("llama-server.exe")):
            with mock.patch.object(distributed, "llama_debug_verbose_args", return_value=[]):
                cmd = distributed.build_server_command(
                    Path("m.gguf"),
                    "127.0.0.1:50052,andruserver:50052",
                    2048,
                    "2,1",
                    devices=devices,
                )
        self.assertEqual(cmd[cmd.index("--rpc") + 1], "127.0.0.1:50052,andruserver:50052")
        self.assertEqual(cmd[cmd.index("--device") + 1], "RPC0,RPC1")

    def test_real_launch_resolves_subset_from_complete_enumeration(self):
        enumeration = [
            _dev(
                "andruserver:50052",
                "RPC0",
                device_key="andruserver:50052|RPC0",
            ),
            _dev(
                "andruserver:50052",
                "RPC1",
                device_key="andruserver:50052|RPC1",
            ),
        ]
        selected = [
            _dev(
                "andruserver:50052",
                "RPC1",
                device_key="andruserver:50052|RPC1",
            )
        ]
        with mock.patch.object(distributed, "_server_binary", return_value=Path("llama-server.exe")):
            with mock.patch.object(distributed, "llama_debug_verbose_args", return_value=[]):
                cmd = distributed.build_server_command(
                    Path("m.gguf"),
                    "andruserver:50052",
                    2048,
                    "1",
                    devices=selected,
                    device_enumeration=enumeration,
                )
        self.assertEqual(cmd[cmd.index("--rpc") + 1], "andruserver:50052")
        self.assertEqual(cmd[cmd.index("--device") + 1], "RPC1")


if __name__ == "__main__":
    unittest.main()
