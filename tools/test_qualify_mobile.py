#!/usr/bin/env python3
"""Unit tests / mocks for tools/qualify_mobile.py (Stage D harness)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qualify_mobile as qm  # noqa: E402


class LayerPlanTests(unittest.TestCase):
    def test_gradual_plan(self):
        self.assertEqual(qm.layer_allocation_plan(1, 1, 4), [1, 2, 3, 4])
        self.assertEqual(qm.layer_allocation_plan(2, 2, 8), [2, 4, 6, 8])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            qm.layer_allocation_plan(0, 1, 4)
        with self.assertRaises(ValueError):
            qm.layer_allocation_plan(2, 1, 1)


class OperatorConfigurationTests(unittest.TestCase):
    def test_operator_config_requires_explicit_hardware_and_limits(self):
        payload = {
            "schema_version": 1,
            "model_id": "model-14b",
            "device_label": "Galaxy S23",
            "device_id": "s23-operator-id",
            "phone_endpoint": "phone.example:50052",
            "core_endpoints": ["core-a.example:50052", "core-b.example:50053"],
            "configuration_id": "stage-d-config",
            "start_layers": 1,
            "layers_step": 1,
            "max_layers": 4,
            "temperature_limit_c": 82,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mobile.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            config = qm.load_mobile_operator_config(path)
        self.assertEqual(config.phone_endpoint, "phone.example:50052")
        self.assertEqual(config.core_endpoints, ("core-a.example:50052", "core-b.example:50053"))
        self.assertEqual(config.max_layers, 4)
        self.assertEqual(qm._split_endpoint("[2001:db8::1]:50052"), ("2001:db8::1", 50052))

        payload.pop("device_id")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mobile.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "device_id"):
                qm.load_mobile_operator_config(path)

    def test_operator_config_rejects_layer_count_above_four(self):
        payload = {
            "schema_version": 1,
            "model_id": "model-14b",
            "device_label": "Galaxy S23",
            "device_id": "s23-operator-id",
            "phone_endpoint": "phone.example:50052",
            "core_endpoints": ["core.example:50052"],
            "configuration_id": "stage-d-config",
            "start_layers": 1,
            "layers_step": 1,
            "max_layers": 5,
            "temperature_limit_c": 82,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mobile.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "1-4"):
                qm.load_mobile_operator_config(path)

    def test_adapter_factory_must_match_operator_selected_phone_and_model(self):
        config = qm.MobileOperatorConfig(
            model_id="model-14b",
            device_label="Galaxy S23",
            device_id="s23-operator-id",
            phone_endpoint="phone.example:50052",
            core_endpoints=("core.example:50052",),
            configuration_id="stage-d-config",
            start_layers=1,
            layers_step=1,
            max_layers=1,
            temperature_limit_c=80,
        )
        adapter = qm.JoinAdapter(
            configuration_id="stage-d-config",
            health_fn=lambda: {},
            launch_fn=lambda layers: None,
            placement_fn=lambda: {},
            recovery_fn=lambda reason: None,
            rollback_fn=lambda: None,
            model_id="model-14b",
            device_id="another-phone",
            phone_endpoint="phone.example:50052",
            core_endpoints=("core.example:50052",),
            temperature_fn=lambda: {},
            screen_off_fn=lambda: {},
        )
        with patch.object(
            qm.importlib,
            "import_module",
            return_value=SimpleNamespace(factory=lambda config: adapter),
        ):
            with self.assertRaisesRegex(ValueError, "device_id"):
                qm.load_join_adapter("mock_adapter:factory", config)


class ParseListDevicesTests(unittest.TestCase):
    def test_parse_s23_line(self):
        text = (
            "Available devices:\n"
            "  RPC0: 100.87.95.74:50052 (7072 MiB, 7072 MiB free)\n"
        )
        devices = qm.parse_list_devices_output(text)
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["endpoint"], "100.87.95.74:50052")
        self.assertEqual(devices[0]["free_mib"], 7072.0)
        self.assertEqual(devices[0]["total_mib"], 7072.0)

    def test_joint_core_allows_multiple_backends_per_endpoint(self):
        cfg = qm.QualifyConfig(
            phone_host="phone",
            phone_port=50052,
            core_rpc="pc:50052,server:50053",
            probe=True,
        )

        def list_fn(rpc, _timeout):
            rows = []
            for index, endpoint in enumerate(rpc.split(",")):
                if endpoint == "pc:50052":
                    rows.extend([
                        {"id": "RPC0", "endpoint": endpoint, "free_mib": 1000, "total_mib": 2000},
                        {"id": "RPC1", "endpoint": endpoint, "free_mib": 4000, "total_mib": 8000},
                    ])
                else:
                    rows.append({"id": f"RPC{index}", "endpoint": endpoint, "free_mib": 1000, "total_mib": 2000})
            return {"ok": True, "devices": rows}

        result = qm.run_qualification(
            cfg,
            tcp_fn=lambda _host, _port, _timeout: True,
            list_fn=list_fn,
            stamp="test",
        )
        joint = next(g for g in result["gates"] if g["id"] == "joint_discovery_with_core")
        self.assertEqual(joint["status"], "pass")


class CapacitySpeedTests(unittest.TestCase):
    def test_capacity_only_dry_run(self):
        a = qm.assess_capacity_vs_speed(phone_free_mib=7072.0, core_free_mib=32000.0)
        self.assertTrue(a.adds_capacity)
        self.assertIsNone(a.adds_speed)
        self.assertEqual(a.verdict, "capacity")

    def test_capacity_is_unknown_without_core_baseline(self):
        a = qm.assess_capacity_vs_speed(phone_free_mib=7072.0)
        self.assertIsNone(a.adds_capacity)
        self.assertIsNone(a.capacity_delta_mib)
        self.assertEqual(a.verdict, "unknown")

    def test_both(self):
        a = qm.assess_capacity_vs_speed(
            phone_free_mib=4000.0,
            core_free_mib=16000.0,
            core_decode_tok_s=1.5,
            with_phone_decode_tok_s=1.8,
        )
        self.assertEqual(a.verdict, "both")
        self.assertAlmostEqual(a.speed_delta_tok_s or 0, 0.3, places=5)

    def test_neither(self):
        a = qm.assess_capacity_vs_speed(
            phone_free_mib=100.0,
            core_decode_tok_s=2.0,
            with_phone_decode_tok_s=1.9,
        )
        self.assertEqual(a.verdict, "neither")


class ConfirmLayersTests(unittest.TestCase):
    def test_planned_when_no_actual(self):
        g = qm.confirm_layer_assignment(1, "100.87.95.74:50052", None)
        self.assertEqual(g.status, "planned")
        self.assertFalse(g.data["joined_live_load"])

    def test_pass_and_fail(self):
        ep = "100.87.95.74:50052"
        self.assertEqual(
            qm.confirm_layer_assignment(2, ep, {ep: 2}).status, "pass"
        )
        self.assertEqual(
            qm.confirm_layer_assignment(2, ep, {ep: 1}).status, "fail"
        )


class DryRunHarnessTests(unittest.TestCase):
    def make_adapter(self, phone, **overrides):
        values = {
            "configuration_id": "stage-d-config",
            "health_fn": lambda: {
                "healthy": True,
                "coordinator_id": "coordinator-1",
                "model_id": "model-14b",
                "configuration_id": "stage-d-config",
            },
            "launch_fn": lambda layers: None,
            "placement_fn": lambda: {phone: 1},
            "recovery_fn": lambda reason: None,
            "rollback_fn": lambda: None,
            "model_id": "model-14b",
            "device_id": "s23-operator-id",
            "phone_endpoint": phone,
            "core_endpoints": tuple(qm.DEFAULT_CORE_RPC.split(",")),
            "temperature_fn": lambda: {
                "temperature_c": 55.0,
                "source": "SoC",
                "observed_at": "2026-12-16T10:00:00Z",
                "device_id": "s23-operator-id",
                "phone_endpoint": phone,
            },
            "screen_off_fn": lambda: {
                "screen_off_minutes": 5.0,
                "rpc_reachable": True,
                "observed_at": "2026-12-16T10:05:00Z",
                "device_id": "s23-operator-id",
                "phone_endpoint": phone,
            },
        }
        values.update(overrides)
        return qm.JoinAdapter(**values)

    def test_cli_output_with_cp1252_console(self):
        output = BytesIO()
        console = TextIOWrapper(output, encoding="cp1252", errors="strict")
        with tempfile.TemporaryDirectory() as tmp, patch("sys.stdout", console):
            rc = qm.main(["--dry-run", "--report-dir", tmp])
            console.flush()
            text = output.getvalue().decode("cp1252")

            self.assertEqual(rc, 0)
            self.assertIn(r"\u22655m", text)
            report = next(Path(tmp).glob("qualify_s23_*.md"))
            self.assertIn("≥5m", report.read_text(encoding="utf-8"))

    def test_dry_run_emits_all_gates_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = qm.QualifyConfig(
                dry_run=True,
                probe=False,
                start_layers=1,
                layers_step=1,
                max_layers=3,
                report_dir=Path(tmp),
            )
            result = qm.run_qualification(cfg, stamp="testrun")
            self.assertFalse(result["joined_live_load"])
            self.assertEqual(result["layer_plan"], [1, 2, 3])
            self.assertEqual(result["active_layers"], 1)
            ids = [g["id"] for g in result["gates"]]
            self.assertEqual(ids, list(qm.GATE_ORDER))
            by_id = {g["id"]: g for g in result["gates"]}
            self.assertEqual(by_id["individual_discovery"]["status"], "pass")
            self.assertEqual(by_id["joint_discovery_with_core"]["status"], "pass")
            self.assertEqual(by_id["layer_assignment_confirmed"]["status"], "planned")
            self.assertEqual(by_id["short"]["status"], "planned")
            self.assertEqual(by_id["long"]["status"], "planned")
            self.assertEqual(by_id["sustained_30m"]["status"], "planned")
            self.assertEqual(by_id["screen_off_note"]["status"], "note")
            self.assertEqual(by_id["disconnect_recovery_hook"]["status"], "note")
            self.assertEqual(by_id["thermal_note"]["status"], "note")
            self.assertEqual(result["capacity_vs_speed"]["verdict"], "unknown")
            self.assertIsNone(result["capacity_vs_speed"]["phone_free_mib"])
            self.assertIsNone(result["capacity_vs_speed"]["core_free_mib"])

            path = qm.write_report(result, report_dir=Path(tmp))
            self.assertTrue(path.is_file())
            self.assertTrue(path.name.startswith("qualify_s23_"))
            text = path.read_text(encoding="utf-8")
            self.assertIn("Individual discovery", text)
            self.assertIn("Capacity vs speed", text)
            self.assertIn("Joined live model load", text)

    def test_probe_path_with_mocks(self):
        phone = "100.87.95.74:50052"

        def fake_tcp(host: str, port: int, timeout_s: float) -> bool:
            return host == "100.87.95.74" and port == 50052

        def fake_list(rpc: str, timeout_s: float) -> dict:
            eps = [e.strip() for e in rpc.split(",") if e.strip()]
            return {
                "ok": True,
                "rpc": rpc,
                "devices": [
                    {
                        "id": f"RPC{i}",
                        "endpoint": ep,
                        "total_mib": 7072.0 if ep == phone else 16000.0,
                        "free_mib": 7072.0 if ep == phone else 16000.0,
                        "raw": ep,
                    }
                    for i, ep in enumerate(eps)
                ],
            }

        with tempfile.TemporaryDirectory() as tmp:
            cfg = qm.QualifyConfig(
                dry_run=False,
                probe=True,
                report_dir=Path(tmp),
                start_layers=2,
                max_layers=2,
            )
            result = qm.run_qualification(
                cfg,
                tcp_fn=fake_tcp,
                list_fn=fake_list,
                stamp="probe1",
            )
            by_id = {g["id"]: g for g in result["gates"]}
            self.assertEqual(by_id["individual_discovery"]["status"], "pass")
            self.assertEqual(by_id["joint_discovery_with_core"]["status"], "pass")
            self.assertEqual(result["active_layers"], 2)
            self.assertFalse(result["joined_live_load"])

    def test_joint_discovery_requires_all_configured_core_endpoints(self):
        phone = "100.87.95.74:50052"
        core = "127.0.0.1:50052,10.0.0.2:50053"

        def fake_list(rpc: str, timeout_s: float) -> dict:
            if rpc == phone:
                endpoints = [phone]
            else:
                endpoints = [phone, "127.0.0.1:50052"]
            return {
                "ok": True,
                "rpc": rpc,
                "devices": [
                    {"endpoint": endpoint, "free_mib": 7072.0}
                    for endpoint in endpoints
                ],
            }

        with tempfile.TemporaryDirectory() as tmp:
            cfg = qm.QualifyConfig(
                dry_run=False,
                probe=True,
                phone_host="100.87.95.74",
                phone_port=50052,
                core_rpc=core,
                report_dir=Path(tmp),
            )
            result = qm.run_qualification(
                cfg,
                tcp_fn=lambda host, port, timeout: True,
                list_fn=fake_list,
                stamp="missing-core",
            )
        gates = {gate["id"]: gate for gate in result["gates"]}
        self.assertEqual(gates["joint_discovery_with_core"]["status"], "fail")
        self.assertIn("10.0.0.2:50053", gates["joint_discovery_with_core"]["detail"])
        self.assertIsNone(result["capacity_vs_speed"]["core_free_mib"])
        self.assertIsNone(result["capacity_vs_speed"]["adds_capacity"])
        self.assertEqual(result["capacity_vs_speed"]["verdict"], "unknown")

    def test_joint_discovery_rejects_unselected_phone(self):
        phone = "100.87.95.74:50052"
        unselected = "10.0.0.9:50054"
        launch_calls: list[int] = []

        def fake_list(rpc: str, timeout_s: float) -> dict:
            endpoints = [item.strip() for item in rpc.split(",") if item.strip()]
            if rpc == qm.DEFAULT_CORE_RPC + "," + phone:
                endpoints.append(unselected)
            return {
                "ok": True,
                "devices": [{"endpoint": endpoint} for endpoint in endpoints],
            }

        cfg = qm.QualifyConfig(
            dry_run=False,
            join_load=True,
            allow_live_join=True,
            allow_configuration_changes=True,
            expected_model_id="model-14b",
            expected_configuration_id="stage-d-config",
            device_id="s23-operator-id",
            temperature_limit_c=80,
            start_layers=1,
            max_layers=1,
        )
        result = qm.run_qualification(
            cfg,
            tcp_fn=lambda host, port, timeout: True,
            list_fn=fake_list,
            join_adapter=self.make_adapter(
                phone,
                launch_fn=lambda layers: launch_calls.append(layers),
            ),
            stamp="unselected-phone",
        )
        gates = {gate["id"]: gate for gate in result["gates"]}
        self.assertEqual(gates["joint_discovery_with_core"]["status"], "fail")
        self.assertIn(unselected, gates["joint_discovery_with_core"]["detail"])
        self.assertEqual(launch_calls, [])

    def test_controlled_join_ramps_and_verifies_each_placement_with_mocks(self):
        phone = "100.87.95.74:50052"
        core = qm.DEFAULT_CORE_RPC.split(",")
        layer_state = {"count": 0}
        calls = {"launch": [], "health": 0, "placement": 0, "order": []}

        def fake_list(rpc: str, timeout_s: float) -> dict:
            endpoints = [item.strip() for item in rpc.split(",") if item.strip()]
            return {
                "ok": True,
                "devices": [
                    {"endpoint": endpoint, "free_mib": 7000.0}
                    for endpoint in endpoints
                ],
            }

        def health() -> dict:
            calls["health"] += 1
            calls["order"].append("health")
            return {
                "healthy": True,
                "coordinator_id": "coordinator-1",
                "model_id": "model-14b",
                "configuration_id": "stage-d-config",
            }

        def launch(layers: int) -> None:
            calls["launch"].append(layers)
            calls["order"].append(f"launch:{layers}")
            layer_state["count"] = layers

        def placement() -> dict[str, int]:
            calls["placement"] += 1
            calls["order"].append("placement")
            return {phone: layer_state["count"]}

        def temperature() -> dict:
            calls["order"].append("temperature")
            return {
                "temperature_c": 55.0,
                "source": "SoC",
                "observed_at": "2026-12-16T10:00:00Z",
                "device_id": "s23-operator-id",
                "phone_endpoint": phone,
            }

        def screen_off() -> dict:
            calls["order"].append("screen_off")
            return {
                "screen_off_minutes": 5,
                "rpc_reachable": True,
                "observed_at": "2026-12-16T10:05:00Z",
                "device_id": "s23-operator-id",
                "phone_endpoint": phone,
            }

        with tempfile.TemporaryDirectory() as tmp:
            cfg = qm.QualifyConfig(
                dry_run=False,
                probe=False,
                join_load=True,
                allow_live_join=True,
                allow_configuration_changes=True,
                expected_model_id="model-14b",
                expected_configuration_id="stage-d-config",
                device_id="s23-operator-id",
                temperature_limit_c=80.0,
                start_layers=1,
                layers_step=1,
                max_layers=2,
                report_dir=Path(tmp),
            )
            result = qm.run_qualification(
                cfg,
                tcp_fn=lambda host, port, timeout: host == "100.87.95.74",
                list_fn=fake_list,
                join_adapter=self.make_adapter(
                    phone,
                    health_fn=health,
                    launch_fn=launch,
                    placement_fn=placement,
                    temperature_fn=temperature,
                    screen_off_fn=screen_off,
                    recovery_fn=lambda reason: self.fail("unexpected recovery"),
                    rollback_fn=lambda: self.fail("unexpected rollback"),
                ),
                stamp="mock-join",
            )

        gates = {gate["id"]: gate for gate in result["gates"]}
        self.assertEqual(gates["controlled_join"]["status"], "pass")
        self.assertEqual(gates["layer_assignment_confirmed"]["status"], "pass")
        self.assertTrue(result["joined_live_load"])
        self.assertEqual(result["active_layers"], 2)
        self.assertEqual(calls["launch"], [1, 2])
        self.assertEqual(calls["placement"], 2)
        self.assertEqual(calls["health"], 3)
        self.assertEqual(
            calls["order"],
            [
                "health", "launch:1", "health", "placement", "temperature",
                "launch:2", "health", "placement", "temperature", "screen_off",
            ],
        )
        self.assertEqual(gates["thermal_note"]["status"], "pass")
        self.assertEqual(gates["screen_off_note"]["status"], "pass")

    def test_join_fails_closed_without_adapter_and_configuration(self):
        phone = "100.87.95.74:50052"

        def fake_list(rpc: str, timeout_s: float) -> dict:
            endpoints = [item.strip() for item in rpc.split(",") if item.strip()]
            return {
                "ok": True,
                "devices": [
                    {"endpoint": endpoint, "free_mib": 1000.0}
                    for endpoint in endpoints
                ],
            }

        cfg = qm.QualifyConfig(
            dry_run=False,
            join_load=True,
            allow_live_join=True,
            allow_configuration_changes=True,
            expected_model_id="model-14b",
            expected_configuration_id="stage-d-config",
            device_id="s23-operator-id",
            temperature_limit_c=80.0,
            report_dir=Path("."),
        )
        result = qm.run_qualification(
            cfg,
            tcp_fn=lambda host, port, timeout: True,
            list_fn=fake_list,
            stamp="no-adapter",
        )
        gates = {gate["id"]: gate for gate in result["gates"]}
        self.assertEqual(gates["controlled_join"]["status"], "fail")
        self.assertFalse(result["joined_live_load"])
        self.assertIn("launch adapter", gates["controlled_join"]["detail"])
        self.assertIn("configuration identity", gates["controlled_join"]["detail"])
        self.assertEqual(gates["layer_assignment_confirmed"]["status"], "fail")

    def test_join_rolls_back_after_unverified_placement(self):
        phone = "100.87.95.74:50052"
        calls: list[str] = []

        def fake_list(rpc: str, timeout_s: float) -> dict:
            endpoints = [item.strip() for item in rpc.split(",") if item.strip()]
            return {
                "ok": True,
                "devices": [
                    {"endpoint": endpoint, "free_mib": 1000.0}
                    for endpoint in endpoints
                ],
            }

        adapter = self.make_adapter(
            phone,
            launch_fn=lambda layers: calls.append(f"launch:{layers}"),
            placement_fn=lambda: {phone: 0},
            recovery_fn=lambda reason: calls.append("recovery"),
            rollback_fn=lambda: calls.append("rollback"),
        )
        cfg = qm.QualifyConfig(
            dry_run=False,
            join_load=True,
            allow_live_join=True,
            allow_configuration_changes=True,
            expected_model_id="model-14b",
            expected_configuration_id="stage-d-config",
            device_id="s23-operator-id",
            temperature_limit_c=80.0,
            start_layers=1,
            max_layers=1,
        )
        result = qm.run_qualification(
            cfg,
            tcp_fn=lambda host, port, timeout: True,
            list_fn=fake_list,
            join_adapter=adapter,
            stamp="rollback",
        )
        gate = next(g for g in result["gates"] if g["id"] == "controlled_join")
        self.assertEqual(gate["status"], "fail")
        self.assertFalse(result["joined_live_load"])
        self.assertEqual(calls, ["launch:1", "recovery", "rollback"])

    def test_missing_live_opt_in_prevents_adapter_operations(self):
        phone = "100.87.95.74:50052"
        calls: list[str] = []
        discovery_calls: list[str] = []

        def fake_list(rpc: str, timeout_s: float) -> dict:
            discovery_calls.append("list")
            endpoints = [item.strip() for item in rpc.split(",") if item.strip()]
            return {
                "ok": True,
                "devices": [
                    {"endpoint": endpoint, "free_mib": 1000.0}
                    for endpoint in endpoints
                ],
            }

        adapter = self.make_adapter(
            phone,
            health_fn=lambda: calls.append("health") or {},
            launch_fn=lambda layers: calls.append("launch"),
            placement_fn=lambda: calls.append("placement") or {phone: 1},
            recovery_fn=lambda reason: calls.append("recovery"),
            rollback_fn=lambda: calls.append("rollback"),
        )
        cfg = qm.QualifyConfig(
            dry_run=False,
            join_load=True,
            allow_configuration_changes=True,
            expected_model_id="model-14b",
            expected_configuration_id="stage-d-config",
            device_id="s23-operator-id",
            temperature_limit_c=80.0,
            start_layers=1,
            max_layers=1,
        )
        result = qm.run_qualification(
            cfg,
            tcp_fn=lambda host, port, timeout: discovery_calls.append("tcp") or True,
            list_fn=fake_list,
            join_adapter=adapter,
            stamp="no-live-opt-in",
        )
        gate = next(g for g in result["gates"] if g["id"] == "controlled_join")
        self.assertEqual(gate["status"], "fail")
        self.assertFalse(result["joined_live_load"])
        self.assertEqual(calls, [])
        self.assertEqual(discovery_calls, [])

    def test_disconnect_restores_without_retry_and_requires_separate_requalification(self):
        phone = "100.87.95.74:50052"
        calls: list[str] = []
        health_checks = {"count": 0}

        def health():
            health_checks["count"] += 1
            calls.append("health")
            if health_checks["count"] == 2:
                return {"healthy": False}
            return {
                "healthy": True,
                "coordinator_id": "coordinator-1",
                "model_id": "model-14b",
                "configuration_id": "stage-d-config",
            }

        adapter = self.make_adapter(
            phone,
            health_fn=health,
            launch_fn=lambda layers: calls.append(f"launch:{layers}"),
            placement_fn=lambda: calls.append("placement") or {phone: 0},
            recovery_fn=lambda reason: calls.append("recovery"),
            rollback_fn=lambda: calls.append("rollback"),
        )
        cfg = qm.QualifyConfig(
            dry_run=False,
            join_load=True,
            allow_live_join=True,
            allow_configuration_changes=True,
            expected_model_id="model-14b",
            expected_configuration_id="stage-d-config",
            device_id="s23-operator-id",
            temperature_limit_c=80,
            start_layers=1,
            max_layers=1,
        )

        def fake_list(rpc: str, timeout_s: float) -> dict:
            endpoints = [item.strip() for item in rpc.split(",") if item.strip()]
            return {
                "ok": True,
                "devices": [{"endpoint": endpoint, "free_mib": 1000} for endpoint in endpoints],
            }

        first = qm.run_qualification(
            cfg,
            tcp_fn=lambda host, port, timeout: True,
            list_fn=fake_list,
            join_adapter=adapter,
            stamp="disconnected",
        )
        first_gates = {gate["id"]: gate for gate in first["gates"]}
        self.assertFalse(first["joined_live_load"])
        self.assertEqual(first_gates["controlled_join"]["status"], "fail")
        self.assertEqual(first_gates["disconnect_recovery_hook"]["status"], "pass")
        self.assertEqual(calls, ["health", "launch:1", "health", "recovery", "rollback", "health", "placement"])
        self.assertIn("no automatic rejoin attempted", first_gates["controlled_join"]["detail"])

        requalification_calls: list[str] = []
        requalified = qm.run_qualification(
            cfg,
            tcp_fn=lambda host, port, timeout: True,
            list_fn=fake_list,
            join_adapter=self.make_adapter(
                phone,
                launch_fn=lambda layers: requalification_calls.append(f"launch:{layers}"),
                placement_fn=lambda: {phone: 1},
            ),
            stamp="requalified",
        )
        self.assertTrue(requalified["joined_live_load"])
        self.assertEqual(requalification_calls, ["launch:1"])

    def test_temperature_and_screen_off_evidence_fail_closed_and_rollback(self):
        phone = "100.87.95.74:50052"
        calls: list[str] = []
        adapter = self.make_adapter(
            phone,
            launch_fn=lambda layers: calls.append(f"launch:{layers}"),
            placement_fn=lambda: {phone: 1},
            temperature_fn=lambda: {
                "temperature_c": 85,
                "source": "SoC",
                "observed_at": "2026-12-16T10:00:00Z",
                "device_id": "s23-operator-id",
                "phone_endpoint": phone,
            },
            recovery_fn=lambda reason: calls.append("recovery"),
            rollback_fn=lambda: calls.append("rollback"),
        )
        cfg = qm.QualifyConfig(
            dry_run=False,
            join_load=True,
            allow_live_join=True,
            allow_configuration_changes=True,
            expected_model_id="model-14b",
            expected_configuration_id="stage-d-config",
            device_id="s23-operator-id",
            temperature_limit_c=80,
            start_layers=1,
            max_layers=1,
        )

        def fake_list(rpc: str, timeout_s: float) -> dict:
            endpoints = [item.strip() for item in rpc.split(",") if item.strip()]
            return {
                "ok": True,
                "devices": [{"endpoint": endpoint, "free_mib": 1000} for endpoint in endpoints],
            }

        result = qm.run_qualification(
            cfg,
            tcp_fn=lambda host, port, timeout: True,
            list_fn=fake_list,
            join_adapter=adapter,
            stamp="thermal-limit",
        )
        gates = {gate["id"]: gate for gate in result["gates"]}
        self.assertFalse(result["joined_live_load"])
        self.assertEqual(gates["thermal_note"]["status"], "fail")
        self.assertEqual(gates["screen_off_note"]["status"], "fail")
        self.assertIn("exceeds the operator limit", gates["controlled_join"]["detail"])
        self.assertEqual(calls, ["launch:1", "recovery", "rollback"])

    def test_short_screen_off_observation_rolls_back(self):
        phone = "100.87.95.74:50052"
        calls: list[str] = []
        layer_state = {"count": 0}
        adapter = self.make_adapter(
            phone,
            launch_fn=lambda layers: layer_state.update(count=layers) or calls.append("launch"),
            placement_fn=lambda: {phone: layer_state["count"]},
            rollback_fn=lambda: layer_state.update(count=0) or calls.append("rollback"),
            recovery_fn=lambda reason: calls.append("recovery"),
            screen_off_fn=lambda: {
                "screen_off_minutes": 4.9,
                "rpc_reachable": True,
                "observed_at": "2026-12-16T10:05:00Z",
                "device_id": "s23-operator-id",
                "phone_endpoint": phone,
            },
        )
        cfg = qm.QualifyConfig(
            dry_run=False,
            join_load=True,
            allow_live_join=True,
            allow_configuration_changes=True,
            expected_model_id="model-14b",
            expected_configuration_id="stage-d-config",
            device_id="s23-operator-id",
            temperature_limit_c=80,
            start_layers=1,
            max_layers=1,
        )

        def fake_list(rpc: str, timeout_s: float) -> dict:
            endpoints = [item.strip() for item in rpc.split(",") if item.strip()]
            return {
                "ok": True,
                "devices": [{"endpoint": endpoint, "free_mib": 1000} for endpoint in endpoints],
            }

        result = qm.run_qualification(
            cfg,
            tcp_fn=lambda host, port, timeout: True,
            list_fn=fake_list,
            join_adapter=adapter,
            stamp="short-screen-off",
        )
        gates = {gate["id"]: gate for gate in result["gates"]}
        self.assertFalse(result["joined_live_load"])
        self.assertEqual(gates["screen_off_note"]["status"], "fail")
        self.assertIn("at least 5 minutes", gates["controlled_join"]["detail"])
        self.assertEqual(calls, ["launch", "recovery", "rollback"])

    def test_capacity_requires_a_complete_measured_core_baseline(self):
        result = qm._valid_core_baseline(
            [
                {"endpoint": "core-a:50052", "free_mib": 1000.0},
                {"endpoint": "core-b:50053", "free_mib": None},
            ],
            {"core-a:50052", "core-b:50053"},
        )
        self.assertIsNone(result)

    def test_capacity_stays_unknown_when_a_core_metric_is_missing(self):
        phone = "100.87.95.74:50052"

        def fake_list(rpc: str, timeout_s: float) -> dict:
            endpoints = [item.strip() for item in rpc.split(",") if item.strip()]
            return {
                "ok": True,
                "devices": [
                    {
                        "endpoint": endpoint,
                        "free_mib": None if endpoint == qm.DEFAULT_CORE_RPC.split(",")[1] else 9000.0,
                    }
                    for endpoint in endpoints
                ],
            }

        cfg = qm.QualifyConfig(
            dry_run=False,
            probe=True,
            report_dir=Path("."),
        )
        result = qm.run_qualification(
            cfg,
            tcp_fn=lambda host, port, timeout: True,
            list_fn=fake_list,
            stamp="missing-core-memory",
        )
        self.assertIsNone(result["capacity_vs_speed"]["core_free_mib"])
        self.assertIsNone(result["capacity_vs_speed"]["adds_capacity"])
        self.assertEqual(result["capacity_vs_speed"]["verdict"], "unknown")

    def test_joint_discovery_fails_without_configured_core(self):
        phone = "100.87.95.74:50052"

        def fake_list(rpc: str, timeout_s: float) -> dict:
            return {
                "ok": True,
                "devices": [{"endpoint": phone, "free_mib": 7000.0}],
            }

        cfg = qm.QualifyConfig(
            dry_run=False,
            probe=True,
            core_rpc="",
            report_dir=Path("."),
        )
        result = qm.run_qualification(
            cfg,
            tcp_fn=lambda host, port, timeout: True,
            list_fn=fake_list,
            stamp="no-core",
        )
        joint = next(
            gate for gate in result["gates"]
            if gate["id"] == "joint_discovery_with_core"
        )
        self.assertEqual(joint["status"], "fail")
        self.assertIsNone(result["capacity_vs_speed"]["core_free_mib"])

    def test_join_load_cli_rejected(self):
        rc = qm.main(["--join-load", "--dry-run"])
        self.assertEqual(rc, 2)

    def test_non_s23_target_requires_an_explicit_host(self):
        rc = qm.main(["--device-label", "Galaxy S10", "--dry-run"])
        self.assertEqual(rc, 2)

    def test_cli_dry_run_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = qm.main(
                [
                    "--dry-run",
                    "--layers",
                    "1",
                    "--max-layers",
                    "2",
                    "--report-dir",
                    tmp,
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            reports = list(Path(tmp).glob("qualify_s23_*.md"))
            self.assertEqual(len(reports), 1)


class RpcProtocolTests(unittest.TestCase):
    def test_normalize_and_compatibility(self):
        self.assertEqual(qm.normalize_rpc_protocol("rpc7"), "7.0.0")
        self.assertEqual(qm.normalize_rpc_protocol("12"), "12.0.0")
        self.assertEqual(qm.normalize_rpc_protocol("v12.1.3"), "12.1.3")
        self.assertIsNone(qm.normalize_rpc_protocol(""))
        self.assertIsNone(qm.normalize_rpc_protocol("rpc7.x"))
        self.assertIsNone(qm.normalize_rpc_protocol(True))
        self.assertFalse(qm.rpc_protocol_compatible("7.0.0", "12.0.0"))
        self.assertTrue(qm.rpc_protocol_compatible("rpc12", "12.0.0"))
        self.assertTrue(qm.rpc_protocol_compatible("12.0.9", "12.0.0"))
        self.assertFalse(qm.rpc_protocol_compatible("12.1.0", "12.0.0"))
        self.assertFalse(qm.rpc_protocol_compatible("13.0.0", "12.0.0"))
        self.assertFalse(qm.rpc_protocol_compatible("bogus", "12.0.0"))

    def test_mismatch_action_is_actionable(self):
        message = qm.protocol_mismatch_action("7.0.0", "12.0.0")
        self.assertIn("7.0.0", message)
        self.assertIn("12.0.0", message)
        self.assertIn("b13501", message)
        self.assertIn("candidate-only", message)

    def test_detect_handshake_version_mismatch(self):
        text = "RPC server version mismatch: 7.0.0\nfailed to list devices\n"
        result = qm.detect_handshake_protocol_mismatch(text)
        self.assertIsNotNone(result)
        self.assertTrue(result["mismatch"])
        self.assertFalse(result["compatible"])
        self.assertEqual(result["worker_protocol"], "7.0.0")
        self.assertEqual(result["expected_protocol"], "12.0.0")
        self.assertIn("b13501", result["message"])
        self.assertIsNone(qm.detect_handshake_protocol_mismatch("RPC0: host:50052 (1 MiB, 1 MiB free)"))

    def test_detect_hello_size_and_command_mismatch(self):
        hello = (
            "HELLO request size mismatch (8 vs 12) — client needs upgrade to "
            "protocol v7.x\n"
        )
        result = qm.detect_handshake_protocol_mismatch(hello)
        self.assertIsNotNone(result)
        self.assertTrue(result["mismatch"])
        self.assertEqual(result["worker_protocol"], "7.0.0")

        command = qm.detect_handshake_protocol_mismatch("Expected HELLO command, update client\n")
        self.assertIsNotNone(command)
        self.assertTrue(command["mismatch"])
        self.assertIsNone(command["worker_protocol"])

    def test_extract_protocol_from_registration_and_mdns_shapes(self):
        registration = {
            "capabilities": {
                "rpc_protocol": "7.0.0",
                "worker_protocol_version": "7.0.0",
            }
        }
        self.assertEqual(qm.extract_worker_protocol(registration), "7.0.0")
        mdn = {"v": "rpc7", "proto": "7.0.0", "txt": {"proto": "7.0.0"}}
        self.assertEqual(qm.extract_worker_protocol(mdn), "7.0.0")
        legacy = {"txt": {"v": "rpc7"}}
        self.assertEqual(qm.extract_worker_protocol(legacy), "7.0.0")
        assessed = qm.assess_worker_protocol_metadata(registration)
        self.assertIsNotNone(assessed)
        self.assertTrue(assessed["mismatch"])
        self.assertFalse(assessed["compatible"])
        self.assertIsNone(qm.extract_worker_protocol({"name": "phone"}))

    def test_list_devices_cli_reports_actionable_protocol_mismatch(self):
        proc = SimpleNamespace(
            returncode=0,
            stdout="",
            stderr="RPC server version mismatch: 7.0.0\n",
        )
        with patch.object(qm.Path, "is_file", return_value=True), patch.object(
            qm.subprocess, "run", return_value=proc
        ):
            result = qm.list_devices_cli("llama-cli", "phone:50052", 5.0)
        self.assertFalse(result["ok"])
        self.assertIsNotNone(result["protocol_mismatch"])
        self.assertIn("b13501", result["error"])
        self.assertEqual(result["devices"], [])

    def test_run_qualification_fails_on_probe_handshake_protocol_mismatch(self):
        phone = "100.87.95.74:50052"

        def fake_list(rpc: str, timeout_s: float) -> dict:
            return {
                "ok": False,
                "rpc": rpc,
                "devices": [],
                "error": "no RPC devices parsed",
                "stdout": "RPC server version mismatch: 7.0.0\n",
            }

        with tempfile.TemporaryDirectory() as tmp:
            cfg = qm.QualifyConfig(
                dry_run=False,
                probe=True,
                report_dir=Path(tmp),
            )
            result = qm.run_qualification(
                cfg,
                tcp_fn=lambda host, port, timeout: True,
                list_fn=fake_list,
                stamp="protocol-mismatch",
            )
        gates = {gate["id"]: gate for gate in result["gates"]}
        self.assertEqual(gates["individual_discovery"]["status"], "fail")
        self.assertEqual(gates["rpc_protocol_compatibility"]["status"], "fail")
        self.assertIn("b13501", gates["rpc_protocol_compatibility"]["detail"])
        self.assertTrue(result["protocol_compatibility"]["mismatch"])
        self.assertEqual(result["protocol_compatibility"]["worker_protocol"], "7.0.0")

    def test_run_qualification_checks_registration_and_handshake_log_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            registration = Path(tmp) / "worker.json"
            registration.write_text(
                json.dumps({"capabilities": {"rpc_protocol": "7.0.0"}}),
                encoding="utf-8",
            )
            cfg = qm.QualifyConfig(
                dry_run=True,
                report_dir=Path(tmp),
                worker_registration_path=registration,
            )
            result = qm.run_qualification(cfg, stamp="registration")
            self.assertTrue(result["protocol_compatibility"]["mismatch"])
            gates = {gate["id"]: gate for gate in result["gates"]}
            self.assertEqual(gates["rpc_protocol_compatibility"]["status"], "fail")
            self.assertEqual(gates["individual_discovery"]["status"], "fail")

            matching = Path(tmp) / "worker-ok.json"
            matching.write_text(
                json.dumps({"capabilities": {"rpc_protocol": "12.0.0"}}),
                encoding="utf-8",
            )
            ok_cfg = qm.QualifyConfig(
                dry_run=True,
                report_dir=Path(tmp),
                worker_registration_path=matching,
            )
            ok_result = qm.run_qualification(ok_cfg, stamp="registration-ok")
            self.assertFalse(ok_result["protocol_compatibility"]["mismatch"])
            self.assertTrue(ok_result["protocol_compatibility"]["compatible"])
            ok_gates = {gate["id"]: gate for gate in ok_result["gates"]}
            self.assertEqual(ok_gates["rpc_protocol_compatibility"]["status"], "pass")

            log_path = Path(tmp) / "handshake.log"
            log_path.write_text("RPC server version mismatch: 7.0.0\n", encoding="utf-8")
            log_cfg = qm.QualifyConfig(
                dry_run=True,
                report_dir=Path(tmp),
                handshake_log_path=log_path,
            )
            log_result = qm.run_qualification(log_cfg, stamp="handshake-log")
            self.assertTrue(log_result["protocol_compatibility"]["mismatch"])
            log_gates = {gate["id"]: gate for gate in log_result["gates"]}
            self.assertEqual(log_gates["rpc_protocol_compatibility"]["status"], "fail")

    def test_cli_protocol_mismatch_fails_with_actionable_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            stderr = StringIO()
            stdout = StringIO()
            with patch("sys.stderr", stderr), patch("sys.stdout", stdout):
                rc = qm.main(
                    [
                        "--dry-run",
                        "--worker-protocol",
                        "rpc7",
                        "--report-dir",
                        tmp,
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("b13501", stderr.getvalue())
            report = next(Path(tmp).glob("qualify_s23_*.md"))
            self.assertIn("RPC protocol compatibility", report.read_text(encoding="utf-8"))

            stdout = StringIO()
            with patch("sys.stdout", stdout):
                rc_ok = qm.main(
                    [
                        "--dry-run",
                        "--worker-protocol",
                        "rpc12",
                        "--report-dir",
                        tmp,
                    ]
                )
            self.assertEqual(rc_ok, 0)


if __name__ == "__main__":
    unittest.main()
