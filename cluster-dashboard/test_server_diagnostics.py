import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import server_diagnostics


class ServerDiagnosticsTests(unittest.TestCase):
    def test_format_command_line_quotes_spaces(self):
        line = server_diagnostics.format_command_line(
            [r"C:\bin\llama-server.exe", "-m", r"D:\models\a b.gguf"]
        )
        self.assertIn('"D:\\models\\a b.gguf"', line)

    def test_collect_env_snapshot_includes_llama_keys(self):
        with mock.patch.dict(
            "os.environ",
            {"LLAMA_DEBUG": "1", "UNRELATED": "x"},
            clear=False,
        ):
            snap = server_diagnostics.collect_env_snapshot()
        self.assertEqual(snap.get("LLAMA_DEBUG"), "1")
        self.assertNotIn("UNRELATED", snap)

    def test_llama_debug_verbose_args(self):
        with mock.patch("server_diagnostics.env", return_value="1"):
            self.assertEqual(server_diagnostics.llama_debug_verbose_args(), ["-lv", "4"])
        with mock.patch("server_diagnostics.env", return_value=""):
            self.assertEqual(server_diagnostics.llama_debug_verbose_args(), [])

    def test_runtime_flags_default_to_no_extra_arguments(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(server_diagnostics.llama_runtime_args(), [])
            self.assertEqual(
                server_diagnostics.runtime_flags_snapshot(),
                {
                    "flash_attn": None,
                    "no_warmup": False,
                    "safe_runtime": False,
                    "fit": None,
                    "tensor_split_override": None,
                },
            )

    def test_runtime_flags_accept_only_safe_values(self):
        with mock.patch.dict(
            "os.environ",
            {"LLAMA_FLASH_ATTN": "ON", "LLAMA_NO_WARMUP": "yes"},
            clear=True,
        ):
            self.assertEqual(
                server_diagnostics.llama_runtime_args(),
                ["-fa", "on", "--no-warmup"],
            )
            self.assertEqual(
                server_diagnostics.runtime_flags_snapshot(),
                {
                    "flash_attn": "on",
                    "no_warmup": True,
                    "safe_runtime": False,
                    "fit": None,
                    "tensor_split_override": None,
                },
            )

        with mock.patch.dict(
            "os.environ",
            {"LLAMA_FLASH_ATTN": "--rpc evil", "LLAMA_NO_WARMUP": "maybe"},
            clear=True,
        ):
            self.assertEqual(server_diagnostics.llama_runtime_args(), [])

    def test_safe_runtime_overrides_unit_llama_values(self):
        with mock.patch.dict(
            "os.environ",
            {
                "COMPUTE_KOMBINAT_SAFE_RUNTIME": "1",
                "LLAMA_FLASH_ATTN": "on",
                "LLAMA_NO_WARMUP": "0",
            },
            clear=True,
        ):
            self.assertEqual(
                server_diagnostics.llama_runtime_args(),
                ["-fa", "off", "--no-warmup", "--fit", "off"],
            )
            self.assertEqual(
                server_diagnostics.runtime_flags_snapshot(),
                {
                    "flash_attn": "off",
                    "no_warmup": True,
                    "safe_runtime": True,
                    "fit": "off",
                    "tensor_split_override": None,
                },
            )

    def test_safe_tensor_split_override_is_validated(self):
        with mock.patch.dict(
            "os.environ",
            {
                "COMPUTE_KOMBINAT_SAFE_RUNTIME": "1",
                "COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT": "4, 10, 4, 31",
            },
            clear=True,
        ):
            self.assertEqual(
                server_diagnostics.safe_tensor_split_override(), "4,10,4,31"
            )
        with mock.patch.dict(
            "os.environ",
            {
                "COMPUTE_KOMBINAT_SAFE_RUNTIME": "0",
                "COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT": "4,10,4,31",
            },
            clear=True,
        ):
            self.assertIsNone(server_diagnostics.safe_tensor_split_override())

    def test_begin_session_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            placement = {"ok": True, "tensor_split": "1,1"}
            workers = [{"endpoint": "10.0.0.1:50052", "id": "RPC0"}]
            cmd = ["llama-server.exe", "-m", "model.gguf"]
            with mock.patch.dict(
                os.environ,
                {
                    "COMPUTE_KOMBINAT_SAFE_RUNTIME": "0",
                    "LLAMA_FLASH_ATTN": "",
                    "LLAMA_NO_WARMUP": "0",
                    "COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT": "",
                },
                clear=False,
            ):
                session = server_diagnostics.begin_session(
                    root,
                    "stories15M",
                    cmd,
                    placement,
                    workers,
                    meta={"id": "stories15M"},
                )
            self.assertTrue((session.path / "launch_command.txt").is_file())
            self.assertTrue((session.path / "env.json").is_file())
            self.assertTrue((session.path / "workers.json").is_file())
            plan = json.loads((session.path / "placement_plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["placement"]["tensor_split"], "1,1")
            self.assertIn("runtime_flags", plan)
            self.assertEqual(plan["runtime_flags"]["no_warmup"], False)
            latest = (root / "diagnostics" / "latest.txt").read_text(encoding="utf-8").strip()
            self.assertEqual(latest, str(session.path))
            session.close_without_report()

    def test_finalize_exit_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "sess"
            session = server_diagnostics.DiagnosticsSession(session_dir)
            session.record_launch(
                ["a.exe"],
                {"ok": True},
                [],
            )
            for i in range(5):
                session.append_log_line(f"line {i}")
            report_path = session.finalize(
                1,
                [f"tail {i}" for i in range(250)],
                rpc_devices=[{"id": "RPC0"}],
                reason="test",
            )
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(data["exit_code"], 1)
            self.assertEqual(data["reason"], "test")
            self.assertEqual(len(data["log_tail"]), 200)
            self.assertEqual(data["rpc_devices"][0]["id"], "RPC0")
            self.assertIn("runtime_flags", data)
            report_path2 = session.finalize(2, [], reason="again")
            data2 = json.loads(report_path2.read_text(encoding="utf-8"))
            self.assertEqual(data2["exit_code"], 1)


if __name__ == "__main__":
    unittest.main()
