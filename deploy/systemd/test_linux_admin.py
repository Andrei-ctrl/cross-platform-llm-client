from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
import os
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
ADMIN = REPO_ROOT / "deploy" / "linux" / "compute-kombinat-admin"
SUDOERS = REPO_ROOT / "deploy" / "linux" / "compute-kombinat-admin.sudoers"


def load_admin():
    loader = SourceFileLoader("compute_kombinat_admin_tested", str(ADMIN))
    spec = spec_from_loader(loader.name, loader)
    module = module_from_spec(spec)
    loader.exec_module(module)
    return module


class LinuxAdminWrapperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.admin = load_admin()

    def test_wrapper_is_isolated_python_and_has_no_shell_execution(self):
        text = ADMIN.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("#!/usr/bin/python3 -I\n"))
        self.assertNotIn("shell=True", text)
        self.assertNotIn("os.system", text)
        self.assertNotIn("eval(", text)
        self.assertNotIn("exec(", text)
        self.assertNotIn("mktemp", text)

    def test_wrapper_exposes_required_operations(self):
        text = ADMIN.read_text(encoding="utf-8")
        for command in (
            '"stage"',
            '"deploy"',
            '"publish"',
            '"rollback"',
            '"restart"',
            '"status"',
            '"health"',
            '"logs"',
            '"rpc"',
            '"config"',
            '"validate"',
            '"secure-access"',
            "compute-kombinat-rpc.service",
            "compute-kombinat-dashboard.service",
            "compute-kombinat.target",
        ):
            self.assertIn(command, text)

    def test_sudoers_is_narrow_single_command_nopasswd(self):
        text = SUDOERS.read_text(encoding="utf-8")
        lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        self.assertEqual(lines, ["cursor ALL=(root) NOPASSWD: /usr/local/sbin/compute-kombinat-admin"])
        self.assertNotIn("ALL=(ALL)", text)
        self.assertNotIn("NOPASSWD: ALL", text)

    def test_release_id_is_strict(self):
        self.admin.validate_release_id("20261219T180000Z-deadbeef")
        for bad in ("", "../release", "20261219T180000Z-DEADBEEF", "x", "20261219T180000Z-deadbeef/../x"):
            with self.assertRaises(self.admin.AdminError):
                self.admin.validate_release_id(bad)

    def test_config_allowlist_and_value_validation(self):
        self.admin.validate_env_key("COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT")
        self.admin.validate_env_key("LAN_RPC_ENDPOINTS")
        for bad in ("PATH", "LD_PRELOAD", "PYTHONPATH", "not_a_key", "COMPUTE_KOMBINAT_UNKNOWN"):
            with self.assertRaises(self.admin.AdminError):
                self.admin.validate_env_key(bad)
        self.admin.validate_env_value("192.168.1.3:50052,127.0.0.1:50053")
        self.admin.validate_env_value("")
        for bad in ("one\ntwo", "one\rtwo", "nul\x00byte", "x" * 5000):
            with self.assertRaises(self.admin.AdminError):
                self.admin.validate_env_value(bad)

    def test_secret_values_are_redacted(self):
        self.assertEqual(self.admin.redact_env_value("COMPUTE_KOMBINAT_AUTH_TOKEN", "secret"), "<redacted>")
        self.assertEqual(self.admin.redact_env_value("LAN_RPC_ENDPOINTS", "a:1,b:2"), "a:1,b:2")

    def test_staging_filter_excludes_mutable_state_and_secrets(self):
        for name in (".env", ".env.local", "benchmarks.sqlite", "benchmarks.sqlite3", "app.db", "server.pyc", "run.log", "notes.tmp"):
            self.assertTrue(self.admin.excluded_entry(name, is_dir=False), name)
        for name in ("data", "backups", "__pycache__", ".git", "logs", "node_modules"):
            self.assertTrue(self.admin.excluded_entry(name, is_dir=True), name)
        for name in ("server.py", "rpc-start.sh", "requirements.txt", "deployment_history.py"):
            self.assertFalse(self.admin.excluded_entry(name, is_dir=False), name)
        self.assertFalse(self.admin.excluded_entry("runtime", is_dir=True))

    def test_tree_validation_rejects_escapes_and_requires_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "release"
            dashboard = root / "cluster-dashboard"
            dashboard.mkdir(parents=True)
            (dashboard / "server.py").write_text("# server\n", encoding="utf-8")
            (dashboard / "rpc-start.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            self.admin._validate_tree(root, nested=True)

            # A flat backup tree (server.py at top) requires nested=False.
            flat = Path(tmp) / "backup"
            flat.mkdir()
            (flat / "server.py").write_text("# server\n", encoding="utf-8")
            (flat / "rpc-start.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            self.admin._validate_tree(flat, nested=False)

            # An absolute symlink must fail closed.
            os.symlink("/etc/passwd", dashboard / "leak")
            with self.assertRaises(self.admin.AdminError):
                self.admin._validate_tree(root, nested=True)

    def test_clean_env_drops_user_environment(self):
        from unittest import mock

        with mock.patch.dict(os.environ, {"LD_PRELOAD": "/tmp/evil.so", "PYTHONPATH": "/tmp/evil"}):
            env = self.admin.clean_env()
        self.assertEqual(env["PATH"], "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("PYTHONPATH", env)


if __name__ == "__main__":
    unittest.main()
