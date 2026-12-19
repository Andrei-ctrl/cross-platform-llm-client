from pathlib import Path
import os
import stat
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
UPDATER = REPO_ROOT / "deploy" / "linux" / "compute-kombinat-update"
SECURE_ACCESS = REPO_ROOT / "deploy" / "linux" / "configure-dashboard-secure-access"


class LinuxDeploySecurityTests(unittest.TestCase):
    def read(self, path: Path) -> str:
        return path.read_text(encoding="utf-8")

    def test_deploy_scripts_pass_shell_syntax_check(self):
        for script in (UPDATER, SECURE_ACCESS):
            result = subprocess.run(
                ["sh", "-n", str(script)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(script.read_text(encoding="utf-8").startswith("#!/bin/sh\n"))

    def test_no_tls_verification_bypass_remains(self):
        for script in (UPDATER, SECURE_ACCESS):
            text = self.read(script)
            self.assertNotIn("--insecure", text)
            self.assertNotIn("-k ", text)
            self.assertIn("--cacert", text)

    def test_updater_requires_ca_certificate_for_https_health(self):
        text = self.read(UPDATER)
        self.assertIn("compute-kombinat-ca.crt", text)
        self.assertIn('elif ! health_curl --cacert "$CA_CERT"; then', text)
        self.assertIn("refusing HTTPS health check without readable CA certificate", text)
        self.assertIn("http://127.0.0.1:*|http://localhost:*", text)
        self.assertIn("refusing health check outside loopback without verified HTTPS", text)

    def test_secure_access_health_uses_ca_and_loopback_san(self):
        text = self.read(SECURE_ACCESS)
        self.assertIn('curl --fail --silent --show-error --cacert "$CA_CERT"', text)
        self.assertIn("IP:127.0.0.1,IP:$LAN_IP,IP:$TAILSCALE_IP", text)
        self.assertIn("server_cert_valid=0", text)
        self.assertIn("IP Address:127\\.0\\.0\\.1", text)

    def test_updater_rejects_user_writable_sources_and_symlinks(self):
        text = self.read(UPDATER)
        self.assertIn('APPROVED_SOURCE_ROOT="${COMPUTE_KOMBINAT_APPROVED_SOURCE_ROOT:-/opt/compute-kombinat/releases}"', text)
        self.assertIn("refusing non-root-owned release path", text)
        self.assertIn("refusing group/world-writable release path", text)
        self.assertIn("! -uid 0", text)
        self.assertIn("-perm -002 -o -perm -020", text)
        self.assertIn("absolute symlink is not allowed in release source", text)
        self.assertIn("symlink escapes release source", text)
        self.assertIn("systemd template is missing or is a symlink", text)
        self.assertIn("refusing symlink environment file", text)
        self.assertIn("refusing symlink target directory", text)

    def test_secure_access_rejects_user_writable_updater_source(self):
        text = self.read(SECURE_ACCESS)
        self.assertIn("validate_updater_source", text)
        self.assertIn("refusing symlinked updater source", text)
        self.assertIn("updater source must resolve under approved root-owned release root", text)
        self.assertIn("refusing non-root-owned source path", text)
        self.assertIn("refusing group/world-writable source path", text)
        self.assertIn("refusing symlink TLS material", text)

    def test_updater_installs_root_owned_read_only_release_atomically(self):
        text = self.read(UPDATER)
        self.assertIn('install -d -o root -g root -m 0750 "$BACKUP_DIR"', text)
        self.assertIn("chown -R root:root", text)
        self.assertIn("install -o root -g root -m \"$file_mode\"", text)
        self.assertIn("find -P \"$target\" -type d -exec chmod 0555 {} +", text)
        self.assertIn("find -P \"$target\" -type f -exec chmod a-w {} +", text)
        self.assertIn("mktemp -d", text)
        self.assertIn("swap_staged_tree", text)
        self.assertIn("rollback", text)
        self.assertIn('install -D -o root -g root -m 0644', text)

    def test_updater_excludes_worktree_runtime_state_from_release(self):
        text = self.read(UPDATER)
        for pattern in ("data", "backups", "__pycache__", ".env", "*.sqlite", "*.log", ".git"):
            self.assertIn(pattern, text)

    def test_secure_access_restricts_firewall_and_documents_rpc_bind(self):
        text = self.read(SECURE_ACCESS)
        for rule in (
            "allow in on wlp3s0 from 192.168.1.0/24 to any port 8787 proto tcp",
            "allow in on tailscale0 from 100.64.0.0/10 to any port 8787 proto tcp",
            "deny in to any port 8787 proto tcp",
            "allow in on wlp3s0 from 192.168.1.0/24 to any port 50053 proto tcp",
            "allow in on tailscale0 from 100.64.0.0/10 to any port 50053 proto tcp",
            "deny in to any port 50053 proto tcp",
        ):
            self.assertIn(rule, text)
        self.assertIn("COMPUTE_KOMBINAT_RPC_BIND", text)
        self.assertIn("set_env RPC_BIND", text)

    def test_updater_fails_closed_when_approved_source_is_missing_or_owned_by_user(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            fake_id = fake_bin / "id"
            fake_id.write_text("#!/bin/sh\necho 0\n", encoding="utf-8")
            fake_id.chmod(fake_id.stat().st_mode | stat.S_IXUSR)
            source = tmp_path / "cluster-dashboard"
            source.mkdir()
            (source / "server.py").write_text("print('x')\n", encoding="utf-8")
            systemd = tmp_path / "deploy" / "systemd"
            systemd.mkdir(parents=True)
            env = dict(os.environ)
            env.update(
                {
                    "PATH": f"{fake_bin}:{env.get('PATH', '')}",
                    "COMPUTE_KOMBINAT_SOURCE": str(source),
                    "COMPUTE_KOMBINAT_APP_SOURCE": str(tmp_path),
                    "COMPUTE_KOMBINAT_SYSTEMD_SOURCE": str(systemd),
                    "COMPUTE_KOMBINAT_APPROVED_SOURCE_ROOT": str(tmp_path),
                    "COMPUTE_KOMBINAT_TARGET": str(tmp_path / "target"),
                    "COMPUTE_KOMBINAT_LLAMA_BUILD": str(tmp_path / "missing-llama-build"),
                    "COMPUTE_KOMBINAT_ENV_FILE": str(tmp_path / "env"),
                    "COMPUTE_KOMBINAT_HEALTH_URL": "http://127.0.0.1:8787/api/state",
                }
            )
            result = subprocess.run(
                ["sh", str(UPDATER)],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("refusing non-root-owned release path", result.stderr)
            self.assertFalse((tmp_path / "target").exists())

    def test_secure_access_refuses_untrusted_updater_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            deploy_linux = tmp_path / "deploy" / "linux"
            deploy_linux.mkdir(parents=True)
            (deploy_linux / "compute-kombinat-update").write_text(
                "#!/bin/sh\nexit 0\n", encoding="utf-8"
            )
            source = tmp_path / "cluster-dashboard"
            source.mkdir()
            (source / "server.py").write_text(
                "def validate_tls_configuration(*args):\n    return None\n",
                encoding="utf-8",
            )
            app_dir = tmp_path / "app"
            app_dir.mkdir()
            (app_dir / "server.py").write_text(
                "def validate_tls_configuration(*args):\n    return None\n",
                encoding="utf-8",
            )
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            fake_id = fake_bin / "id"
            fake_id.write_text("#!/bin/sh\necho 0\n", encoding="utf-8")
            fake_id.chmod(fake_id.stat().st_mode | stat.S_IXUSR)
            fake_avahi = fake_bin / "avahi-daemon"
            fake_avahi.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_avahi.chmod(fake_avahi.stat().st_mode | stat.S_IXUSR)
            env = dict(os.environ)
            env.update(
                {
                    "PATH": f"{fake_bin}:{env.get('PATH', '')}",
                    "COMPUTE_KOMBINAT_SOURCE": str(source),
                    "COMPUTE_KOMBINAT_APPROVED_SOURCE_ROOT": str(tmp_path),
                    "COMPUTE_KOMBINAT_APP_DIR": str(app_dir),
                    "COMPUTE_KOMBINAT_ENV_FILE": str(tmp_path / "env"),
                    "COMPUTE_KOMBINAT_TLS_DIR": str(tmp_path / "tls"),
                    "COMPUTE_KOMBINAT_TOKEN_DIR": str(tmp_path / "tokens"),
                }
            )
            result = subprocess.run(
                ["sh", str(SECURE_ACCESS)],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("refusing non-root-owned source path", result.stderr)


if __name__ == "__main__":
    unittest.main()
