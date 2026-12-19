from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent


class SystemdTemplateTests(unittest.TestCase):
    def read(self, name: str) -> str:
        return (ROOT / name).read_text(encoding="utf-8")

    def test_target_orders_rpc_before_dashboard(self):
        text = self.read("compute-kombinat.target")
        self.assertIn("Requires=compute-kombinat-rpc.service compute-kombinat-dashboard.service", text)
        self.assertIn("After=network-online.target compute-kombinat-rpc.service", text)

    def test_services_are_unprivileged_and_restartable(self):
        for name in ("compute-kombinat-rpc.service", "compute-kombinat-dashboard.service"):
            text = self.read(name)
            self.assertIn("User=compute-kombinat", text)
            self.assertIn("NoNewPrivileges=true", text)
            self.assertIn("Restart=on-failure", text)
            self.assertIn("EnvironmentFile=-/etc/compute-kombinat/compute-kombinat.env", text)

    def test_services_are_owned_by_the_platform_target(self):
        dashboard = self.read("compute-kombinat-dashboard.service")
        rpc = self.read("compute-kombinat-rpc.service")
        self.assertIn("WantedBy=compute-kombinat.target", dashboard)
        self.assertIn("WantedBy=compute-kombinat.target", rpc)
        self.assertIn("BindsTo=compute-kombinat-rpc.service", dashboard)
        self.assertIn("PartOf=compute-kombinat.target", dashboard)
        self.assertIn("PartOf=compute-kombinat.target", rpc)

    def test_services_have_basic_systemd_sandboxing(self):
        for name in ("compute-kombinat-rpc.service", "compute-kombinat-dashboard.service"):
            text = self.read(name)
            self.assertIn("PrivateTmp=true", text)
            self.assertIn("ProtectSystem=full", text)
            self.assertIn("ProtectHome=true", text)
            self.assertIn("ReadWritePaths=/var/lib/compute-kombinat", text)

    def test_rpc_binding_is_configurable_via_env(self):
        wrapper = self.read("start-rpc.sh")
        env_template = self.read("compute-kombinat.env.example")
        self.assertIn('rpc_bind="${RPC_BIND:-0.0.0.0}"', wrapper)
        self.assertIn('exec "$rpc_binary" -H "$rpc_bind"', wrapper)
        self.assertIn("RPC_BIND=0.0.0.0", env_template)
        self.assertIn("RPC_PORT=50053", env_template)

    def test_rpc_wrapper_is_explicit_and_fail_closed(self):
        text = self.read("start-rpc.sh")
        self.assertIn('set -eu', text)
        self.assertIn('if [ ! -x "$rpc_binary" ]; then', text)
        self.assertIn('exec "$rpc_binary"', text)

    def test_rpc_service_has_gpu_device_access_and_versioned_fallback(self):
        unit = self.read("compute-kombinat-rpc.service")
        wrapper = (ROOT.parent.parent / "cluster-dashboard" / "rpc-start.sh").read_text(encoding="utf-8")
        self.assertIn("SupplementaryGroups=video render", unit)
        self.assertIn("ggml-rpc-server-b13501", unit)
        self.assertIn("ggml-rpc-server-b13501", wrapper)


if __name__ == "__main__":
    unittest.main()
