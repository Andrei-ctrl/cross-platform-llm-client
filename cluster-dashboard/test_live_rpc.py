import unittest
from server import merge_rpc_endpoints, parse_rpc_devices, rpc_targets, _cache, _lock

class LiveRpcPipelineTests(unittest.TestCase):
    def test_merge_keeps_only_live_endpoints(self):
        added = [
            {"endpoint": "100.87.95.74:50052"},
            {"endpoint": "100.87.95.74:50052"},
            {"endpoint": "127.0.0.1:50052"},
        ]
        self.assertEqual(
            merge_rpc_endpoints(added),
            "100.87.95.74:50052,127.0.0.1:50052",
        )

    def test_parse_rpc_devices(self):
        text = "Available devices:\n  RPC0: 100.87.95.74:50052 (7072 MiB, 7072 MiB free)\n"
        devices = parse_rpc_devices(text)
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["endpoint"], "100.87.95.74:50052")
        self.assertEqual(devices[0]["free_mib"], 7072)

    def test_rpc_targets_prefer_live_cache(self):
        with _lock:
            _cache["live"] = [{"endpoint": "100.87.95.74:50052", "name": "desktop", "mobile": False}]
            _cache["endpoints"] = "100.87.95.74:50052"
        self.assertEqual(rpc_targets(), "100.87.95.74:50052")

    def test_rpc_targets_excludes_mobile_discovery_ports(self):
        with _lock:
            _cache["live"] = [
                {"endpoint": "192.168.1.3:50052", "name": "desktop", "mobile": False},
                {"endpoint": "192.168.1.17:50052", "name": "galaxy-s10", "mobile": True},
            ]
        self.assertEqual(rpc_targets(), "192.168.1.3:50052")

if __name__ == "__main__":
    unittest.main()
