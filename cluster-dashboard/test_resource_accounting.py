import copy
import unittest

from memory_accounting import (
    MOBILE_CANDIDATE_REASON,
    account_endpoints,
    apply_host_memory_caps,
    cluster_capacity,
    normalize_host_memory_sample,
    partition_mobile_devices,
)


def _device(endpoint, total, free, **extra):
    row = {
        "endpoint": endpoint,
        "total_mib": total,
        "free_mib": free,
        "id": extra.pop("id", "RPC0"),
    }
    row.update(extra)
    return row


class HostMemoryCapTests(unittest.TestCase):
    def test_single_linux_cpu_pool_capped_to_os_available(self):
        rows = [
            _device(
                "10.10.0.1:50052",
                15880,
                15880,
                kind="extra-cpu",
                id="RPC0",
            )
        ]
        original = copy.deepcopy(rows)
        host_memory = {
            "linux-server": {
                "available_mib": 14271,
                "total_mib": 15880,
                "source": "proc_meminfo",
                "observed_at": 1234.5,
                "stale": False,
            }
        }
        capped, metadata = apply_host_memory_caps(
            rows,
            host_memory,
            endpoint_hosts={"10.10.0.1:50052": "linux-server"},
        )
        self.assertEqual(rows, original)
        row = capped[0]
        self.assertEqual(row["free_mib"], 14271)
        self.assertEqual(row["free_mib_raw"], 15880)
        self.assertEqual(row["total_mib"], 15880)
        self.assertEqual(row["memory_source"], "os_memory_cap")
        cap = row["memory_cap"]
        self.assertTrue(cap["applied"])
        self.assertTrue(cap["fresh"])
        self.assertTrue(cap["changed"])
        self.assertEqual(cap["reported_free_mib"], 15880)
        self.assertEqual(cap["capped_free_mib"], 14271)
        self.assertEqual(cap["host_available_mib"], 14271)
        self.assertEqual(cap["reserve_mib"], 0)
        self.assertEqual(cap["source"], "proc_meminfo")
        self.assertEqual(cap["observed_at"], 1234.5)
        host = metadata["hosts"]["linux-server"]
        self.assertTrue(host["applied"])
        self.assertTrue(host["fresh"])
        self.assertEqual(host["reported_free_mib"], 15880)
        self.assertEqual(host["capped_free_mib"], 14271)
        self.assertEqual(metadata["endpoints"]["10.10.0.1:50052|RPC0"]["capped_free_mib"], 14271)

        base = cluster_capacity(
            rows,
            online_endpoints={"10.10.0.1:50052"},
        )
        capped_summary = cluster_capacity(
            rows,
            phone_hosts=set(),
            online_endpoints={"10.10.0.1:50052"},
            host_memory=host_memory,
            endpoint_hosts={"10.10.0.1:50052": "linux-server"},
        )
        self.assertLess(capped_summary.allocatable_mib, base.allocatable_mib)
        self.assertAlmostEqual(
            base.allocatable_mib - capped_summary.allocatable_mib,
            15880 - 14271,
            places=2,
        )
        self.assertEqual(capped_summary.endpoints[0].reported_free_mib, 14271)

    def test_windows_cpu_cap_with_reserve_leaves_gpu_untouched(self):
        rows = [
            _device(
                "192.168.1.3:50052",
                2047,
                1605,
                id="RPC0",
                kind="gpu",
            ),
            _device(
                "192.168.1.3:50052",
                16000,
                16000,
                id="RPC1",
                kind="server-cpu",
            ),
        ]
        original = copy.deepcopy(rows)
        host_memory = {
            "windows-desktop": {
                "available_mib": 7000,
                "total_mib": 16384,
                "reserve_mib": 4096,
                "source": "worker_registry",
                "observed_at": 200.0,
            }
        }
        capped, metadata = apply_host_memory_caps(
            rows,
            host_memory,
            endpoint_hosts={"192.168.1.3:50052": "windows-desktop"},
        )
        self.assertEqual(rows, original)
        gpu, cpu = capped
        self.assertEqual(gpu["free_mib"], 1605)
        self.assertEqual(gpu["total_mib"], 2047)
        self.assertNotIn("memory_cap", gpu)
        self.assertNotIn("free_mib_raw", gpu)
        self.assertEqual(cpu["free_mib"], 2904)
        self.assertEqual(cpu["free_mib_raw"], 16000)
        self.assertEqual(cpu["total_mib"], 16000)
        self.assertEqual(cpu["memory_source"], "os_memory_cap")
        self.assertEqual(cpu["memory_cap"]["host_available_mib"], 7000)
        self.assertEqual(cpu["memory_cap"]["reserve_mib"], 4096)
        self.assertEqual(cpu["memory_cap"]["capped_free_mib"], 2904)
        self.assertEqual(
            metadata["hosts"]["windows-desktop"]["capped_free_mib"],
            2904,
        )

    def test_multiple_cpu_pools_same_host_share_cap_proportionally(self):
        rows = [
            _device(
                "10.0.0.2:50052",
                16000,
                3000,
                id="RPC0",
                kind="extra-cpu",
            ),
            _device(
                "10.0.0.2:50052",
                8000,
                1000,
                id="RPC1",
                kind="extra-cpu",
            ),
        ]
        original = copy.deepcopy(rows)
        capped, metadata = apply_host_memory_caps(
            rows,
            {"10.0.0.2": {"available_mib": 2500, "reserve_mib": 500}},
        )
        self.assertEqual(rows, original)
        first, second = capped
        self.assertAlmostEqual(first["free_mib"], 1500.0, places=6)
        self.assertAlmostEqual(second["free_mib"], 500.0, places=6)
        self.assertLessEqual(first["free_mib"], 3000)
        self.assertLessEqual(second["free_mib"], 1000)
        self.assertAlmostEqual(first["free_mib"] + second["free_mib"], 2000.0, places=6)
        self.assertEqual(first["free_mib_raw"], 3000)
        self.assertEqual(second["free_mib_raw"], 1000)
        self.assertEqual(first["total_mib"], 16000)
        self.assertEqual(second["total_mib"], 8000)
        self.assertEqual(first["memory_source"], "os_memory_cap")
        self.assertEqual(second["memory_source"], "os_memory_cap")
        host = metadata["hosts"]["10.0.0.2"]
        self.assertEqual(host["reported_free_mib"], 4000)
        self.assertAlmostEqual(host["capped_free_mib"], 2000.0, places=6)

    def test_stale_or_missing_sample_leaves_values_unchanged_and_marks_freshness(self):
        rows = [
            _device("10.0.0.3:50052", 16000, 16000, id="RPC0", kind="extra-cpu"),
            _device("10.0.0.4:50052", 16000, 16000, id="RPC1", kind="extra-cpu"),
        ]
        original = copy.deepcopy(rows)
        capped, metadata = apply_host_memory_caps(
            rows,
            {
                "10.0.0.3": {
                    "available_mib": 1000,
                    "source": "proc_meminfo",
                    "observed_at": 50.0,
                    "stale": True,
                }
            },
        )
        self.assertEqual(rows, original)
        stale_row, missing_row = capped
        for row in (stale_row, missing_row):
            self.assertEqual(row["free_mib"], 16000)
            self.assertEqual(row["total_mib"], 16000)
            self.assertNotIn("free_mib_raw", row)
            self.assertNotIn("memory_source", row)
            self.assertFalse(row["memory_cap"]["applied"])
            self.assertFalse(row["memory_cap"]["fresh"])
            self.assertFalse(row["memory_cap"]["changed"])
        self.assertEqual(stale_row["memory_cap"]["reason"], "stale")
        self.assertEqual(stale_row["memory_cap"]["host_available_mib"], 1000)
        self.assertEqual(stale_row["memory_cap"]["source"], "proc_meminfo")
        self.assertEqual(missing_row["memory_cap"]["reason"], "missing_sample")
        self.assertIsNone(missing_row["memory_cap"]["host_available_mib"])
        self.assertFalse(metadata["hosts"]["10.0.0.3"]["fresh"])
        self.assertFalse(metadata["hosts"]["10.0.0.3"]["applied"])
        self.assertFalse(metadata["hosts"]["10.0.0.4"]["fresh"])
        self.assertFalse(metadata["hosts"]["10.0.0.4"]["applied"])

    def test_host_memory_can_be_keyed_by_endpoint_or_device_id_with_bare_number(self):
        rows = [
            _device("10.0.0.6:50052", 16000, 7000, id="RPC0", kind="extra-cpu"),
            _device("10.0.0.7:50052", 16000, 7000, id="RPC1", kind="extra-cpu"),
        ]
        capped, _metadata = apply_host_memory_caps(
            rows,
            {
                "RPC0": 6000,
                "10.0.0.7:50052": {"available_mib": 5000},
            },
            default_reserve_mib=1000,
        )
        self.assertEqual(capped[0]["free_mib"], 5000)
        self.assertEqual(capped[1]["free_mib"], 4000)
        self.assertEqual(capped[0]["total_mib"], 16000)
        self.assertEqual(capped[1]["total_mib"], 16000)

    def test_normalize_host_memory_sample_validates_values(self):
        sample = normalize_host_memory_sample(
            {
                "available_mib": 4096,
                "total_mib": 8192,
                "reserve_mib": 512,
                "source": "agent",
                "observed_at": 10,
                "stale": False,
            }
        )
        self.assertEqual(sample["available_mib"], 4096)
        self.assertEqual(sample["reserve_mib"], 512)
        self.assertTrue(sample["fresh"])
        invalid = normalize_host_memory_sample(
            {"available_mib": True, "reserve_mib": "bad"},
            default_reserve_mib=768,
        )
        self.assertIsNone(invalid["available_mib"])
        self.assertEqual(invalid["reserve_mib"], 768)
        self.assertFalse(invalid["fresh"])


class MobileSeparationTests(unittest.TestCase):
    def test_mobile_telemetry_memory_not_counted_in_rpc_capacity(self):
        devices = [
            _device(
                "10.10.0.1:50052",
                16000,
                8000,
                id="RPC0",
                kind="extra-cpu",
                memory_source="rpc_free",
            ),
            _device(
                "100.1.1.1:50052",
                7424,
                4500,
                id="RPC0",
                kind="phone",
                memory_source="mdns_available",
                mdns={"ram_available_mib": 4500},
            ),
            _device(
                "100.1.1.2:50052",
                7424,
                4500,
                id="RPC0",
                kind="extra-cpu",
                mobile=True,
                memory_source="worker_registry",
                registry={"memory_available_mib": 4500},
            ),
        ]
        online = {"10.10.0.1:50052", "100.1.1.1:50052", "100.1.1.2:50052"}
        summary = cluster_capacity(
            devices,
            phone_hosts={"100.1.1.1"},
            online_endpoints=online,
        )
        deployable = summary.deployable_endpoints
        self.assertEqual([row.endpoint for row in deployable], ["10.10.0.1:50052"])
        self.assertEqual(summary.physical_total_mib, 16000)
        self.assertEqual(summary.reported_free_deployable_mib, 8000)
        self.assertAlmostEqual(summary.allocatable_mib, deployable[0].allocatable_mib, places=2)
        self.assertLess(summary.allocatable_mib, 8000)
        self.assertEqual(len(summary.mobile_candidates), 2)
        self.assertEqual(summary.mobile_reported_free_mib, 9000)
        by_endpoint = {row.endpoint: row for row in summary.endpoints}
        for endpoint in ("100.1.1.1:50052", "100.1.1.2:50052"):
            row = by_endpoint[endpoint]
            self.assertFalse(row.deployable)
            self.assertEqual(row.allocatable_mib, 0.0)
            self.assertEqual(row.weight_budget_mib, 0.0)
            self.assertTrue(row.mobile_candidate)
            self.assertEqual(row.excluded_reason, MOBILE_CANDIDATE_REASON)
            self.assertEqual(row.exclusion, "mobile_candidate")
        state = summary.as_dict()
        self.assertEqual(state["mobile_candidate_count"], 2)
        self.assertEqual(len(state["mobile_candidates"]), 2)
        self.assertTrue(all(not row["deployable"] for row in state["mobile_candidates"]))

        rpc_rows, mobile_rows = partition_mobile_devices(
            devices,
            phone_hosts={"100.1.1.1"},
        )
        self.assertEqual(len(rpc_rows), 1)
        self.assertEqual(len(mobile_rows), 2)

    def test_unified_mobile_pools_not_double_counted(self):
        devices = [
            _device("10.10.0.2:50052", 16000, 8000, id="RPC0", kind="extra-cpu"),
            _device("100.1.1.1:50052", 7424, 4000, id="RPC0", kind="phone"),
            _device(
                "100.1.1.1:50053",
                7424,
                4000,
                id="RPC1",
                kind="gpu",
                mobile=True,
            ),
        ]
        online = {"10.10.0.2:50052", "100.1.1.1:50052", "100.1.1.1:50053"}
        summary = cluster_capacity(
            devices,
            phone_hosts={"100.1.1.1"},
            online_endpoints=online,
        )
        self.assertEqual(len(summary.mobile_candidates), 2)
        self.assertEqual(summary.mobile_reported_free_mib, 4000)
        # All-endpoint reported free must not double-count the unified phone pool.
        self.assertEqual(summary.reported_free_mib, 12000)
        self.assertEqual(summary.reported_free_deployable_mib, 8000)
        self.assertEqual(
            {row.shared_group for row in summary.mobile_candidates},
            {"unified:100.1.1.1"},
        )
        # Phone endpoints never increase deployable/allocatable capacity.
        rpc_only = cluster_capacity(
            [devices[0]],
            online_endpoints={"10.10.0.2:50052"},
        )
        self.assertAlmostEqual(summary.allocatable_mib, rpc_only.allocatable_mib, places=2)
        self.assertEqual(summary.weight_capacity_mib, summary.allocatable_mib)
        accounts = account_endpoints(
            devices,
            phone_hosts={"100.1.1.1"},
            online_endpoints=online,
        )
        self.assertTrue(any(row.mobile_candidate and not row.deployable for row in accounts))

    def test_cluster_capacity_metadata_is_additive_and_exposes_cap_evidence(self):
        rows = [
            _device("10.10.0.3:50052", 15880, 15880, id="RPC0", kind="extra-cpu")
        ]
        summary = cluster_capacity(
            rows,
            phone_hosts=set(),
            online_endpoints={"10.10.0.3:50052"},
            kv_mib_total=64,
            model_weight_mib=5000,
            host_memory={
                "linux": {
                    "available_mib": 14271,
                    "total_mib": 15880,
                    "source": "proc_meminfo",
                    "observed_at": "2026-12-19T00:00:00Z",
                    "stale": False,
                }
            },
            endpoint_hosts={"10.10.0.3:50052": "linux"},
        )
        state = summary.as_dict()
        for key in (
            "physical_total_mib",
            "reported_free_mib",
            "reported_free_deployable_mib",
            "allocatable_mib",
            "weight_capacity_mib",
            "safety_reserve_mib",
            "kv_reserve_mib",
            "compute_buffers_mib",
            "rpc_overhead_mib",
            "endpoints",
            "excluded",
        ):
            self.assertIn(key, state)
        self.assertEqual(state["memory_sources"], {"os_memory_cap": 1})
        self.assertEqual(state["mobile_candidate_count"], 0)
        self.assertEqual(state["mobile_reported_free_mib"], 0)
        self.assertEqual(len(state["memory_cap_evidence"]), 1)
        evidence = state["memory_cap_evidence"][0]
        self.assertTrue(evidence["applied"])
        self.assertTrue(evidence["fresh"])
        self.assertEqual(evidence["reported_free_mib"], 15880)
        self.assertEqual(evidence["capped_free_mib"], 14271)
        host = state["host_memory"]["hosts"]["linux"]
        self.assertEqual(host["host_available_mib"], 14271)
        self.assertEqual(host["source"], "proc_meminfo")
        self.assertTrue(host["applied"])
        endpoint = state["endpoints"][0]
        self.assertEqual(endpoint["memory_source"], "os_memory_cap")
        self.assertEqual(endpoint["memory_observed_at"], "2026-12-19T00:00:00Z")
        self.assertIs(endpoint["memory_fresh"], True)
        self.assertTrue(endpoint["memory_cap"]["applied"])
        self.assertEqual(endpoint["memory_cap"]["capped_free_mib"], 14271)


if __name__ == "__main__":
    unittest.main()
