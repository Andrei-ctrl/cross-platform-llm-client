import unittest

import device_inventory as di


def make_obs(
    device_id,
    address,
    *,
    port=50052,
    transport="lan",
    source="mdns",
    observed_at=100.0,
    expires_at=200.0,
    service_name=None,
    metadata=None,
):
    return di.EndpointObservation(
        device_id=device_id,
        address=address,
        port=port,
        transport=transport,
        source=source,
        observed_at=observed_at,
        expires_at=expires_at,
        service_name=service_name,
        metadata=metadata or {},
    )


def make_sample(
    sample_id,
    device_id,
    metric,
    value,
    *,
    unit="MiB",
    method="procfs",
    source="registry",
    observed_at=100.0,
    received_at=100.0,
    expires_at=200.0,
    quality=di.QUALITY_MEASURED,
    backend_id=None,
    pool_id=None,
):
    return di.TelemetrySample(
        sample_id=sample_id,
        device_id=device_id,
        backend_id=backend_id,
        pool_id=pool_id,
        metric=metric,
        value=value,
        unit=unit,
        method=method,
        source=source,
        observed_at=observed_at,
        received_at=received_at,
        expires_at=expires_at,
        quality=quality,
    )


class IdentityAndAddressTests(unittest.TestCase):
    def test_dhcp_address_move_preserves_identity(self):
        registered = [di.RegisteredDevice(device_id="laptop", name="Laptop", authenticated=True)]
        # Both observations are unexpired and carry the same persistent device_id.
        old = make_obs(
            "laptop",
            "192.168.1.50",
            source="lan",
            observed_at=100.0,
            expires_at=220.0,
        )
        new = make_obs(
            "laptop",
            "192.168.1.77",
            source="lan",
            observed_at=150.0,
            expires_at=300.0,
        )
        merged = di.merge_observations([old, new], now=160.0, registered_devices=registered)
        self.assertEqual(list(merged.by_device), ["laptop"])
        self.assertEqual(len(merged.by_device["laptop"]), 2)
        self.assertEqual(
            di.select_endpoint(merged, device_id="laptop", service="rpc_data", now=160.0),
            "192.168.1.77:50052",
        )

        inventory = di.materialize_inventory(
            observations=[old, new],
            registered_devices=registered,
            now=160.0,
        )
        self.assertEqual([row["device_id"] for row in inventory["devices"]], ["laptop"])
        device = inventory["devices"][0]
        self.assertEqual(len(device["addresses"]), 2)
        self.assertEqual(device["endpoints"]["rpc_data"], "192.168.1.77:50052")
        self.assertEqual(device["registration"]["authenticated"], True)

        # Once the old lease observation expires it disappears while identity persists.
        later = di.materialize_inventory(
            observations=[old, new],
            registered_devices=registered,
            now=250.0,
        )
        later_device = later["devices"][0]
        self.assertEqual([row["address"] for row in later_device["addresses"]], ["192.168.1.77"])
        self.assertEqual(later_device["endpoints"]["rpc_data"], "192.168.1.77:50052")
        self.assertEqual(
            [row["reason"] for row in later["rejected"]["observations"]],
            ["expired"],
        )

    def test_duplicate_names_never_merge_devices(self):
        registered = [
            di.RegisteredDevice(device_id="phone-a", name="Phone", authenticated=True),
            di.RegisteredDevice(device_id="phone-b", name="Phone", authenticated=True),
        ]
        observations = [
            make_obs("phone-a", "192.168.1.31", service_name="Phone"),
            make_obs("phone-b", "192.168.1.32", service_name="Phone"),
            make_obs(None, "192.168.1.99", service_name="Phone"),
        ]
        merged = di.merge_observations(
            observations,
            now=150.0,
            registered_devices=registered,
        )
        self.assertEqual(sorted(merged.by_device), ["phone-a", "phone-b"])
        self.assertEqual(merged.by_device["phone-a"][0].address, "192.168.1.31")
        self.assertEqual(merged.by_device["phone-b"][0].address, "192.168.1.32")
        self.assertEqual(merged.duplicate_service_names["phone"], ("phone-a", "phone-b"))
        self.assertEqual(len(merged.unclaimed), 1)
        ambiguous = [item for item in merged.conflicts if item.kind == "ambiguous_identity"]
        self.assertTrue(ambiguous)
        self.assertEqual(ambiguous[0].reason, "ambiguous_service_name")
        self.assertEqual(ambiguous[0].device_ids, ("phone-a", "phone-b"))

        inventory = di.materialize_inventory(
            observations=observations,
            registered_devices=registered,
            now=150.0,
        )
        self.assertEqual(sorted(row["device_id"] for row in inventory["devices"]), ["phone-a", "phone-b"])
        self.assertEqual(inventory["duplicate_names"], {"Phone": ["phone-a", "phone-b"]})
        self.assertEqual(len(inventory["devices"]), 2)

    def test_conflicting_identity_and_unauthenticated_claims_are_queued(self):
        registered = [
            di.RegisteredDevice(device_id="node-a", name="Node A", authenticated=True),
            di.RegisteredDevice(device_id="node-b", name="Node B", authenticated=True),
        ]
        # Same endpoint claimed by two stable identities: queued, never merged.
        observations = [
            make_obs("node-a", "192.168.1.60", observed_at=120.0),
            make_obs("node-b", "192.168.1.60", observed_at=120.0),
        ]
        merged = di.merge_observations(observations, now=150.0, registered_devices=registered)
        self.assertEqual(merged.by_device, {})
        self.assertIsNone(
            di.select_endpoint(merged, device_id="node-a", service="rpc_data", now=150.0)
        )
        address_conflicts = [c for c in merged.conflicts if c.kind == "address_conflict"]
        self.assertTrue(address_conflicts)
        self.assertEqual(address_conflicts[0].device_ids, ("node-a", "node-b"))
        self.assertTrue(all(c.status == "pending" for c in merged.conflict_queue.pending()))

        inventory = di.materialize_inventory(
            observations=observations,
            registered_devices=registered,
            now=150.0,
        )
        self.assertEqual(
            sorted(row["device_id"] for row in inventory["devices"]),
            ["node-a", "node-b"],
        )
        self.assertTrue(all(row["addresses"] == [] for row in inventory["devices"]))
        self.assertTrue(any(c["kind"] == "address_conflict" for c in inventory["conflicts"]))

        # Hardware conflict under an existing authenticated identity is quarantined.
        hardware_registered = [
            di.RegisteredDevice(
                device_id="node-c",
                authenticated=True,
                hardware_ids={"mac": "aa:bb:cc:dd:ee:ff"},
            )
        ]
        hardware_obs = make_obs(
            "node-c",
            "192.168.1.61",
            metadata={"mac": "11:22:33:44:55:66"},
        )
        hardware_merge = di.merge_observations(
            [hardware_obs],
            now=150.0,
            registered_devices=hardware_registered,
        )
        self.assertEqual(hardware_merge.by_device, {})
        hardware_conflicts = [
            c for c in hardware_merge.conflicts if c.reason == "hardware_mismatch"
        ]
        self.assertEqual(len(hardware_conflicts), 1)
        self.assertEqual(hardware_conflicts[0].kind, "identity_conflict")

        # An unregistered mDNS claim is materialized provisionally and queued.
        rogue = make_obs("rogue-phone", "192.168.1.70", service_name="PrivateLM Phone")
        unauth_inventory = di.materialize_inventory(
            observations=[rogue],
            registered_devices=[],
            now=150.0,
        )
        rogue_row = unauth_inventory["devices"][0]
        self.assertEqual(rogue_row["device_id"], "rogue-phone")
        self.assertEqual(rogue_row["binding"], "unauthenticated")
        self.assertFalse(rogue_row["trusted"])
        self.assertTrue(
            any(
                c["kind"] == "unauthenticated_identity" and c["status"] == "pending"
                for c in unauth_inventory["conflicts"]
            )
        )

    def test_conflict_queue_can_resolve_pending_conflicts(self):
        conflict = di.IdentityConflict(
            kind="ambiguous_identity",
            reason="missing_device_id",
            observation=make_obs(None, "192.168.1.80"),
            observed_at=100.0,
        )
        queue = di.ConflictQueue([conflict])
        self.assertEqual(len(queue.pending()), 1)
        updated = queue.resolve(conflict.conflict_id, resolution="bound", device_id="phone-x")
        self.assertEqual(updated.status, "resolved")
        self.assertEqual(updated.resolved_device_id, "phone-x")
        self.assertEqual(queue.pending(), [])


class TelemetryAndResourceViewTests(unittest.TestCase):
    def test_future_dated_expired_and_invalid_values_are_rejected(self):
        now = 1000.0
        future = make_sample(
            "future",
            "phone",
            "memory_available_mib",
            4096,
            observed_at=1001.0,
            received_at=1001.0,
            expires_at=1100.0,
        )
        self.assertEqual(di.telemetry_sample_error(future, now=now), "future_dated")
        with self.assertRaises(ValueError):
            di.validate_telemetry_sample(future, now=now)

        expired = make_sample(
            "expired",
            "phone",
            "memory_available_mib",
            4096,
            observed_at=100.0,
            received_at=100.0,
            expires_at=200.0,
        )
        self.assertEqual(di.telemetry_sample_error(expired, now=now), "expired")
        with self.assertRaises(ValueError):
            di.validate_telemetry_sample(expired, now=now)

        future_receipt = make_sample(
            "future-receipt",
            "phone",
            "memory_available_mib",
            4096,
            observed_at=900.0,
            received_at=1001.0,
            expires_at=1100.0,
        )
        self.assertEqual(di.telemetry_sample_error(future_receipt, now=now), "future_dated_receipt")

        with self.assertRaises(ValueError):
            make_sample("nan", "phone", "memory_available_mib", float("nan"))
        with self.assertRaises(ValueError):
            make_sample("bool", "phone", "memory_available_mib", True)
        with self.assertRaises(ValueError):
            make_sample("negative", "phone", "memory_available_mib", -1)

        valid = make_sample(
            "valid",
            "phone",
            "memory_available_mib",
            3500,
            observed_at=950.0,
            received_at=960.0,
            expires_at=1200.0,
        )
        view = di.build_resource_view([future, expired, valid], now=now)
        self.assertEqual([row["sample_id"] for row in view["measured"]], ["valid"])
        reasons = sorted(item["reason"] for item in view["rejected"])
        self.assertEqual(reasons, ["expired", "future_dated"])

        # Future-dated observations are rejected as well.
        future_obs = make_obs(
            "laptop",
            "192.168.1.10",
            observed_at=1001.0,
            expires_at=1100.0,
        )
        merged = di.merge_observations([future_obs], now=now)
        self.assertEqual(merged.by_device, {})
        self.assertEqual(merged.rejected[0]["reason"], "future_dated")

    def test_expiry_removes_evidence_and_missing_totals_are_not_synthesized(self):
        registered = [di.RegisteredDevice(device_id="phone", name="Phone", authenticated=True)]
        observation = make_obs(
            "phone",
            "192.168.1.40",
            observed_at=100.0,
            expires_at=150.0,
        )
        inventory = di.materialize_inventory(
            observations=[observation],
            registered_devices=registered,
            now=200.0,
        )
        device = inventory["devices"][0]
        self.assertEqual(device["device_id"], "phone")
        self.assertEqual(device["addresses"], [])
        self.assertIsNone(device["endpoints"]["rpc_data"])
        self.assertIsNone(device["endpoints"]["telemetry"])
        self.assertFalse(device["freshness"]["fresh"])
        self.assertEqual(inventory["rejected"]["observations"][0]["reason"], "expired")

        # Explicit assumptions / unavailable markers stay separate from measurements.
        measured = make_sample(
            "m1",
            "phone",
            "memory_available_mib",
            3500,
            observed_at=150.0,
            received_at=151.0,
            expires_at=300.0,
        )
        policy_sample = make_sample(
            "m2",
            "phone",
            "effective_available_mib",
            3200,
            quality=di.QUALITY_POLICY_ASSUMPTION,
            observed_at=150.0,
            received_at=151.0,
            expires_at=300.0,
        )
        unavailable = make_sample(
            "m3",
            "phone",
            "memory_total_mib",
            None,
            quality=di.QUALITY_UNAVAILABLE,
            observed_at=150.0,
            received_at=151.0,
            expires_at=300.0,
        )
        view = di.build_resource_view(
            [measured, policy_sample, unavailable],
            now=200.0,
            assumptions=[
                di.ResourceAssumption(
                    device_id="phone",
                    metric="os_reserve_mib",
                    value=512,
                    unit="MiB",
                    source="policy",
                    explanation="reserved for OS",
                )
            ],
        )
        self.assertEqual([row["metric"] for row in view["measured"]], ["memory_available_mib"])
        self.assertEqual(view["measured"][0]["value"], 3500)
        self.assertNotIn("memory_total_mib", [row["metric"] for row in view["measured"]])
        assumption_metrics = {row["metric"] for row in view["assumptions"]}
        self.assertEqual(assumption_metrics, {"os_reserve_mib", "effective_available_mib"})
        self.assertTrue(all(row["quality"] == "policy_assumption" for row in view["assumptions"]))
        self.assertEqual([row["metric"] for row in view["unavailable"]], ["memory_total_mib"])
        self.assertNotIn("total", view)
        self.assertNotIn("totals", view)

    def test_materialize_rejects_expired_unknown_and_invalid_telemetry(self):
        registered = [di.RegisteredDevice(device_id="phone", authenticated=True)]
        expired = make_sample(
            "expired",
            "phone",
            "memory_available_mib",
            3500,
            observed_at=100.0,
            received_at=100.0,
            expires_at=150.0,
        )
        unknown = make_sample(
            "unknown",
            "ghost",
            "memory_available_mib",
            3500,
            observed_at=150.0,
            received_at=150.0,
            expires_at=300.0,
        )
        future = make_sample(
            "future",
            "phone",
            "memory_available_mib",
            3500,
            observed_at=250.0,
            received_at=250.0,
            expires_at=300.0,
        )
        valid = make_sample(
            "valid",
            "phone",
            "memory_available_mib",
            3600,
            observed_at=180.0,
            received_at=180.0,
            expires_at=300.0,
        )
        inventory = di.materialize_inventory(
            telemetry=[expired, unknown, future, valid],
            registered_devices=registered,
            now=200.0,
        )
        self.assertEqual(
            [row["metric"] for row in inventory["resource_view"]["measured"]],
            ["memory_available_mib"],
        )
        self.assertEqual(inventory["resource_view"]["measured"][0]["value"], 3600)
        rejected = {row["sample_id"]: row["reason"] for row in inventory["rejected"]["telemetry"]}
        self.assertEqual(
            rejected,
            {"expired": "expired", "unknown": "unknown_device", "future": "future_dated"},
        )


class TransportPolicyTests(unittest.TestCase):
    def test_rpc_data_lan_only_and_telemetry_control_fallback(self):
        registered = [
            di.RegisteredDevice(device_id="dual", authenticated=True),
            di.RegisteredDevice(device_id="tailscale-only", authenticated=True),
        ]
        observations = [
            make_obs("dual", "192.168.1.20", transport="lan", source="lan"),
            make_obs("dual", "100.64.0.5", transport="tailscale", source="tailscale"),
            make_obs(
                "tailscale-only",
                "100.64.0.6",
                transport="tailscale",
                source="tailscale",
            ),
        ]
        merged = di.merge_observations(observations, now=150.0, registered_devices=registered)
        self.assertEqual(
            di.select_endpoint(merged, device_id="dual", service="rpc_data", now=150.0),
            "192.168.1.20:50052",
        )
        self.assertEqual(
            di.select_endpoint(merged, device_id="dual", service="telemetry", now=150.0),
            "192.168.1.20:50052",
        )
        self.assertIsNone(
            di.select_endpoint(merged, device_id="tailscale-only", service="rpc_data", now=150.0)
        )
        self.assertFalse(di.transport_allowed("tailscale", "rpc_data"))
        self.assertTrue(di.transport_allowed("tailscale", "telemetry"))
        self.assertTrue(di.transport_allowed("tailscale", "control"))
        self.assertEqual(
            di.select_endpoint(
                merged,
                device_id="tailscale-only",
                service="telemetry",
                now=150.0,
            ),
            "100.64.0.6:50052",
        )
        self.assertEqual(
            di.select_endpoint(
                merged,
                device_id="tailscale-only",
                service="control",
                now=150.0,
            ),
            "100.64.0.6:50052",
        )
        self.assertEqual(
            di.select_endpoint(
                merged,
                device_id="tailscale-only",
                service="rpc_data",
                now=150.0,
                allow_tailscale_rpc=True,
            ),
            "100.64.0.6:50052",
        )
        self.assertEqual(
            di.resolve_endpoints(merged, service="rpc_data", now=150.0),
            {"dual": "192.168.1.20:50052"},
        )
        self.assertEqual(
            di.resolve_endpoints(merged, service="telemetry", now=150.0),
            {
                "dual": "192.168.1.20:50052",
                "tailscale-only": "100.64.0.6:50052",
            },
        )

        inventory = di.materialize_inventory(
            observations=observations,
            registered_devices=registered,
            now=150.0,
        )
        by_id = {row["device_id"]: row for row in inventory["devices"]}
        self.assertEqual(by_id["dual"]["endpoints"]["rpc_data"], "192.168.1.20:50052")
        self.assertEqual(by_id["dual"]["endpoints"]["telemetry"], "192.168.1.20:50052")
        self.assertIsNone(by_id["tailscale-only"]["endpoints"]["rpc_data"])
        self.assertEqual(
            by_id["tailscale-only"]["endpoints"]["telemetry"],
            "100.64.0.6:50052",
        )
        self.assertEqual(
            by_id["tailscale-only"]["endpoints"]["control"],
            "100.64.0.6:50052",
        )

    def test_observation_providers_translate_records_without_name_identity(self):
        now = 200.0
        mdns = di.observations_from_mdns(
            [
                {
                    "service_name": "PrivateLM Phone._privatelm._tcp.local",
                    "name": "PrivateLM Phone",
                    "ip": "192.168.1.88",
                    "port": 50052,
                    "worker_id": "phone-mdns",
                    "model": "SM-S911",
                    "txt": {"ram": "4096"},
                }
            ],
            now=now,
            ttl_s=60.0,
        )
        self.assertEqual(len(mdns), 1)
        self.assertEqual(mdns[0].device_id, "phone-mdns")
        self.assertEqual(mdns[0].transport, "lan")
        self.assertEqual(mdns[0].endpoint, "192.168.1.88:50052")
        self.assertFalse(mdns[0].metadata["authenticated"])

        lan = di.observations_from_lan_peers(
            [
                {
                    "device_id": "phone-lan",
                    "name": "PrivateLM Phone",
                    "ip": "192.168.1.89",
                    "os": "android",
                    "online": True,
                },
                {"name": "anonymous-lan", "ip": "192.168.1.90", "os": "android"},
            ],
            now=now,
            ttl_s=60.0,
            default_port=50052,
        )
        self.assertEqual([row.device_id for row in lan], ["phone-lan", None])
        self.assertTrue(all(row.transport == "lan" for row in lan))
        self.assertEqual(lan[0].endpoint, "192.168.1.89:50052")

        tailscale = di.observations_from_tailscale_peers(
            [
                {
                    "device_id": "phone-ts",
                    "ip": "100.64.0.9",
                    "name": "PrivateLM Phone",
                    "os": "android",
                    "online": True,
                }
            ],
            now=now,
            ttl_s=60.0,
            default_port=50052,
        )
        self.assertEqual(tailscale[0].device_id, "phone-ts")
        self.assertEqual(tailscale[0].transport, "tailscale")
        self.assertEqual(tailscale[0].endpoint, "100.64.0.9:50052")

        merged = di.merge_observations(
            mdns + lan + tailscale,
            now=now,
            registered_devices=[],
        )
        # Same advertised name across distinct IDs/unknown records must not merge.
        self.assertEqual(
            sorted(merged.by_device),
            ["phone-lan", "phone-mdns", "phone-ts"],
        )
        self.assertEqual(len(merged.unclaimed), 1)
        self.assertTrue(
            any(c.kind == "ambiguous_identity" for c in merged.conflicts)
        )


class MaterializationTests(unittest.TestCase):
    def test_shared_pool_dedupe_and_multiple_backends_per_device(self):
        registered = [
            di.RegisteredDevice(
                device_id="phone",
                authenticated=True,
                backends=(
                    {"backend_id": "cpu", "pool_id": "unified:phone", "kind": "cpu_ram"},
                    {"backend_id": "gpu", "pool_id": "unified:phone", "kind": "vram"},
                ),
                pools=({"pool_id": "unified:phone", "kind": "unified"},),
            )
        ]
        samples = [
            make_sample(
                "s-cpu",
                "phone",
                "memory_total_mib",
                8192,
                observed_at=150.0,
                received_at=150.0,
                expires_at=300.0,
                backend_id="cpu",
                pool_id="unified:phone",
            ),
            make_sample(
                "s-gpu",
                "phone",
                "memory_total_mib",
                8192,
                observed_at=150.0,
                received_at=150.0,
                expires_at=300.0,
                backend_id="gpu",
                pool_id="unified:phone",
            ),
            make_sample(
                "s-avail",
                "phone",
                "memory_available_mib",
                3000,
                observed_at=160.0,
                received_at=160.0,
                expires_at=300.0,
                backend_id="cpu",
                pool_id="unified:phone",
            ),
        ]
        inventory = di.materialize_inventory(
            telemetry=samples,
            registered_devices=registered,
            now=200.0,
        )
        self.assertEqual(len(inventory["backends"]), 2)
        self.assertEqual(
            [(row["device_id"], row["backend_id"]) for row in inventory["backends"]],
            [("phone", "cpu"), ("phone", "gpu")],
        )
        self.assertTrue(all(row["pool_id"] == "unified:phone" for row in inventory["backends"]))
        self.assertEqual(len(inventory["pools"]), 1)
        pool = inventory["pools"][0]
        self.assertEqual(pool["pool_id"], "unified:phone")
        self.assertTrue(pool["shared"])
        self.assertEqual(pool["member_count"], 2)
        self.assertEqual(pool["device_ids"], ["phone"])
        self.assertEqual(pool["backend_ids"], ["cpu", "gpu"])
        self.assertEqual(pool["kind"], "unified")
        # Shared pool metric is deduped to one value, never summed across backends.
        self.assertEqual(pool["metrics"]["memory_total_mib"]["value"], 8192)
        self.assertEqual(pool["metrics"]["memory_available_mib"]["value"], 3000)
        self.assertEqual(len(pool["metrics"]), 2)
        device = inventory["devices"][0]
        self.assertEqual(device["backends"], ["cpu", "gpu"])
        self.assertEqual(device["backend_count"], 2)
        self.assertEqual(device["pools"], ["unified:phone"])
        self.assertEqual(device["pool_count"], 1)

    def test_new_device_materialized_from_mdns_and_registry_without_config_edit(self):
        now = 200.0
        mdns_observations = di.observations_from_mdns(
            [
                {
                    "service_name": "PrivateLM NewPhone._privatelm._tcp.local",
                    "name": "PrivateLM NewPhone",
                    "ip": "192.168.1.91",
                    "port": 50052,
                    "worker_id": "new-phone",
                    "model": "Pixel",
                    "ram_mb": 4096,
                }
            ],
            now=now,
            ttl_s=60.0,
        )
        mdns_inventory = di.materialize_inventory(
            observations=mdns_observations,
            telemetry=[],
            registered_devices=[],
            now=now + 5.0,
        )
        self.assertEqual(len(mdns_inventory["devices"]), 1)
        mdns_device = mdns_inventory["devices"][0]
        self.assertEqual(mdns_device["device_id"], "new-phone")
        self.assertEqual(mdns_device["binding"], "unauthenticated")
        self.assertFalse(mdns_device["trusted"])
        self.assertEqual(mdns_device["addresses"][0]["endpoint"], "192.168.1.91:50052")
        self.assertEqual(mdns_device["endpoints"]["rpc_data"], "192.168.1.91:50052")
        self.assertEqual(mdns_device["provenance"]["observation_sources"], ["mdns"])
        self.assertTrue(mdns_device["freshness"]["fresh"])
        self.assertTrue(
            any(
                conflict["kind"] == "unauthenticated_identity"
                and conflict["device_ids"] == ["new-phone"]
                for conflict in mdns_inventory["conflicts"]
            )
        )

        registry_observations = di.observations_from_registry(
            [
                {
                    "device_id": "new-agent",
                    "name": "New Agent",
                    "platform": "linux",
                    "authenticated": True,
                    "token_hash": "secret-hash-not-for-metadata",
                    "endpoints": {
                        "lan": "192.168.1.92:50052",
                        "tailscale": "100.64.0.92:50052",
                    },
                }
            ],
            now=now,
            ttl_s=60.0,
        )
        self.assertEqual(len(registry_observations), 2)
        self.assertTrue(all("token_hash" not in item.metadata for item in registry_observations))
        registry_inventory = di.materialize_inventory(
            observations=registry_observations,
            telemetry=[],
            registered_devices=[],
            now=now + 5.0,
        )
        self.assertEqual(len(registry_inventory["devices"]), 1)
        agent = registry_inventory["devices"][0]
        self.assertEqual(agent["device_id"], "new-agent")
        self.assertEqual(agent["binding"], "authenticated")
        self.assertTrue(agent["trusted"])
        self.assertTrue(agent["authenticated"])
        self.assertEqual(agent["name"], "New Agent")
        self.assertEqual(agent["endpoints"]["rpc_data"], "192.168.1.92:50052")
        self.assertEqual(agent["endpoints"]["telemetry"], "192.168.1.92:50052")
        self.assertEqual(
            sorted(row["address"] for row in agent["addresses"]),
            ["100.64.0.92", "192.168.1.92"],
        )
        self.assertEqual(agent["provenance"]["observation_sources"], ["registry"])
        self.assertFalse(
            any(
                conflict["kind"] == "unauthenticated_identity"
                for conflict in registry_inventory["conflicts"]
            )
        )


if __name__ == "__main__":
    unittest.main()
