import struct
import unittest

import mdns_discovery as mdns


def _packet(records):
    header = struct.pack("!HHHHHH", 0, 0x8400, 0, len(records), 0, 0)
    body = b""
    for name, rtype, rdata in records:
        body += mdns._encode_name(name)
        body += struct.pack("!HHIH", rtype, 1, 120, len(rdata))
        body += rdata
    return header + body


class MdnsDiscoveryTests(unittest.TestCase):
    def test_parse_packet_reads_ptr_srv_txt_and_a_records(self):
        records = [
            ("_privatelm._tcp.local", mdns._TYPE_PTR, mdns._encode_name("PrivateLM SM-G973F._privatelm._tcp.local")),
            (
                "PrivateLM SM-G973F._privatelm._tcp.local",
                mdns._TYPE_SRV,
                struct.pack("!HHH", 0, 0, 50052) + mdns._encode_name("Android.local"),
            ),
            (
                "PrivateLM SM-G973F._privatelm._tcp.local",
                mdns._TYPE_TXT,
                b"".join(bytes([len(item)]) + item for item in (b"v=rpc7", b"ram=4561", b"bw=20.0", b"id=worker-1", b"model=SM-G973F")),
            ),
            ("Android.local", mdns._TYPE_A, bytes([192, 168, 1, 17])),
        ]
        parsed = mdns.parse_packet(_packet(records))
        services = mdns.records_to_services(parsed)
        self.assertEqual(len(services), 1)
        service = services[0]
        self.assertEqual(service["name"], "PrivateLM SM-G973F")
        self.assertEqual(service["ip"], "192.168.1.17")
        self.assertEqual(service["port"], 50052)
        self.assertEqual(service["ram_mb"], 4561)
        self.assertEqual(service["bandwidth_gbps"], 20.0)
        self.assertEqual(service["worker_id"], "worker-1")
        self.assertIsNone(service["total_ram_mb"])

    def test_prefers_ipv4_and_keeps_missing_totals_null(self):
        records = [
            {"name": "_privatelm._tcp.local", "type": mdns._TYPE_PTR, "target": "PrivateLM Phone._privatelm._tcp.local"},
            {
                "name": "PrivateLM Phone._privatelm._tcp.local",
                "type": mdns._TYPE_SRV,
                "target": "Phone.local",
                "port": 50052,
            },
            {
                "name": "PrivateLM Phone._privatelm._tcp.local",
                "type": mdns._TYPE_TXT,
                "txt": {"ram": "3566", "total": "8192", "bw": "31.9"},
            },
            {"name": "Phone.local", "type": mdns._TYPE_AAAA, "address": "fe80::1"},
            {"name": "Phone.local", "type": mdns._TYPE_A, "address": "192.168.1.16"},
        ]
        service = mdns.records_to_services(records)[0]
        self.assertEqual(service["ip"], "192.168.1.16")
        self.assertEqual(service["ram_mb"], 3566)
        self.assertEqual(service["total_ram_mb"], 8192)

    def test_malformed_packet_is_ignored(self):
        self.assertEqual(mdns.parse_packet(b""), [])
        self.assertEqual(mdns.parse_packet(b"\x00" * 12), [])
        self.assertEqual(mdns.records_to_services([{"name": "bad", "type": mdns._TYPE_TXT}]), [])


if __name__ == "__main__":
    unittest.main()
