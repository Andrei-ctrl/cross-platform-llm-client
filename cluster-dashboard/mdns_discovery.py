#!/usr/bin/env python3
"""Minimal DNS-SD/mDNS discovery for PrivateLM phone workers.

The mobile apps advertise ``_privatelm._tcp.local`` with a TXT record that
contains measured free RAM (``ram`` in MiB), memory bandwidth, the worker id,
and the device model. The dashboard keeps that telemetry authoritative:
only values actually advertised by a live responder are reported, with no
synthetic totals or estimates.
"""

from __future__ import annotations

import socket
import struct
import time
from typing import Any

DEFAULT_SERVICE_TYPE = "_privatelm._tcp.local"
MDNS_GROUP = "224.0.0.251"
MDNS_PORT = 5353

_TYPE_A = 1
_TYPE_PTR = 12
_TYPE_TXT = 16
_TYPE_AAAA = 28
_TYPE_SRV = 33


def _encode_name(name: str) -> bytes:
    labels = [part for part in name.strip(".").split(".") if part]
    out = bytearray()
    for label in labels:
        raw = label.encode("utf-8")
        if len(raw) > 63:
            raise ValueError("DNS label is too long")
        out.append(len(raw))
        out.extend(raw)
    out.append(0)
    return bytes(out)


def decode_name(data: bytes, offset: int) -> tuple[str, int]:
    """Decode a DNS name, following compression pointers safely."""
    labels: list[str] = []
    end: int | None = None
    seen: set[int] = set()
    cursor = offset
    hops = 0
    while cursor < len(data):
        length = data[cursor]
        if length == 0:
            if end is None:
                end = cursor + 1
            break
        if length & 0xC0 == 0xC0:
            if cursor + 1 >= len(data):
                break
            pointer = ((length & 0x3F) << 8) | data[cursor + 1]
            if end is None:
                end = cursor + 2
            if pointer in seen or pointer >= len(data) or hops > 32:
                break
            seen.add(pointer)
            hops += 1
            cursor = pointer
            continue
        cursor += 1
        if cursor + length > len(data):
            break
        labels.append(data[cursor : cursor + length].decode("utf-8", errors="replace"))
        cursor += length
    if end is None:
        end = cursor
    return ".".join(labels), end


def _decode_txt(rdata: bytes) -> dict[str, str]:
    values: dict[str, str] = {}
    index = 0
    while index < len(rdata):
        length = rdata[index]
        index += 1
        if length == 0:
            continue
        chunk = rdata[index : index + length]
        index += length
        text = chunk.decode("utf-8", errors="replace")
        key, sep, value = text.partition("=")
        if not sep:
            continue
        key = key.strip().lower()
        if key:
            values[key] = value.strip()
    return values


def parse_packet(data: bytes) -> list[dict[str, Any]]:
    """Return resource records from one mDNS packet. Malformed tails stop."""
    if len(data) < 12:
        return []
    try:
        _ident, _flags, qdcount, ancount, nscount, arcount = struct.unpack("!HHHHHH", data[:12])
    except struct.error:
        return []
    offset = 12
    for _ in range(qdcount):
        _name, offset = decode_name(data, offset)
        offset += 4
        if offset > len(data):
            return []
    records: list[dict[str, Any]] = []
    for _ in range(ancount + nscount + arcount):
        if offset >= len(data):
            break
        name, offset = decode_name(data, offset)
        if offset + 10 > len(data):
            break
        rtype, rclass, ttl, rdlength = struct.unpack("!HHIH", data[offset : offset + 10])
        offset += 10
        rdata_start = offset
        rdata_end = offset + rdlength
        if rdata_end > len(data):
            break
        rdata = data[rdata_start:rdata_end]
        record: dict[str, Any] = {
            "name": name.rstrip("."),
            "type": rtype,
            "class": rclass & 0x7FFF,
            "ttl": ttl,
        }
        try:
            if rtype == _TYPE_PTR:
                target, _ = decode_name(data, rdata_start)
                record["target"] = target.rstrip(".")
            elif rtype == _TYPE_SRV and len(rdata) >= 6:
                _priority, _weight, port = struct.unpack("!HHH", rdata[:6])
                target, _ = decode_name(data, rdata_start + 6)
                record["target"] = target.rstrip(".")
                record["port"] = port
            elif rtype == _TYPE_TXT:
                record["txt"] = _decode_txt(rdata)
            elif rtype == _TYPE_A and len(rdata) == 4:
                record["address"] = socket.inet_ntop(socket.AF_INET, rdata)
            elif rtype == _TYPE_AAAA and len(rdata) == 16:
                record["address"] = socket.inet_ntop(socket.AF_INET6, rdata)
        except (OSError, ValueError, struct.error):
            continue
        offset = rdata_end
        records.append(record)
    return records


def _number(txt: dict[str, str], *keys: str) -> float | None:
    for key in keys:
        raw = txt.get(key)
        if raw is None or raw == "":
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value > 0 and value == value and value not in (float("inf"), float("-inf")):
            return value
    return None


def records_to_services(
    records: list[dict[str, Any]],
    *,
    source_ips: dict[str, str] | None = None,
    service_type: str = DEFAULT_SERVICE_TYPE,
) -> list[dict[str, Any]]:
    """Assemble service rows from flat DNS records."""
    service_suffix = service_type.rstrip(".").lower()
    ptr_targets: dict[str, str] = {}
    srv: dict[str, dict[str, Any]] = {}
    txt: dict[str, dict[str, str]] = {}
    hosts: dict[str, str] = {}
    hosts_ipv6: dict[str, str] = {}
    for record in records:
        name = str(record.get("name") or "").rstrip(".")
        key = name.lower()
        rtype = record.get("type")
        if rtype == _TYPE_PTR and key == service_suffix:
            target = str(record.get("target") or "").rstrip(".")
            if target:
                ptr_targets.setdefault(target.lower(), target)
        elif rtype == _TYPE_SRV and key.endswith("." + service_suffix):
            srv[key] = record
        elif rtype == _TYPE_TXT and key.endswith("." + service_suffix):
            txt[key] = dict(record.get("txt") or {})
        elif rtype == _TYPE_A and record.get("address"):
            hosts.setdefault(key, str(record["address"]))
        elif rtype == _TYPE_AAAA and record.get("address"):
            hosts_ipv6.setdefault(key, str(record["address"]))

    instance_keys = set(ptr_targets) | set(srv) | set(txt)
    services: list[dict[str, Any]] = []
    for key in sorted(instance_keys):
        if not key.endswith("." + service_suffix):
            continue
        srv_record = srv.get(key) or {}
        host = str(srv_record.get("target") or "").rstrip(".")
        txt_values = txt.get(key) or {}
        source = source_ips or {}
        ip = (
            hosts.get(host.lower())
            or source.get(host.lower())
            or source.get(key)
            or hosts_ipv6.get(host.lower())
        )
        if not ip:
            continue
        display_instance = ptr_targets.get(key) or str(srv_record.get("name") or key)
        short_name = display_instance[: -(len(service_type.rstrip(".")) + 1)] if display_instance.lower().endswith("." + service_suffix) else display_instance
        ram_mb = _number(txt_values, "ram", "availableram", "available_ram", "memory_available_mib")
        total_mb = _number(txt_values, "total", "ramtotal", "total_ram", "memory_total_mib")
        bandwidth = _number(txt_values, "bw", "bandwidth")
        services.append(
            {
                "service_name": display_instance,
                "name": short_name or display_instance,
                "host": host,
                "ip": ip,
                "port": int(srv_record.get("port") or 0) or None,
                "worker_id": txt_values.get("id") or None,
                "model": txt_values.get("model") or None,
                "version": txt_values.get("v") or None,
                "bandwidth_gbps": bandwidth,
                "ram_mb": int(ram_mb) if ram_mb is not None else None,
                "total_ram_mb": int(total_mb) if total_mb is not None else None,
                "txt": txt_values,
            }
        )
    return services


def discover_privatelm_services(
    *,
    service_type: str = DEFAULT_SERVICE_TYPE,
    timeout: float = 1.2,
) -> list[dict[str, Any]]:
    """Browse ``_privatelm._tcp.local`` and return measured worker metadata."""
    try:
        question = _encode_name(service_type) + struct.pack("!HH", _TYPE_PTR, 0x8001)
        packet = struct.pack("!HHHHHH", 0, 0, 1, 0, 0, 0) + question
    except ValueError:
        return []

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    records: list[dict[str, Any]] = []
    source_ips: dict[str, str] = {}
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        try:
            sock.bind(("", MDNS_PORT))
        except OSError:
            sock.bind(("", 0))
        try:
            sock.setsockopt(
                socket.IPPROTO_IP,
                socket.IP_ADD_MEMBERSHIP,
                socket.inet_aton(MDNS_GROUP) + socket.inet_aton("0.0.0.0"),
            )
        except OSError:
            # Fallback socket mode still sends a QU query; a failed multicast
            # membership must not discard the whole discovery round.
            pass
        sock.sendto(packet, (MDNS_GROUP, MDNS_PORT))
        started = time.monotonic()
        next_query = started + 0.45
        while True:
            elapsed = time.monotonic() - started
            remaining = timeout - elapsed
            if remaining <= 0:
                break
            if elapsed >= next_query - started:
                try:
                    sock.sendto(packet, (MDNS_GROUP, MDNS_PORT))
                except OSError:
                    pass
                next_query = started + timeout + 1.0
            sock.settimeout(min(0.25, remaining))
            try:
                data, address = sock.recvfrom(9000)
            except socket.timeout:
                continue
            except OSError:
                break
            parsed = parse_packet(data)
            if not parsed:
                continue
            records.extend(parsed)
            sender = str(address[0])
            for record in parsed:
                name = str(record.get("name") or "").rstrip(".").lower()
                if name:
                    source_ips.setdefault(name, sender)
                target = str(record.get("target") or "").rstrip(".").lower()
                if name.endswith("." + service_type.rstrip(".").lower()):
                    source_ips.setdefault(name, sender)
                if target and name.endswith("." + service_type.rstrip(".").lower()):
                    source_ips.setdefault(target, sender)
    except OSError:
        return []
    finally:
        sock.close()
    return records_to_services(records, source_ips=source_ips, service_type=service_type)
