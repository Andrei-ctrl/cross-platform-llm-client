#!/usr/bin/env python3
"""Explicit memory accounting for Compute Kombinat cluster capacity.

Distinguishes physical totals, reported free, and allocatable weight budget
after safety / KV / RPC / compute reserves. Unified phone RAM is not summed
twice across backends on the same host.

Deployable capacity counts only online RPC workers; endpoints marked offline
or HANDSHAKE_FAILED are excluded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from layer_split import (
    COMPUTE_BUFFER_MIB,
    RPC_OVERHEAD_MIB,
    BackendBudget,
    build_budgets,
    classify,
    device_uid,
    safety_margin_mib,
    usable_mib,
)

HANDSHAKE_FAILED = "HANDSHAKE_FAILED"
OFFLINE_REASON = "RPC worker offline"

ExclusionKind = Literal[
    "offline",
    "handshake_failed",
    "no_usable_memory",
    "shared_pool_exhausted",
    "mobile_candidate",
    "",
]

# RPC pools backed by host system RAM. GPU/VRAM pools and unified mobile pools
# must never be capped by a host-memory sample.
CPU_HOST_POOL_KINDS = frozenset({"server-cpu", "pc-cpu", "cpu", "extra-cpu"})
MOBILE_UNIFIED_KINDS = frozenset({"phone", "unified"})
MOBILE_CANDIDATE_REASON = "Mobile candidate telemetry; not an RPC deployable worker"

# Mobile ggml-rpc backends often advertise the full Vulkan/Metal/CPU heap as
# both total and free. PrivateLM's UI uses OS available RAM (Android
# MemAvailable / ActivityManager, iOS os_proc_available ∩ Metal working set),
# which is substantially lower. When free≈total, estimate that usable pool.
_MOBILE_FREE_INFLATED_RATIO = 0.90
# Android: OS + services typically keep ~2.8–3.2 GiB off the table even when
# "idle". Empirically matches PrivateLM MemAvailable on S10 (~4.4 of 7.3) and
# S23 (~4.0 of 6.9).
ANDROID_SYSTEM_RESERVE_MIB = 3000
# iOS: Metal heap free≈total; PrivateLM usableMemoryMb ≈ ~72% of that heap
# (min of process available and recommendedMaxWorkingSetSize).
IOS_USABLE_HEAP_FRACTION = 0.725


def _host_of(endpoint: str) -> str:
    return endpoint.rsplit(":", 1)[0] if endpoint else ""


def _is_ios(os_name: str | None) -> bool:
    kind = (os_name or "").lower()
    return kind in {"ios", "iphone", "ipad", "ipados"} or "ios" in kind


def _is_android(os_name: str | None) -> bool:
    kind = (os_name or "").lower()
    return kind == "android" or "android" in kind


def mobile_free_looks_inflated(total_mib: int, free_mib: int) -> bool:
    """True when RPC free is essentially the whole heap (not OS MemAvailable)."""
    if total_mib <= 0 or free_mib <= 0:
        return False
    return free_mib >= int(total_mib * _MOBILE_FREE_INFLATED_RATIO)


def estimate_mobile_available_mib(
    total_mib: int,
    free_mib: int,
    os_name: str | None = None,
) -> int:
    """Map RPC-reported mobile heap memory to PrivateLM-style available MiB.

    Trusts free_mib when it already looks like real headroom. Otherwise
    estimates from total using platform heuristics aligned with the app UI.
    """
    total = max(0, int(total_mib))
    free = max(0, int(free_mib))
    if total <= 0:
        return free
    if not mobile_free_looks_inflated(total, free):
        return free

    if _is_ios(os_name):
        estimated = int(total * IOS_USABLE_HEAP_FRACTION)
    elif _is_android(os_name) or not os_name:
        # Default mobile path is Android-like unified RAM when OS unknown.
        estimated = max(0, total - ANDROID_SYSTEM_RESERVE_MIB)
        low = int(total * 0.45)
        high = int(total * 0.70)
        estimated = min(high, max(low, estimated))
    else:
        estimated = int(total * 0.60)

    # Never invent more free than RPC claimed, and never exceed total.
    return max(0, min(free, total, estimated))


def correct_mobile_device_memory(
    devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    endpoint_os: dict[str, str] | None = None,
) -> list[dict]:
    """Rewrite free_mib on mobile RPC rows when the heap is advertised as free.

    Preserves original free as free_mib_raw. Non-mobile endpoints unchanged.
    """
    hosts = {h for h in (phone_hosts or set()) if h}
    os_by_ep = dict(endpoint_os or {})
    out: list[dict] = []
    for dev in devices:
        row = dict(dev)
        endpoint = str(row.get("endpoint") or "")
        host = _host_of(endpoint)
        os_name = os_by_ep.get(endpoint) or os_by_ep.get(host) or ""
        is_phone = bool(hosts and host in hosts) or _is_ios(os_name) or _is_android(os_name)
        if not is_phone:
            row.setdefault("memory_source", "rpc_free")
            out.append(row)
            continue
        total = int(row.get("total_mib") or 0)
        free = int(row.get("free_mib") or 0)
        corrected = estimate_mobile_available_mib(total, free, os_name or None)
        if corrected != free:
            row["free_mib_raw"] = free
            row["free_mib"] = corrected
            row["memory_source"] = "estimated_available"
        else:
            row["memory_source"] = "rpc_free"
        out.append(row)
    return out


def endpoint_handshake_failed(dev: dict, handshake_failed: set[str] | None = None) -> bool:
    """True when RPC probing reported a bad handshake for this endpoint."""
    endpoint = str(dev.get("endpoint") or "")
    if handshake_failed and endpoint in handshake_failed:
        return True
    status = str(dev.get("rpc_status") or dev.get("rpc_probe") or dev.get("status") or "")
    upper = status.upper()
    return upper == HANDSHAKE_FAILED or "HANDSHAKE_FAILED" in upper


def endpoint_worker_online(
    dev: dict,
    online_endpoints: set[str] | None,
) -> bool:
    if dev.get("online") is False or dev.get("worker") == "down":
        return False
    if online_endpoints is None:
        return True
    endpoint = str(dev.get("endpoint") or "")
    host = _host_of(endpoint)
    online_hosts = {_host_of(e) for e in online_endpoints}
    return endpoint in online_endpoints or (bool(host) and host in online_hosts)


def infer_handshake_failed_endpoints(
    configured_endpoints: list[str] | set[str],
    rpc_devices: list[dict],
    *,
    online_endpoints: set[str] | None,
) -> set[str]:
    """Configured workers that are 'up' but missing from a successful --list-devices."""
    seen = {str(d.get("endpoint") or "") for d in rpc_devices if d.get("endpoint")}
    failed: set[str] = set()
    for endpoint in configured_endpoints:
        ep = endpoint.strip()
        if not ep or ep in seen:
            continue
        if not endpoint_worker_online({"endpoint": ep}, online_endpoints):
            continue
        failed.add(ep)
    return failed


def _exclusion_kind(reason: str) -> ExclusionKind:
    if not reason:
        return ""
    if HANDSHAKE_FAILED in reason.upper():
        return "handshake_failed"
    if reason == OFFLINE_REASON:
        return "offline"
    if reason == MOBILE_CANDIDATE_REASON:
        return "mobile_candidate"
    if "usable memory" in reason.lower():
        return "no_usable_memory"
    if "shared" in reason.lower():
        return "shared_pool_exhausted"
    return ""


def _as_number(value: Any) -> int | float | None:
    """Return a finite non-negative number, or None for invalid input."""
    if isinstance(value, bool) or value is None:
        return None
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    if isinstance(value, int):
        return value
    return int(number) if number.is_integer() else number


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on", "stale"}
    return bool(value)


def _clean_mib(value: float, *, original: int | float | None = None) -> int | float:
    if original is not None and isinstance(original, int) and math.isclose(value, original, abs_tol=1e-9):
        return original
    if math.isclose(value, round(value), abs_tol=1e-9):
        return int(round(value))
    return round(float(value), 6)


def normalize_host_memory_sample(
    value: Mapping[str, Any] | int | float | None,
    *,
    default_reserve_mib: float = 0.0,
) -> dict[str, Any]:
    """Normalize one host memory sample into a pure, JSON-friendly mapping.

    Accepts either a bare available-MiB number or a mapping with optional
    available_mib, total_mib, reserve_mib, source, observed_at and stale.
    Invalid/negative/non-finite numbers are treated as unknown. Missing
    reserve_mib falls back to ``default_reserve_mib``.
    """
    default_reserve = _as_number(default_reserve_mib)
    if default_reserve is None:
        default_reserve = 0
    if isinstance(value, Mapping):
        present = True
        def pick(*keys: str) -> Any:
            for key in keys:
                if key in value and value.get(key) is not None:
                    return value.get(key)
            return None
        available = _as_number(
            pick(
                "available_mib",
                "memory_available_mib",
                "available_ram_mib",
                "ram_available_mib",
            )
        )
        total = _as_number(
            pick("total_mib", "memory_total_mib", "total_ram_mib", "ram_total_mib")
        )
        reserve_raw = pick("reserve_mib", "memory_reserve_mib", "reserve_ram_mib")
        reserve = _as_number(reserve_raw)
        if reserve is None:
            reserve = default_reserve
        stale = _as_bool(value.get("stale")) if "stale" in value else False
        source_raw = value.get("source")
        source = str(source_raw).strip() if source_raw not in (None, "") else None
        observed_at = value.get("observed_at")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        available = _as_number(value)
        present = available is not None
        total = None
        reserve = default_reserve
        stale = False
        source = None
        observed_at = None
    else:
        available = None
        present = False
        total = None
        reserve = default_reserve
        stale = False
        source = None
        observed_at = None
    fresh = bool(present and not stale and available is not None)
    return {
        "available_mib": available,
        "total_mib": total,
        "reserve_mib": reserve,
        "source": source,
        "observed_at": observed_at,
        "stale": bool(stale),
        "fresh": fresh,
        "present": bool(present),
    }


def normalize_host_memory_samples(
    host_memory: Mapping[str, Any] | None,
    *,
    default_reserve_mib: float = 0.0,
) -> dict[str, dict[str, Any]]:
    """Normalize a host_memory mapping keyed by host, endpoint or device id."""
    samples: dict[str, dict[str, Any]] = {}
    if not isinstance(host_memory, Mapping):
        return samples
    for raw_key, raw_sample in host_memory.items():
        key = str(raw_key or "").strip()
        if not key:
            continue
        samples[key] = normalize_host_memory_sample(
            raw_sample,
            default_reserve_mib=default_reserve_mib,
        )
    return samples


def resolve_device_host(
    dev: Mapping[str, Any],
    endpoint_hosts: Mapping[str, str] | None = None,
) -> str:
    """Resolve the physical host for a device row.

    ``endpoint_hosts`` may map a full endpoint, device id or raw host to a
    physical host id.
    """
    endpoint = str(dev.get("endpoint") or "")
    raw_host = _host_of(endpoint)
    dev_id = str(dev.get("id") or dev.get("device_id") or "")
    if isinstance(endpoint_hosts, Mapping):
        for key in (endpoint, dev_id, raw_host):
            if key and key in endpoint_hosts and str(endpoint_hosts.get(key) or "").strip():
                return str(endpoint_hosts[key]).strip()
    for key in ("physical_host", "host"):
        value = str(dev.get(key) or "").strip()
        if value:
            return value
    return raw_host


def is_mobile_device(
    dev: Mapping[str, Any],
    *,
    phone_hosts: set[str] | None = None,
    endpoint_hosts: Mapping[str, str] | None = None,
) -> bool:
    """True for phone/unified-memory candidate rows (never RPC deployable)."""
    if _as_bool(dev.get("mobile")) or _as_bool(dev.get("is_phone")) or _as_bool(dev.get("phone")):
        return True
    kind = str(dev.get("kind") or "").strip().lower()
    if kind in MOBILE_UNIFIED_KINDS:
        return True
    endpoint = str(dev.get("endpoint") or "")
    raw_host = _host_of(endpoint)
    resolved_host = resolve_device_host(dev, endpoint_hosts)
    phones = {str(host) for host in (phone_hosts or set()) if host}
    if raw_host in phones or (resolved_host and resolved_host in phones):
        return True
    os_name = str(dev.get("os") or dev.get("platform") or "")
    if os_name and (_is_ios(os_name) or _is_android(os_name)):
        return True
    return False


def partition_mobile_devices(
    devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    endpoint_hosts: Mapping[str, str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Split rows into (RPC capacity rows, mobile candidate telemetry rows)."""
    rpc_rows: list[dict] = []
    mobile_rows: list[dict] = []
    for dev in devices:
        row = dict(dev)
        if is_mobile_device(row, phone_hosts=phone_hosts, endpoint_hosts=endpoint_hosts):
            mobile_rows.append(row)
        else:
            rpc_rows.append(row)
    return rpc_rows, mobile_rows


def _infer_device_kind(
    dev: Mapping[str, Any],
    *,
    mobile: bool,
    phone_hosts: set[str] | None = None,
) -> str:
    kind = str(dev.get("kind") or "").strip().lower()
    if kind:
        return kind
    if mobile:
        return "phone"
    total = _as_number(dev.get("total_mib")) or 0
    endpoint = str(dev.get("endpoint") or "")
    try:
        inferred, _ = classify(endpoint, int(total), 0, phone_hosts)
        return inferred
    except Exception:  # noqa: BLE001 - classification fallback only
        return "cpu"


def _host_memory_candidates(
    dev: Mapping[str, Any],
    host: str,
    endpoint_hosts: Mapping[str, str] | None,
) -> list[str]:
    endpoint = str(dev.get("endpoint") or "")
    raw_host = _host_of(endpoint)
    candidates: list[str] = []
    for value in (
        endpoint,
        dev.get("id"),
        dev.get("device_id"),
        host,
        raw_host,
        dev.get("physical_host"),
        dev.get("host"),
    ):
        text = str(value or "").strip()
        if text and text not in candidates:
            candidates.append(text)
    if isinstance(endpoint_hosts, Mapping):
        mapped = endpoint_hosts.get(endpoint)
        if mapped:
            text = str(mapped).strip()
            if text and text not in candidates:
                candidates.append(text)
    return candidates


def _distribute_cap(pool_frees: list[float], cap_limit: float) -> list[float]:
    total = sum(pool_frees)
    if total <= 0 or cap_limit <= 0:
        return [0.0 for _ in pool_frees]
    if cap_limit >= total:
        return list(pool_frees)
    allocations = [
        min(free, free * cap_limit / total) if free > 0 else 0.0
        for free in pool_frees
    ]
    over = sum(allocations) - cap_limit
    if over > 0:
        largest = max(range(len(allocations)), key=lambda index: allocations[index])
        allocations[largest] = max(0.0, allocations[largest] - over)
    return allocations


def apply_host_memory_caps(
    devices: list[dict],
    host_memory: Mapping[str, Mapping[str, Any] | int | float] | None,
    *,
    endpoint_hosts: Mapping[str, str] | None = None,
    default_reserve_mib: float = 0.0,
    phone_hosts: set[str] | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """Cap host-RAM RPC pools using OS/agent memory samples.

    For each physical host, only CPU/host-RAM pools (server-cpu, pc-cpu, cpu,
    extra-cpu) are capped so their combined ``free_mib`` does not exceed
    ``max(0, available_mib - reserve_mib)``. Multiple CPU pools on one host
    share the cap proportionally to their reported ``free_mib``. GPU/VRAM and
    mobile unified pools are never capped by system RAM. ``total_mib`` is
    never rewritten and input rows are never mutated.

    Stale or missing samples leave numeric values unchanged and attach
    ``memory_cap`` metadata with ``applied=False`` and freshness evidence.
    Returns ``(rows, metadata)`` where metadata has normalized ``samples``,
    per-``hosts`` cap evidence and per-``endpoints`` cap metadata.
    """
    normalized = normalize_host_memory_samples(
        host_memory,
        default_reserve_mib=default_reserve_mib,
    )
    exact_lookup = dict(normalized)
    casefold_lookup: dict[str, dict[str, Any]] = {}
    for key, sample in normalized.items():
        casefold_lookup.setdefault(key.casefold(), sample)

    default_reserve = _as_number(default_reserve_mib)
    if default_reserve is None:
        default_reserve = 0
    out: list[dict] = [dict(dev) for dev in devices]
    metadata: dict[str, Any] = {
        "samples": {key: dict(sample) for key, sample in normalized.items()},
        "hosts": {},
        "endpoints": {},
    }
    groups: dict[str, list[int]] = {}
    keys_by_index: dict[int, list[str]] = {}

    for index, row in enumerate(out):
        endpoint = str(row.get("endpoint") or "")
        host = resolve_device_host(row, endpoint_hosts)
        mobile = is_mobile_device(
            row,
            phone_hosts=phone_hosts,
            endpoint_hosts=endpoint_hosts,
        )
        kind = _infer_device_kind(row, mobile=mobile, phone_hosts=phone_hosts)
        if mobile or kind not in CPU_HOST_POOL_KINDS:
            continue
        host_key = host or _host_of(endpoint)
        groups.setdefault(host_key, []).append(index)
        keys_by_index[index] = _host_memory_candidates(row, host_key, endpoint_hosts)

    def find_sample(indices: list[int]) -> dict[str, Any] | None:
        candidates: list[str] = []
        for index in indices:
            for candidate in keys_by_index.get(index, []):
                if candidate not in candidates:
                    candidates.append(candidate)
        for candidate in candidates:
            if candidate in exact_lookup:
                return exact_lookup[candidate]
        for candidate in candidates:
            hit = casefold_lookup.get(candidate.casefold())
            if hit is not None:
                return hit
        return None

    for host_key, indices in groups.items():
        sample = find_sample(indices)
        sample_present = sample is not None
        if sample is None:
            sample_info: dict[str, Any] = {
                "available_mib": None,
                "total_mib": None,
                "reserve_mib": default_reserve,
                "source": None,
                "observed_at": None,
                "stale": False,
                "fresh": False,
                "present": False,
            }
        else:
            sample_info = sample
        available = sample_info.get("available_mib")
        reserve = sample_info.get("reserve_mib")
        if reserve is None:
            reserve = default_reserve
        stale = bool(sample_info.get("stale"))
        fresh = bool(sample_info.get("fresh"))
        reported_values: list[int | float] = []
        weight_values: list[float] = []
        for index in indices:
            raw_free = _as_number(out[index].get("free_mib"))
            reported = raw_free if raw_free is not None else 0
            reported_values.append(reported)
            weight_values.append(max(0.0, float(reported)))

        cap_limit: int | float | None = None
        if fresh and available is not None:
            cap_limit = _clean_mib(max(0.0, float(available) - float(reserve)))
            applied = True
            reason = "applied"
            allocations = _distribute_cap(weight_values, float(cap_limit))
        else:
            applied = False
            if not sample_present:
                reason = "missing_sample"
            elif stale:
                reason = "stale"
            else:
                reason = "missing_available"
            allocations = list(weight_values)

        capped_values: list[int | float] = []
        any_changed = False
        for position, index in enumerate(indices):
            row = out[index]
            reported = reported_values[position]
            capped = _clean_mib(allocations[position], original=reported)
            if capped > reported:
                capped = reported
            changed = bool(applied and capped < reported - 1e-9)
            if changed:
                any_changed = True
            capped_values.append(capped)
            cap_meta = {
                "applied": applied,
                "fresh": fresh,
                "changed": changed,
                "reason": reason,
                "host": host_key,
                "reported_free_mib": reported,
                "capped_free_mib": capped,
                "host_available_mib": available,
                "reserve_mib": reserve,
                "source": sample_info.get("source"),
                "observed_at": sample_info.get("observed_at"),
            }
            row["memory_cap"] = dict(cap_meta)
            if changed:
                if "free_mib_raw" not in row:
                    row["free_mib_raw"] = reported
                row["free_mib"] = capped
                row["memory_source"] = "os_memory_cap"
            uid = device_uid(row)
            metadata["endpoints"][uid] = {
                "endpoint": str(row.get("endpoint") or ""),
                **dict(cap_meta),
            }

        host_entry = {
            "host": host_key,
            "endpoints": [
                device_uid(out[index]) for index in indices
            ],
            "reported_free_mib": sum(reported_values),
            "capped_free_mib": sum(capped_values),
            "host_available_mib": available,
            "reserve_mib": reserve,
            "cap_limit_mib": cap_limit,
            "source": sample_info.get("source"),
            "observed_at": sample_info.get("observed_at"),
            "present": sample_present,
            "stale": stale,
            "fresh": fresh,
            "applied": applied,
            "changed": any_changed,
            "reason": reason,
        }
        metadata["hosts"][host_key] = host_entry

    return out, metadata


@dataclass
class ReserveBreakdown:
    safety_reserve_mib: float
    kv_reserve_mib: float
    compute_buffers_mib: float
    rpc_overhead_mib: float

    @property
    def total_mib(self) -> float:
        return (
            self.safety_reserve_mib
            + self.kv_reserve_mib
            + self.compute_buffers_mib
            + self.rpc_overhead_mib
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "safety_reserve_mib": round(self.safety_reserve_mib, 2),
            "kv_reserve_mib": round(self.kv_reserve_mib, 2),
            "compute_buffers_mib": round(self.compute_buffers_mib, 2),
            "rpc_overhead_mib": round(self.rpc_overhead_mib, 2),
            "reserves_total_mib": round(self.total_mib, 2),
        }


@dataclass
class EndpointMemoryAccount:
    endpoint: str
    kind: str
    deployable: bool
    physical_total_mib: int
    reported_free_mib: int
    allocatable_mib: float
    weight_budget_mib: float
    reserves: ReserveBreakdown
    shared_group: str = ""
    excluded_reason: str = ""
    exclusion: ExclusionKind = ""
    memory_source: str = ""
    memory_observed_at: Any = None
    memory_fresh: bool | None = None
    memory_cap: dict[str, Any] | None = None
    mobile_candidate: bool = False

    def as_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "endpoint": self.endpoint,
            "kind": self.kind,
            "deployable": self.deployable,
            "physical_total_mib": self.physical_total_mib,
            "reported_free_mib": self.reported_free_mib,
            "allocatable_mib": round(self.allocatable_mib, 2),
            "weight_budget_mib": round(self.weight_budget_mib, 2),
            "shared_group": self.shared_group,
            "excluded_reason": self.excluded_reason,
            "exclusion": self.exclusion,
            **self.reserves.as_dict(),
        }
        if self.memory_source:
            row["memory_source"] = self.memory_source
        if self.memory_observed_at is not None:
            row["memory_observed_at"] = self.memory_observed_at
        if self.memory_fresh is not None:
            row["memory_fresh"] = self.memory_fresh
        if self.memory_cap is not None:
            row["memory_cap"] = dict(self.memory_cap)
        if self.mobile_candidate:
            row["mobile_candidate"] = True
        return row


def reserve_breakdown(kind: str, *, kv_mib: float = 0.0) -> ReserveBreakdown:
    return ReserveBreakdown(
        safety_reserve_mib=float(safety_margin_mib(kind)),
        kv_reserve_mib=float(kv_mib),
        compute_buffers_mib=float(COMPUTE_BUFFER_MIB),
        rpc_overhead_mib=float(RPC_OVERHEAD_MIB),
    )


def _prepare_devices(
    raw_devices: list[dict],
    *,
    handshake_failed: set[str],
) -> list[dict]:
    rows: list[dict] = []
    for dev in raw_devices:
        row = dict(dev)
        if endpoint_handshake_failed(row, handshake_failed):
            row["online"] = False
            row["worker"] = "down"
        rows.append(row)
    return rows


def _memory_metadata_for_row(row: Mapping[str, Any]) -> dict[str, Any]:
    cap_raw = row.get("memory_cap")
    cap = dict(cap_raw) if isinstance(cap_raw, Mapping) else None
    source_raw = row.get("memory_source")
    source = str(source_raw).strip() if source_raw not in (None, "") else ""
    observed_at = row.get("memory_observed_at")
    fresh_raw = row.get("memory_fresh")
    fresh = fresh_raw if isinstance(fresh_raw, bool) else None
    if cap is not None:
        if observed_at is None:
            observed_at = cap.get("observed_at")
        if fresh is None and isinstance(cap.get("fresh"), bool):
            fresh = bool(cap.get("fresh"))
        if not source:
            if cap.get("applied"):
                source = "os_memory_cap"
            elif cap.get("source"):
                source = str(cap.get("source"))
    return {
        "memory_source": source,
        "memory_observed_at": observed_at,
        "memory_fresh": fresh,
        "memory_cap": cap,
    }


def _account_endpoints_impl(
    raw_devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    handshake_failed_endpoints: set[str] | None = None,
    kv_mib_total: float = 0.0,
    host_memory: Mapping[str, Any] | None = None,
    endpoint_hosts: Mapping[str, str] | None = None,
    default_reserve_mib: float = 0.0,
) -> tuple[list[EndpointMemoryAccount], dict[str, Any]]:
    handshake_failed = {e for e in (handshake_failed_endpoints or set()) if e}
    prepared = _prepare_devices(raw_devices, handshake_failed=handshake_failed)
    host_memory_meta: dict[str, Any] = {}
    if host_memory is not None:
        prepared, host_memory_meta = apply_host_memory_caps(
            prepared,
            host_memory,
            endpoint_hosts=endpoint_hosts,
            default_reserve_mib=default_reserve_mib,
            phone_hosts=phone_hosts,
        )

    rpc_rows, _mobile_rows = partition_mobile_devices(
        prepared,
        phone_hosts=phone_hosts,
        endpoint_hosts=endpoint_hosts,
    )
    eligible, excluded = build_budgets(
        rpc_rows,
        phone_hosts=phone_hosts,
        kv_mib_total=float(kv_mib_total),
        online_endpoints=online_endpoints,
    )
    by_endpoint: dict[str, BackendBudget] = {device_uid(b): b for b in eligible + excluded}

    # Re-classify handshake failures that build_budgets labeled offline
    for b in excluded:
        src = next((d for d in rpc_rows if str(d.get("endpoint")) == b.endpoint), None)
        if src and endpoint_handshake_failed(src, handshake_failed):
            b.excluded_reason = HANDSHAKE_FAILED

    n_online = len(eligible)
    kv_each = (float(kv_mib_total) / n_online) if n_online else 0.0

    accounts: list[EndpointMemoryAccount] = []
    seen_pc = 0
    for dev in prepared:
        endpoint = str(dev.get("endpoint") or "")
        total = int(_as_number(dev.get("total_mib")) or 0)
        free = int(_as_number(dev.get("free_mib")) or 0)
        mobile = is_mobile_device(
            dev,
            phone_hosts=phone_hosts,
            endpoint_hosts=endpoint_hosts,
        )
        if mobile:
            kind = str(dev.get("kind") or "").strip().lower() or "phone"
            host = resolve_device_host(dev, endpoint_hosts) or _host_of(endpoint)
            shared_group = f"unified:{host}" if host else "unified:"
            reserves = reserve_breakdown(kind, kv_mib=0.0)
            hs = endpoint_handshake_failed(dev, handshake_failed)
            worker_up = endpoint_worker_online(dev, online_endpoints)
            if hs:
                reason = HANDSHAKE_FAILED
            elif not worker_up:
                reason = OFFLINE_REASON
            else:
                reason = MOBILE_CANDIDATE_REASON
            meta = _memory_metadata_for_row(dev)
            accounts.append(
                EndpointMemoryAccount(
                    endpoint=endpoint,
                    kind=kind,
                    deployable=False,
                    physical_total_mib=total,
                    reported_free_mib=free,
                    allocatable_mib=0.0,
                    weight_budget_mib=0.0,
                    reserves=reserves,
                    shared_group=shared_group,
                    excluded_reason=reason,
                    exclusion=_exclusion_kind(reason),
                    mobile_candidate=True,
                    **meta,
                )
            )
            continue

        kind, seen_pc = classify(endpoint, total, seen_pc, phone_hosts)
        budget = by_endpoint.get(device_uid(dev))
        reserves = reserve_breakdown(kind, kv_mib=kv_each)
        meta = _memory_metadata_for_row(dev)
        if budget is not None:
            kind = budget.kind
            reserves = reserve_breakdown(kind, kv_mib=kv_each)
            deployable = budget in eligible
            reason = "" if deployable else budget.excluded_reason
            alloc = budget.usable_mib if deployable else 0.0
            accounts.append(
                EndpointMemoryAccount(
                    endpoint=endpoint,
                    kind=kind,
                    deployable=deployable,
                    physical_total_mib=budget.total_mib,
                    reported_free_mib=budget.free_mib,
                    allocatable_mib=alloc,
                    weight_budget_mib=alloc,
                    reserves=reserves,
                    shared_group=budget.shared_group,
                    excluded_reason=reason,
                    exclusion=_exclusion_kind(reason),
                    **meta,
                )
            )
            continue

        # Row not seen by build_budgets (should not happen) — still report.
        worker_up = endpoint_worker_online(dev, online_endpoints)
        hs = endpoint_handshake_failed(dev, handshake_failed)
        if hs:
            reason = HANDSHAKE_FAILED
        elif not worker_up:
            reason = OFFLINE_REASON
        else:
            reason = ""
        alloc = (
            usable_mib(free, total, kind=kind, kv_mib=kv_each)
            if worker_up and not hs
            else 0.0
        )
        deployable = bool(reason == "" and alloc > 0)
        if not deployable and not reason and alloc <= 0:
            reason = "No usable memory after reserves"
        accounts.append(
            EndpointMemoryAccount(
                endpoint=endpoint,
                kind=kind,
                deployable=deployable,
                physical_total_mib=total,
                reported_free_mib=free,
                allocatable_mib=alloc if deployable else 0.0,
                weight_budget_mib=alloc if deployable else 0.0,
                reserves=reserves,
                shared_group="",
                excluded_reason=reason,
                exclusion=_exclusion_kind(reason),
                **meta,
            )
        )
    return accounts, host_memory_meta


def account_endpoints(
    raw_devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    handshake_failed_endpoints: set[str] | None = None,
    kv_mib_total: float = 0.0,
    host_memory: Mapping[str, Any] | None = None,
    endpoint_hosts: Mapping[str, str] | None = None,
    default_reserve_mib: float = 0.0,
) -> list[EndpointMemoryAccount]:
    """Per-backend memory view aligned with layer_split.build_budgets."""
    accounts, _host_memory = _account_endpoints_impl(
        raw_devices,
        phone_hosts=phone_hosts,
        online_endpoints=online_endpoints,
        handshake_failed_endpoints=handshake_failed_endpoints,
        kv_mib_total=kv_mib_total,
        host_memory=host_memory,
        endpoint_hosts=endpoint_hosts,
        default_reserve_mib=default_reserve_mib,
    )
    return accounts


def unified_reported_free_mib(accounts: list[EndpointMemoryAccount]) -> float:
    """Sum reported free without double-counting unified memory pools."""
    counted: set[str] = set()
    total = 0.0
    for row in accounts:
        if row.shared_group.startswith("unified:"):
            if row.shared_group in counted:
                continue
            counted.add(row.shared_group)
            group_free = max(
                r.reported_free_mib
                for r in accounts
                if r.shared_group == row.shared_group
            )
            total += group_free
        else:
            total += row.reported_free_mib
    return total


@dataclass
class ClusterCapacitySummary:
    endpoints: list[EndpointMemoryAccount] = field(default_factory=list)
    kv_mib_total: float = 0.0
    model_weight_mib: float | None = None
    host_memory: dict[str, Any] = field(default_factory=dict)

    @property
    def deployable_endpoints(self) -> list[EndpointMemoryAccount]:
        return [e for e in self.endpoints if e.deployable and not e.mobile_candidate]

    @property
    def mobile_candidates(self) -> list[EndpointMemoryAccount]:
        return [e for e in self.endpoints if e.mobile_candidate]

    @property
    def physical_total_mib(self) -> float:
        return float(sum(e.physical_total_mib for e in self.deployable_endpoints))

    @property
    def reported_free_mib(self) -> float:
        return unified_reported_free_mib(self.endpoints)

    @property
    def reported_free_deployable_mib(self) -> float:
        return unified_reported_free_mib(self.deployable_endpoints)

    @property
    def allocatable_mib(self) -> float:
        return float(sum(e.allocatable_mib for e in self.deployable_endpoints))

    @property
    def weight_capacity_mib(self) -> float:
        return self.allocatable_mib

    @property
    def mobile_reported_free_mib(self) -> float:
        return unified_reported_free_mib(self.mobile_candidates)

    def need_mib(self) -> float | None:
        if self.model_weight_mib is None:
            return None
        return float(self.model_weight_mib) + float(self.kv_mib_total)

    def sufficient_for_model(self) -> bool | None:
        need = self.need_mib()
        if need is None:
            return None
        return self.allocatable_mib + 1e-6 >= need

    def as_dict(self) -> dict[str, Any]:
        deployable = self.deployable_endpoints
        reserves = ReserveBreakdown(0, 0, 0, 0)
        for row in deployable:
            reserves = ReserveBreakdown(
                reserves.safety_reserve_mib + row.reserves.safety_reserve_mib,
                reserves.kv_reserve_mib + row.reserves.kv_reserve_mib,
                reserves.compute_buffers_mib + row.reserves.compute_buffers_mib,
                reserves.rpc_overhead_mib + row.reserves.rpc_overhead_mib,
            )
        excluded = [e.as_dict() for e in self.endpoints if not e.deployable]
        mobile = self.mobile_candidates
        memory_sources: dict[str, int] = {}
        for endpoint in self.endpoints:
            source = endpoint.memory_source
            if source:
                memory_sources[source] = memory_sources.get(source, 0) + 1
        cap_evidence = [
            {
                "endpoint": endpoint.endpoint,
                "kind": endpoint.kind,
                **dict(endpoint.memory_cap),
            }
            for endpoint in self.endpoints
            if endpoint.memory_cap is not None
        ]
        return {
            "physical_total_mib": round(
                sum(e.physical_total_mib for e in self.endpoints),
                2,
            ),
            "reported_free_mib": round(self.reported_free_mib, 2),
            "reported_free_deployable_mib": round(self.reported_free_deployable_mib, 2),
            "allocatable_mib": round(self.allocatable_mib, 2),
            "weight_capacity_mib": round(self.weight_capacity_mib, 2),
            "kv_mib": round(float(self.kv_mib_total), 2),
            "model_weight_mib": self.model_weight_mib,
            "need_mib": round(self.need_mib(), 2) if self.need_mib() is not None else None,
            "sufficient_for_model": self.sufficient_for_model(),
            "deployable_count": len(deployable),
            "excluded_count": len(excluded),
            "safety_reserve_mib": round(reserves.safety_reserve_mib, 2),
            "kv_reserve_mib": round(reserves.kv_reserve_mib, 2),
            "compute_buffers_mib": round(reserves.compute_buffers_mib, 2),
            "rpc_overhead_mib": round(reserves.rpc_overhead_mib, 2),
            "memory_sources": memory_sources,
            "memory_cap_evidence": cap_evidence,
            "host_memory": dict(self.host_memory),
            "mobile_candidate_count": len(mobile),
            "mobile_reported_free_mib": round(self.mobile_reported_free_mib, 2),
            "mobile_candidates": [e.as_dict() for e in mobile],
            "endpoints": [e.as_dict() for e in self.endpoints],
            "excluded": excluded,
        }


def cluster_capacity(
    raw_devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    configured_endpoints: list[str] | set[str] | None = None,
    handshake_failed_endpoints: set[str] | None = None,
    kv_mib_total: float = 0.0,
    model_weight_mib: float | None = None,
    host_memory: Mapping[str, Any] | None = None,
    endpoint_hosts: Mapping[str, str] | None = None,
    default_reserve_mib: float = 0.0,
) -> ClusterCapacitySummary:
    """Full cluster capacity snapshot for dashboard / API state."""
    inferred = infer_handshake_failed_endpoints(
        list(configured_endpoints or ()),
        raw_devices,
        online_endpoints=online_endpoints,
    )
    handshake = set(handshake_failed_endpoints or set()) | inferred
    devices = list(raw_devices)
    seen_eps = {str(d.get("endpoint") or "") for d in devices}
    for ep in handshake:
        if ep and ep not in seen_eps:
            devices.append(
                {
                    "endpoint": ep,
                    "total_mib": 0,
                    "free_mib": 0,
                    "rpc_status": HANDSHAKE_FAILED,
                }
            )
    endpoints, host_meta = _account_endpoints_impl(
        devices,
        phone_hosts=phone_hosts,
        online_endpoints=online_endpoints,
        handshake_failed_endpoints=handshake,
        kv_mib_total=kv_mib_total,
        host_memory=host_memory,
        endpoint_hosts=endpoint_hosts,
        default_reserve_mib=default_reserve_mib,
    )
    return ClusterCapacitySummary(
        endpoints=endpoints,
        kv_mib_total=float(kv_mib_total),
        model_weight_mib=model_weight_mib,
        host_memory=host_meta,
    )