#!/usr/bin/env python3
"""Canonical device identity, endpoint observations and telemetry inventory.

This module is intentionally pure and standard-library only.  It does not read
environment configuration, probe the network, mutate persistence, or import
``server.py`` (or any module that runs environment-dependent setup at import
time).

Core rules
----------

* ``device_id`` is the stable identity.  ``backend_id`` is a stable child
  identity scoped to one device (a device may have several backends).  A
  ``pool_id`` names a physical memory pool and is shared across any backends or
  devices that reference it.
* Addresses, ports, transports, advertised names and hardware hints live in
  :class:`EndpointObservation` records.  They are observations only and never
  become device identity.  Devices are never merged by IP, name, service name
  or MAC address.
* Observations that lack a stable identity, claim an endpoint currently claimed
  by another identity, conflict with registered hardware evidence, or are not
  backed by an authenticated registration/operator binding are queued in an
  :class:`IdentityConflict` queue for operator review.
* Transport policy follows the cluster split: ``rpc_data`` is LAN-only by
  default, while ``telemetry`` and ``control`` may fall back to Tailscale.
* Telemetry has an explicit quality tag (``measured``,
  ``policy_assumption`` or ``unavailable``).  Future-dated, expired and invalid
  samples are rejected.  Resource views contain only currently valid measured
  values plus explicit assumptions/unavailable markers; missing totals are
  never synthesized.
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = 1

QUALITY_MEASURED = "measured"
QUALITY_POLICY_ASSUMPTION = "policy_assumption"
QUALITY_UNAVAILABLE = "unavailable"
QUALITIES = frozenset({QUALITY_MEASURED, QUALITY_POLICY_ASSUMPTION, QUALITY_UNAVAILABLE})

TRANSPORT_LAN = "lan"
TRANSPORT_TAILSCALE = "tailscale"
TRANSPORT_LOOPBACK = "loopback"
TRANSPORTS = frozenset({TRANSPORT_LAN, TRANSPORT_TAILSCALE, TRANSPORT_LOOPBACK})

SERVICE_RPC_DATA = "rpc_data"
SERVICE_TELEMETRY = "telemetry"
SERVICE_CONTROL = "control"
SERVICES = frozenset({SERVICE_RPC_DATA, SERVICE_TELEMETRY, SERVICE_CONTROL})

SOURCE_MDNS = "mdns"
SOURCE_TAILSCALE = "tailscale"
SOURCE_LAN = "lan"
SOURCE_REGISTRY = "registry"
SOURCE_OPERATOR = "operator"

DEFAULT_OBSERVATION_TTL_S = 120.0
DEFAULT_TELEMETRY_TTL_S = 120.0

_HARDWARE_KEYS = (
    "hardware_id",
    "machine_id",
    "serial",
    "device_serial",
    "mac",
    "fingerprint",
    "device_fingerprint",
)

_SOURCE_PRIORITY = {
    SOURCE_OPERATOR: 4,
    SOURCE_REGISTRY: 3,
    SOURCE_LAN: 2,
    SOURCE_MDNS: 2,
    SOURCE_TAILSCALE: 1,
}


# ---------------------------------------------------------------------------
# Small validation / normalization helpers
# ---------------------------------------------------------------------------


def _now_value(now: float | None) -> float:
    value = time.time() if now is None else now
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("now must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError("now must be finite")
    return out


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _optional_text(value: Any) -> str | None:
    return _text(value) or None


def _timestamp(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _port_value(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("port must be an integer in 1..65535")
    if isinstance(value, int):
        port = value
    elif isinstance(value, float) and value.is_integer():
        port = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        port = int(value.strip())
    else:
        raise ValueError("port must be an integer in 1..65535")
    if not 1 <= port <= 65535:
        raise ValueError("port must be an integer in 1..65535")
    return port


def _normalize_address(value: Any) -> str:
    text = _text(value)
    if not text:
        raise ValueError("address is required")
    if any(char.isspace() for char in text):
        raise ValueError("address must not contain whitespace")
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if not text:
        raise ValueError("address is required")
    return text.lower()


def normalize_transport(value: Any) -> str:
    text = _text(value).lower()
    if text not in TRANSPORTS:
        raise ValueError(f"unsupported transport: {value!r}")
    return text


def format_endpoint(address: Any, port: Any) -> str:
    """Return canonical ``host:port`` form (matches core_profile concepts).

    Hostnames are lowercased, ``localhost`` is mapped to ``127.0.0.1`` and
    IPv6 hosts are bracketed.  No network lookup is performed.
    """
    host = _normalize_address(address)
    if host == "localhost":
        host = "127.0.0.1"
    p = _port_value(port)
    if ":" in host:
        return f"[{host}]:{p}"
    return f"{host}:{p}"


def parse_endpoint(value: Any) -> tuple[str, int] | None:
    """Parse ``host:port`` / ``[ipv6]:port`` without resolving names."""
    text = _text(value)
    if not text or ":" not in text:
        return None
    if text.startswith("["):
        close = text.find("]")
        if close < 0 or close + 2 > len(text) or text[close + 1] != ":":
            return None
        host = text[1:close]
        port_text = text[close + 2 :]
    else:
        host, sep, port_text = text.rpartition(":")
        if not sep:
            return None
    if not host or not port_text.isdigit():
        return None
    try:
        return _normalize_address(host), _port_value(int(port_text))
    except ValueError:
        return None


def normalize_endpoint_text(value: Any) -> str:
    parsed = parse_endpoint(value)
    if parsed is None:
        return ""
    return format_endpoint(parsed[0], parsed[1])


def _is_loopback_host(host: str) -> bool:
    lowered = host.strip().strip("[]").lower()
    if lowered in {"localhost", "::1"}:
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def _hardware_ids_from(raw: Mapping[str, Any] | None) -> dict[str, str]:
    """Collect non-identity hardware evidence hints for conflict detection."""
    if not isinstance(raw, Mapping):
        return {}
    found: dict[str, str] = {}
    sources: list[Mapping[str, Any]] = []
    nested = raw.get("metadata")
    if isinstance(nested, Mapping):
        sources.append(nested)
    sources.append(raw)
    for source in sources:
        for key in _HARDWARE_KEYS:
            if key in source:
                value = _optional_text(source.get(key))
                if value:
                    found[key] = value.lower()
    return found


def _raw_authenticated(raw: Mapping[str, Any]) -> bool:
    # Trust only explicit authentication projections, never a raw credential
    # field; registry snapshots strip secrets and must emit the explicit flag.
    if raw.get("authenticated") is True:
        return True
    if raw.get("registration_verified") is True:
        return True
    binding = _text(raw.get("binding")).lower()
    return binding in {"authenticated", "token", "verified", "registry_authenticated"}


def _row_observed_at(raw: Mapping[str, Any], now: float) -> float:
    for key in ("observed_at", "last_heartbeat_at"):
        value = raw.get(key)
        if value is not None:
            return _timestamp(value, key)
    return now


def _row_expires_at(raw: Mapping[str, Any], observed_at: float, default_ttl_s: float) -> float:
    if raw.get("expires_at") is not None:
        return _timestamp(raw.get("expires_at"), "expires_at")
    if raw.get("ttl") is not None:
        ttl = _timestamp(raw.get("ttl"), "ttl")
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        return observed_at + ttl
    return observed_at + float(default_ttl_s)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EndpointObservation:
    """One provider's observation of an address/port at a point in time.

    ``device_id`` is optional because an observation may be anonymous or
    unauthenticated.  Missing identities are queued instead of being inferred
    from the address, service name or hardware hint.
    """

    address: str
    port: int
    transport: str
    source: str
    observed_at: float
    expires_at: float
    device_id: str | None = None
    service_name: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        address = _normalize_address(self.address)
        port = _port_value(self.port)
        transport = normalize_transport(self.transport)
        source = _text(self.source)
        if not source:
            raise ValueError("source is required")
        observed_at = _timestamp(self.observed_at, "observed_at")
        expires_at = _timestamp(self.expires_at, "expires_at")
        if expires_at <= observed_at:
            raise ValueError("expires_at must be after observed_at")
        metadata = self.metadata if isinstance(self.metadata, Mapping) else {}
        object.__setattr__(self, "address", address)
        object.__setattr__(self, "port", port)
        object.__setattr__(self, "transport", transport)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "observed_at", observed_at)
        object.__setattr__(self, "expires_at", expires_at)
        object.__setattr__(self, "device_id", _optional_text(self.device_id))
        object.__setattr__(self, "service_name", _optional_text(self.service_name))
        object.__setattr__(self, "metadata", dict(metadata))

    @property
    def endpoint(self) -> str:
        return format_endpoint(self.address, self.port)

    def is_fresh(self, now: float | None = None) -> bool:
        current = _now_value(now)
        return self.observed_at <= current < self.expires_at

    def age_s(self, now: float | None = None) -> float:
        current = _now_value(now)
        return current - self.observed_at

    def as_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "address": self.address,
            "port": self.port,
            "endpoint": self.endpoint,
            "transport": self.transport,
            "source": self.source,
            "service_name": self.service_name,
            "observed_at": self.observed_at,
            "expires_at": self.expires_at,
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Telemetry samples and explicit assumptions
# ---------------------------------------------------------------------------


def _metric_value_error(quality: str, value: Any) -> str | None:
    if quality == QUALITY_UNAVAILABLE and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "invalid_value"
    number = float(value)
    if not math.isfinite(number):
        return "invalid_value"
    if number < 0:
        return "negative_value"
    return None


@dataclass(frozen=True)
class TelemetrySample:
    """A quality-tagged telemetry measurement or availability marker.

    The constructor rejects structurally invalid values.  Relative-time
    validation (future-dated, expired, observed after receipt) is performed by
    :func:`validate_telemetry_sample` / :func:`telemetry_sample_error` against
    an explicit ``now``.
    """

    sample_id: str
    device_id: str
    metric: str
    value: float | None
    unit: str
    method: str
    source: str
    observed_at: float
    received_at: float
    expires_at: float
    quality: str
    backend_id: str | None = None
    pool_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("sample_id", "device_id", "metric", "unit", "method", "source"):
            value = _text(getattr(self, name))
            if not value:
                raise ValueError(f"{name} is required")
            object.__setattr__(self, name, value)
        quality = _text(self.quality).lower()
        if quality not in QUALITIES:
            raise ValueError(f"unsupported telemetry quality: {self.quality!r}")
        object.__setattr__(self, "quality", quality)
        reason = _metric_value_error(quality, self.value)
        if reason is not None:
            raise ValueError(reason)
        if self.value is not None:
            object.__setattr__(self, "value", float(self.value))
        observed_at = _timestamp(self.observed_at, "observed_at")
        received_at = _timestamp(self.received_at, "received_at")
        expires_at = _timestamp(self.expires_at, "expires_at")
        if expires_at <= observed_at:
            raise ValueError("expires_at must be after observed_at")
        object.__setattr__(self, "observed_at", observed_at)
        object.__setattr__(self, "received_at", received_at)
        object.__setattr__(self, "expires_at", expires_at)
        object.__setattr__(self, "backend_id", _optional_text(self.backend_id))
        object.__setattr__(self, "pool_id", _optional_text(self.pool_id))

    @property
    def identity_key(self) -> tuple[str, str, str, str, str]:
        return (
            self.device_id,
            self.backend_id or "",
            self.pool_id or "",
            self.metric,
            self.unit,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "device_id": self.device_id,
            "backend_id": self.backend_id,
            "pool_id": self.pool_id,
            "metric": self.metric,
            "value": self.value,
            "unit": self.unit,
            "method": self.method,
            "source": self.source,
            "observed_at": self.observed_at,
            "received_at": self.received_at,
            "expires_at": self.expires_at,
            "quality": self.quality,
        }


def telemetry_sample_error(
    sample: TelemetrySample,
    *,
    now: float | None = None,
    max_future_skew_s: float = 0.0,
) -> str | None:
    """Return a rejection reason for ``sample`` at ``now``, or ``None``."""
    if not isinstance(sample, TelemetrySample):
        return "invalid_type"
    for name in ("sample_id", "device_id", "metric", "unit", "method", "source"):
        if not _text(getattr(sample, name, None)):
            return f"missing_{name}"
    if sample.quality not in QUALITIES:
        return "invalid_quality"
    value_error = _metric_value_error(sample.quality, sample.value)
    if value_error is not None:
        return value_error
    try:
        current = _now_value(now)
        skew = _timestamp(max_future_skew_s, "max_future_skew_s")
    except ValueError:
        return "invalid_now"
    if skew < 0:
        return "invalid_now"
    try:
        observed_at = _timestamp(sample.observed_at, "observed_at")
        received_at = _timestamp(sample.received_at, "received_at")
        expires_at = _timestamp(sample.expires_at, "expires_at")
    except ValueError:
        return "invalid_timestamp"
    if expires_at <= observed_at:
        return "invalid_expiry"
    if observed_at > current + skew:
        return "future_dated"
    if received_at > current + skew:
        return "future_dated_receipt"
    if observed_at > received_at + skew:
        return "observed_after_received"
    if expires_at <= current:
        return "expired"
    return None


def validate_telemetry_sample(
    sample: TelemetrySample,
    *,
    now: float | None = None,
    max_future_skew_s: float = 0.0,
) -> TelemetrySample:
    reason = telemetry_sample_error(sample, now=now, max_future_skew_s=max_future_skew_s)
    if reason is not None:
        raise ValueError(reason)
    return sample


@dataclass(frozen=True)
class ResourceAssumption:
    """An explicit assumption supplied by policy/operator, never a measurement."""

    metric: str
    value: float
    unit: str
    source: str
    explanation: str = ""
    device_id: str | None = None
    backend_id: str | None = None
    pool_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("metric", "unit", "source"):
            value = _text(getattr(self, name))
            if not value:
                raise ValueError(f"{name} is required")
            object.__setattr__(self, name, value)
        reason = _metric_value_error(QUALITY_POLICY_ASSUMPTION, self.value)
        if reason is not None:
            raise ValueError(reason)
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "explanation", _text(self.explanation))
        object.__setattr__(self, "device_id", _optional_text(self.device_id))
        object.__setattr__(self, "backend_id", _optional_text(self.backend_id))
        object.__setattr__(self, "pool_id", _optional_text(self.pool_id))
        metadata = self.metadata if isinstance(self.metadata, Mapping) else {}
        object.__setattr__(self, "metadata", dict(metadata))

    def as_dict(self) -> dict[str, Any]:
        return {
            "quality": QUALITY_POLICY_ASSUMPTION,
            "explicit": True,
            "device_id": self.device_id,
            "backend_id": self.backend_id,
            "pool_id": self.pool_id,
            "metric": self.metric,
            "value": self.value,
            "unit": self.unit,
            "source": self.source,
            "explanation": self.explanation,
            "metadata": dict(self.metadata),
        }


# Friendly alias for callers that describe these as policy assumptions.
PolicyAssumption = ResourceAssumption


def _assumption_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("device_id") or ""),
        str(row.get("backend_id") or ""),
        str(row.get("pool_id") or ""),
        str(row.get("metric") or ""),
        str(row.get("unit") or ""),
        str(row.get("source") or ""),
        str(row.get("quality") or ""),
    )


def build_resource_view(
    samples: Iterable[TelemetrySample] = (),
    *,
    now: float | None = None,
    assumptions: Iterable[ResourceAssumption | Mapping[str, Any]] = (),
    max_future_skew_s: float = 0.0,
) -> dict[str, Any]:
    """Build a resource view from valid measured samples and explicit assumptions.

    Missing metrics (for example an unreported memory total) are simply absent;
    no totals, sums or estimates are synthesized.  Policy-assumption samples
    and explicit :class:`ResourceAssumption` entries are reported separately
    under ``assumptions``.  ``unavailable`` samples are explicit availability
    markers and are never treated as measurements.
    """
    current = _now_value(now)
    rejected: list[dict[str, Any]] = []
    measured_candidates: dict[tuple[str, str, str, str, str], tuple[tuple[Any, ...], dict[str, Any]]] = {}
    unavailable_candidates: dict[tuple[str, str, str, str, str], tuple[tuple[Any, ...], dict[str, Any]]] = {}
    sample_assumptions: list[dict[str, Any]] = []

    iterable = samples if samples is not None else ()
    for raw in iterable:
        if not isinstance(raw, TelemetrySample):
            rejected.append({"kind": "sample", "sample": repr(raw), "reason": "invalid_type"})
            continue
        reason = telemetry_sample_error(raw, now=current, max_future_skew_s=max_future_skew_s)
        if reason is not None:
            rejected.append(
                {
                    "kind": "sample",
                    "sample_id": raw.sample_id,
                    "device_id": raw.device_id,
                    "reason": reason,
                }
            )
            continue
        row = raw.as_dict()
        rank = (raw.observed_at, raw.received_at, raw.expires_at, raw.sample_id)
        if raw.quality == QUALITY_MEASURED:
            previous = measured_candidates.get(raw.identity_key)
            if previous is None or rank > previous[0]:
                measured_candidates[raw.identity_key] = (rank, row)
        elif raw.quality == QUALITY_POLICY_ASSUMPTION:
            sample_assumptions.append(row)
        elif raw.quality == QUALITY_UNAVAILABLE:
            previous = unavailable_candidates.get(raw.identity_key)
            if previous is None or rank > previous[0]:
                unavailable_candidates[raw.identity_key] = (rank, row)

    explicit_assumptions: list[dict[str, Any]] = []
    for raw in assumptions if assumptions is not None else ():
        try:
            if isinstance(raw, ResourceAssumption):
                row = raw.as_dict()
            elif isinstance(raw, Mapping):
                quality = _optional_text(raw.get("quality"))
                if quality is not None and quality.lower() != QUALITY_POLICY_ASSUMPTION:
                    raise ValueError("assumption quality must be policy_assumption")
                row = ResourceAssumption(
                    metric=raw.get("metric"),
                    value=raw.get("value"),
                    unit=raw.get("unit"),
                    source=raw.get("source"),
                    explanation=raw.get("explanation") or raw.get("reason") or raw.get("note") or "",
                    device_id=raw.get("device_id"),
                    backend_id=raw.get("backend_id"),
                    pool_id=raw.get("pool_id"),
                    metadata=raw.get("metadata") if isinstance(raw.get("metadata"), Mapping) else {},
                ).as_dict()
            else:
                raise ValueError("unsupported assumption type")
        except (TypeError, ValueError) as exc:
            rejected.append(
                {
                    "kind": "assumption",
                    "reason": str(exc),
                    "assumption": dict(raw) if isinstance(raw, Mapping) else repr(raw),
                }
            )
            continue
        explicit_assumptions.append(row)

    measured = [measured_candidates[key][1] for key in sorted(measured_candidates)]
    unavailable = [unavailable_candidates[key][1] for key in sorted(unavailable_candidates)]
    all_assumptions = sorted(explicit_assumptions + sample_assumptions, key=_assumption_sort_key)

    by_device: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in measured:
        bucket = by_device.setdefault(
            row["device_id"], {"measured": [], "assumptions": [], "unavailable": []}
        )
        bucket["measured"].append(row)
    for row in all_assumptions:
        device_id = row.get("device_id")
        if device_id:
            bucket = by_device.setdefault(
                device_id, {"measured": [], "assumptions": [], "unavailable": []}
            )
            bucket["assumptions"].append(row)
    for row in unavailable:
        bucket = by_device.setdefault(
            row["device_id"], {"measured": [], "assumptions": [], "unavailable": []}
        )
        bucket["unavailable"].append(row)

    return {
        "generated_at": current,
        "measured": measured,
        "assumptions": all_assumptions,
        "unavailable": unavailable,
        "rejected": rejected,
        "by_device": {device_id: by_device[device_id] for device_id in sorted(by_device)},
    }


# ---------------------------------------------------------------------------
# Observation providers
# ---------------------------------------------------------------------------


def observations_from_mdns(
    rows: Iterable[Mapping[str, Any]],
    *,
    now: float | None = None,
    ttl_s: float = DEFAULT_OBSERVATION_TTL_S,
    source: str = SOURCE_MDNS,
) -> list[EndpointObservation]:
    """Translate DNS-SD service rows into LAN observations.

    An advertised ``worker_id``/``device_id`` is carried as the *claimed*
    identity.  It is not trusted until backed by registration/operator binding.
    Advertised names and addresses are never used to invent an identity.
    """
    current = _now_value(now)
    observations: list[EndpointObservation] = []
    for row in rows if rows is not None else ():
        if not isinstance(row, Mapping):
            continue
        try:
            observed_at = _row_observed_at(row, current)
            expires_at = _row_expires_at(row, observed_at, ttl_s)
            metadata = {
                "name": row.get("name"),
                "model": row.get("model"),
                "version": row.get("version"),
                "worker_id": row.get("worker_id"),
                "ram_mb": row.get("ram_mb"),
                "total_ram_mb": row.get("total_ram_mb"),
                "bandwidth_gbps": row.get("bandwidth_gbps"),
                "authenticated": False,
                "provider": SOURCE_MDNS,
            }
            if isinstance(row.get("txt"), Mapping):
                metadata["txt"] = dict(row["txt"])
            metadata = {key: value for key, value in metadata.items() if value is not None}
            observation = EndpointObservation(
                address=row.get("ip") or row.get("address"),
                port=row.get("port"),
                transport=TRANSPORT_LAN,
                source=source,
                observed_at=observed_at,
                expires_at=expires_at,
                device_id=row.get("device_id") or row.get("worker_id"),
                service_name=row.get("service_name") or row.get("name"),
                metadata=metadata,
            )
        except (TypeError, ValueError):
            continue
        observations.append(observation)
    return observations


def observations_from_lan_peers(
    rows: Iterable[Mapping[str, Any]],
    *,
    now: float | None = None,
    ttl_s: float = DEFAULT_OBSERVATION_TTL_S,
    default_port: int | None = None,
    source: str = SOURCE_LAN,
) -> list[EndpointObservation]:
    """Translate LAN peer records into LAN observations."""
    current = _now_value(now)
    observations: list[EndpointObservation] = []
    for row in rows if rows is not None else ():
        if not isinstance(row, Mapping):
            continue
        try:
            observed_at = _row_observed_at(row, current)
            expires_at = _row_expires_at(row, observed_at, ttl_s)
            port = row.get("port") if row.get("port") is not None else default_port
            metadata = {
                "name": row.get("name"),
                "os": row.get("os"),
                "online": row.get("online"),
                "lan_online": row.get("lan_online"),
                "status": row.get("status"),
                "role": row.get("role"),
                "unit_title": row.get("unit_title"),
                "provider": SOURCE_LAN,
            }
            metadata = {key: value for key, value in metadata.items() if value is not None}
            observation = EndpointObservation(
                address=row.get("lan_ip") or row.get("ip") or row.get("address"),
                port=port,
                transport=TRANSPORT_LAN,
                source=source,
                observed_at=observed_at,
                expires_at=expires_at,
                device_id=row.get("device_id") or row.get("worker_id"),
                service_name=row.get("service_name") or row.get("name"),
                metadata=metadata,
            )
        except (TypeError, ValueError):
            continue
        observations.append(observation)
    return observations


def observations_from_tailscale_peers(
    rows: Iterable[Mapping[str, Any]],
    *,
    now: float | None = None,
    ttl_s: float = DEFAULT_OBSERVATION_TTL_S,
    default_port: int | None = None,
    source: str = SOURCE_TAILSCALE,
) -> list[EndpointObservation]:
    """Translate Tailscale peer records into Tailscale observations.

    Tailscale names, IPs and node IDs are kept as metadata; only an explicit
    ``device_id``/``worker_id`` is treated as a claimed stable identity.
    """
    current = _now_value(now)
    observations: list[EndpointObservation] = []
    for row in rows if rows is not None else ():
        if not isinstance(row, Mapping):
            continue
        try:
            observed_at = _row_observed_at(row, current)
            expires_at = _row_expires_at(row, observed_at, ttl_s)
            address = row.get("tailscale_ip") or row.get("ip") or row.get("address")
            if not address:
                raw_ips = row.get("TailscaleIPs")
                if isinstance(raw_ips, (list, tuple)) and raw_ips:
                    address = raw_ips[0]
            port = row.get("port") if row.get("port") is not None else default_port
            node_id = row.get("tailscale_id") or row.get("node_id") or row.get("NodeID") or row.get("ID")
            metadata = {
                "name": row.get("name") or row.get("HostName"),
                "os": row.get("os") or row.get("OS"),
                "online": row.get("online"),
                "status": row.get("status"),
                "role": row.get("role"),
                "unit_title": row.get("unit_title"),
                "tailscale_id": node_id,
                "dns_name": row.get("DNSName") if row.get("DNSName") is not None else row.get("dns_name"),
                "provider": SOURCE_TAILSCALE,
            }
            metadata = {key: value for key, value in metadata.items() if value is not None}
            observation = EndpointObservation(
                address=address,
                port=port,
                transport=TRANSPORT_TAILSCALE,
                source=source,
                observed_at=observed_at,
                expires_at=expires_at,
                device_id=row.get("device_id") or row.get("worker_id"),
                service_name=(
                    row.get("service_name")
                    or row.get("name")
                    or row.get("HostName")
                    or row.get("DNSName")
                ),
                metadata=metadata,
            )
        except (TypeError, ValueError):
            continue
        observations.append(observation)
    return observations


def _registry_endpoint_candidates(raw: Mapping[str, Any]) -> list[tuple[str, Any]]:
    candidates: list[tuple[str, Any]] = []
    endpoints = raw.get("endpoints")
    if isinstance(endpoints, Mapping):
        for key in ("lan", "loopback", "tailscale", "rpc"):
            if key not in endpoints:
                continue
            value = endpoints.get(key)
            values = value if isinstance(value, (list, tuple)) else [value]
            for item in values:
                candidates.append((key, item))
    top_level = (
        ("lan", raw.get("lan_endpoint")),
        ("loopback", raw.get("loopback_endpoint")),
        ("tailscale", raw.get("tailscale_endpoint")),
        ("rpc", raw.get("rpc_endpoint")),
    )
    for key, value in top_level:
        if value is not None:
            candidates.append((key, value))
    if raw.get("endpoint") is not None:
        candidates.append((_text(raw.get("transport")) or "rpc", raw.get("endpoint")))
    return candidates


def observations_from_registry(
    rows: Iterable[Mapping[str, Any]],
    *,
    now: float | None = None,
    ttl_s: float = DEFAULT_OBSERVATION_TTL_S,
    source: str = SOURCE_REGISTRY,
) -> list[EndpointObservation]:
    """Translate authenticated worker-registry rows into observations.

    Worker identity comes only from ``device_id``.  Endpoint values are
    observations and may move over time.  Secret material such as
    ``token_hash`` or ``registration_token`` is never copied into metadata.
    """
    current = _now_value(now)
    observations: list[EndpointObservation] = []
    for raw in rows if rows is not None else ():
        if not isinstance(raw, Mapping):
            continue
        device_id = _optional_text(raw.get("device_id") or raw.get("id"))
        if not device_id:
            continue
        try:
            observed_at = _row_observed_at(raw, current)
            expires_at = _row_expires_at(raw, observed_at, ttl_s)
        except ValueError:
            continue
        name = _optional_text(raw.get("name"))
        authenticated = _raw_authenticated(raw)
        metadata_base = {
            "agent_state": raw.get("agent_state"),
            "stale": raw.get("stale"),
            "platform": raw.get("platform"),
            "authenticated": authenticated,
            "provider": SOURCE_REGISTRY,
        }
        capabilities = raw.get("capabilities")
        if isinstance(capabilities, Mapping):
            metadata_base["capabilities"] = dict(capabilities)
        metadata_base = {key: value for key, value in metadata_base.items() if value is not None}
        seen: set[tuple[str, str, int]] = set()
        for key, endpoint_text in _registry_endpoint_candidates(raw):
            parsed = parse_endpoint(endpoint_text)
            if parsed is None:
                continue
            address, port = parsed
            key_lower = _text(key).lower()
            if key_lower in {TRANSPORT_LAN, TRANSPORT_TAILSCALE, TRANSPORT_LOOPBACK}:
                transport = key_lower
            elif key_lower == "rpc":
                transport = TRANSPORT_LOOPBACK if _is_loopback_host(address) else TRANSPORT_LAN
            elif "tailscale" in key_lower:
                transport = TRANSPORT_TAILSCALE
            elif "loopback" in key_lower or "local" in key_lower:
                transport = TRANSPORT_LOOPBACK
            else:
                transport = TRANSPORT_LAN
            dedupe_key = (transport, address, port)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            metadata = dict(metadata_base)
            metadata["endpoint_kind"] = _text(key) or "rpc"
            try:
                observation = EndpointObservation(
                    address=address,
                    port=port,
                    transport=transport,
                    source=source,
                    observed_at=observed_at,
                    expires_at=expires_at,
                    device_id=device_id,
                    service_name=name,
                    metadata=metadata,
                )
            except (TypeError, ValueError):
                continue
            observations.append(observation)
    return observations


# ---------------------------------------------------------------------------
# Registered devices / identity records
# ---------------------------------------------------------------------------


def _normalize_backend_list(entries: Any, *, top_level_pool_id: str | None = None) -> tuple[dict[str, Any], ...]:
    items: list[Any] = []
    if isinstance(entries, Mapping):
        for key, value in sorted(entries.items(), key=lambda item: str(item[0])):
            if isinstance(value, Mapping):
                item = dict(value)
                item.setdefault("backend_id", str(key))
            else:
                item = {"backend_id": str(key)}
            items.append(item)
    elif entries is not None:
        if isinstance(entries, (str, bytes)):
            items = [entries]
        else:
            try:
                items = list(entries)
            except TypeError:
                items = [entries]
    normalized: dict[str, dict[str, Any]] = {}
    for entry in items:
        if isinstance(entry, str):
            entry = {"backend_id": entry}
        if not isinstance(entry, Mapping):
            continue
        backend_id = _optional_text(entry.get("backend_id") or entry.get("id"))
        if not backend_id:
            continue
        pool_id = _optional_text(entry.get("pool_id"))
        if pool_id is None and len(items) == 1 and top_level_pool_id:
            pool_id = top_level_pool_id
        pool_ids: set[str] = set()
        if pool_id:
            pool_ids.add(pool_id)
        extra_pools = entry.get("pool_ids")
        if isinstance(extra_pools, (list, tuple, set)):
            for item in extra_pools:
                text = _optional_text(item)
                if text:
                    pool_ids.add(text)
        elif isinstance(extra_pools, str) and _optional_text(extra_pools):
            pool_ids.add(_text(extra_pools))
        kind = _optional_text(entry.get("kind") or entry.get("type") or entry.get("accelerator"))
        label = _optional_text(entry.get("label") or entry.get("name"))
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else {}
        if backend_id in normalized:
            existing = normalized[backend_id]
            existing["pool_ids"] = sorted(set(existing["pool_ids"]) | pool_ids)
            if not existing.get("pool_id") and pool_id:
                existing["pool_id"] = pool_id
            existing["metadata"].update(dict(metadata))
        else:
            normalized[backend_id] = {
                "backend_id": backend_id,
                "pool_id": pool_id,
                "pool_ids": sorted(pool_ids),
                "kind": kind,
                "label": label,
                "metadata": dict(metadata),
            }
    return tuple(normalized[key] for key in sorted(normalized))


def _normalize_pool_list(entries: Any) -> tuple[dict[str, Any], ...]:
    items: list[Any] = []
    if isinstance(entries, Mapping):
        if "pool_id" in entries or "id" in entries:
            items = [entries]
        else:
            for key, value in sorted(entries.items(), key=lambda item: str(item[0])):
                if isinstance(value, Mapping):
                    item = dict(value)
                    item.setdefault("pool_id", str(key))
                else:
                    item = {"pool_id": str(key)}
                items.append(item)
    elif entries is not None:
        if isinstance(entries, (str, bytes)):
            items = [entries]
        else:
            try:
                items = list(entries)
            except TypeError:
                items = [entries]
    normalized: dict[str, dict[str, Any]] = {}
    for entry in items:
        if isinstance(entry, str):
            entry = {"pool_id": entry}
        if not isinstance(entry, Mapping):
            continue
        pool_id = _optional_text(entry.get("pool_id") or entry.get("id"))
        if not pool_id:
            continue
        kind = _optional_text(entry.get("kind") or entry.get("type"))
        label = _optional_text(entry.get("label") or entry.get("name"))
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else {}
        if pool_id in normalized:
            existing = normalized[pool_id]
            existing["kind"] = existing.get("kind") or kind
            existing["label"] = existing.get("label") or label
            existing["metadata"].update(dict(metadata))
        else:
            normalized[pool_id] = {
                "pool_id": pool_id,
                "kind": kind,
                "label": label,
                "metadata": dict(metadata),
            }
    return tuple(normalized[key] for key in sorted(normalized))


@dataclass(frozen=True)
class RegisteredDevice:
    """Persistent device/backend/pool identity record from registration/operator."""

    device_id: str
    name: str | None = None
    platform: str | None = None
    authenticated: bool = False
    operator_bound: bool = False
    backends: tuple[Mapping[str, Any], ...] = ()
    pools: tuple[Mapping[str, Any], ...] = ()
    hardware_ids: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        device_id = _text(self.device_id)
        if not device_id:
            raise ValueError("device_id is required")
        object.__setattr__(self, "device_id", device_id)
        object.__setattr__(self, "name", _optional_text(self.name))
        object.__setattr__(self, "platform", _optional_text(self.platform))
        object.__setattr__(self, "authenticated", bool(self.authenticated))
        object.__setattr__(self, "operator_bound", bool(self.operator_bound))
        object.__setattr__(self, "backends", tuple(self.backends or ()))
        object.__setattr__(self, "pools", tuple(self.pools or ()))
        hardware = self.hardware_ids if isinstance(self.hardware_ids, Mapping) else {}
        object.__setattr__(
            self,
            "hardware_ids",
            {str(key): str(value).lower() for key, value in hardware.items() if _optional_text(value)},
        )
        metadata = self.metadata if isinstance(self.metadata, Mapping) else {}
        object.__setattr__(self, "metadata", dict(metadata))

    @property
    def trusted(self) -> bool:
        return bool(self.authenticated or self.operator_bound)

    @property
    def binding(self) -> str:
        if self.authenticated:
            return "authenticated"
        if self.operator_bound:
            return "operator"
        return "unauthenticated"

    def as_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "platform": self.platform,
            "authenticated": self.authenticated,
            "operator_bound": self.operator_bound,
            "binding": self.binding,
            "backends": [dict(item) for item in self.backends],
            "pools": [dict(item) for item in self.pools],
            "hardware_ids": dict(self.hardware_ids),
            "metadata": dict(self.metadata),
        }


def registered_device_from_mapping(raw: RegisteredDevice | Mapping[str, Any]) -> RegisteredDevice:
    """Coerce a registry/config mapping into :class:`RegisteredDevice`.

    Authentication is only inferred from explicit authentication fields
    (``authenticated``/``token_hash``/verified binding), never from the
    presence of an address or name.  ``operator_bound`` similarly requires an
    explicit operator/config flag or binding marker.
    """
    if isinstance(raw, RegisteredDevice):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("registered device must be a mapping")
    device_id = _optional_text(raw.get("device_id") or raw.get("id"))
    if not device_id:
        raise ValueError("device_id is required")
    authenticated = _raw_authenticated(raw)
    binding = _text(raw.get("binding")).lower()
    operator_bound = (
        bool(raw.get("operator_bound"))
        or bool(raw.get("operator_binding"))
        or binding in {"operator", "operator_bound", "config", "manual"}
    )
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), Mapping) else {}
    backends_entries: list[Any] = []
    raw_backends = raw.get("backends")
    if raw_backends is not None:
        backends_entries.append(raw_backends)
    if raw.get("backend_id") is not None:
        backends_entries.append(
            {
                "backend_id": raw.get("backend_id"),
                "pool_id": raw.get("pool_id"),
                "kind": raw.get("backend_kind") or raw.get("kind"),
                "label": raw.get("backend_label"),
                "metadata": {},
            }
        )
    if isinstance(raw.get("backend_ids"), (list, tuple, set)):
        for backend_id in raw.get("backend_ids"):
            backends_entries.append({"backend_id": backend_id})
    normalized_backends: dict[str, dict[str, Any]] = {}
    for group in backends_entries:
        for item in _normalize_backend_list(group, top_level_pool_id=_optional_text(raw.get("pool_id"))):
            existing = normalized_backends.get(item["backend_id"])
            if existing is None:
                normalized_backends[item["backend_id"]] = item
            else:
                existing["pool_id"] = existing.get("pool_id") or item.get("pool_id")
                existing["pool_ids"] = sorted(set(existing["pool_ids"]) | set(item["pool_ids"]))
                existing["kind"] = existing.get("kind") or item.get("kind")
                existing["label"] = existing.get("label") or item.get("label")
                existing["metadata"].update(item.get("metadata") or {})
    pool_entries: list[Any] = []
    if raw.get("pools") is not None:
        pool_entries.append(raw.get("pools"))
    if raw.get("pool_id") is not None:
        pool_entries.append({"pool_id": raw.get("pool_id")})
    if isinstance(raw.get("pool_ids"), (list, tuple, set)):
        for pool_id in raw.get("pool_ids"):
            pool_entries.append({"pool_id": pool_id})
    normalized_pools: dict[str, dict[str, Any]] = {}
    for group in pool_entries:
        for item in _normalize_pool_list(group):
            existing = normalized_pools.get(item["pool_id"])
            if existing is None:
                normalized_pools[item["pool_id"]] = item
            else:
                existing["kind"] = existing.get("kind") or item.get("kind")
                existing["label"] = existing.get("label") or item.get("label")
                existing["metadata"].update(item.get("metadata") or {})
    return RegisteredDevice(
        device_id=device_id,
        name=raw.get("name"),
        platform=raw.get("platform"),
        authenticated=authenticated,
        operator_bound=operator_bound,
        backends=tuple(normalized_backends[key] for key in sorted(normalized_backends)),
        pools=tuple(normalized_pools[key] for key in sorted(normalized_pools)),
        hardware_ids=_hardware_ids_from(raw),
        metadata=dict(metadata),
    )


def _coerce_registered_devices(rows: Iterable[RegisteredDevice | Mapping[str, Any]]) -> list[RegisteredDevice]:
    devices: list[RegisteredDevice] = []
    seen: set[str] = set()
    for raw in rows if rows is not None else ():
        try:
            device = registered_device_from_mapping(raw)
        except (TypeError, ValueError):
            continue
        if device.device_id in seen:
            continue
        seen.add(device.device_id)
        devices.append(device)
    return devices


def _combine_registered_devices(
    rows: Iterable[RegisteredDevice | Mapping[str, Any]],
) -> tuple[list[RegisteredDevice], list[dict[str, Any]]]:
    rejected: list[dict[str, Any]] = []
    accumulated: dict[str, dict[str, Any]] = {}
    for raw in rows if rows is not None else ():
        try:
            device = registered_device_from_mapping(raw)
        except (TypeError, ValueError) as exc:
            rejected.append({"device": repr(raw), "reason": str(exc)})
            continue
        existing = accumulated.get(device.device_id)
        if existing is None:
            accumulated[device.device_id] = {
                "device_id": device.device_id,
                "name": device.name,
                "platform": device.platform,
                "authenticated": device.authenticated,
                "operator_bound": device.operator_bound,
                "backends": {item["backend_id"]: dict(item) for item in device.backends if item.get("backend_id")},
                "pools": {item["pool_id"]: dict(item) for item in device.pools if item.get("pool_id")},
                "hardware_ids": dict(device.hardware_ids),
                "metadata": dict(device.metadata),
            }
            continue
        existing["authenticated"] = existing["authenticated"] or device.authenticated
        existing["operator_bound"] = existing["operator_bound"] or device.operator_bound
        existing["name"] = existing["name"] or device.name
        existing["platform"] = existing["platform"] or device.platform
        existing["metadata"].update(dict(device.metadata))
        for key, value in device.hardware_ids.items():
            existing["hardware_ids"].setdefault(key, value)
        for backend in device.backends:
            backend_id = backend.get("backend_id")
            if not backend_id:
                continue
            current = existing["backends"].get(backend_id)
            if current is None:
                existing["backends"][backend_id] = dict(backend)
            else:
                current["pool_id"] = current.get("pool_id") or backend.get("pool_id")
                current["pool_ids"] = sorted(set(current.get("pool_ids") or []) | set(backend.get("pool_ids") or []))
                current["kind"] = current.get("kind") or backend.get("kind")
                current["label"] = current.get("label") or backend.get("label")
                current["metadata"].update(backend.get("metadata") or {})
        for pool in device.pools:
            pool_id = pool.get("pool_id")
            if not pool_id:
                continue
            current = existing["pools"].get(pool_id)
            if current is None:
                existing["pools"][pool_id] = dict(pool)
            else:
                current["kind"] = current.get("kind") or pool.get("kind")
                current["label"] = current.get("label") or pool.get("label")
                current["metadata"].update(pool.get("metadata") or {})
    combined: list[RegisteredDevice] = []
    for device_id in sorted(accumulated):
        item = accumulated[device_id]
        combined.append(
            RegisteredDevice(
                device_id=device_id,
                name=item["name"],
                platform=item["platform"],
                authenticated=item["authenticated"],
                operator_bound=item["operator_bound"],
                backends=tuple(item["backends"][key] for key in sorted(item["backends"])),
                pools=tuple(item["pools"][key] for key in sorted(item["pools"])),
                hardware_ids=item["hardware_ids"],
                metadata=item["metadata"],
            )
        )
    return combined, rejected


# ---------------------------------------------------------------------------
# Conflicts and observation merging
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentityConflict:
    """A queued identity issue requiring operator review/resolution."""

    kind: str
    reason: str
    device_ids: tuple[str, ...] = ()
    observation: EndpointObservation | None = None
    observed_at: float = 0.0
    details: Mapping[str, Any] = field(default_factory=dict)
    status: str = "pending"
    resolution: str | None = None
    resolved_device_id: str | None = None
    conflict_id: str = field(init=False)

    def __post_init__(self) -> None:
        kind = _text(self.kind)
        reason = _text(self.reason)
        if not kind or not reason:
            raise ValueError("conflict kind and reason are required")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "device_ids", tuple(sorted({_text(item) for item in self.device_ids if _text(item)})))
        details = dict(self.details) if isinstance(self.details, Mapping) else {}
        object.__setattr__(self, "details", details)
        parts = [kind, reason, ",".join(self.device_ids)]
        if self.observation is not None:
            parts.extend(
                [
                    self.observation.endpoint,
                    self.observation.transport,
                    self.observation.source,
                    self.observation.service_name or "",
                    f"{self.observation.observed_at:.6f}",
                ]
            )
        digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]
        object.__setattr__(self, "conflict_id", digest)

    def as_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "kind": self.kind,
            "reason": self.reason,
            "device_ids": list(self.device_ids),
            "observation": self.observation.as_dict() if self.observation is not None else None,
            "observed_at": self.observed_at,
            "details": dict(self.details),
            "status": self.status,
            "resolution": self.resolution,
            "resolved_device_id": self.resolved_device_id,
        }


class ConflictQueue:
    """Deterministic in-memory queue for identity conflicts."""

    def __init__(self, conflicts: Iterable[IdentityConflict] = ()) -> None:
        self._items: dict[str, IdentityConflict] = {}
        for conflict in conflicts or ():
            if isinstance(conflict, IdentityConflict):
                self._items[conflict.conflict_id] = conflict

    def add(self, conflict: IdentityConflict) -> IdentityConflict:
        if not isinstance(conflict, IdentityConflict):
            raise TypeError("conflict must be an IdentityConflict")
        self._items[conflict.conflict_id] = conflict
        return conflict

    def pending(self) -> list[IdentityConflict]:
        rows = [item for item in self._items.values() if item.status == "pending"]
        return sorted(rows, key=lambda item: (item.observed_at, item.kind, item.conflict_id))

    def all(self) -> list[IdentityConflict]:
        return sorted(self._items.values(), key=lambda item: (item.observed_at, item.kind, item.conflict_id))

    def resolve(
        self,
        conflict_id: str,
        *,
        resolution: str = "resolved",
        device_id: str | None = None,
    ) -> IdentityConflict | None:
        conflict = self._items.get(_text(conflict_id))
        if conflict is None:
            return None
        if device_id is not None and device_id not in conflict.device_ids:
            device_ids = tuple(sorted(set(conflict.device_ids) | {_text(device_id)}))
        else:
            device_ids = conflict.device_ids
        updated = replace(
            conflict,
            device_ids=device_ids,
            status="resolved",
            resolution=_text(resolution) or "resolved",
            resolved_device_id=_optional_text(device_id),
        )
        self._items.pop(conflict.conflict_id, None)
        self._items[updated.conflict_id] = updated
        return updated

    def as_list(self, *, pending_only: bool = False) -> list[dict[str, Any]]:
        rows = self.pending() if pending_only else self.all()
        return [item.as_dict() for item in rows]


@dataclass
class ObservationMergeResult:
    """Result of merging observations with expiry/conflict policy."""

    now: float
    by_device: dict[str, tuple[EndpointObservation, ...]]
    observations: tuple[EndpointObservation, ...]
    unclaimed: tuple[EndpointObservation, ...]
    conflicts: tuple[IdentityConflict, ...]
    rejected: tuple[dict[str, Any], ...]
    bindings: dict[str, str]
    duplicate_service_names: dict[str, tuple[str, ...]]
    conflict_queue: ConflictQueue

    def active_for(self, device_id: str) -> tuple[EndpointObservation, ...]:
        return self.by_device.get(device_id, ())


def _set_binding(bindings: dict[str, str], device_id: str, binding: str) -> None:
    rank = {"unauthenticated": 0, "operator": 1, "authenticated": 2}
    current = bindings.get(device_id, "unauthenticated")
    if rank.get(binding, 0) > rank.get(current, 0):
        bindings[device_id] = binding


def merge_observations(
    observations: Iterable[EndpointObservation],
    *,
    now: float | None = None,
    registered_devices: Iterable[RegisteredDevice | Mapping[str, Any]] = (),
    conflict_queue: ConflictQueue | None = None,
) -> ObservationMergeResult:
    """Filter observations by expiry, detect identity conflicts and merge by ID.

    Observations are grouped exclusively by claimed ``device_id``.  An
    endpoint claimed by two identities, conflicting hardware hints, anonymous
    observations and unauthenticated claims are queued; conflicted endpoints
    are excluded from active per-device observations.  Expired or future-dated
    observations are rejected.
    """
    current = _now_value(now)
    queue = conflict_queue if isinstance(conflict_queue, ConflictQueue) else ConflictQueue()
    registered = _coerce_registered_devices(registered_devices)
    regs_by_id = {device.device_id: device for device in registered}
    bindings: dict[str, str] = {device.device_id: device.binding for device in registered}

    rejected: list[dict[str, Any]] = []
    active: list[EndpointObservation] = []
    for raw in observations if observations is not None else ():
        if not isinstance(raw, EndpointObservation):
            rejected.append({"observation": repr(raw), "reason": "invalid_type"})
            continue
        if raw.observed_at > current:
            rejected.append({"observation": raw.as_dict(), "reason": "future_dated"})
            continue
        if raw.expires_at <= current:
            rejected.append({"observation": raw.as_dict(), "reason": "expired"})
            continue
        active.append(raw)

    active.sort(
        key=lambda item: (
            item.device_id or "",
            item.transport,
            item.endpoint,
            item.source,
            item.observed_at,
        )
    )

    for observation in active:
        if not observation.device_id:
            continue
        if observation.source == SOURCE_REGISTRY and observation.metadata.get("authenticated") is True:
            _set_binding(bindings, observation.device_id, "authenticated")
        elif observation.source == SOURCE_OPERATOR and observation.metadata.get("operator_bound") is True:
            _set_binding(bindings, observation.device_id, "operator")

    # Hardware hints are conflict evidence only; they never merge identities.
    reg_hardware: dict[str, dict[str, str]] = {
        device.device_id: dict(device.hardware_ids) for device in registered
    }
    evidence: dict[tuple[str, str], set[str]] = {}
    for device_id in sorted(reg_hardware):
        for key, value in sorted(reg_hardware[device_id].items()):
            evidence.setdefault((key, value), set()).add(device_id)
    for (key, value), device_ids in sorted(evidence.items()):
        if len(device_ids) > 1:
            queue.add(
                IdentityConflict(
                    kind="identity_conflict",
                    reason="hardware_identity_conflict",
                    device_ids=tuple(sorted(device_ids)),
                    observed_at=current,
                    details={"hardware_id": key, "value": value, "evidence": "registration"},
                )
            )

    conflicted_ids: set[int] = set()
    observed_hardware_by_device: dict[str, dict[str, str]] = {}
    for observation in active:
        if not observation.device_id:
            continue
        hardware = _hardware_ids_from(observation.metadata)
        for key, value in sorted(hardware.items()):
            registered_value = reg_hardware.get(observation.device_id, {}).get(key)
            if registered_value is not None and registered_value != value:
                queue.add(
                    IdentityConflict(
                        kind="identity_conflict",
                        reason="hardware_mismatch",
                        device_ids=(observation.device_id,),
                        observation=observation,
                        observed_at=current,
                        details={
                            "hardware_id": key,
                            "registered": registered_value,
                            "observed": value,
                        },
                    )
                )
                conflicted_ids.add(id(observation))
                break
            prior = evidence.get((key, value))
            if prior and any(other != observation.device_id for other in prior):
                queue.add(
                    IdentityConflict(
                        kind="identity_conflict",
                        reason="hardware_identity_conflict",
                        device_ids=tuple(sorted(set(prior) | {observation.device_id})),
                        observation=observation,
                        observed_at=current,
                        details={"hardware_id": key, "value": value},
                    )
                )
                conflicted_ids.add(id(observation))
                break
        if id(observation) in conflicted_ids:
            continue
        device_seen = observed_hardware_by_device.setdefault(observation.device_id, {})
        for key, value in sorted(hardware.items()):
            if key in device_seen and device_seen[key] != value:
                queue.add(
                    IdentityConflict(
                        kind="identity_conflict",
                        reason="hardware_mismatch",
                        device_ids=(observation.device_id,),
                        observation=observation,
                        observed_at=current,
                        details={
                            "hardware_id": key,
                            "previous": device_seen[key],
                            "observed": value,
                        },
                    )
                )
                conflicted_ids.add(id(observation))
                break
            evidence.setdefault((key, value), set()).add(observation.device_id)
            device_seen[key] = value

    service_names: dict[str, set[str]] = {}
    for device_id, device in regs_by_id.items():
        if device.name:
            service_names.setdefault(device.name.lower(), set()).add(device_id)
    for observation in active:
        if observation.device_id and id(observation) not in conflicted_ids and observation.service_name:
            service_names.setdefault(observation.service_name.lower(), set()).add(observation.device_id)

    unclaimed: list[EndpointObservation] = []
    claimed: list[EndpointObservation] = []
    for observation in active:
        if id(observation) in conflicted_ids:
            continue
        if not observation.device_id:
            unclaimed.append(observation)
            candidates = (
                sorted(service_names.get(observation.service_name.lower(), set()))
                if observation.service_name
                else []
            )
            if len(candidates) > 1:
                reason = "ambiguous_service_name"
            elif candidates:
                reason = "unclaimed_service_name"
            else:
                reason = "missing_device_id"
            queue.add(
                IdentityConflict(
                    kind="ambiguous_identity",
                    reason=reason,
                    device_ids=tuple(candidates),
                    observation=observation,
                    observed_at=current,
                    details={
                        "service_name": observation.service_name,
                        "candidates": candidates,
                        "endpoint": observation.endpoint,
                        "source": observation.source,
                    },
                )
            )
            continue
        claimed.append(observation)

    endpoint_groups: dict[tuple[str, str], list[EndpointObservation]] = {}
    for observation in claimed:
        endpoint_groups.setdefault((observation.transport, observation.endpoint), []).append(observation)
    conflicted_endpoint_ids: set[int] = set()
    for (transport, endpoint), group in sorted(endpoint_groups.items()):
        device_ids = sorted({item.device_id for item in group if item.device_id})
        if len(device_ids) <= 1:
            continue
        for observation in group:
            conflicted_endpoint_ids.add(id(observation))
            queue.add(
                IdentityConflict(
                    kind="address_conflict",
                    reason="endpoint_claimed_by_multiple_devices",
                    device_ids=tuple(device_ids),
                    observation=observation,
                    observed_at=current,
                    details={
                        "transport": transport,
                        "endpoint": endpoint,
                        "claimed_by": device_ids,
                    },
                )
            )
    accepted = [item for item in claimed if id(item) not in conflicted_endpoint_ids]

    grouped: dict[str, list[EndpointObservation]] = {}
    for observation in accepted:
        if observation.device_id:
            grouped.setdefault(observation.device_id, []).append(observation)
            bindings.setdefault(observation.device_id, "unauthenticated")
    for device_id in sorted(grouped):
        binding = bindings.get(device_id, "unauthenticated")
        if binding in {"authenticated", "operator"}:
            continue
        group = sorted(
            grouped[device_id],
            key=lambda item: (-item.observed_at, item.endpoint, item.source),
        )
        representative = group[0]
        reason = (
            "device_binding_not_authenticated"
            if device_id in regs_by_id
            else "unregistered_device_claim"
        )
        queue.add(
            IdentityConflict(
                kind="unauthenticated_identity",
                reason=reason,
                device_ids=(device_id,),
                observation=representative,
                observed_at=current,
                details={
                    "binding": binding,
                    "sources": sorted({item.source for item in group}),
                    "observation_count": len(group),
                },
            )
        )

    name_to_devices: dict[str, set[str]] = {}
    for device_id, device in regs_by_id.items():
        if device.name:
            name_to_devices.setdefault(device.name.lower(), set()).add(device_id)
    for observation in accepted:
        if observation.device_id and observation.service_name:
            name_to_devices.setdefault(observation.service_name.lower(), set()).add(observation.device_id)
    duplicate_service_names = {
        name: tuple(sorted(device_ids))
        for name, device_ids in sorted(name_to_devices.items())
        if len(device_ids) > 1
    }

    by_device: dict[str, tuple[EndpointObservation, ...]] = {}
    for device_id in sorted(grouped):
        group = sorted(
            grouped[device_id],
            key=lambda item: (
                item.transport,
                item.address,
                item.port,
                -item.observed_at,
                item.source,
            ),
        )
        by_device[device_id] = tuple(group)

    pending = tuple(sorted(queue.pending(), key=lambda item: (item.observed_at, item.kind, item.conflict_id)))
    return ObservationMergeResult(
        now=current,
        by_device=by_device,
        observations=tuple(accepted),
        unclaimed=tuple(unclaimed),
        conflicts=pending,
        rejected=tuple(rejected),
        bindings={key: bindings[key] for key in sorted(bindings)},
        duplicate_service_names=duplicate_service_names,
        conflict_queue=queue,
    )


# ---------------------------------------------------------------------------
# Transport policy and endpoint selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransportPolicy:
    """Per-service ordered transport allow-list."""

    rpc_data: tuple[str, ...] = (TRANSPORT_LAN,)
    telemetry: tuple[str, ...] = (TRANSPORT_LAN, TRANSPORT_TAILSCALE)
    control: tuple[str, ...] = (TRANSPORT_LAN, TRANSPORT_TAILSCALE)

    def __post_init__(self) -> None:
        for service in (SERVICE_RPC_DATA, SERVICE_TELEMETRY, SERVICE_CONTROL):
            raw = getattr(self, service)
            if isinstance(raw, str):
                raw = (raw,)
            normalized: list[str] = []
            for item in raw:
                transport = normalize_transport(item)
                if transport not in normalized:
                    normalized.append(transport)
            object.__setattr__(self, service, tuple(normalized))

    def transports_for(self, service: str) -> tuple[str, ...]:
        name = _text(service).lower()
        if name not in SERVICES:
            raise ValueError(f"unsupported service class: {service!r}")
        return tuple(getattr(self, name))

    def allows(self, transport: str, service: str) -> bool:
        return normalize_transport(transport) in self.transports_for(service)


DEFAULT_TRANSPORT_POLICY = TransportPolicy()


def transport_allowed(
    transport: str,
    service: str = SERVICE_RPC_DATA,
    *,
    policy: TransportPolicy = DEFAULT_TRANSPORT_POLICY,
) -> bool:
    return policy.allows(transport, service)


def effective_transport_order(
    service: str,
    *,
    policy: TransportPolicy | None = None,
    allow_tailscale_rpc: bool = False,
    allow_loopback: bool = False,
) -> tuple[str, ...]:
    """Ordered transports for ``service`` with explicit escape hatches.

    ``rpc_data`` defaults to LAN only.  Passing ``allow_tailscale_rpc=True`` or
    ``allow_loopback=True`` opts in explicitly; telemetry/control already allow
    Tailscale fallback by default.
    """
    active = policy or DEFAULT_TRANSPORT_POLICY
    order = list(active.transports_for(service))
    if allow_loopback and TRANSPORT_LOOPBACK not in order:
        order.append(TRANSPORT_LOOPBACK)
    if allow_tailscale_rpc and TRANSPORT_TAILSCALE not in order:
        order.append(TRANSPORT_TAILSCALE)
    return tuple(order)


def _observation_sort_key(observation: EndpointObservation, order_index: Mapping[str, int]) -> tuple[Any, ...]:
    return (
        order_index[observation.transport],
        -observation.observed_at,
        -observation.expires_at,
        -_SOURCE_PRIORITY.get(observation.source, 0),
        observation.address,
        observation.port,
    )


def _choose_observation(
    observations: Iterable[EndpointObservation],
    *,
    now: float,
    transport_order: tuple[str, ...],
    reachable: Iterable[str] | None = None,
) -> EndpointObservation | None:
    order_index = {transport: index for index, transport in enumerate(transport_order)}
    allowed_endpoints: set[str] | None = None
    if reachable is not None:
        allowed_endpoints = {
            normalized
            for normalized in (normalize_endpoint_text(item) for item in reachable)
            if normalized
        }
    candidates: list[EndpointObservation] = []
    for observation in observations:
        if observation.transport not in order_index:
            continue
        if not observation.is_fresh(now):
            continue
        if allowed_endpoints is not None and observation.endpoint not in allowed_endpoints:
            continue
        candidates.append(observation)
    if not candidates:
        return None
    return min(candidates, key=lambda item: _observation_sort_key(item, order_index))


def _as_merge_result(
    source: ObservationMergeResult | Iterable[EndpointObservation],
    *,
    now: float | None,
) -> ObservationMergeResult:
    if isinstance(source, ObservationMergeResult):
        return source
    return merge_observations(source, now=now)


def select_observation(
    source: ObservationMergeResult | Iterable[EndpointObservation],
    *,
    device_id: str,
    service: str = SERVICE_RPC_DATA,
    now: float | None = None,
    policy: TransportPolicy = DEFAULT_TRANSPORT_POLICY,
    allow_tailscale_rpc: bool = False,
    allow_loopback: bool = False,
    reachable: Iterable[str] | None = None,
) -> EndpointObservation | None:
    """Choose the best fresh observation for one device/service class."""
    merge_result = _as_merge_result(source, now=now)
    current = _now_value(now if now is not None else merge_result.now)
    order = effective_transport_order(
        service,
        policy=policy,
        allow_tailscale_rpc=allow_tailscale_rpc,
        allow_loopback=allow_loopback,
    )
    chosen = _choose_observation(
        merge_result.active_for(_text(device_id)),
        now=current,
        transport_order=order,
        reachable=reachable,
    )
    return chosen


def select_endpoint(
    source: ObservationMergeResult | Iterable[EndpointObservation],
    *,
    device_id: str,
    service: str = SERVICE_RPC_DATA,
    now: float | None = None,
    policy: TransportPolicy = DEFAULT_TRANSPORT_POLICY,
    allow_tailscale_rpc: bool = False,
    allow_loopback: bool = False,
    reachable: Iterable[str] | None = None,
) -> str | None:
    chosen = select_observation(
        source,
        device_id=device_id,
        service=service,
        now=now,
        policy=policy,
        allow_tailscale_rpc=allow_tailscale_rpc,
        allow_loopback=allow_loopback,
        reachable=reachable,
    )
    return chosen.endpoint if chosen is not None else None


def resolve_endpoints(
    source: ObservationMergeResult | Iterable[EndpointObservation],
    *,
    service: str = SERVICE_RPC_DATA,
    now: float | None = None,
    policy: TransportPolicy = DEFAULT_TRANSPORT_POLICY,
    allow_tailscale_rpc: bool = False,
    allow_loopback: bool = False,
    reachable: Iterable[str] | None = None,
    device_ids: Iterable[str] | None = None,
) -> dict[str, str]:
    """Return deterministic ``{device_id: endpoint}`` for fresh observations."""
    merge_result = _as_merge_result(source, now=now)
    current = _now_value(now if now is not None else merge_result.now)
    order = effective_transport_order(
        service,
        policy=policy,
        allow_tailscale_rpc=allow_tailscale_rpc,
        allow_loopback=allow_loopback,
    )
    candidates = sorted(set(merge_result.by_device) | set(device_ids or ()))
    resolved: dict[str, str] = {}
    for device_id in candidates:
        chosen = _choose_observation(
            merge_result.active_for(device_id),
            now=current,
            transport_order=order,
            reachable=reachable,
        )
        if chosen is not None:
            resolved[device_id] = chosen.endpoint
    return resolved


# ---------------------------------------------------------------------------
# Inventory materialization
# ---------------------------------------------------------------------------


def _freshness(
    now: float,
    observations: Iterable[EndpointObservation] = (),
    samples: Iterable[TelemetrySample] = (),
) -> dict[str, Any]:
    obs_list = list(observations)
    sample_list = list(samples)
    observed_times = [item.observed_at for item in obs_list] + [item.observed_at for item in sample_list]
    received_times = [item.received_at for item in sample_list]
    expiries = [item.expires_at for item in obs_list] + [item.expires_at for item in sample_list]
    has_evidence = bool(observed_times or expiries)
    latest_observed = max(observed_times) if observed_times else None
    return {
        "now": now,
        "fresh": has_evidence,
        "latest_observed_at": latest_observed,
        "latest_received_at": max(received_times) if received_times else None,
        "earliest_expires_at": min(expiries) if expiries else None,
        "latest_expires_at": max(expiries) if expiries else None,
        "age_s": (now - latest_observed) if latest_observed is not None else None,
    }


def _address_row(observation: EndpointObservation, now: float) -> dict[str, Any]:
    return {
        "address": observation.address,
        "port": observation.port,
        "endpoint": observation.endpoint,
        "transport": observation.transport,
        "source": observation.source,
        "service_name": observation.service_name,
        "observed_at": observation.observed_at,
        "expires_at": observation.expires_at,
        "age_s": now - observation.observed_at,
        "expires_in_s": observation.expires_at - now,
        "fresh": True,
        "metadata": dict(observation.metadata),
        "provenance": {
            "source": observation.source,
            "transport": observation.transport,
            "service_name": observation.service_name,
        },
    }


def _metrics_map(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
    for raw in rows:
        metric = _optional_text(raw.get("metric"))
        if not metric:
            continue
        rank = (
            raw.get("observed_at") or 0.0,
            raw.get("received_at") or 0.0,
            raw.get("expires_at") or 0.0,
            str(raw.get("sample_id") or ""),
        )
        previous = latest.get(metric)
        if previous is None or rank > previous[0]:
            latest[metric] = (rank, dict(raw))
    return {metric: latest[metric][1] for metric in sorted(latest)}


def _telemetry_provenance(
    samples: Iterable[TelemetrySample],
    *,
    registered: bool = False,
) -> dict[str, Any]:
    sample_list = list(samples)
    sources = sorted({item.source for item in sample_list})
    return {
        "sources": sources,
        "registered": bool(registered),
        "telemetry_sources": sources,
        "methods": sorted({item.method for item in sample_list}),
        "sample_ids": sorted({item.sample_id for item in sample_list}),
    }


def _device_endpoint_selection(
    observations: list[EndpointObservation],
    *,
    now: float,
    policy: TransportPolicy,
) -> tuple[dict[str, str | None], dict[str, dict[str, Any] | None]]:
    endpoints: dict[str, str | None] = {}
    selection: dict[str, dict[str, Any] | None] = {}
    for service in sorted(SERVICES):
        order = effective_transport_order(service, policy=policy)
        chosen = _choose_observation(
            observations,
            now=now,
            transport_order=order,
            reachable=None,
        )
        if chosen is None:
            endpoints[service] = None
            selection[service] = None
            continue
        endpoints[service] = chosen.endpoint
        selection[service] = {
            "endpoint": chosen.endpoint,
            "address": chosen.address,
            "port": chosen.port,
            "transport": chosen.transport,
            "source": chosen.source,
            "observed_at": chosen.observed_at,
            "expires_at": chosen.expires_at,
            "provenance": {
                "source": chosen.source,
                "transport": chosen.transport,
            },
        }
    return endpoints, selection


def materialize_inventory(
    observations: Iterable[EndpointObservation] = (),
    telemetry: Iterable[TelemetrySample] = (),
    registered_devices: Iterable[RegisteredDevice | Mapping[str, Any]] = (),
    *,
    now: float | None = None,
    policy: TransportPolicy = DEFAULT_TRANSPORT_POLICY,
    assumptions: Iterable[ResourceAssumption | Mapping[str, Any]] = (),
    max_future_skew_s: float = 0.0,
) -> dict[str, Any]:
    """Materialize canonical device/backend/pool inventory rows.

    Devices may be sourced from registered records and/or active observations;
    no static configuration list is required.  Rows carry binding/trust state,
    active addresses, per-service selected endpoints, freshness, provenance,
    and quality-separated resource data.  Pools are global by ``pool_id`` so
    shared physical memory is represented once with deduped per-metric values.
    """
    if not isinstance(policy, TransportPolicy):
        raise TypeError("policy must be a TransportPolicy")
    current = _now_value(now)
    registered, rejected_devices = _combine_registered_devices(registered_devices)
    merge_result = merge_observations(
        observations,
        now=current,
        registered_devices=registered,
    )
    bindings = dict(merge_result.bindings)

    rejected_telemetry: list[dict[str, Any]] = []
    accepted_samples: list[TelemetrySample] = []
    for raw in telemetry if telemetry is not None else ():
        if not isinstance(raw, TelemetrySample):
            rejected_telemetry.append({"sample": repr(raw), "reason": "invalid_type"})
            continue
        reason = telemetry_sample_error(raw, now=current, max_future_skew_s=max_future_skew_s)
        if reason is not None:
            rejected_telemetry.append(
                {
                    "sample_id": raw.sample_id,
                    "device_id": raw.device_id,
                    "reason": reason,
                }
            )
            continue
        accepted_samples.append(raw)

    # Device identity records.  Expected values are created from registration
    # first; later discovery observations can only add a provisional device.
    device_info: dict[str, dict[str, Any]] = {}
    backend_info: dict[tuple[str, str], dict[str, Any]] = {}
    pool_decls: dict[str, dict[str, Any]] = {}
    pool_members: dict[str, set[tuple[str, str | None]]] = {}

    def ensure_pool(pool_id: str, *, kind: str | None = None, label: str | None = None,
                    metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        declaration = pool_decls.get(pool_id)
        if declaration is None:
            declaration = {
                "pool_id": pool_id,
                "kind": kind,
                "label": label,
                "metadata": dict(metadata or {}),
                "declared_by": set(),
            }
            pool_decls[pool_id] = declaration
        else:
            declaration["kind"] = declaration.get("kind") or kind
            declaration["label"] = declaration.get("label") or label
            if metadata:
                for key, value in metadata.items():
                    declaration["metadata"].setdefault(key, value)
        return declaration

    for device in registered:
        binding = device.binding
        if binding == "unauthenticated" and bindings.get(device.device_id) in {"authenticated", "operator"}:
            binding = bindings[device.device_id]
        device_info[device.device_id] = {
            "device_id": device.device_id,
            "name": device.name,
            "platform": device.platform,
            "binding": binding,
            "trusted": binding in {"authenticated", "operator"},
            "registration": {
                "present": True,
                "authenticated": bool(device.authenticated or binding == "authenticated"),
                "operator_bound": bool(device.operator_bound or binding == "operator"),
                "name": device.name,
                "platform": device.platform,
            },
            "metadata": dict(device.metadata),
            "hardware_ids": dict(device.hardware_ids),
            "backends": set(),
            "pool_ids": set(),
        }
        for pool in device.pools:
            pool_id = pool.get("pool_id")
            if not pool_id:
                continue
            declaration = ensure_pool(
                pool_id,
                kind=pool.get("kind"),
                label=pool.get("label"),
                metadata=pool.get("metadata") if isinstance(pool.get("metadata"), Mapping) else None,
            )
            declaration["declared_by"].add(("device", device.device_id))
        for backend in device.backends:
            backend_id = _optional_text(backend.get("backend_id"))
            if not backend_id:
                continue
            pool_id = _optional_text(backend.get("pool_id"))
            pool_ids = set()
            if pool_id:
                pool_ids.add(pool_id)
            extra = backend.get("pool_ids")
            if isinstance(extra, (list, tuple, set)):
                for item in extra:
                    text = _optional_text(item)
                    if text:
                        pool_ids.add(text)
            key = (device.device_id, backend_id)
            existing = backend_info.get(key)
            if existing is None:
                existing = {
                    "device_id": device.device_id,
                    "backend_id": backend_id,
                    "pool_id": pool_id,
                    "pool_ids": set(pool_ids),
                    "kind": backend.get("kind"),
                    "label": backend.get("label"),
                    "metadata": dict(backend.get("metadata") or {})
                    if isinstance(backend.get("metadata"), Mapping)
                    else {},
                    "registered": True,
                }
                backend_info[key] = existing
            else:
                existing["pool_id"] = existing.get("pool_id") or pool_id
                existing["pool_ids"].update(pool_ids)
                existing["kind"] = existing.get("kind") or backend.get("kind")
                existing["label"] = existing.get("label") or backend.get("label")
                if isinstance(backend.get("metadata"), Mapping):
                    existing["metadata"].update(backend["metadata"])
            device_info[device.device_id]["backends"].add(backend_id)
            for pid in sorted(pool_ids):
                declaration = ensure_pool(pid)
                declaration["declared_by"].add(("backend", device.device_id, backend_id))
                pool_members.setdefault(pid, set()).add((device.device_id, backend_id))
                device_info[device.device_id]["pool_ids"].add(pid)
                existing["pool_ids"].add(pid)
                if not existing.get("pool_id"):
                    existing["pool_id"] = pid

    for device_id in sorted(merge_result.by_device):
        observations_for_device = merge_result.by_device[device_id]
        binding = bindings.get(device_id, "unauthenticated")
        if device_id not in device_info:
            latest = sorted(
                observations_for_device,
                key=lambda item: (-item.observed_at, item.endpoint, item.source),
            )[0]
            metadata = dict(latest.metadata)
            name = (
                _optional_text(metadata.get("name"))
                or next((item.service_name for item in observations_for_device if item.service_name), None)
                or device_id
            )
            platform = _optional_text(metadata.get("platform"))
            device_info[device_id] = {
                "device_id": device_id,
                "name": name,
                "platform": platform,
                "binding": binding,
                "trusted": binding in {"authenticated", "operator"},
                "registration": None,
                "metadata": metadata,
                "hardware_ids": {},
                "backends": set(),
                "pool_ids": set(),
            }
        else:
            row = device_info[device_id]
            if not row.get("name"):
                row["name"] = next(
                    (item.service_name for item in observations_for_device if item.service_name),
                    device_id,
                )
            if not row.get("platform"):
                row["platform"] = next(
                    (
                        _optional_text(item.metadata.get("platform"))
                        for item in observations_for_device
                        if _optional_text(item.metadata.get("platform"))
                    ),
                    None,
                )

    for sample in accepted_samples:
        if sample.device_id not in device_info:
            rejected_telemetry.append(
                {
                    "sample_id": sample.sample_id,
                    "device_id": sample.device_id,
                    "reason": "unknown_device",
                }
            )
            continue
    accepted_samples = [sample for sample in accepted_samples if sample.device_id in device_info]

    for sample in accepted_samples:
        device_id = sample.device_id
        if sample.backend_id:
            key = (device_id, sample.backend_id)
            backend = backend_info.get(key)
            if backend is None:
                backend = {
                    "device_id": device_id,
                    "backend_id": sample.backend_id,
                    "pool_id": sample.pool_id,
                    "pool_ids": set(),
                    "kind": None,
                    "label": None,
                    "metadata": {},
                    "registered": False,
                }
                backend_info[key] = backend
            device_info[device_id]["backends"].add(sample.backend_id)
            if sample.pool_id:
                backend["pool_ids"].add(sample.pool_id)
                if not backend.get("pool_id"):
                    backend["pool_id"] = sample.pool_id
        if sample.pool_id:
            declaration = ensure_pool(sample.pool_id)
            declaration["declared_by"].add(("telemetry", device_id, sample.backend_id or ""))
            pool_members.setdefault(sample.pool_id, set()).add((device_id, sample.backend_id))
            device_info[device_id]["pool_ids"].add(sample.pool_id)
            if sample.backend_id:
                backend_info[(device_id, sample.backend_id)]["pool_ids"].add(sample.pool_id)

    resource_view = build_resource_view(
        accepted_samples,
        now=current,
        assumptions=assumptions,
        max_future_skew_s=max_future_skew_s,
    )
    measured_rows = resource_view["measured"]
    assumption_rows = resource_view["assumptions"]
    unavailable_rows = resource_view["unavailable"]
    rejected_assumptions = [
        item for item in resource_view.get("rejected", []) if item.get("kind") == "assumption"
    ]
    rejected_telemetry.extend(
        item for item in resource_view.get("rejected", []) if item.get("kind") == "sample"
    )

    device_rows: list[dict[str, Any]] = []
    for device_id in sorted(device_info):
        info = device_info[device_id]
        observations_for_device = list(merge_result.by_device.get(device_id, ()))
        samples_for_device = [item for item in accepted_samples if item.device_id == device_id]
        addresses = sorted(
            (_address_row(item, current) for item in observations_for_device),
            key=lambda row: (
                row["transport"],
                row["address"],
                row["port"],
                -row["observed_at"],
                row["source"],
            ),
        )
        endpoints, endpoint_selection = _device_endpoint_selection(
            observations_for_device,
            now=current,
            policy=policy,
        )
        device_measured = [
            row
            for row in measured_rows
            if row.get("device_id") == device_id
            and not row.get("backend_id")
            and not row.get("pool_id")
        ]
        device_assumptions = [
            row
            for row in assumption_rows
            if row.get("device_id") == device_id
            and not row.get("backend_id")
            and not row.get("pool_id")
        ]
        device_unavailable = [
            row
            for row in unavailable_rows
            if row.get("device_id") == device_id
            and not row.get("backend_id")
            and not row.get("pool_id")
        ]
        registration = dict(info["registration"]) if info.get("registration") else None
        observation_sources = sorted({item.source for item in observations_for_device})
        telemetry_sources = sorted({item.source for item in samples_for_device})
        sources = sorted(
            set(observation_sources)
            | set(telemetry_sources)
            | ({"registration"} if registration is not None else set())
        )
        provenance = {
            "sources": sources,
            "registration": registration,
            "observation_sources": observation_sources,
            "telemetry_sources": telemetry_sources,
            "methods": sorted({item.method for item in samples_for_device}),
            "sample_ids": sorted({item.sample_id for item in samples_for_device}),
            "service_names": sorted(
                {item.service_name for item in observations_for_device if item.service_name}
            ),
        }
        device_rows.append(
            {
                "device_id": device_id,
                "name": info.get("name"),
                "platform": info.get("platform"),
                "binding": info["binding"],
                "trusted": bool(info["trusted"]),
                "authenticated": info["binding"] == "authenticated",
                "operator_bound": info["binding"] == "operator"
                or bool((registration or {}).get("operator_bound")),
                "registration": registration,
                "addresses": addresses,
                "endpoints": endpoints,
                "endpoint_selection": endpoint_selection,
                "backends": sorted(info["backends"]),
                "backend_count": len(info["backends"]),
                "pools": sorted(info["pool_ids"]),
                "pool_count": len(info["pool_ids"]),
                "metrics": _metrics_map(device_measured),
                "assumptions": sorted(device_assumptions, key=_assumption_sort_key),
                "unavailable": sorted(device_unavailable, key=_assumption_sort_key),
                "freshness": _freshness(current, observations_for_device, samples_for_device),
                "sources": sources,
                "provenance": provenance,
                "metadata": dict(info.get("metadata") or {}),
            }
        )

    backend_rows: list[dict[str, Any]] = []
    for (device_id, backend_id) in sorted(backend_info):
        backend = backend_info[(device_id, backend_id)]
        samples_for_backend = [
            item
            for item in accepted_samples
            if item.device_id == device_id and item.backend_id == backend_id
        ]
        backend_measured = [
            row
            for row in measured_rows
            if row.get("device_id") == device_id and row.get("backend_id") == backend_id
        ]
        backend_assumptions = [
            row
            for row in assumption_rows
            if row.get("device_id") == device_id and row.get("backend_id") == backend_id
        ]
        backend_unavailable = [
            row
            for row in unavailable_rows
            if row.get("device_id") == device_id and row.get("backend_id") == backend_id
        ]
        pool_ids = sorted(backend["pool_ids"])
        primary_pool = backend.get("pool_id") if backend.get("pool_id") in pool_ids else (
            pool_ids[0] if len(pool_ids) == 1 else None
        )
        backend_rows.append(
            {
                "device_id": device_id,
                "backend_id": backend_id,
                "backend_key": f"{device_id}:{backend_id}",
                "pool_id": primary_pool,
                "pool_ids": pool_ids,
                "kind": backend.get("kind"),
                "label": backend.get("label"),
                "metadata": dict(backend.get("metadata") or {}),
                "registered": bool(backend.get("registered")),
                "metrics": _metrics_map(backend_measured),
                "assumptions": sorted(backend_assumptions, key=_assumption_sort_key),
                "unavailable": sorted(backend_unavailable, key=_assumption_sort_key),
                "freshness": _freshness(current, (), samples_for_backend),
                "provenance": _telemetry_provenance(
                    samples_for_backend,
                    registered=bool(backend.get("registered")),
                ),
            }
        )

    pool_rows: list[dict[str, Any]] = []
    for pool_id in sorted(pool_decls):
        declaration = pool_decls[pool_id]
        members = sorted(
            pool_members.get(pool_id, set()),
            key=lambda member: (member[0], member[1] or ""),
        )
        member_rows = [
            {"device_id": member[0], "backend_id": member[1]}
            for member in members
        ]
        device_ids = sorted({member[0] for member in members})
        if not device_ids:
            device_ids = sorted(
                {
                    entry[1]
                    for entry in declaration.get("declared_by", set())
                    if entry and entry[0] == "device"
                }
            )
        backend_ids = sorted({member[1] for member in members if member[1]})
        samples_for_pool = [
            item for item in accepted_samples if item.pool_id == pool_id
        ]
        pool_measured = [row for row in measured_rows if row.get("pool_id") == pool_id]
        pool_assumptions = [row for row in assumption_rows if row.get("pool_id") == pool_id]
        pool_unavailable = [row for row in unavailable_rows if row.get("pool_id") == pool_id]
        declared_by = sorted(
            ":".join(str(part) for part in entry if part is not None)
            for entry in declaration.get("declared_by", set())
        )
        pool_rows.append(
            {
                "pool_id": pool_id,
                "kind": declaration.get("kind"),
                "label": declaration.get("label"),
                "shared": len(member_rows) > 1 or len(device_ids) > 1,
                "members": member_rows,
                "member_count": len(member_rows),
                "device_ids": device_ids,
                "backend_ids": backend_ids,
                "metrics": _metrics_map(pool_measured),
                "assumptions": sorted(pool_assumptions, key=_assumption_sort_key),
                "unavailable": sorted(pool_unavailable, key=_assumption_sort_key),
                "freshness": _freshness(current, (), samples_for_pool),
                "provenance": {
                    **{
                        "sources": sorted({item.source for item in samples_for_pool}),
                        "declared_by": declared_by,
                    },
                    **_telemetry_provenance(samples_for_pool),
                },
                "metadata": dict(declaration.get("metadata") or {}),
            }
        )

    name_to_devices: dict[str, list[str]] = {}
    for row in device_rows:
        name = row.get("name")
        if name:
            name_to_devices.setdefault(str(name), []).append(row["device_id"])
    duplicate_names = {
        name: sorted(device_ids)
        for name, device_ids in sorted(name_to_devices.items())
        if len(device_ids) > 1
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": current,
        "devices": device_rows,
        "backends": backend_rows,
        "pools": pool_rows,
        "conflicts": [conflict.as_dict() for conflict in merge_result.conflicts],
        "duplicate_names": duplicate_names,
        "resource_view": resource_view,
        "rejected": {
            "observations": [dict(item) for item in merge_result.rejected],
            "telemetry": rejected_telemetry,
            "assumptions": rejected_assumptions,
            "devices": rejected_devices,
        },
    }


__all__ = [
    "SCHEMA_VERSION",
    "QUALITY_MEASURED",
    "QUALITY_POLICY_ASSUMPTION",
    "QUALITY_UNAVAILABLE",
    "QUALITIES",
    "TRANSPORT_LAN",
    "TRANSPORT_TAILSCALE",
    "TRANSPORT_LOOPBACK",
    "TRANSPORTS",
    "SERVICE_RPC_DATA",
    "SERVICE_TELEMETRY",
    "SERVICE_CONTROL",
    "SERVICES",
    "SOURCE_MDNS",
    "SOURCE_TAILSCALE",
    "SOURCE_LAN",
    "SOURCE_REGISTRY",
    "SOURCE_OPERATOR",
    "DEFAULT_OBSERVATION_TTL_S",
    "DEFAULT_TELEMETRY_TTL_S",
    "DEFAULT_TRANSPORT_POLICY",
    "normalize_transport",
    "format_endpoint",
    "parse_endpoint",
    "normalize_endpoint_text",
    "EndpointObservation",
    "TelemetrySample",
    "ResourceAssumption",
    "PolicyAssumption",
    "telemetry_sample_error",
    "validate_telemetry_sample",
    "build_resource_view",
    "observations_from_mdns",
    "observations_from_lan_peers",
    "observations_from_tailscale_peers",
    "observations_from_registry",
    "RegisteredDevice",
    "registered_device_from_mapping",
    "IdentityConflict",
    "ConflictQueue",
    "ObservationMergeResult",
    "merge_observations",
    "TransportPolicy",
    "transport_allowed",
    "effective_transport_order",
    "select_observation",
    "select_endpoint",
    "resolve_endpoints",
    "materialize_inventory",
]
