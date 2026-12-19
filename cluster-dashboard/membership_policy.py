#!/usr/bin/env python3
"""Capability-driven membership and onboarding policy.

This module is a pure, deterministic selector over canonical device/backend
candidates.  It replaces host-kind branches (PC / server / phone / OS checks)
with serializable policy data:

* ordered :class:`MemberSelector` slots (identity, capability, platform),
* explicit operator pins and candidate pin priority,
* fail-closed transport, freshness, qualification and memory gates,
* aggregate capacity checks,
* an optional fallback policy (for example server-only).

The evaluator never reads environment variables or probes the network.  Time
is supplied explicitly through ``request.now_seconds`` so results are
reproducible and testable.  Memory and endpoint observations must carry a
timestamp and trusted provenance; reachability alone is never promotion
evidence.

Reason codes in ``MembershipDecision.excluded`` are stable strings intended
for UI/debug output.  Every non-selected candidate receives exactly one
exclusion explaining why it is not a launch member.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
import re
from typing import Any, Iterable, Mapping


# ---------------------------------------------------------------------------
# Stable defaults / reason vocabulary
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1

DEFAULT_ALLOWED_TRANSPORTS: tuple[str, ...] = ("lan",)
DEFAULT_QUALIFIED_STATES: tuple[str, ...] = (
    "JointlyVerified",
    "InferenceQualified",
    "ActiveWorker",
)
DEFAULT_MEMORY_PROVENANCES: tuple[str, ...] = (
    "measured",
    "os_reported",
    "worker_registry",
    "mdns_txt",
    "telemetry",
)
DEFAULT_MEMORY_QUALITIES: tuple[str, ...] = ("measured",)

# These tokens mean the value was guessed or copied rather than measured.
_ASSUMED_MEMORY_TOKENS = frozenset(
    {"assumed", "assume", "placeholder", "estimated", "estimate", "fake", "default", "unknown"}
)

_ACTIVE_STATE_TOKENS = frozenset({"activeworker", "serving", "inferenceserving"})
_QUARANTINED_STATE_TOKENS = frozenset({"quarantined"})

DEFAULT_MAX_ENDPOINT_AGE_SECONDS = 300.0
DEFAULT_MAX_MEMORY_AGE_SECONDS = 300.0
DEFAULT_MAX_CLOCK_SKEW_SECONDS = 5.0


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def normalize_endpoint(endpoint: str) -> str:
    """Canonical ``host:port`` comparison form.

    Mirrors ``core_profile.normalize_endpoint`` without importing that module
    (which reads environment configuration at import time).
    """

    raw = (endpoint or "").strip()
    if not raw:
        return ""
    host, sep, port = raw.rpartition(":")
    if not sep or not port.isdigit():
        return raw.lower()
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return f"{host}:{int(port)}"


def _normalize_token(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", _text(value).lower())


def _normalize_plain(value: Any) -> str:
    return _text(value).lower().replace("-", "_").replace(" ", "_")


def _as_tuple_text(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value.strip(),) if value.strip() else ()
    return tuple(_text(item) for item in value if _text(item))


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError("boolean is not a numeric measurement")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid numeric value: {value!r}") from exc


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


# ---------------------------------------------------------------------------
# Canonical candidate contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransportObservation:
    """Endpoint/transport observation and its freshness metadata."""

    endpoint: str = ""
    transport: str = "unknown"
    observed_at: float | None = None
    stale: bool = False

    def normalized_endpoint(self) -> str:
        return normalize_endpoint(self.endpoint)

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "transport": self.transport,
            "observed_at": self.observed_at,
            "stale": bool(self.stale),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | "TransportObservation | None") -> "TransportObservation":
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        return cls(
            endpoint=_text(data.get("endpoint")),
            transport=_text(data.get("transport") or "unknown").lower(),
            observed_at=data.get("observed_at", data.get("seen_at")),
            stale=bool(data.get("stale", False)),
        )


@dataclass(frozen=True)
class MemoryMeasurement:
    """Measured memory with provenance, quality and freshness metadata."""

    total_mib: float | None = None
    available_mib: float | None = None
    provenance: str = "unknown"
    quality: str = "unknown"
    observed_at: float | None = None
    stale: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_mib": self.total_mib,
            "available_mib": self.available_mib,
            "provenance": self.provenance,
            "quality": self.quality,
            "observed_at": self.observed_at,
            "stale": bool(self.stale),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | "MemoryMeasurement | None") -> "MemoryMeasurement":
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        return cls(
            total_mib=data.get("total_mib", data.get("memory_total_mib")),
            available_mib=data.get("available_mib", data.get("memory_available_mib")),
            provenance=_text(data.get("provenance") or data.get("source") or "unknown"),
            quality=_text(data.get("quality") or "unknown"),
            observed_at=data.get("observed_at", data.get("sampled_at")),
            stale=bool(data.get("stale", False)),
        )


@dataclass(frozen=True)
class Capabilities:
    """Declared backend capabilities; booleans are explicit opt-in evidence."""

    rpc_compatible: bool = False
    mobile: bool = False
    backends: tuple[str, ...] = ()

    def normalized_backends(self) -> tuple[str, ...]:
        return tuple(sorted({_normalize_plain(item) for item in self.backends if _text(item)}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rpc_compatible": bool(self.rpc_compatible),
            "mobile": bool(self.mobile),
            "backends": list(self.backends),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | "Capabilities | None") -> "Capabilities":
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        return cls(
            rpc_compatible=bool(data.get("rpc_compatible", data.get("rpc", False))),
            mobile=bool(data.get("mobile", False)),
            backends=_as_tuple_text(data.get("backends", ())),
        )


@dataclass(frozen=True)
class QualificationEvidence:
    """Membership/qualification ladder state and serving evidence."""

    state: str = "Discovered"
    serving: bool = False

    def normalized_state(self) -> str:
        return _normalize_token(self.state)

    def is_quarantined(self) -> bool:
        return self.normalized_state() in _QUARANTINED_STATE_TOKENS

    def is_serving(self) -> bool:
        return bool(self.serving) or self.normalized_state() in _ACTIVE_STATE_TOKENS

    def to_dict(self) -> dict[str, Any]:
        return {"state": self.state, "serving": bool(self.serving)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | "QualificationEvidence | None") -> "QualificationEvidence":
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        state = _text(
            data.get("state")
            or data.get("qualification_state")
            or data.get("membership_state")
            or "Discovered"
        )
        return cls(state=state, serving=bool(data.get("serving", False)))


@dataclass(frozen=True)
class MembershipCandidate:
    """One canonical device/backend membership candidate."""

    device_id: str
    backend_id: str
    name: str = ""
    platform: str = ""
    endpoint_observation: TransportObservation | Mapping[str, Any] = field(
        default_factory=TransportObservation
    )
    memory: MemoryMeasurement | Mapping[str, Any] = field(default_factory=MemoryMeasurement)
    capabilities: Capabilities | Mapping[str, Any] = field(default_factory=Capabilities)
    qualification: QualificationEvidence | Mapping[str, Any] = field(
        default_factory=QualificationEvidence
    )
    reliability: float = 0.0
    pinned: bool = False

    def canonical(self) -> "MembershipCandidate":
        """Return a copy with nested contracts and scalar identities normalized."""
        return MembershipCandidate(
            device_id=_text(self.device_id),
            backend_id=_text(self.backend_id),
            name=_text(self.name),
            platform=_normalize_plain(self.platform),
            endpoint_observation=TransportObservation.from_dict(self.endpoint_observation),
            memory=MemoryMeasurement.from_dict(self.memory),
            capabilities=Capabilities.from_dict(self.capabilities),
            qualification=QualificationEvidence.from_dict(self.qualification),
            reliability=self.reliability,
            pinned=bool(self.pinned),
        )

    def stable_key(self) -> tuple[str, str]:
        return (_text(self.device_id), _text(self.backend_id))

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "backend_id": self.backend_id,
            "name": self.name,
            "platform": self.platform,
            "endpoint_observation": TransportObservation.from_dict(
                self.endpoint_observation
            ).to_dict(),
            "memory": MemoryMeasurement.from_dict(self.memory).to_dict(),
            "capabilities": Capabilities.from_dict(self.capabilities).to_dict(),
            "qualification": QualificationEvidence.from_dict(self.qualification).to_dict(),
            "reliability": self.reliability,
            "pinned": bool(self.pinned),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | "MembershipCandidate") -> "MembershipCandidate":
        if isinstance(data, cls):
            return data.canonical()
        if not isinstance(data, Mapping):
            raise TypeError("candidate must be MembershipCandidate or mapping")
        obs = data.get("endpoint_observation")
        if obs is None:
            obs = data.get("observation")
        if obs is None:
            obs = data.get("transport_observation")
        if obs is None:
            obs = {
                "endpoint": data.get("endpoint", ""),
                "transport": data.get("transport", "unknown"),
                "observed_at": data.get("endpoint_observed_at", data.get("observed_at")),
                "stale": data.get("endpoint_stale", False),
            }
        mem = data.get("memory")
        if mem is None:
            mem = {
                "total_mib": data.get("memory_total_mib", data.get("total_mib")),
                "available_mib": data.get(
                    "memory_available_mib", data.get("available_mib")
                ),
                "provenance": data.get(
                    "memory_provenance", data.get("provenance", "unknown")
                ),
                "quality": data.get("memory_quality", data.get("quality", "unknown")),
                "observed_at": data.get(
                    "memory_observed_at", data.get("sampled_at", data.get("observed_at"))
                ),
                "stale": data.get("memory_stale", False),
            }
        caps = data.get("capabilities")
        if caps is None:
            caps = {
                "rpc_compatible": data.get("rpc_compatible", False),
                "mobile": data.get("mobile", False),
                "backends": data.get("backends", ()),
            }
        qual = data.get("qualification")
        if qual is None:
            qual = {
                "state": data.get(
                    "qualification_state",
                    data.get("membership_state", data.get("state", "Discovered")),
                ),
                "serving": data.get("serving", False),
            }
        return cls(
            device_id=_text(data.get("device_id") or data.get("id")),
            backend_id=_text(data.get("backend_id") or data.get("id")),
            name=_text(data.get("name")),
            platform=_normalize_plain(data.get("platform", data.get("os", ""))),
            endpoint_observation=TransportObservation.from_dict(obs),
            memory=MemoryMeasurement.from_dict(mem),
            capabilities=Capabilities.from_dict(caps),
            qualification=QualificationEvidence.from_dict(qual),
            reliability=_as_float(data.get("reliability", 0.0), 0.0),
            pinned=bool(data.get("pinned", False)),
        ).canonical()


# ---------------------------------------------------------------------------
# Policy / selector / request / decision contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemberSelector:
    """One ordered membership slot.

    ``match_device_ids`` and ``match_endpoints`` are alternative stable/located
    identity clauses (OR).  All other filters are ANDed.  A selector with no
    identity clause matches any candidate passing its filters.
    """

    selector_id: str
    required: bool = True
    count: int | None = 1
    match_device_ids: tuple[str, ...] = ()
    match_endpoints: tuple[str, ...] = ()
    match_platforms: tuple[str, ...] = ()
    match_backends: tuple[str, ...] = ()
    min_available_mib: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selector_id": self.selector_id,
            "required": bool(self.required),
            "count": self.count,
            "match_device_ids": list(self.match_device_ids),
            "match_endpoints": list(self.match_endpoints),
            "match_platforms": list(self.match_platforms),
            "match_backends": list(self.match_backends),
            "min_available_mib": self.min_available_mib,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MemberSelector":
        if not isinstance(data, Mapping):
            raise TypeError("selector must be a mapping")
        selector_id = _text(data.get("selector_id") or data.get("id") or data.get("role"))
        if not selector_id:
            raise ValueError("selector_id is required")
        count = data.get("count", 1)
        if count is not None:
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError("selector count must be a positive int or null")
        min_available = data.get("min_available_mib")
        if min_available is not None:
            min_available = _as_float(min_available, 0.0)
            if min_available < 0 or not math.isfinite(min_available):
                raise ValueError("min_available_mib must be finite and >= 0")
        return cls(
            selector_id=selector_id,
            required=bool(data.get("required", True)),
            count=count,
            match_device_ids=_as_tuple_text(data.get("match_device_ids")),
            match_endpoints=tuple(
                normalize_endpoint(_text(e))
                for e in _as_tuple_text(data.get("match_endpoints"))
            ),
            match_platforms=tuple(
                _normalize_plain(p) for p in _as_tuple_text(data.get("match_platforms"))
            ),
            match_backends=tuple(
                _normalize_plain(b) for b in _as_tuple_text(data.get("match_backends"))
            ),
            min_available_mib=min_available,
        )

    def normalized(self) -> "MemberSelector":
        return MemberSelector(
            selector_id=_text(self.selector_id),
            required=bool(self.required),
            count=self.count,
            match_device_ids=_as_tuple_text(self.match_device_ids),
            match_endpoints=tuple(
                normalize_endpoint(e) for e in _as_tuple_text(self.match_endpoints)
            ),
            match_platforms=tuple(
                _normalize_plain(p) for p in _as_tuple_text(self.match_platforms)
            ),
            match_backends=tuple(
                _normalize_plain(b) for b in _as_tuple_text(self.match_backends)
            ),
            min_available_mib=self.min_available_mib,
        )


@dataclass(frozen=True)
class MembershipPolicy:
    """Serializable membership policy; no host-kind branching is implied."""

    name: str = "core"
    schema_version: int = SCHEMA_VERSION
    description: str = ""
    selectors: tuple[MemberSelector, ...] = ()
    allowed_transports: tuple[str, ...] = DEFAULT_ALLOWED_TRANSPORTS
    require_rpc_compatible: bool = True
    allow_mobile: bool = False
    allowed_platforms: tuple[str, ...] = ()  # empty = any platform
    required_backends: tuple[str, ...] = ()  # empty = any; otherwise any listed
    require_qualified: bool = True
    allowed_qualification_states: tuple[str, ...] = DEFAULT_QUALIFIED_STATES
    require_serving: bool = False
    min_reliability: float = 0.0
    max_endpoint_age_seconds: float | None = DEFAULT_MAX_ENDPOINT_AGE_SECONDS
    max_memory_age_seconds: float | None = DEFAULT_MAX_MEMORY_AGE_SECONDS
    max_clock_skew_seconds: float = DEFAULT_MAX_CLOCK_SKEW_SECONDS
    allowed_memory_provenances: tuple[str, ...] = DEFAULT_MEMORY_PROVENANCES
    allowed_memory_qualities: tuple[str, ...] = DEFAULT_MEMORY_QUALITIES
    min_available_mib: float = 0.0
    max_members: int | None = None
    operator_pins: tuple[str, ...] = ()
    pins_required: bool = True
    include_pinned: bool = True
    fallback: "MembershipPolicy | None" = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "schema_version": self.schema_version,
            "description": self.description,
            "selectors": [selector.to_dict() for selector in self.selectors],
            "allowed_transports": list(self.allowed_transports),
            "require_rpc_compatible": bool(self.require_rpc_compatible),
            "allow_mobile": bool(self.allow_mobile),
            "allowed_platforms": list(self.allowed_platforms),
            "required_backends": list(self.required_backends),
            "require_qualified": bool(self.require_qualified),
            "allowed_qualification_states": list(self.allowed_qualification_states),
            "require_serving": bool(self.require_serving),
            "min_reliability": self.min_reliability,
            "max_endpoint_age_seconds": self.max_endpoint_age_seconds,
            "max_memory_age_seconds": self.max_memory_age_seconds,
            "max_clock_skew_seconds": self.max_clock_skew_seconds,
            "allowed_memory_provenances": list(self.allowed_memory_provenances),
            "allowed_memory_qualities": list(self.allowed_memory_qualities),
            "min_available_mib": self.min_available_mib,
            "max_members": self.max_members,
            "operator_pins": list(self.operator_pins),
            "pins_required": bool(self.pins_required),
            "include_pinned": bool(self.include_pinned),
            "fallback": self.fallback.to_dict() if self.fallback is not None else None,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MembershipPolicy":
        # Note: extra legacy keys are ignored; future schema versions fail closed.
        if not isinstance(data, Mapping):
            raise TypeError("policy must be a mapping")
        version = data.get("schema_version", SCHEMA_VERSION)
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("schema_version must be a positive int")
        if version > SCHEMA_VERSION:
            raise ValueError(f"unsupported membership policy schema_version: {version}")
        raw_selectors = data.get("selectors") or []
        if not isinstance(raw_selectors, (list, tuple)):
            raise ValueError("selectors must be a list")
        selectors = tuple(
            item if isinstance(item, MemberSelector) else MemberSelector.from_dict(item)
            for item in raw_selectors
        )
        fallback_raw = data.get("fallback")
        if isinstance(fallback_raw, MembershipPolicy):
            fallback = fallback_raw
        elif isinstance(fallback_raw, Mapping):
            fallback = MembershipPolicy.from_dict(fallback_raw)
        elif fallback_raw is None:
            fallback = None
        else:
            raise ValueError("fallback must be a policy mapping or null")
        max_members = data.get("max_members")
        if max_members is not None:
            if isinstance(max_members, bool) or not isinstance(max_members, int) or max_members < 0:
                raise ValueError("max_members must be a non-negative int or null")
        for float_name in (
            "min_reliability",
            "min_available_mib",
            "max_clock_skew_seconds",
        ):
            value = _as_float(data.get(float_name, field_default(cls, float_name)), 0.0)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{float_name} must be finite and >= 0")
        for optional_name in ("max_endpoint_age_seconds", "max_memory_age_seconds"):
            raw = data.get(optional_name, field_default(cls, optional_name))
            if raw is not None:
                value = _as_float(raw, 0.0)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{optional_name} must be finite >= 0 or null")
        pins = data.get("operator_pins", data.get("pins", ()))
        return cls(
            name=_text(data.get("name") or "custom"),
            schema_version=version,
            description=_text(data.get("description")),
            selectors=selectors,
            allowed_transports=tuple(
                t.lower()
                for t in _as_tuple_text(
                    data.get("allowed_transports", DEFAULT_ALLOWED_TRANSPORTS)
                )
            ),
            require_rpc_compatible=bool(data.get("require_rpc_compatible", True)),
            allow_mobile=bool(data.get("allow_mobile", False)),
            allowed_platforms=tuple(
                _normalize_plain(p)
                for p in _as_tuple_text(data.get("allowed_platforms", ()))
            ),
            required_backends=tuple(
                _normalize_plain(b)
                for b in _as_tuple_text(data.get("required_backends", ()))
            ),
            require_qualified=bool(data.get("require_qualified", True)),
            allowed_qualification_states=_as_tuple_text(
                data.get(
                    "allowed_qualification_states", DEFAULT_QUALIFIED_STATES
                )
            ),
            require_serving=bool(data.get("require_serving", False)),
            min_reliability=_as_float(
                data.get("min_reliability", 0.0), 0.0
            ),
            max_endpoint_age_seconds=(
                None
                if data.get("max_endpoint_age_seconds", DEFAULT_MAX_ENDPOINT_AGE_SECONDS)
                is None
                else _as_float(
                    data.get("max_endpoint_age_seconds", DEFAULT_MAX_ENDPOINT_AGE_SECONDS),
                    0.0,
                )
            ),
            max_memory_age_seconds=(
                None
                if data.get("max_memory_age_seconds", DEFAULT_MAX_MEMORY_AGE_SECONDS)
                is None
                else _as_float(
                    data.get("max_memory_age_seconds", DEFAULT_MAX_MEMORY_AGE_SECONDS),
                    0.0,
                )
            ),
            max_clock_skew_seconds=_as_float(
                data.get("max_clock_skew_seconds", DEFAULT_MAX_CLOCK_SKEW_SECONDS),
                DEFAULT_MAX_CLOCK_SKEW_SECONDS,
            ),
            allowed_memory_provenances=tuple(
                _normalize_plain(p)
                for p in _as_tuple_text(
                    data.get("allowed_memory_provenances", DEFAULT_MEMORY_PROVENANCES)
                )
            ),
            allowed_memory_qualities=tuple(
                _normalize_plain(q)
                for q in _as_tuple_text(
                    data.get("allowed_memory_qualities", DEFAULT_MEMORY_QUALITIES)
                )
            ),
            min_available_mib=_as_float(data.get("min_available_mib", 0.0), 0.0),
            max_members=max_members,
            operator_pins=_as_tuple_text(pins),
            pins_required=bool(data.get("pins_required", True)),
            include_pinned=bool(data.get("include_pinned", True)),
            fallback=fallback,
        )

    @classmethod
    def from_json(cls, payload: str | bytes) -> "MembershipPolicy":
        return cls.from_dict(json.loads(payload))

    def normalized(self) -> "MembershipPolicy":
        return MembershipPolicy(
            name=_text(self.name) or "custom",
            schema_version=int(self.schema_version),
            description=_text(self.description),
            selectors=tuple(selector.normalized() for selector in self.selectors),
            allowed_transports=tuple(
                sorted({_text(t).lower() for t in self.allowed_transports if _text(t)})
            ),
            require_rpc_compatible=bool(self.require_rpc_compatible),
            allow_mobile=bool(self.allow_mobile),
            allowed_platforms=tuple(
                sorted({_normalize_plain(p) for p in self.allowed_platforms if _text(p)})
            ),
            required_backends=tuple(
                sorted({_normalize_plain(b) for b in self.required_backends if _text(b)})
            ),
            require_qualified=bool(self.require_qualified),
            allowed_qualification_states=_as_tuple_text(self.allowed_qualification_states),
            require_serving=bool(self.require_serving),
            min_reliability=float(self.min_reliability),
            max_endpoint_age_seconds=self.max_endpoint_age_seconds,
            max_memory_age_seconds=self.max_memory_age_seconds,
            max_clock_skew_seconds=float(self.max_clock_skew_seconds),
            allowed_memory_provenances=tuple(
                sorted(
                    {
                        _normalize_plain(p)
                        for p in self.allowed_memory_provenances
                        if _text(p)
                    }
                )
            ),
            allowed_memory_qualities=tuple(
                sorted(
                    {
                        _normalize_plain(q)
                        for q in self.allowed_memory_qualities
                        if _text(q)
                    }
                )
            ),
            min_available_mib=float(self.min_available_mib),
            max_members=self.max_members,
            operator_pins=_as_tuple_text(self.operator_pins),
            pins_required=bool(self.pins_required),
            include_pinned=bool(self.include_pinned),
            fallback=self.fallback.normalized() if self.fallback is not None else None,
        )


def field_default(cls: type, name: str) -> Any:
    """Return the dataclass field default for validation/from_dict helpers."""
    for item in cls.__dataclass_fields__.values():  # type: ignore[attr-defined]
        if item.name == name:
            if item.default is not getattr(__import__("dataclasses"), "MISSING"):
                return item.default
            return item.default_factory()  # type: ignore[misc]
    raise KeyError(name)


@dataclass(frozen=True)
class MembershipRequest:
    """Request-specific constraints and explicit evaluation time."""

    now_seconds: float = 0.0
    required_capacity_mib: float = 0.0
    required_available_mib: float = 0.0
    max_members: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "now_seconds": self.now_seconds,
            "required_capacity_mib": self.required_capacity_mib,
            "required_available_mib": self.required_available_mib,
            "max_members": self.max_members,
        }


@dataclass(frozen=True)
class LaunchMember:
    """One selected ordered launch member."""

    device_id: str
    backend_id: str
    endpoint: str
    transport: str
    selector_id: str
    platform: str = ""
    qualification_state: str = ""
    available_mib: float = 0.0
    reliability: float = 0.0
    pinned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "backend_id": self.backend_id,
            "endpoint": self.endpoint,
            "transport": self.transport,
            "selector_id": self.selector_id,
            "platform": self.platform,
            "qualification_state": self.qualification_state,
            "available_mib": self.available_mib,
            "reliability": self.reliability,
            "pinned": bool(self.pinned),
        }


@dataclass(frozen=True)
class Exclusion:
    """Explicit reason a candidate (or required selector/pin) was excluded."""

    device_id: str
    backend_id: str
    reason: str
    detail: str = ""
    selector_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "backend_id": self.backend_id,
            "reason": self.reason,
            "detail": self.detail,
            "selector_id": self.selector_id,
        }


@dataclass(frozen=True)
class MembershipDecision:
    """Result of :func:`evaluate_membership`."""

    policy_name: str
    ok: bool
    selected: tuple[LaunchMember, ...] = ()
    excluded: tuple[Exclusion, ...] = ()
    missing_required_selectors: tuple[str, ...] = ()
    missing_required_pins: tuple[str, ...] = ()
    capacity_required_mib: float = 0.0
    capacity_selected_mib: float = 0.0
    capacity_shortfall_mib: float = 0.0
    capacity_reason: str = ""
    fallback_used: bool = False
    fallback_reason: str = ""

    @property
    def endpoints(self) -> tuple[str, ...]:
        ordered: list[str] = []
        seen: set[str] = set()
        for member in self.selected:
            if member.endpoint and member.endpoint not in seen:
                seen.add(member.endpoint)
                ordered.append(member.endpoint)
        return tuple(ordered)

    @property
    def device_ids(self) -> tuple[str, ...]:
        return tuple(member.device_id for member in self.selected)

    @property
    def rpc_csv(self) -> str:
        return ",".join(self.endpoints)

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy_name,
            "ok": bool(self.ok),
            "selected": [member.to_dict() for member in self.selected],
            "excluded": [item.to_dict() for item in self.excluded],
            "missing_required_selectors": list(self.missing_required_selectors),
            "missing_required_pins": list(self.missing_required_pins),
            "capacity_required_mib": self.capacity_required_mib,
            "capacity_selected_mib": self.capacity_selected_mib,
            "capacity_shortfall_mib": self.capacity_shortfall_mib,
            "capacity_reason": self.capacity_reason,
            "fallback_used": bool(self.fallback_used),
            "fallback_reason": self.fallback_reason,
        }


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def serialize_policy(policy: MembershipPolicy | Mapping[str, Any]) -> str:
    """Serialize a policy to canonical JSON."""
    obj = policy if isinstance(policy, MembershipPolicy) else MembershipPolicy.from_dict(policy)
    return obj.to_json()


def deserialize_policy(payload: str | bytes | Mapping[str, Any]) -> MembershipPolicy:
    """Deserialize a policy from JSON text/bytes or a mapping."""
    if isinstance(payload, (str, bytes, bytearray)):
        return MembershipPolicy.from_json(payload)
    return MembershipPolicy.from_dict(payload)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def _coerce_candidates(candidates: Iterable[Any]) -> list[MembershipCandidate]:
    result: list[MembershipCandidate] = []
    for raw in candidates:
        if isinstance(raw, MembershipCandidate):
            result.append(raw.canonical())
        elif isinstance(raw, Mapping):
            result.append(MembershipCandidate.from_dict(raw))
        else:
            raise TypeError("candidate must be MembershipCandidate or mapping")
    return result


def _coerce_request(request: MembershipRequest | Mapping[str, Any] | None) -> MembershipRequest:
    if request is None:
        return MembershipRequest()
    if isinstance(request, MembershipRequest):
        return request
    if isinstance(request, Mapping):
        max_members = request.get("max_members")
        if max_members is not None:
            if isinstance(max_members, bool) or not isinstance(max_members, int) or max_members < 0:
                raise ValueError("max_members must be a non-negative int or null")
        return MembershipRequest(
            now_seconds=_as_float(request.get("now_seconds", 0.0), 0.0),
            required_capacity_mib=_as_float(request.get("required_capacity_mib", 0.0), 0.0),
            required_available_mib=_as_float(request.get("required_available_mib", 0.0), 0.0),
            max_members=max_members,
        )
    raise TypeError("request must be MembershipRequest, mapping or None")


def _is_mobile(candidate: MembershipCandidate) -> bool:
    caps = Capabilities.from_dict(candidate.capabilities)
    platform = _normalize_plain(candidate.platform)
    return bool(caps.mobile) or platform in {"android", "ios"}


def _endpoint_age_reason(
    obs: TransportObservation,
    policy: MembershipPolicy,
    request: MembershipRequest,
) -> tuple[str, str] | None:
    endpoint = obs.normalized_endpoint()
    if not endpoint:
        return ("endpoint_missing", "candidate has no observed RPC endpoint")
    transport = _text(obs.transport).lower()
    if not transport or transport not in set(policy.allowed_transports):
        return (
            "transport_not_allowed",
            f"transport '{transport or 'unknown'}' is not in allowed transports "
            f"{list(policy.allowed_transports)} (LAN RPC only by default)",
        )
    if obs.stale:
        return ("endpoint_stale", f"endpoint observation for {endpoint} is marked stale")
    if policy.max_endpoint_age_seconds is None:
        return None
    if obs.observed_at is None:
        return (
            "endpoint_stale",
            f"endpoint observation for {endpoint} has no timestamp",
        )
    age = float(request.now_seconds) - float(obs.observed_at)
    if age > float(policy.max_endpoint_age_seconds):
        return (
            "endpoint_stale",
            f"endpoint observation for {endpoint} is {age:.1f}s old "
            f"(max {policy.max_endpoint_age_seconds:.1f}s)",
        )
    if age < -float(policy.max_clock_skew_seconds):
        return (
            "endpoint_stale",
            f"endpoint observation timestamp for {endpoint} is {-age:.1f}s in the future",
        )
    return None


def _memory_reason(
    mem: MemoryMeasurement,
    policy: MembershipPolicy,
    request: MembershipRequest,
    required_available_mib: float,
) -> tuple[str, str] | None:
    provenance = _normalize_plain(mem.provenance)
    quality = _normalize_plain(mem.quality)
    if provenance in _ASSUMED_MEMORY_TOKENS or quality in _ASSUMED_MEMORY_TOKENS:
        return (
            "memory_assumed",
            f"memory provenance/quality '{provenance}/{quality}' is assumed, not measured",
        )
    allowed_prov = {_normalize_plain(p) for p in policy.allowed_memory_provenances}
    allowed_qual = {_normalize_plain(q) for q in policy.allowed_memory_qualities}
    if provenance not in allowed_prov:
        return (
            "memory_provenance_untrusted",
            f"memory provenance '{provenance or 'unknown'}' is not trusted by policy",
        )
    if quality not in allowed_qual:
        return (
            "memory_quality_untrusted",
            f"memory quality '{quality or 'unknown'}' is not trusted by policy",
        )
    if mem.stale:
        return ("memory_stale", "memory observation is marked stale")
    if policy.max_memory_age_seconds is not None:
        if mem.observed_at is None:
            return ("memory_stale", "memory observation has no timestamp")
        age = float(request.now_seconds) - float(mem.observed_at)
        if age > float(policy.max_memory_age_seconds):
            return (
                "memory_stale",
                f"memory observation is {age:.1f}s old "
                f"(max {policy.max_memory_age_seconds:.1f}s)",
            )
        if age < -float(policy.max_clock_skew_seconds):
            return (
                "memory_stale",
                f"memory observation timestamp is {-age:.1f}s in the future",
            )
    total = mem.total_mib
    available = mem.available_mib
    if total is not None and (not _finite_number(total) or float(total) < 0):
        return ("memory_unavailable", f"invalid total memory value: {total!r}")
    if available is None or not _finite_number(available):
        return (
            "memory_unavailable",
            f"available memory is not measured/reported: {available!r}",
        )
    available_f = float(available)
    if available_f <= 0:
        return ("memory_unavailable", "available memory must be positive")
    if total is not None and available_f > float(total) + 1e-6:
        return (
            "memory_unavailable",
            f"available memory {available_f:.1f} MiB exceeds total {float(total):.1f} MiB",
        )
    if available_f + 1e-9 < float(required_available_mib):
        return (
            "insufficient_memory",
            f"available memory {available_f:.1f} MiB is below required "
            f"{float(required_available_mib):.1f} MiB",
        )
    return None


def _accepted_qualification_states(policy: MembershipPolicy) -> set[str]:
    return {_normalize_token(item) for item in policy.allowed_qualification_states}


def _base_exclusion(
    candidate: MembershipCandidate,
    policy: MembershipPolicy,
    request: MembershipRequest,
) -> tuple[str, str] | None:
    if not candidate.device_id or not candidate.backend_id:
        return (
            "invalid_identity",
            "candidate requires non-empty stable device_id and backend_id",
        )
    obs = TransportObservation.from_dict(candidate.endpoint_observation)
    endpoint_reason = _endpoint_age_reason(obs, policy, request)
    if endpoint_reason is not None:
        return endpoint_reason

    caps = Capabilities.from_dict(candidate.capabilities)
    mobile = _is_mobile(candidate)

    if mobile and not caps.rpc_compatible:
        return (
            "phone_not_rpc_compatible",
            "mobile candidate lacks rpc_compatible capability evidence",
        )
    if not caps.rpc_compatible and policy.require_rpc_compatible:
        return (
            "rpc_incompatible",
            "candidate is not declared rpc_compatible",
        )
    if mobile and not policy.allow_mobile:
        return (
            "mobile_not_allowed",
            f"mobile candidate excluded by policy '{policy.name}' "
            "(allow_mobile is false, including for pinned phones)",
        )

    qual = QualificationEvidence.from_dict(candidate.qualification)
    if policy.require_qualified:
        if qual.is_quarantined():
            return (
                "quarantined",
                f"candidate is quarantined ({_text(qual.state)})",
            )
        accepted = _accepted_qualification_states(policy)
        if qual.normalized_state() not in accepted:
            return (
                "unqualified",
                f"qualification state '{_text(qual.state) or 'unknown'}' is not "
                "accepted; reachability/discovery alone is not qualification evidence",
            )
    if policy.require_serving and not qual.is_serving():
        return (
            "not_serving",
            f"candidate lacks serving evidence (state '{_text(qual.state) or 'unknown'}')",
        )

    allowed_platforms = {_normalize_plain(p) for p in policy.allowed_platforms}
    platform = _normalize_plain(candidate.platform)
    if allowed_platforms and platform not in allowed_platforms:
        return (
            "platform_not_allowed",
            f"platform '{platform or 'unknown'}' is not in allowed platforms "
            f"{sorted(allowed_platforms)}",
        )

    required_backends = {_normalize_plain(b) for b in policy.required_backends}
    if required_backends:
        advertised = set(caps.normalized_backends())
        if not advertised & required_backends:
            return (
                "backend_not_supported",
                f"candidate backends {sorted(advertised)} do not satisfy "
                f"required backends {sorted(required_backends)}",
            )

    rel = candidate.reliability
    if not _finite_number(rel):
        return ("invalid_reliability", f"reliability is not finite: {rel!r}")
    if float(rel) < 0 or float(rel) < float(policy.min_reliability) - 1e-9:
        return (
            "low_reliability",
            f"reliability {float(rel):.3f} is below required "
            f"{float(policy.min_reliability):.3f}",
        )

    required_mem = max(
        float(policy.min_available_mib),
        float(request.required_available_mib),
    )
    mem_reason = _memory_reason(
        MemoryMeasurement.from_dict(candidate.memory),
        policy,
        request,
        required_mem,
    )
    if mem_reason is not None:
        return mem_reason
    return None


def _selector_matches(selector: MemberSelector, candidate: MembershipCandidate) -> bool:
    sel = selector.normalized()
    obs = TransportObservation.from_dict(candidate.endpoint_observation)
    endpoint = obs.normalized_endpoint()
    id_constraints = bool(sel.match_device_ids or sel.match_endpoints)
    if id_constraints:
        matched_identity = False
        if sel.match_device_ids and candidate.device_id in set(sel.match_device_ids):
            matched_identity = True
        if sel.match_endpoints and endpoint in set(sel.match_endpoints):
            matched_identity = True
        if not matched_identity:
            return False
    if sel.match_platforms:
        if _normalize_plain(candidate.platform) not in set(sel.match_platforms):
            return False
    if sel.match_backends:
        caps = Capabilities.from_dict(candidate.capabilities)
        if not set(caps.normalized_backends()) & set(sel.match_backends):
            return False
    return True


def _rank_key(candidate: MembershipCandidate) -> tuple[Any, ...]:
    """Deterministic preference order; input order never affects selection."""
    mem = MemoryMeasurement.from_dict(candidate.memory)
    qual = QualificationEvidence.from_dict(candidate.qualification)
    available = float(mem.available_mib) if _finite_number(mem.available_mib) else 0.0
    reliability = float(candidate.reliability) if _finite_number(candidate.reliability) else 0.0
    return (
        0 if candidate.pinned else 1,
        0 if qual.is_serving() else 1,
        -reliability,
        -available,
        candidate.device_id,
        candidate.backend_id,
    )


def _pin_matches(candidate: MembershipCandidate, pin: str) -> bool:
    target = _text(pin)
    if not target:
        return False
    if target == candidate.device_id or target == candidate.backend_id:
        return True
    if target in {
        f"{candidate.device_id}|{candidate.backend_id}",
        f"{candidate.device_id}#{candidate.backend_id}",
    }:
        return True
    return False


def _make_member(
    candidate: MembershipCandidate,
    selector_id: str,
    *,
    pinned: bool,
) -> LaunchMember:
    obs = TransportObservation.from_dict(candidate.endpoint_observation)
    mem = MemoryMeasurement.from_dict(candidate.memory)
    qual = QualificationEvidence.from_dict(candidate.qualification)
    return LaunchMember(
        device_id=candidate.device_id,
        backend_id=candidate.backend_id,
        endpoint=obs.normalized_endpoint(),
        transport=_text(obs.transport).lower(),
        selector_id=selector_id,
        platform=_normalize_plain(candidate.platform),
        qualification_state=_text(qual.state),
        available_mib=float(mem.available_mib) if _finite_number(mem.available_mib) else 0.0,
        reliability=(
            float(candidate.reliability)
            if _finite_number(candidate.reliability)
            else 0.0
        ),
        pinned=bool(pinned),
    )


def _summary_failure_reason(
    policy_name: str,
    missing_selectors: tuple[str, ...],
    missing_pins: tuple[str, ...],
    capacity_reason: str,
) -> str:
    parts: list[str] = []
    if missing_selectors:
        parts.append("missing selectors: " + ", ".join(missing_selectors))
    if missing_pins:
        parts.append("missing pins: " + ", ".join(missing_pins))
    if capacity_reason:
        parts.append(capacity_reason)
    return f"{policy_name}: " + "; ".join(parts or ["membership requirements not met"])


def _evaluate_once(
    policy: MembershipPolicy,
    candidates: list[MembershipCandidate],
    request: MembershipRequest,
) -> MembershipDecision:
    reasons: dict[int, tuple[str, str, str | None]] = {}
    eligible: list[int] = []

    # Duplicate stable identity is fail-closed: both rows are excluded.
    id_counts: dict[tuple[str, str], list[int]] = {}
    for idx, candidate in enumerate(candidates):
        id_counts.setdefault(candidate.stable_key(), []).append(idx)
    duplicate_ids = {
        key for key, indices in id_counts.items() if key != ("", "") and len(indices) > 1
    }

    for idx, candidate in enumerate(candidates):
        key = candidate.stable_key()
        if not candidate.device_id or not candidate.backend_id:
            reasons[idx] = (
                "invalid_identity",
                "candidate requires non-empty stable device_id and backend_id",
                None,
            )
            continue
        if key in duplicate_ids:
            reasons[idx] = (
                "duplicate_stable_id",
                f"multiple candidates share stable identity {key[0]}|{key[1]}",
                None,
            )
            continue
        base = _base_exclusion(candidate, policy, request)
        if base is not None:
            reasons[idx] = (base[0], base[1], None)
            continue
        eligible.append(idx)

    selected_indices: list[tuple[int, str, bool]] = []
    selected_set: set[int] = set()
    passed_but_not_chosen: dict[int, tuple[str, str, str]] = {}
    memory_failures: dict[int, tuple[str, str, str]] = {}

    def sort_indices(indices: Iterable[int]) -> list[int]:
        return sorted(indices, key=lambda i: _rank_key(candidates[i]))

    # Ordered selectors.
    selector_selected_counts: dict[str, int] = {
        selector.normalized().selector_id: 0 for selector in policy.selectors
    }
    for raw_selector in policy.selectors:
        selector = raw_selector.normalized()
        if not selector.selector_id:
            continue
        matching = [
            idx
            for idx in eligible
            if idx not in selected_set and _selector_matches(selector, candidates[idx])
        ]
        if not matching:
            continue
        required_mem = max(
            float(policy.min_available_mib),
            float(request.required_available_mib),
            float(selector.min_available_mib or 0.0),
        )
        passing: list[int] = []
        for idx in matching:
            candidate = candidates[idx]
            mem = MemoryMeasurement.from_dict(candidate.memory)
            available = float(mem.available_mib)
            if available + 1e-9 < required_mem:
                memory_failures[idx] = (
                    "insufficient_memory",
                    f"available memory {available:.1f} MiB is below selector "
                    f"'{selector.selector_id}' requirement {required_mem:.1f} MiB",
                    selector.selector_id,
                )
                continue
            passing.append(idx)
        ranked = sort_indices(passing)
        take = ranked if selector.count is None else ranked[: selector.count]
        for idx in take:
            selected_indices.append((idx, selector.selector_id, False))
            selected_set.add(idx)
            selector_selected_counts[selector.selector_id] += 1
        for idx in ranked[len(take) :]:
            passed_but_not_chosen[idx] = (
                "not_selected_by_selector",
                f"selector '{selector.selector_id}' ranked other eligible candidates higher",
                selector.selector_id,
            )

    # Operator pins are ordered selection slots in addition to selectors.
    missing_pins: list[str] = []
    for pin in policy.operator_pins:
        pin_text = _text(pin)
        if not pin_text:
            continue
        already = any(
            _pin_matches(candidates[idx], pin_text) for idx, _, _ in selected_indices
        )
        if already:
            continue
        matching_pin = [
            idx
            for idx in eligible
            if idx not in selected_set and _pin_matches(candidates[idx], pin_text)
        ]
        if matching_pin:
            chosen = sort_indices(matching_pin)[0]
            selected_indices.append((chosen, f"pin:{pin_text}", True))
            selected_set.add(chosen)
            continue
        # Pin may reference a candidate that existed but failed a hard gate.
        if not any(_pin_matches(candidate, pin_text) for candidate in candidates):
            missing_pins.append(pin_text)
        elif policy.pins_required:
            missing_pins.append(pin_text)

    # Candidate-level pinned flag auto-includes when no selector claimed it.
    if policy.include_pinned:
        auto_pinned = [
            idx
            for idx in eligible
            if idx not in selected_set and candidates[idx].pinned
        ]
        for idx in sort_indices(auto_pinned):
            selected_indices.append((idx, "pinned", True))
            selected_set.add(idx)

    # Apply member limit in the already-deterministic selection order.
    effective_limit = (
        request.max_members if request.max_members is not None else policy.max_members
    )
    limit_dropped: list[tuple[int, str]] = []
    if effective_limit is not None and len(selected_indices) > max(0, effective_limit):
        kept = selected_indices[: max(0, effective_limit)]
        limit_dropped = [(idx, role) for idx, role, _ in selected_indices[max(0, effective_limit) :]]
        selected_indices = kept
        selected_set = {idx for idx, _, _ in kept}
        selector_selected_counts = {
            selector.normalized().selector_id: 0 for selector in policy.selectors
        }
        for _, role, _ in kept:
            if role in selector_selected_counts:
                selector_selected_counts[role] += 1

    # Every selector that produced zero selected members is a hard failure if required.
    missing_selectors: list[str] = []
    for raw_selector in policy.selectors:
        selector = raw_selector.normalized()
        if not selector.required:
            continue
        if selector_selected_counts.get(selector.selector_id, 0) <= 0:
            missing_selectors.append(selector.selector_id)

    # Capacity aggregate.
    selected_available = sum(
        float(MemoryMeasurement.from_dict(candidates[idx].memory).available_mib or 0.0)
        for idx, _, _ in selected_indices
    )
    required_capacity = float(request.required_capacity_mib)
    shortfall = max(0.0, required_capacity - selected_available)
    capacity_reason = ""
    if required_capacity > 0 and shortfall > 1e-6:
        capacity_reason = (
            f"selected capacity {selected_available:.1f} MiB is below required "
            f"{required_capacity:.1f} MiB (shortfall {shortfall:.1f} MiB)"
        )

    # Assemble selected launch members.
    selected: list[LaunchMember] = []
    pin_ids = {_text(pin) for pin in policy.operator_pins if _text(pin)}
    for idx, role, force_pin in selected_indices:
        candidate = candidates[idx]
        pinned = bool(
            force_pin
            or candidate.pinned
            or any(_pin_matches(candidate, pin) for pin in pin_ids)
        )
        selected.append(_make_member(candidate, role, pinned=pinned))

    # Assemble exclusions for every non-selected candidate.
    excluded: list[Exclusion] = []
    dropped_by_idx = {idx: role for idx, role in limit_dropped}
    for idx, candidate in enumerate(candidates):
        if idx in selected_set:
            continue
        if idx in reasons:
            reason, detail, selector_id = reasons[idx]
        elif idx in dropped_by_idx:
            reason, detail, selector_id = (
                "member_limit",
                f"excluded by membership limit ({effective_limit})",
                dropped_by_idx[idx],
            )
        elif idx in memory_failures:
            reason, detail, selector_id = memory_failures[idx]
        elif idx in passed_but_not_chosen:
            reason, detail, selector_id = passed_but_not_chosen[idx]
        else:
            reason, detail, selector_id = (
                "not_selected_by_policy",
                "no selector or operator pin matched this eligible candidate",
                None,
            )
        excluded.append(
            Exclusion(
                device_id=candidate.device_id,
                backend_id=candidate.backend_id,
                reason=reason,
                detail=detail,
                selector_id=selector_id,
            )
        )
    excluded.sort(
        key=lambda row: (row.device_id, row.backend_id, row.reason, row.selector_id or "")
    )

    ok = (
        not missing_selectors
        and not (missing_pins and policy.pins_required)
        and not capacity_reason
        and bool(selected or not policy.selectors)
    )
    # A policy with no selectors and no pins selects nothing by design; explicit
    # empty membership is okay only when there are no required selectors/pins.
    if policy.selectors and not selected:
        ok = False

    return MembershipDecision(
        policy_name=policy.name,
        ok=ok,
        selected=tuple(selected),
        excluded=tuple(excluded),
        missing_required_selectors=tuple(missing_selectors),
        missing_required_pins=tuple(missing_pins),
        capacity_required_mib=required_capacity,
        capacity_selected_mib=selected_available,
        capacity_shortfall_mib=shortfall,
        capacity_reason=capacity_reason,
    )


def evaluate_membership(
    policy: MembershipPolicy | Mapping[str, Any],
    candidates: Iterable[Any],
    request: MembershipRequest | Mapping[str, Any] | None = None,
) -> MembershipDecision:
    """Evaluate a membership policy over canonical candidates.

    Pure and deterministic: no env reads, no I/O, no network access.  Every
    input candidate appears in either ``decision.selected`` or
    ``decision.excluded`` (with an explicit reason).
    """

    if isinstance(policy, MembershipPolicy):
        normalized_policy = policy
    elif isinstance(policy, Mapping):
        normalized_policy = MembershipPolicy.from_dict(policy)
    else:
        raise TypeError("policy must be MembershipPolicy or mapping")
    normalized_policy = normalized_policy.normalized()
    normalized_request = _coerce_request(request)
    if not math.isfinite(float(normalized_request.now_seconds)):
        raise ValueError("request.now_seconds must be finite")
    if (
        not math.isfinite(float(normalized_request.required_capacity_mib))
        or float(normalized_request.required_capacity_mib) < 0
    ):
        raise ValueError("required_capacity_mib must be finite and >= 0")
    if (
        not math.isfinite(float(normalized_request.required_available_mib))
        or float(normalized_request.required_available_mib) < 0
    ):
        raise ValueError("required_available_mib must be finite and >= 0")
    normalized_candidates = _coerce_candidates(candidates)

    decision = _evaluate_once(normalized_policy, normalized_candidates, normalized_request)
    if not decision.ok and normalized_policy.fallback is not None:
        fallback_decision = _evaluate_with_depth(
            normalized_policy.fallback,
            normalized_candidates,
            normalized_request,
            depth=1,
        )
        reason = _summary_failure_reason(
            normalized_policy.name,
            decision.missing_required_selectors,
            decision.missing_required_pins,
            decision.capacity_reason,
        )
        return replace(
            fallback_decision,
            fallback_used=True,
            fallback_reason=reason,
        )
    return decision


def _evaluate_with_depth(
    policy: MembershipPolicy,
    candidates: list[MembershipCandidate],
    request: MembershipRequest,
    *,
    depth: int,
) -> MembershipDecision:
    normalized_policy = policy.normalized()
    decision = _evaluate_once(normalized_policy, candidates, request)
    if not decision.ok and normalized_policy.fallback is not None and depth < 4:
        fallback_decision = _evaluate_with_depth(
            normalized_policy.fallback,
            candidates,
            request,
            depth=depth + 1,
        )
        reason = _summary_failure_reason(
            normalized_policy.name,
            decision.missing_required_selectors,
            decision.missing_required_pins,
            decision.capacity_reason,
        )
        return replace(
            fallback_decision,
            fallback_used=True,
            fallback_reason=reason,
        )
    return decision


# ---------------------------------------------------------------------------
# Legacy profile/config migration helpers
# ---------------------------------------------------------------------------


def _extract(profile: Any, key: str, default: Any = None) -> Any:
    if isinstance(profile, Mapping):
        return profile.get(key, default)
    return getattr(profile, key, default)


def _profile_to_payload(profile: Any) -> dict[str, Any]:
    return {
        "name": _text(_extract(profile, "name", "core")) or "core",
        "endpoints": [normalize_endpoint(e) for e in (_extract(profile, "endpoints", ()) or ()) if normalize_endpoint(e)],
        "members": [_text(m) for m in (_extract(profile, "members", ()) or ()) if _text(m)],
        "operator_pins": _as_tuple_text(
            _extract(profile, "operator_pins", _extract(profile, "pins", ()))
        ),
    }


def _build_profile_policy(
    *,
    name: str,
    endpoints: list[str],
    members: list[str],
    operator_pins: tuple[str, ...],
    description: str,
) -> MembershipPolicy:
    selectors: list[MemberSelector] = []
    if not endpoints:
        # Member-only legacy profile: address each member by stable id.
        for index, member in enumerate(members):
            selectors.append(
                MemberSelector(
                    selector_id=member or f"member-{index}",
                    required=True,
                    count=1,
                    match_device_ids=(member,) if member else (),
                )
            )
    else:
        for index, endpoint in enumerate(endpoints):
            member = members[index] if index < len(members) else f"member-{index}"
            selector_id = member or f"member-{index}"
            selectors.append(
                MemberSelector(
                    selector_id=selector_id,
                    required=True,
                    count=1,
                    match_device_ids=(member,) if member else (),
                    match_endpoints=(normalize_endpoint(endpoint),),
                )
            )
        # Preserve any extra member labels as identity-only optional? Existing
        # profiles pair members with endpoints; ignore extras beyond endpoints.
    return MembershipPolicy(
        name=name,
        description=description,
        selectors=tuple(selectors),
        operator_pins=operator_pins,
    )


def migrate_legacy_profile(profile: Any) -> MembershipPolicy:
    """Migrate a legacy core/server-only profile object or dict to a policy.

    Accepts ``core_profile.LaunchProfile``-like objects (``name``,
    ``endpoints``, ``members``) or mappings with those keys.  Existing core
    behavior is reproduced as two ordered required selectors (PC then server)
    without any host-kind branch in the evaluator.
    """
    if isinstance(profile, MembershipPolicy):
        return profile
    if profile is None:
        raise ValueError("profile is required")
    payload = _profile_to_payload(profile)
    name = (payload["name"] or "core").strip().lower()
    if name not in {"core", "server-only"}:
        raise ValueError(f"unsupported legacy profile: {name!r}")
    if not payload["endpoints"] and not payload["members"]:
        raise ValueError("legacy profile has no endpoints or members")
    return _build_profile_policy(
        name=name,
        endpoints=payload["endpoints"],
        members=payload["members"],
        operator_pins=tuple(payload["operator_pins"]),
        description=f"migrated from legacy {name} profile",
    )


def migrate_core_profile(
    profile: Any | None = None,
    *,
    pc_endpoint: str | None = None,
    server_endpoint: str | None = None,
    members: tuple[str, ...] | None = None,
    operator_pins: tuple[str, ...] = (),
) -> MembershipPolicy:
    """Build/migrate the core (PC + andruserver) launch policy.

    When ``profile`` is supplied, its ordered endpoints/members are migrated.
    Otherwise explicit endpoints are required; this helper never reads env.
    """
    if profile is not None:
        migrated = migrate_legacy_profile(profile)
        if migrated.name == "server-only":
            raise ValueError("expected a core profile, got server-only")
        if operator_pins and not migrated.operator_pins:
            return replace(migrated, operator_pins=_as_tuple_text(operator_pins))
        return migrated
    labels = list(members) if members is not None else ["pc", "andruserver"]
    endpoints: list[str] = []
    used_labels: list[str] = []
    for label, endpoint in zip(labels, (pc_endpoint, server_endpoint)):
        norm = normalize_endpoint(_text(endpoint))
        if not norm:
            continue
        if norm in endpoints:
            continue
        endpoints.append(norm)
        used_labels.append(label)
    if not endpoints:
        raise ValueError("core migration requires profile or pc/server endpoints")
    return _build_profile_policy(
        name="core",
        endpoints=endpoints,
        members=used_labels,
        operator_pins=_as_tuple_text(operator_pins),
        description="migrated from legacy core profile",
    )


def migrate_server_only_profile(
    profile: Any | None = None,
    *,
    server_endpoint: str | None = None,
    member: str = "andruserver",
    operator_pins: tuple[str, ...] = (),
) -> MembershipPolicy:
    """Build/migrate the server-only fallback launch policy."""
    if profile is not None:
        payload = _profile_to_payload(profile)
        endpoints = payload["endpoints"]
        if server_endpoint is not None:
            normalized = normalize_endpoint(server_endpoint)
            endpoints = [normalized] if normalized else endpoints
        label = payload["members"][0] if payload["members"] else member
        pins = tuple(payload["operator_pins"]) or _as_tuple_text(operator_pins)
        if not endpoints:
            raise ValueError("legacy server-only profile has no server endpoint")
        return _build_profile_policy(
            name="server-only",
            endpoints=endpoints[:1],
            members=[label],
            operator_pins=pins,
            description="migrated from legacy server-only profile",
        )
    normalized = normalize_endpoint(_text(server_endpoint))
    if not normalized:
        raise ValueError("server-only migration requires server_endpoint")
    return _build_profile_policy(
        name="server-only",
        endpoints=[normalized],
        members=[member],
        operator_pins=_as_tuple_text(operator_pins),
        description="migrated from legacy server-only profile",
    )


def with_server_only_fallback(
    primary: MembershipPolicy,
    fallback: MembershipPolicy | None = None,
) -> MembershipPolicy:
    """Attach an explicit server-only fallback policy to ``primary``."""
    if fallback is None:
        raise ValueError("fallback policy is required")
    return replace(primary.normalized(), fallback=fallback.normalized())


def migrate_config(config: Mapping[str, Any]) -> MembershipPolicy:
    """Migrate legacy core/server-only profile configuration to a policy.

    Recognizes nested ``profile`` mappings plus environment/config-style keys
    (``LAUNCH_PROFILE``, ``COMPUTE_KOMBINAT_LAUNCH_PROFILE``, ``PC_ENDPOINT``,
    ``SERVER_ENDPOINT``, ``operator_pins``/``pins`` and optional fallback data).
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")

    nested_profile = config.get("profile")
    if isinstance(nested_profile, Mapping) and (
        "endpoints" in nested_profile or "members" in nested_profile
    ):
        policy = migrate_legacy_profile(nested_profile)
        pins = _as_tuple_text(config.get("operator_pins", config.get("pins", ())))
        if pins and not policy.operator_pins:
            policy = replace(policy, operator_pins=pins)
        return _apply_config_fallback(policy, config)

    raw_name = (
        config.get("COMPUTE_KOMBINAT_LAUNCH_PROFILE")
        or config.get("LAUNCH_PROFILE")
        or config.get("launch_profile")
        or config.get("profile_name")
        or (nested_profile if isinstance(nested_profile, str) else "")
        or config.get("name")
        or "core"
    )
    name = _text(raw_name).strip().lower() or "core"
    if name not in {"core", "server-only"}:
        raise ValueError(f"unsupported legacy launch profile: {name!r}")

    pins = _as_tuple_text(config.get("operator_pins", config.get("pins", ())))
    endpoints = [
        normalize_endpoint(_text(e))
        for e in (config.get("endpoints") or ())
        if normalize_endpoint(_text(e))
    ]
    pc = normalize_endpoint(_text(config.get("PC_ENDPOINT") or config.get("pc_endpoint") or ""))
    server = normalize_endpoint(
        _text(config.get("SERVER_ENDPOINT") or config.get("server_endpoint") or "")
    )
    members = _as_tuple_text(config.get("members", ()))

    if name == "server-only":
        endpoint = server or (endpoints[0] if endpoints else "")
        if not endpoint:
            raise ValueError("server-only config requires SERVER_ENDPOINT/server_endpoint")
        policy = migrate_server_only_profile(
            server_endpoint=endpoint,
            member=members[0] if members else "andruserver",
            operator_pins=pins,
        )
    else:
        if endpoints and not (pc or server):
            labels = list(members) if members else ["pc", "andruserver"]
            policy = _build_profile_policy(
                name="core",
                endpoints=endpoints,
                members=labels,
                operator_pins=pins,
                description="migrated from legacy core config",
            )
        else:
            policy = migrate_core_profile(
                pc_endpoint=pc or None,
                server_endpoint=server or None,
                members=members or None,
                operator_pins=pins,
            )
    return _apply_config_fallback(policy, config)


def _apply_config_fallback(
    policy: MembershipPolicy,
    config: Mapping[str, Any],
) -> MembershipPolicy:
    fallback_raw = config.get("fallback")
    server_endpoint = normalize_endpoint(
        _text(config.get("SERVER_ENDPOINT") or config.get("server_endpoint") or "")
    )
    if isinstance(fallback_raw, Mapping):
        return replace(policy, fallback=migrate_config(fallback_raw))
    if isinstance(fallback_raw, MembershipPolicy):
        return replace(policy, fallback=fallback_raw)
    if (
        config.get("server_only_fallback") is True
        or fallback_raw is True
    ) and server_endpoint:
        return replace(
            policy,
            fallback=migrate_server_only_profile(server_endpoint=server_endpoint),
        )
    return policy


# Conventional aliases for callers migrating legacy names.
migrate_profile = migrate_legacy_profile
migrate_legacy_config = migrate_config
