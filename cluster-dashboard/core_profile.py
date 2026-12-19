#!/usr/bin/env python3
"""Named launch profiles for Compute Kombinat distributed inference.

The default **core** profile is PC + andruserver only. Discovered phones stay
outside the launch set unless an explicit non-core profile is selected later.
Addresses resolve from configuration (PC_ENDPOINT / SERVER_ENDPOINT) with
stable defaults when unset.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

import membership_policy as _membership_policy
from envfile import env

CORE_PROFILE_NAME = "core"
SERVER_ONLY_PROFILE_NAME = "server-only"

# Stable defaults when .env omits endpoints (plan §1).
if env("TRANSPORT_MODE", "").lower() == "lan" or __import__("os").name != "nt":
    DEFAULT_PC_ENDPOINT = "192.168.1.3:50052"
    DEFAULT_SERVER_ENDPOINT = "192.168.1.14:50053"
else:
    DEFAULT_PC_ENDPOINT = "127.0.0.1:50052"
    DEFAULT_SERVER_ENDPOINT = "100.119.147.60:50053"

PC_MEMBER = "pc"
SERVER_MEMBER = "andruserver"


@dataclass(frozen=True)
class LaunchProfile:
    """Ordered membership for one launch / reuse fingerprint."""

    name: str
    endpoints: tuple[str, ...]
    members: tuple[str, ...] = field(default_factory=tuple)

    def rpc_csv(self) -> str:
        return ",".join(self.endpoints)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "endpoints": list(self.endpoints),
            "members": list(self.members),
        }


def normalize_endpoint(endpoint: str) -> str:
    """Canonical host:port form for comparison (lowercase host, strip brackets)."""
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


def endpoint_host(endpoint: str) -> str:
    normalized = normalize_endpoint(endpoint)
    if not normalized:
        return ""
    return normalized.rsplit(":", 1)[0]


def resolve_pc_endpoint(override: str | None = None) -> str:
    value = (override if override is not None else env("PC_ENDPOINT") or DEFAULT_PC_ENDPOINT).strip()
    return normalize_endpoint(value) or DEFAULT_PC_ENDPOINT


def resolve_server_endpoint(override: str | None = None) -> str:
    value = (
        override if override is not None else env("SERVER_ENDPOINT") or DEFAULT_SERVER_ENDPOINT
    ).strip()
    return normalize_endpoint(value) or DEFAULT_SERVER_ENDPOINT


def core_endpoints(
    *,
    pc_endpoint: str | None = None,
    server_endpoint: str | None = None,
) -> list[str]:
    """Ordered core launch endpoints: PC then andruserver. Phones never included."""
    pc = resolve_pc_endpoint(pc_endpoint)
    server = resolve_server_endpoint(server_endpoint)
    ordered: list[str] = []
    seen: set[str] = set()
    for endpoint in (pc, server):
        if not endpoint or endpoint in seen:
            continue
        seen.add(endpoint)
        ordered.append(endpoint)
    return ordered


def get_core_profile(
    *,
    pc_endpoint: str | None = None,
    server_endpoint: str | None = None,
) -> LaunchProfile:
    endpoints = tuple(core_endpoints(pc_endpoint=pc_endpoint, server_endpoint=server_endpoint))
    return LaunchProfile(
        name=CORE_PROFILE_NAME,
        endpoints=endpoints,
        members=(PC_MEMBER, SERVER_MEMBER),
    )


def server_only_endpoints(*, server_endpoint: str | None = None) -> list[str]:
    """Return the configured server endpoint as a one-node launch set."""
    endpoint = resolve_server_endpoint(server_endpoint)
    return [endpoint] if endpoint else []


def get_server_only_profile(*, server_endpoint: str | None = None) -> LaunchProfile:
    """Build a serializable profile that can launch on the server alone.

    The profile intentionally contains only ``SERVER_MEMBER`` and the resolved
    server endpoint. PC, Android and iOS devices cannot enter this profile even
    when they appear in a discovery result.
    """
    return LaunchProfile(
        name=SERVER_ONLY_PROFILE_NAME,
        endpoints=tuple(server_only_endpoints(server_endpoint=server_endpoint)),
        members=(SERVER_MEMBER,),
    )


def is_core_endpoint(
    endpoint: str,
    core: Iterable[str] | LaunchProfile | None = None,
) -> bool:
    """True when the normalized host:port belongs to the core launch set."""
    if core is None:
        allowed = core_endpoints()
    elif isinstance(core, LaunchProfile):
        allowed = list(core.endpoints)
    else:
        allowed = list(core)
    target = normalize_endpoint(endpoint)
    if not target:
        return False
    allowed_norm = {normalize_endpoint(e) for e in allowed if e}
    return target in allowed_norm


def filter_to_core_devices(
    devices: Iterable[dict],
    core: Iterable[str] | LaunchProfile | None = None,
) -> list[dict]:
    """Keep devices whose endpoint is in the core set; drop phones / extras."""
    if core is None:
        profile = get_core_profile()
        allowed = list(profile.endpoints)
    elif isinstance(core, LaunchProfile):
        allowed = list(core.endpoints)
    else:
        allowed = list(core)
    kept: list[dict] = []
    for raw in devices:
        row = dict(raw)
        endpoint = str(row.get("endpoint") or "")
        if row.get("mobile") or row.get("phone"):
            continue
        if not is_core_endpoint(endpoint, allowed):
            continue
        kept.append(row)
    return kept


def filter_to_server_only_devices(
    devices: Iterable[dict],
    profile: LaunchProfile | None = None,
) -> list[dict]:
    """Keep only non-mobile devices matching the server-only profile."""
    selected = profile or get_server_only_profile()
    allowed = {normalize_endpoint(endpoint) for endpoint in selected.endpoints}
    kept: list[dict] = []
    for raw in devices:
        row = dict(raw)
        if row.get("mobile") or row.get("phone"):
            continue
        endpoint = normalize_endpoint(str(row.get("endpoint") or ""))
        if endpoint in allowed:
            kept.append(row)
    return kept


def order_devices_by_endpoints(
    devices: Iterable[dict],
    endpoints: Iterable[str],
) -> list[dict]:
    """Reorder devices to follow the frozen endpoint order.

    Within each endpoint the original enumeration order is preserved (a host
    may expose multiple backends such as GPU then CPU). Deduplication uses the
    persistent ``(endpoint, identity)`` pair, never a bare runtime ``id`` that
    may repeat across endpoints or change after endpoint reordering.
    """
    by_endpoint: dict[str, list[dict]] = {}
    for raw in devices:
        row = dict(raw)
        endpoint = normalize_endpoint(str(row.get("endpoint") or ""))
        if not endpoint:
            continue
        by_endpoint.setdefault(endpoint, []).append(row)

    ordered: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for endpoint in endpoints:
        key = normalize_endpoint(endpoint)
        for row in by_endpoint.get(key, []):
            explicit = str(
                row.get("device_key")
                or row.get("persistent_device_key")
                or row.get("backend_id")
                or ""
            ).strip()
            rid = str(row.get("id") or row.get("probe_id") or "").strip()
            row_endpoint = key or normalize_endpoint(row.get("endpoint"))
            identity = explicit or (
                f"{row_endpoint}|{rid}" if row_endpoint and rid else (rid or row_endpoint)
            )
            if not identity:
                identity = row_endpoint
            dedupe_key = (row_endpoint, identity)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            copy = dict(row)
            copy["endpoint"] = row_endpoint
            if not copy.get("device_key"):
                copy["device_key"] = identity
            ordered.append(copy)
    return ordered


def missing_required_endpoints(
    devices: Iterable[dict],
    required: Iterable[str],
) -> list[str]:
    """Required endpoints with no matching device in the probe result."""
    present_endpoints = {
        normalize_endpoint(str(d.get("endpoint") or ""))
        for d in devices
        if d.get("endpoint")
    }
    missing: list[str] = []
    for endpoint in required:
        key = normalize_endpoint(endpoint)
        if not key:
            continue
        if key in present_endpoints:
            continue
        missing.append(key)
    return missing


# ---------------------------------------------------------------------------
# Capability-driven membership policy integration
# ---------------------------------------------------------------------------
#
# The legacy LaunchProfile helpers above remain the compatibility surface.
# The helpers below build deterministic MembershipPolicy objects from the same
# ordered core/server-only membership and evaluate explicit canonical
# candidates against them.  Policy evaluation itself is pure: only the policy
# builders consult existing resolve_* configuration helpers.


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _profile_field(profile: Any, key: str, default: Any = None) -> Any:
    if isinstance(profile, Mapping):
        return profile.get(key, default)
    return getattr(profile, key, default)


def _migrate_launch_profile(
    profile: Any,
    *,
    operator_pins: Iterable[str] = (),
    server_only_fallback: bool = False,
    server_endpoint: str | None = None,
) -> _membership_policy.MembershipPolicy:
    """Migrate an existing core/server-only profile to MembershipPolicy.

    The legacy profile's ordered endpoints/members are preserved.  Core keeps
    PC before andruserver; server-only keeps its single server endpoint.
    """
    if profile is None:
        raise ValueError("profile is required")
    name = _text(_profile_field(profile, "name", "core")).lower() or "core"
    pins = tuple(_text(pin) for pin in operator_pins if _text(pin))
    if name == "core":
        policy = _membership_policy.migrate_core_profile(
            profile,
            operator_pins=pins,
        )
        if server_only_fallback:
            endpoints = [
                normalize_endpoint(str(e))
                for e in (_profile_field(profile, "endpoints", ()) or ())
                if normalize_endpoint(str(e))
            ]
            fallback_endpoint = server_endpoint
            if fallback_endpoint is None:
                fallback_endpoint = endpoints[-1] if endpoints else resolve_server_endpoint()
            policy = _membership_policy.with_server_only_fallback(
                policy,
                _membership_policy.migrate_server_only_profile(
                    server_endpoint=fallback_endpoint
                ),
            )
        return policy
    if name == "server-only":
        return _membership_policy.migrate_server_only_profile(
            profile,
            server_endpoint=server_endpoint,
            operator_pins=pins,
        )
    raise ValueError(f"unsupported legacy profile: {name!r}")


def core_membership_policy(
    *,
    profile: LaunchProfile | Mapping[str, Any] | None = None,
    pc_endpoint: str | None = None,
    server_endpoint: str | None = None,
    operator_pins: Iterable[str] = (),
    server_only_fallback: bool = False,
) -> _membership_policy.MembershipPolicy:
    """Build the migrated core membership policy (PC then andruserver).

    When ``profile`` is supplied its ordered endpoints/members are migrated.
    Otherwise endpoints resolve through the existing ``resolve_*`` config
    helpers so env/config profiles keep identical behavior.  Set
    ``server_only_fallback`` to attach an explicit server-only fallback policy.
    """
    if profile is not None:
        policy = _migrate_launch_profile(
            profile,
            operator_pins=operator_pins,
            server_only_fallback=server_only_fallback,
            server_endpoint=server_endpoint,
        )
        if policy.name != CORE_PROFILE_NAME:
            raise ValueError("expected a core profile")
        return policy

    pc = resolve_pc_endpoint(pc_endpoint)
    server = resolve_server_endpoint(server_endpoint)
    policy = _membership_policy.migrate_core_profile(
        pc_endpoint=pc,
        server_endpoint=server,
        operator_pins=tuple(_text(pin) for pin in operator_pins if _text(pin)),
    )
    if server_only_fallback:
        policy = _membership_policy.with_server_only_fallback(
            policy,
            _membership_policy.migrate_server_only_profile(server_endpoint=server),
        )
    return policy


def server_only_membership_policy(
    *,
    profile: LaunchProfile | Mapping[str, Any] | None = None,
    server_endpoint: str | None = None,
    operator_pins: Iterable[str] = (),
) -> _membership_policy.MembershipPolicy:
    """Build the migrated server-only fallback membership policy."""
    pins = tuple(_text(pin) for pin in operator_pins if _text(pin))
    if profile is not None:
        policy = _migrate_launch_profile(
            profile,
            operator_pins=pins,
            server_endpoint=server_endpoint,
        )
        if policy.name != SERVER_ONLY_PROFILE_NAME:
            raise ValueError("expected a server-only profile")
        return policy
    endpoint = resolve_server_endpoint(server_endpoint)
    return _membership_policy.migrate_server_only_profile(
        server_endpoint=endpoint,
        operator_pins=pins,
    )


def migrate_profile_config(
    config: Mapping[str, Any] | None = None,
    *,
    profile_name: str | None = None,
    pc_endpoint: str | None = None,
    server_endpoint: str | None = None,
    operator_pins: Iterable[str] = (),
    server_only_fallback: bool | None = None,
) -> _membership_policy.MembershipPolicy:
    """Migrate env/config style launch settings into a MembershipPolicy.

    Recognizes ``LAUNCH_PROFILE``/``COMPUTE_KOMBINAT_LAUNCH_PROFILE``,
    ``PC_ENDPOINT``/``SERVER_ENDPOINT``, pin keys and
    ``server_only_fallback``.  Missing endpoints fall back to the existing
    resolve_* config helpers.  Core preserves PC-then-andruserver order and
    can attach an explicit server-only fallback.
    """
    cfg: Mapping[str, Any] = config if config is not None else {}
    if not isinstance(cfg, Mapping):
        raise TypeError("config must be a mapping")

    nested_profile = cfg.get("profile")
    if isinstance(nested_profile, Mapping) and (
        "endpoints" in nested_profile or "members" in nested_profile
    ):
        pins = tuple(_text(pin) for pin in operator_pins if _text(pin))
        if not pins:
            raw_pins = cfg.get("operator_pins", cfg.get("pins", ()))
            pins = tuple(_text(pin) for pin in _as_iterable(raw_pins) if _text(pin))
        fallback_flag = (
            bool(server_only_fallback)
            if server_only_fallback is not None
            else bool(
                cfg.get("server_only_fallback") is True or cfg.get("fallback") is True
            )
        )
        return _migrate_launch_profile(
            nested_profile,
            operator_pins=pins,
            server_only_fallback=fallback_flag,
            server_endpoint=(
                server_endpoint
                if server_endpoint is not None
                else _text(cfg.get("SERVER_ENDPOINT") or cfg.get("server_endpoint")) or None
            ),
        )

    raw_name = (
        profile_name
        or cfg.get("COMPUTE_KOMBINAT_LAUNCH_PROFILE")
        or cfg.get("LAUNCH_PROFILE")
        or cfg.get("launch_profile")
        or cfg.get("profile_name")
        or (nested_profile if isinstance(nested_profile, str) else "")
        or cfg.get("name")
        or "core"
    )
    name = _text(raw_name).lower() or "core"
    if name not in {CORE_PROFILE_NAME, SERVER_ONLY_PROFILE_NAME}:
        raise ValueError(f"unsupported legacy launch profile: {name!r}")

    pins = tuple(_text(pin) for pin in operator_pins if _text(pin))
    if not pins:
        raw_pins = cfg.get("operator_pins", cfg.get("pins", ()))
        pins = tuple(_text(pin) for pin in _as_iterable(raw_pins) if _text(pin))

    pc_value = pc_endpoint if pc_endpoint is not None else (
        cfg.get("PC_ENDPOINT") if cfg.get("PC_ENDPOINT") is not None else cfg.get("pc_endpoint")
    )
    server_value = server_endpoint if server_endpoint is not None else (
        cfg.get("SERVER_ENDPOINT")
        if cfg.get("SERVER_ENDPOINT") is not None
        else cfg.get("server_endpoint")
    )

    if name == SERVER_ONLY_PROFILE_NAME:
        endpoint = resolve_server_endpoint(server_value) if server_value is not None else resolve_server_endpoint()
        return _membership_policy.migrate_server_only_profile(
            server_endpoint=endpoint,
            operator_pins=pins,
        )

    pc = resolve_pc_endpoint(pc_value) if pc_value is not None else resolve_pc_endpoint()
    server = resolve_server_endpoint(server_value) if server_value is not None else resolve_server_endpoint()
    policy = _membership_policy.migrate_core_profile(
        pc_endpoint=pc,
        server_endpoint=server,
        operator_pins=pins,
    )
    fallback_flag = (
        bool(server_only_fallback)
        if server_only_fallback is not None
        else bool(
            cfg.get("server_only_fallback") is True or cfg.get("fallback") is True
        )
    )
    if fallback_flag:
        policy = _membership_policy.with_server_only_fallback(
            policy,
            _membership_policy.migrate_server_only_profile(server_endpoint=server),
        )
    return policy


def _as_iterable(value: Any) -> Iterable[Any]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    return value


def _coerce_policy(
    policy: Any,
) -> _membership_policy.MembershipPolicy | Mapping[str, Any]:
    if isinstance(policy, _membership_policy.MembershipPolicy):
        return policy
    if isinstance(policy, LaunchProfile):
        return _migrate_launch_profile(policy)
    if isinstance(policy, Mapping):
        if "selectors" in policy or "schema_version" in policy:
            return policy
        return _migrate_launch_profile(policy)
    raise TypeError("policy must be MembershipPolicy, LaunchProfile or mapping")


def evaluate_profile(
    policy: Any,
    candidates: Iterable[Any],
    *,
    request: _membership_policy.MembershipRequest | Mapping[str, Any] | None = None,
    now_seconds: float | None = None,
) -> _membership_policy.MembershipDecision:
    """Evaluate explicit candidates against a membership policy.

    Pure with respect to configuration: no env reads, probing or I/O.  ``now``
    must be supplied via ``request`` or ``now_seconds``.
    """
    coerced_policy = _coerce_policy(policy)
    request_obj: Any = request
    if now_seconds is not None:
        if request is None:
            request_obj = _membership_policy.MembershipRequest(
                now_seconds=float(now_seconds)
            )
        elif isinstance(request, _membership_policy.MembershipRequest):
            request_obj = replace(request, now_seconds=float(now_seconds))
        elif isinstance(request, Mapping):
            updated = dict(request)
            updated["now_seconds"] = float(now_seconds)
            request_obj = updated
        else:
            raise TypeError("request must be MembershipRequest, mapping or None")
    return _membership_policy.evaluate_membership(
        coerced_policy,
        candidates,
        request_obj,
    )


def profile_from_policy(
    policy: Any,
    candidates: Iterable[Any],
    *,
    request: _membership_policy.MembershipRequest | Mapping[str, Any] | None = None,
    now_seconds: float | None = None,
    name: str | None = None,
    strict: bool = True,
) -> LaunchProfile:
    """Evaluate candidates and return a LaunchProfile-compatible result.

    Endpoints preserve policy selector/pin order and rpc_csv is the ordered
    comma join, matching legacy core/server-only launch profiles.
    """
    decision = evaluate_profile(
        policy,
        candidates,
        request=request,
        now_seconds=now_seconds,
    )
    if strict and not decision.ok:
        details = list(decision.missing_required_selectors) + list(
            decision.missing_required_pins
        )
        if decision.capacity_reason:
            details.append(decision.capacity_reason)
        raise ValueError(
            f"membership policy '{decision.policy_name}' not satisfied"
            + (": " + ", ".join(details) if details else "")
        )
    return LaunchProfile(
        name=name or decision.policy_name,
        endpoints=decision.endpoints,
        members=tuple(
            member.selector_id or member.device_id for member in decision.selected
        ),
    )
