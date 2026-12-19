#!/usr/bin/env python3
"""Worker watchdog: classify RPC endpoints and track state transitions."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from core_profile import normalize_endpoint
import worker_states

# Worker lifecycle states (API values are uppercase strings).
OFFLINE = "OFFLINE"
CONNECTING = "CONNECTING"
HANDSHAKE_FAILED = "HANDSHAKE_FAILED"
READY = "READY"
LOADING = "LOADING"
COMPUTING = "COMPUTING"
DEGRADED = "DEGRADED"
FAILED = "FAILED"
RECOVERING = "RECOVERING"

TERMINAL_BAD = frozenset({OFFLINE, HANDSHAKE_FAILED, FAILED})
_FAILS_BEFORE_FAILED = 3
_RECOVERING_TTL = 8.0

_lock = threading.Lock()
_memory: dict[str, dict[str, Any]] = {}


def parse_host_port(endpoint: str) -> tuple[str, int] | None:
    host, sep, port = endpoint.rpartition(":")
    if not sep or not port.isdigit():
        return None
    return host, int(port)


def reset_watchdog_for_tests() -> None:
    with _lock:
        _memory.clear()
    worker_states.reset_worker_states_for_tests()


def collect_candidates(
    *,
    live: list[dict] | None = None,
    configured: list[str] | None = None,
    rpc_devices: list[dict] | None = None,
    named_endpoints: dict[str, str] | None = None,
) -> list[dict]:
    """Build a deduped list of {name, endpoint} rows to classify."""
    by_ep: dict[str, str] = {}
    for name, endpoint in (named_endpoints or {}).items():
        ep = (endpoint or "").strip()
        if ep:
            by_ep.setdefault(ep, name)
    for row in live or []:
        ep = str(row.get("endpoint") or "").strip()
        if not ep:
            continue
        by_ep.setdefault(ep, str(row.get("name") or ep))
    for ep in configured or []:
        text = ep.strip()
        if not text:
            continue
        by_ep.setdefault(text, text)
    for row in rpc_devices or []:
        ep = str(row.get("endpoint") or "").strip()
        if ep:
            by_ep.setdefault(ep, ep)
    return [{"name": name, "endpoint": endpoint} for endpoint, name in sorted(by_ep.items())]


def _probe_raw_state(
    endpoint: str,
    *,
    port_open: Callable[..., bool],
    list_devices: Callable[[str], list[dict]],
    tcp_timeout: float = 0.9,
) -> tuple[str, str]:
    parsed = parse_host_port(endpoint)
    if not parsed:
        return OFFLINE, "invalid endpoint"
    host, port = parsed
    if not port_open(host, port, tcp_timeout):
        return OFFLINE, "TCP unreachable"
    devices = list_devices(endpoint)
    matching = [d for d in devices if str(d.get("endpoint") or "").strip() == endpoint]
    if not matching and devices:
        matching = devices
    if matching:
        return READY, f"{len(matching)} device(s)"
    return HANDSHAKE_FAILED, "port open but --list-devices failed"


def classify_probe(
    endpoint: str,
    *,
    port_open: Callable[..., bool],
    list_devices: Callable[[str], list[dict]],
    probing: bool = False,
) -> tuple[str, str]:
    """Single-shot classification without transition memory."""
    if probing:
        return CONNECTING, "probe in progress"
    return _probe_raw_state(endpoint, port_open=port_open, list_devices=list_devices)


def _sync_membership_ladder(
    endpoint: str,
    *,
    name: str,
    raw: str,
    detail: str,
    prev: str,
    state: str,
) -> dict[str, Any]:
    """Wire probe / failure outcomes into the inference membership ladder.

    Individual --list-devices success → IndividuallyVerified only (not joint).
    Peer fail from a good watchdog state → Quarantined (bounded recovery elsewhere).
    """
    worker_states.note_discovered(endpoint, name=name)

    if state in {FAILED, DEGRADED} and prev in {
        READY,
        RECOVERING,
        LOADING,
        COMPUTING,
        DEGRADED,
    }:
        return worker_states.apply_peer_failure(
            endpoint,
            reason=f"watchdog {state}: {detail}",
            name=name,
        )

    if raw == READY:
        # Diagnostic only — does not auto-qualify for joint inference.
        return worker_states.sync_from_probe(
            endpoint,
            tcp_ok=True,
            list_devices_ok=True,
            name=name,
            detail=detail or "list-devices ok (diagnostic only)",
        )

    if raw == HANDSHAKE_FAILED:
        return worker_states.sync_from_probe(
            endpoint,
            tcp_ok=True,
            list_devices_ok=False,
            name=name,
            detail=detail,
        )

    if raw == OFFLINE:
        return worker_states.sync_from_probe(
            endpoint,
            tcp_ok=False,
            list_devices_ok=False,
            name=name,
            detail=detail,
        )

    row = worker_states.get_worker(endpoint)
    return row or worker_states.note_discovered(endpoint, name=name)


def _apply_transition(endpoint: str, raw: str, detail: str, now: float) -> tuple[str, str, float | None]:
    with _lock:
        row = dict(_memory.get(endpoint) or {})
        prev = str(row.get("state") or OFFLINE)
        had_prior = endpoint in _memory
        last_ok = row.get("last_ok")
        fails = int(row.get("consecutive_failures") or 0)
        recovering_until = float(row.get("recovering_until") or 0.0)

    if raw == READY:
        fails = 0
        if had_prior and (prev in TERMINAL_BAD or prev == DEGRADED):
            state = RECOVERING
            recovering_until = now + _RECOVERING_TTL
            last_ok = now
        elif prev == RECOVERING and now < recovering_until:
            state = RECOVERING
            last_ok = now
        else:
            state = READY
            recovering_until = 0.0
            last_ok = now
    elif raw == HANDSHAKE_FAILED:
        if prev in {READY, RECOVERING, LOADING, COMPUTING}:
            fails += 1
            state = FAILED if fails >= _FAILS_BEFORE_FAILED else DEGRADED
        else:
            fails = max(fails, 1)
            state = HANDSHAKE_FAILED
    elif raw == OFFLINE:
        if prev in {READY, RECOVERING, LOADING, COMPUTING, DEGRADED}:
            fails += 1
            state = FAILED if fails >= _FAILS_BEFORE_FAILED else DEGRADED
        else:
            fails = 0
            state = OFFLINE
    else:
        state = raw

    with _lock:
        _memory[endpoint] = {
            "state": state,
            "last_ok": last_ok,
            "consecutive_failures": fails,
            "recovering_until": recovering_until,
            "detail": detail,
        }
    return state, detail, last_ok


def _promote_verified_worker(ep: str, name: str, detail: str) -> None:
    """Advance a worker to ActiveWorker only on verified placement evidence."""
    if worker_states.is_quarantined(ep):
        worker_states.requalify(ep, name=name, detail="verified placement requalification")
    worker_states.note_individually_verified(ep, name=name, detail=detail)
    worker_states.note_jointly_verified(ep, name=name, detail=detail)
    worker_states.mark_inference_qualified(ep, name=name, detail=detail)
    worker_states.mark_active_worker(ep, name=name, detail=detail)


def _verified_active_placement_eps(llama: dict | None) -> set[str]:
    """Endpoints in active verified coordinator placement (normalized)."""
    if not isinstance(llama, dict):
        return set()
    if llama.get("running") is not True or llama.get("ready") is not True:
        return set()
    if llama.get("healthy") is False:
        return set()
    verification = str(llama.get("placement_verification") or "").strip().lower()
    if verification != "runtime_verified":
        return set()
    placement = llama.get("placement") if isinstance(llama.get("placement"), dict) else {}
    predicted = placement.get("predicted_devices") or placement.get("devices") or []
    eps: set[str] = set()
    for item in predicted:
        if not isinstance(item, dict):
            continue
        endpoint = str(item.get("endpoint") or "").strip()
        if endpoint:
            eps.add(normalize_endpoint(endpoint))
    return eps


def _overlay_llama_states(
    rows: list[dict],
    *,
    llama: dict | None,
    inference_active: bool,
) -> None:
    if not llama:
        return
    rpc = str(llama.get("rpc") or "")
    rpc_eps = {
        normalize_endpoint(part.strip())
        for part in rpc.split(",")
        if part.strip()
    }
    placement = llama.get("placement") if isinstance(llama.get("placement"), dict) else {}
    predicted = placement.get("predicted_devices") or placement.get("devices") or []
    placement_eps = {
        normalize_endpoint(str(item.get("endpoint") or "").strip())
        for item in predicted
        if isinstance(item, dict) and item.get("endpoint")
    }
    verification = str(llama.get("placement_verification") or "").strip().lower()
    running = bool(llama.get("running"))
    ready = bool(llama.get("ready"))
    healthy_ok = llama.get("healthy") is not False
    dep = str((llama.get("deployment") or {}).get("state") or "").upper()
    for row in rows:
        ep = row["endpoint"]
        ep_norm = normalize_endpoint(ep)
        if ep_norm not in rpc_eps and ep_norm not in placement_eps:
            continue
        base = row["state"]
        in_placement = ep_norm in placement_eps
        active = ready and in_placement and healthy_ok and verification != "runtime_mismatch"
        verified_active = active and running and verification == "runtime_verified"
        if active:
            # A healthy coordinator using this endpoint is stronger evidence
            # for membership than a diagnostic probe timeout, but keep the
            # raw probe outcome visible separately instead of faking a fresh
            # successful probe on every refresh.
            already_probe_blocked = bool(row.get("probe_blocked"))
            probe_blocked = already_probe_blocked or base in {
                OFFLINE,
                HANDSHAKE_FAILED,
                FAILED,
                DEGRADED,
            }
            row["probe_blocked"] = probe_blocked
            if probe_blocked and not already_probe_blocked:
                row["detail"] = (
                    "active in verified coordinator placement; new probes blocked"
                    if verified_active
                    else "active in coordinator placement"
                )
            if verified_active and base in {OFFLINE, HANDSHAKE_FAILED, FAILED, DEGRADED}:
                row["state"] = READY
            if inference_active and ready:
                row["state"] = COMPUTING
                row["detail"] = "inference active"
            if verified_active:
                row["active_member"] = True
                try:
                    existing = worker_states.get_worker(ep) or {}
                    if str(existing.get("state") or "") != worker_states.ACTIVE_WORKER:
                        _promote_verified_worker(
                            ep,
                            str(row.get("name") or ep),
                            "active in verified coordinator placement",
                        )
                except (ValueError, RuntimeError):
                    pass
        elif running and not ready:
            row["state"] = LOADING
            row["detail"] = "llama-server loading model"
        elif dep in {DEGRADED, FAILED} and base == READY and not (running and ready):
            # Only apply deployment failure when the coordinator is not
            # actually running healthy; stale failure snapshots must not
            # quarantine serving or standby workers.
            row["state"] = DEGRADED if dep == DEGRADED else FAILED
            row["detail"] = f"deployment {dep.lower()}"
            mem = worker_states.apply_peer_failure(
                ep,
                reason=f"deployment {dep.lower()}",
                name=str(row.get("name") or ep),
            )
            row["membership"] = mem["state"]
            row["membership_detail"] = mem.get("detail")
    # Active inference membership is exactly the verified placement set. Any
    # previously-qualified worker outside the current placement returns to
    # standby instead of lingering as a phantom inference member.
    if running and ready and healthy_ok and verification == "runtime_verified" and placement_eps:
        placed = {normalize_endpoint(ep) for ep in placement_eps if ep}
        for existing in worker_states.snapshot():
            ep = str(existing.get("endpoint") or "")
            if not ep:
                continue
            if normalize_endpoint(ep) in placed:
                continue
            if existing.get("inference_member") or existing.get("serving"):
                try:
                    worker_states.standby(
                        ep,
                        name=existing.get("name"),
                        detail="standby: not in active verified placement",
                    )
                except (ValueError, RuntimeError):
                    continue
    # Refresh membership fields on every row after reconciliation.
    for row in rows:
        updated = worker_states.get_worker(row["endpoint"])
        if updated:
            row["membership"] = updated.get("state")
            row["membership_detail"] = updated.get("detail")
            row["inference_member"] = worker_states.is_inference_member(
                str(updated.get("state") or "")
            )
            row["serving"] = worker_states.is_serving(
                str(updated.get("state") or "")
            )
        else:
            row["serving"] = False
        if row.get("active_member"):
            row["inference_member"] = True
            row["serving"] = True


def build_workers_status(
    candidates: list[dict],
    *,
    port_open: Callable[..., bool],
    list_devices: Callable[[str], list[dict]],
    llama: dict | None = None,
    inference_active: int = 0,
    probing: bool = False,
) -> list[dict]:
    """Classify each worker endpoint and return API rows."""
    now = time.time()
    protected_eps = _verified_active_placement_eps(llama)
    rows: list[dict] = []
    for item in candidates:
        name = str(item.get("name") or item.get("endpoint") or "")
        endpoint = str(item.get("endpoint") or "").strip()
        if not endpoint:
            continue
        with _lock:
            memory_row = dict(_memory.get(endpoint) or {})
            prev = str(memory_row.get("state") or OFFLINE)
        protected = normalize_endpoint(endpoint) in protected_eps
        probe_blocked = False
        if probing:
            raw, detail = CONNECTING, "probe in progress"
            state, detail, last_ok = _apply_transition(endpoint, raw, detail, now)
            membership = _sync_membership_ladder(
                endpoint,
                name=name,
                raw=raw,
                detail=detail,
                prev=prev,
                state=state,
            )
        elif protected:
            # Verified active placement endpoints can block 8-25s in a second
            # diagnostic --list-devices probe (occupied RPC session). Skip the
            # probe entirely, preserve the real previous probe timestamp, and
            # let the overlay keep the verified READY/ActiveWorker state.
            raw = "PROBE_BLOCKED"
            detail = "active in verified coordinator placement; diagnostic probe blocked"
            state = READY
            last_ok = memory_row.get("last_ok")
            probe_blocked = True
            with _lock:
                _memory[endpoint] = {
                    "state": state,
                    "last_ok": last_ok,
                    "consecutive_failures": 0,
                    "recovering_until": 0.0,
                    "detail": detail,
                }
            membership = worker_states.get_worker(endpoint) or worker_states.note_discovered(
                endpoint, name=name
            )
        else:
            raw, detail = _probe_raw_state(
                endpoint,
                port_open=port_open,
                list_devices=list_devices,
                tcp_timeout=1.2,
            )
            state, detail, last_ok = _apply_transition(endpoint, raw, detail, now)
            membership = _sync_membership_ladder(
                endpoint,
                name=name,
                raw=raw,
                detail=detail,
                prev=prev,
                state=state,
            )
        rows.append(
            {
                "name": name,
                "endpoint": endpoint,
                "state": state,
                "detail": detail,
                "last_ok": last_ok,
                "probe_raw": raw,
                "probe_blocked": probe_blocked,
                "active_placement": protected,
                "membership": membership.get("state"),
                "membership_detail": membership.get("detail"),
                "platform": membership.get("platform"),
                "mobile": membership.get("mobile"),
                "capabilities": membership.get("capabilities"),
                "resources": membership.get("resources"),
                "qualification": membership.get("qualification"),
                "inference_member": worker_states.is_inference_member(
                    str(membership.get("state") or "")
                ),
                "serving": worker_states.is_serving(
                    str(membership.get("state") or "")
                ),
            }
        )
    _overlay_llama_states(rows, llama=llama, inference_active=inference_active > 0)
    # Drop internal probe field from API payload.
    for row in rows:
        row.pop("probe_raw", None)
    return rows
