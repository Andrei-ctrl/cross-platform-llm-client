#!/usr/bin/env python3
"""Inference membership ladder for RPC workers.

Discovery (list-devices) is separate from inference membership. A peer that
answers --list-devices reaches IndividuallyVerified only; joint verification
and explicit qualification are required before ActiveWorker.

Any failure → Quarantined until explicit requalification.
"""

from __future__ import annotations

import threading
import time
from typing import Any

# Membership ladder (ordered). API / export values use these exact names.
DISCOVERED = "Discovered"
REACHABLE = "Reachable"
INDIVIDUALLY_VERIFIED = "IndividuallyVerified"
JOINTLY_VERIFIED = "JointlyVerified"
INFERENCE_QUALIFIED = "InferenceQualified"
ACTIVE_WORKER = "ActiveWorker"
QUARANTINED = "Quarantined"

LADDER: tuple[str, ...] = (
    DISCOVERED,
    REACHABLE,
    INDIVIDUALLY_VERIFIED,
    JOINTLY_VERIFIED,
    INFERENCE_QUALIFIED,
    ACTIVE_WORKER,
)

# Discovery / diagnostic only — never implies inference membership.
DISCOVERY_STATES = frozenset({DISCOVERED, REACHABLE, INDIVIDUALLY_VERIFIED})
# Peers allowed in a joint inference set (after qualification gates).
MEMBERSHIP_STATES = frozenset({JOINTLY_VERIFIED, INFERENCE_QUALIFIED, ACTIVE_WORKER})
SERVING_STATES = frozenset({ACTIVE_WORKER})

# Forward-only steps. Quarantine is a side transition, not a ladder rung.
_FORWARD: dict[str, str] = {
    DISCOVERED: REACHABLE,
    REACHABLE: INDIVIDUALLY_VERIFIED,
    INDIVIDUALLY_VERIFIED: JOINTLY_VERIFIED,
    JOINTLY_VERIFIED: INFERENCE_QUALIFIED,
    INFERENCE_QUALIFIED: ACTIVE_WORKER,
}

# Bounded recovery attempts while Quarantined (no unlimited loops / no Ollama).
DEFAULT_MAX_RECOVERY_ATTEMPTS = 1

_lock = threading.Lock()
_workers: dict[str, dict[str, Any]] = {}


def reset_worker_states_for_tests() -> None:
    with _lock:
        _workers.clear()


def _blank(endpoint: str, *, name: str | None = None) -> dict[str, Any]:
    return {
        "endpoint": endpoint,
        "name": name or endpoint,
        "state": DISCOVERED,
        "detail": "discovered",
        "updated_at": time.time(),
        "quarantine_reason": None,
        "quarantined_at": None,
        "recovery_attempts": 0,
        "max_recovery_attempts": DEFAULT_MAX_RECOVERY_ATTEMPTS,
        "last_ok_at": None,
        "platform": None,
        "mobile": None,
        "capabilities": {"rpc": False, "target": False, "draft": False, "backends": []},
        "resources": {
            "memory_total_mib": None,
            "memory_available_mib": None,
            "vram_total_mib": None,
            "vram_available_mib": None,
            "sampled_at": None,
        },
        "qualification": {
            "state": "unqualified",
            "last_run_at": None,
            "reason": "qualification required",
        },
    }


def _recovery_attempt_count(row: dict[str, Any]) -> int:
    return max(0, int(row.get("recovery_attempts") or 0))


def _recovery_attempt_limit(row: dict[str, Any]) -> int:
    value = row.get("max_recovery_attempts")
    return max(0, int(DEFAULT_MAX_RECOVERY_ATTEMPTS if value is None else value))


def _row(endpoint: str) -> dict[str, Any] | None:
    with _lock:
        row = _workers.get(endpoint)
        return dict(row) if row else None


def _store(endpoint: str, row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    row["endpoint"] = endpoint
    row["updated_at"] = time.time()
    with _lock:
        _workers[endpoint] = row
        return dict(row)


def ladder_index(state: str) -> int:
    try:
        return LADDER.index(state)
    except ValueError:
        return -1


def is_discovery_only(state: str) -> bool:
    return state in DISCOVERY_STATES


def is_inference_member(state: str) -> bool:
    """True only for joint/qualified/active — IndividuallyVerified does not count."""
    return state in MEMBERSHIP_STATES


def is_serving(state: str) -> bool:
    return state in SERVING_STATES


def is_quarantined(endpoint: str) -> bool:
    row = _row(endpoint)
    return bool(row and row.get("state") == QUARANTINED)


def get_state(endpoint: str) -> str | None:
    row = _row(endpoint)
    return None if row is None else str(row["state"])


def get_worker(endpoint: str) -> dict[str, Any] | None:
    return _row(endpoint)


def note_discovered(endpoint: str, *, name: str | None = None) -> dict[str, Any]:
    """Register a known peer. Does not imply reachability or membership."""
    ep = (endpoint or "").strip()
    if not ep:
        raise ValueError("endpoint required")
    with _lock:
        existing = _workers.get(ep)
        if existing is None:
            row = _blank(ep, name=name)
            _workers[ep] = row
            return dict(row)
        if name and not existing.get("name"):
            existing["name"] = name
        if existing.get("state") == QUARANTINED:
            return dict(existing)
        # Stay put or ensure at least Discovered.
        if ladder_index(str(existing.get("state") or "")) < 0:
            existing["state"] = DISCOVERED
            existing["detail"] = "discovered"
            existing["updated_at"] = time.time()
        return dict(existing)


def _ensure(endpoint: str, *, name: str | None = None) -> dict[str, Any]:
    with _lock:
        row = _workers.get(endpoint)
        if row is None:
            row = _blank(endpoint, name=name)
            _workers[endpoint] = row
        elif name:
            row["name"] = name
        return dict(row)


def update_device_metadata(
    endpoint: str,
    *,
    platform: str | None = None,
    mobile: bool | None = None,
    capabilities: dict[str, Any] | None = None,
    resources: dict[str, Any] | None = None,
    qualification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach advisory device metadata without changing membership state."""
    ep = (endpoint or "").strip()
    if not ep:
        raise ValueError("endpoint required")
    row = _ensure(ep)
    if platform is not None:
        row["platform"] = str(platform)
    if mobile is not None:
        row["mobile"] = bool(mobile)
    for key, value in (("capabilities", capabilities), ("resources", resources), ("qualification", qualification)):
        if isinstance(value, dict):
            current = row.get(key) if isinstance(row.get(key), dict) else {}
            merged = dict(current)
            merged.update(value)
            if key == "capabilities" and isinstance(value.get("backends"), list):
                merged["backends"] = [str(item) for item in value["backends"] if str(item)]
            row[key] = merged
    return _store(ep, row)


def _advance_discovery(
    endpoint: str,
    target: str,
    *,
    detail: str,
    name: str | None = None,
) -> dict[str, Any]:
    """Walk forward within discovery rungs only (up to IndividuallyVerified)."""
    if target not in DISCOVERY_STATES:
        raise ValueError(f"not a discovery state: {target}")
    ep = (endpoint or "").strip()
    if not ep:
        raise ValueError("endpoint required")
    row = _ensure(ep, name=name)
    state = str(row.get("state") or DISCOVERED)

    if state == QUARANTINED:
        return row

    # Already in membership — do not demote on a diagnostic probe.
    if is_inference_member(state):
        row["detail"] = detail
        row["last_ok_at"] = time.time()
        return _store(ep, row)

    target_i = ladder_index(target)
    cur_i = ladder_index(state)
    if cur_i < 0:
        cur_i = 0
        state = DISCOVERED

    if cur_i >= target_i:
        row["detail"] = detail
        if target_i >= ladder_index(INDIVIDUALLY_VERIFIED):
            row["last_ok_at"] = time.time()
        return _store(ep, row)

    while cur_i < target_i:
        nxt = _FORWARD.get(LADDER[cur_i])
        if nxt is None:
            break
        # Never cross into membership via discovery helpers.
        if ladder_index(nxt) > ladder_index(INDIVIDUALLY_VERIFIED):
            break
        state = nxt
        cur_i = ladder_index(state)
    row["state"] = state
    row["detail"] = detail
    if ladder_index(state) >= ladder_index(INDIVIDUALLY_VERIFIED):
        row["last_ok_at"] = time.time()
    return _store(ep, row)


def _step_membership(
    endpoint: str,
    target: str,
    *,
    required_from: str,
    detail: str,
    name: str | None = None,
) -> dict[str, Any]:
    """Single explicit membership step. Refuses to skip rungs."""
    if target not in LADDER:
        raise ValueError(f"unknown ladder state: {target}")
    ep = (endpoint or "").strip()
    if not ep:
        raise ValueError("endpoint required")
    row = _ensure(ep, name=name)
    state = str(row.get("state") or DISCOVERED)

    if state == QUARANTINED:
        return row

    target_i = ladder_index(target)
    cur_i = ladder_index(state)
    if cur_i >= target_i:
        # Re-asserting an already reached state must not fake a fresh
        # successful probe timestamp.
        row["detail"] = detail
        return _store(ep, row)

    if state != required_from:
        row["detail"] = (
            f"blocked: need {required_from} before {target} (now {state})"
        )
        return _store(ep, row)

    row["state"] = target
    row["detail"] = detail
    row["last_ok_at"] = time.time()
    return _store(ep, row)


def note_reachable(endpoint: str, *, name: str | None = None, detail: str = "TCP reachable") -> dict[str, Any]:
    return _advance_discovery(endpoint, REACHABLE, detail=detail, name=name)


def note_individually_verified(
    endpoint: str,
    *,
    name: str | None = None,
    detail: str = "list-devices ok (diagnostic only)",
) -> dict[str, Any]:
    """Per-peer --list-devices succeeded. Does NOT qualify for joint inference."""
    return _advance_discovery(endpoint, INDIVIDUALLY_VERIFIED, detail=detail, name=name)


def note_jointly_verified(
    endpoint: str,
    *,
    name: str | None = None,
    detail: str = "joint probe verified",
) -> dict[str, Any]:
    """Explicit joint probe with expected identities passed."""
    return _step_membership(
        endpoint,
        JOINTLY_VERIFIED,
        required_from=INDIVIDUALLY_VERIFIED,
        detail=detail,
        name=name,
    )


def mark_inference_qualified(
    endpoint: str,
    *,
    name: str | None = None,
    detail: str = "qualified for inference membership",
) -> dict[str, Any]:
    """Explicit operator/gate promotion into the inference set."""
    return _step_membership(
        endpoint,
        INFERENCE_QUALIFIED,
        required_from=JOINTLY_VERIFIED,
        detail=detail,
        name=name,
    )


def mark_active_worker(
    endpoint: str,
    *,
    name: str | None = None,
    detail: str = "serving in active RPC set",
) -> dict[str, Any]:
    return _step_membership(
        endpoint,
        ACTIVE_WORKER,
        required_from=INFERENCE_QUALIFIED,
        detail=detail,
        name=name,
    )


def standby(
    endpoint: str,
    *,
    name: str | None = None,
    detail: str = "standby: not in active placement",
) -> dict[str, Any]:
    """Return an inference member to standby without quarantining it.

    Used when a new frozen placement no longer includes a previously active
    worker. Qualification evidence (individually verified) is retained so the
    worker can re-enter a future plan after a fresh joint verification.
    """
    ep = (endpoint or "").strip()
    if not ep:
        raise ValueError("endpoint required")
    row = _row(ep)
    if row is None:
        return note_discovered(ep, name=name)
    state = str(row.get("state") or "")
    if state in MEMBERSHIP_STATES or state == ACTIVE_WORKER:
        row["state"] = INDIVIDUALLY_VERIFIED
        row["detail"] = detail
        if name:
            row["name"] = name
        return _store(ep, row)
    return row


def quarantine(
    endpoint: str,
    *,
    reason: str = "peer failure",
    name: str | None = None,
) -> dict[str, Any]:
    """Any failure → Quarantined until requalification. Idempotent."""
    ep = (endpoint or "").strip()
    if not ep:
        raise ValueError("endpoint required")
    row = _ensure(ep, name=name)
    already_quarantined = row.get("state") == QUARANTINED
    if not already_quarantined:
        row["recovery_attempts"] = 0
        row["quarantined_at"] = time.time()
    row["state"] = QUARANTINED
    row["detail"] = reason
    row["quarantine_reason"] = reason
    row["last_ok_at"] = None
    return _store(ep, row)


def can_attempt_recovery(endpoint: str) -> bool:
    """Bounded recovery: False when attempts exhausted or not quarantined."""
    row = _row(endpoint)
    if not row or row.get("state") != QUARANTINED:
        return False
    attempts = _recovery_attempt_count(row)
    max_attempts = _recovery_attempt_limit(row)
    return attempts < max_attempts


def record_recovery_attempt(endpoint: str, *, detail: str = "recovery attempt") -> dict[str, Any]:
    """Increment recovery counter while Quarantined. Raises if not quarantined.

    Returns the updated row. Does not clear quarantine — success still requires
    requalify() after health/placement/canary gates.
    """
    result = claim_recovery_attempt(endpoint, detail=detail)
    if result is None:
        row = _row((endpoint or "").strip())
        if not row or row.get("state") != QUARANTINED:
            raise ValueError("recovery attempts only apply while Quarantined")
        row["detail"] = "recovery attempts exhausted"
        return _store(row["endpoint"], row)
    return result


def claim_recovery_attempt(
    endpoint: str,
    *,
    detail: str = "recovery attempt",
) -> dict[str, Any] | None:
    """Atomically consume the single shared recovery budget, if available."""
    ep = (endpoint or "").strip()
    if not ep:
        raise ValueError("endpoint required")
    with _lock:
        row = _workers.get(ep)
        if not row or row.get("state") != QUARANTINED:
            return None
        max_attempts = _recovery_attempt_limit(row)
        attempts = _recovery_attempt_count(row)
        if attempts >= max_attempts:
            row["detail"] = "recovery attempts exhausted"
            row["updated_at"] = time.time()
            return None
        row["recovery_attempts"] = attempts + 1
        row["detail"] = detail
        row["updated_at"] = time.time()
        return dict(row)


def recovery_attempts_remaining(endpoint: str) -> int:
    row = _row(endpoint)
    if not row:
        return 0
    max_attempts = _recovery_attempt_limit(row)
    attempts = _recovery_attempt_count(row)
    return max(0, max_attempts - attempts)


def requalify(
    endpoint: str,
    *,
    name: str | None = None,
    to_state: str = DISCOVERED,
    detail: str = "requalification started",
) -> dict[str, Any]:
    """Clear quarantine and restart the ladder. Default restart: Discovered.

    Requalification is explicit — connectivity alone after quarantine does not
    restore InferenceQualified / ActiveWorker.
    """
    if to_state not in LADDER:
        raise ValueError(f"unknown ladder state: {to_state}")
    # Do not allow jumping straight back into membership without re-walking gates.
    if ladder_index(to_state) > ladder_index(INDIVIDUALLY_VERIFIED):
        raise ValueError(
            "requalify cannot restore membership directly; "
            "re-run joint verification and qualification"
        )
    ep = (endpoint or "").strip()
    if not ep:
        raise ValueError("endpoint required")
    row = _row(ep)
    if row is None or row.get("state") != QUARANTINED:
        raise ValueError("requalify only applies to quarantined workers")
    if name:
        row["name"] = name
    row["state"] = to_state
    row["detail"] = detail
    row["quarantine_reason"] = None
    row["quarantined_at"] = None
    row["recovery_attempts"] = 0
    row["last_ok_at"] = None
    return _store(ep, row)


def sync_from_probe(
    endpoint: str,
    *,
    tcp_ok: bool,
    list_devices_ok: bool,
    name: str | None = None,
    detail: str | None = None,
) -> dict[str, Any]:
    """Map a single-peer probe into discovery ladder rungs only.

    list_devices_ok advances at most to IndividuallyVerified — never joint
    membership. Failures from a membership/serving state quarantine the peer.
    """
    ep = (endpoint or "").strip()
    if not ep:
        raise ValueError("endpoint required")
    row = _ensure(ep, name=name)
    state = str(row.get("state") or DISCOVERED)

    if state == QUARANTINED:
        # Stay quarantined until requalify(); probes alone cannot clear it.
        return row

    if not tcp_ok:
        if is_inference_member(state) or state == INDIVIDUALLY_VERIFIED:
            return quarantine(ep, reason=detail or "TCP unreachable", name=name)
        return note_discovered(ep, name=name)

    if list_devices_ok:
        return note_individually_verified(
            ep,
            name=name,
            detail=detail or "list-devices ok (diagnostic only)",
        )

    # Port open but handshake failed.
    if is_inference_member(state):
        return quarantine(ep, reason=detail or "handshake failed", name=name)
    return note_reachable(
        ep,
        name=name,
        detail=detail or "reachable; list-devices pending/failed",
    )


def apply_peer_failure(
    endpoint: str,
    *,
    reason: str = "peer failure",
    name: str | None = None,
) -> dict[str, Any]:
    """Watchdog / recovery hook: peer fail → Quarantined."""
    return quarantine(endpoint, reason=reason, name=name)


def inference_membership(endpoints: list[str] | None = None) -> list[str]:
    """Endpoints currently in MEMBERSHIP_STATES (joint+), excluding quarantine."""
    with _lock:
        items = list(_workers.values())
    allowed = set(endpoints) if endpoints is not None else None
    out: list[str] = []
    for row in items:
        ep = str(row.get("endpoint") or "")
        if allowed is not None and ep not in allowed:
            continue
        if is_inference_member(str(row.get("state") or "")):
            out.append(ep)
    return sorted(out)


def snapshot() -> list[dict[str, Any]]:
    """API-friendly rows for every tracked worker."""
    with _lock:
        rows = [dict(v) for v in _workers.values()]
    rows.sort(key=lambda r: str(r.get("endpoint") or ""))
    for row in rows:
        state = str(row.get("state") or "")
        row["discovery_only"] = is_discovery_only(state)
        row["inference_member"] = is_inference_member(state)
        row["serving"] = is_serving(state)
        row["can_recover"] = (
            state == QUARANTINED
            and _recovery_attempt_count(row) < _recovery_attempt_limit(row)
        )
    return rows


def export_for_recovery() -> dict[str, Any]:
    """Stub export interface for a future recovery.py consumer.

    recovery.py must not auto-loop or fall back to Ollama; callers use
    can_attempt_recovery / record_recovery_attempt / requalify.
    """
    return {
        "ladder": list(LADDER),
        "quarantined": QUARANTINED,
        "default_max_recovery_attempts": DEFAULT_MAX_RECOVERY_ATTEMPTS,
        "workers": snapshot(),
        "inference_members": inference_membership(),
        "api": {
            "quarantine": "worker_states.quarantine",
            "requalify": "worker_states.requalify",
            "can_attempt_recovery": "worker_states.can_attempt_recovery",
            "claim_recovery_attempt": "worker_states.claim_recovery_attempt",
            "record_recovery_attempt": "worker_states.record_recovery_attempt",
            "apply_peer_failure": "worker_states.apply_peer_failure",
            "note_jointly_verified": "worker_states.note_jointly_verified",
            "mark_inference_qualified": "worker_states.mark_inference_qualified",
            "mark_active_worker": "worker_states.mark_active_worker",
        },
    }
