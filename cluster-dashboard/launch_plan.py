#!/usr/bin/env python3
"""Pure placement-plan and single llama-server command compiler.

This module owns the contract between placement and launch:

* ``PlacementRequest`` describes the requested model/context/policy.
* ``PlacementPlan`` freezes ordered ``PlannedSlot`` entries with persistent
  backend ids, selected endpoint observations, budgets, provenance and
  assumptions.
* ``RpcCommandPlan`` is compiled *from one validated plan*.  ``--rpc``,
  ``--device`` and ``--tensor-split`` are derived from the same slot order and
  the compiler never re-plans or re-orders them independently.

The module is deliberately stdlib-only and pure: it does not read environment
variables, probe workers, or touch the process/filesystem state.  Callers pass
explicit observations/parameters (including server binary, host, port and
context).  Runtime integration lives in ``distributed``/``server``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

TRANSPORT_LAN = "lan"
TRANSPORT_TAILSCALE = "tailscale"
TRANSPORTS = frozenset({TRANSPORT_LAN, TRANSPORT_TAILSCALE})

DEFAULT_RPC_DATA_TRANSPORTS = (TRANSPORT_LAN,)
VALID_SCHEDULE_MODES = frozenset({"fastest", "max_capacity", "balanced", "all_workers"})

# Canonical policy flag names accepted in PlacementRequest.policy_flags.
POLICY_ALLOW_MISSING_MEMORY_EVIDENCE = "allow_missing_memory_evidence"
POLICY_RPC_DATA_TRANSPORTS = "rpc_data_transports"
POLICY_ASSUMED_FREE_MIB = "assumed_free_mib_by_backend"
POLICY_ALLOW_TAILSCALE_RPC_DATA = "allow_tailscale_rpc_data"

# Stamped on a slot/plan when free-memory evidence is only an explicit policy
# assumption.  Such a plan is never promotion/serving eligible.
POLICY_ASSUMPTION_MEMORY_EVIDENCE = "policy_assumption:missing_free_memory_evidence"

# Sample sources that are not measured free-memory evidence.
UNMEASURED_SOURCES = frozenset(
    {
        "assumption",
        "policy_assumption",
        "assumed",
        "estimated",
        "unmeasured",
        "missing",
        "unknown",
        "synthetic",
        "default",
        "predicted",
    }
)


class PlanValidationError(ValueError):
    """A plan or compiled command violates the launch-plan contract."""


class PlacementPlanningError(PlanValidationError):
    """A valid request could not be placed with the supplied observations."""


def normalize_endpoint(endpoint: str) -> str:
    """Canonical host:port form (same rules as core_profile.normalize_endpoint).

    Kept local so importing this module never triggers env/probe side effects.
    """
    raw = str(endpoint or "").strip()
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


def valid_endpoint(endpoint: str) -> bool:
    """Validate host:port syntax and port range; reject whitespace/commas."""
    raw = str(endpoint or "").strip()
    if not raw or any(ch.isspace() for ch in raw) or "," in raw:
        return False
    host, sep, port_text = raw.rpartition(":")
    if not sep or not host or not port_text.isdigit():
        return False
    if not 1 <= int(port_text) <= 65535:
        return False
    return True


def _canonical_json(value: Any) -> str:
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _as_tuple_strings(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip()
        return (text,) if text else ()
    return tuple(str(item).strip() for item in value if str(item).strip())


def _as_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise PlanValidationError("expected a mapping")
    return dict(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_number(value: Any, label: str) -> float:
    if not _is_number(value):
        raise PlanValidationError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise PlanValidationError(f"{label} must be finite and > 0")
    return number


def _parse_split_text(text: Any) -> list[float]:
    raw = str(text or "").strip()
    if not raw:
        raise PlanValidationError("tensor_split is empty")
    parts = [part.strip() for part in raw.split(",")]
    if any(not part for part in parts):
        raise PlanValidationError(f"invalid tensor_split: {text!r}")
    values: list[float] = []
    for part in parts:
        try:
            value = float(part)
        except ValueError as exc:
            raise PlanValidationError(f"invalid tensor_split value {part!r}") from exc
        if not math.isfinite(value) or value <= 0:
            raise PlanValidationError(
                f"tensor_split values must be finite and > 0 (got {part!r})"
            )
        values.append(value)
    return values


def _canonical_split_text(text: Any) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    return ",".join(part.strip() for part in raw.split(","))


def _split_number(value: Any) -> float:
    return _positive_number(value, "split")


def _split_json_value(value: Any) -> int | float:
    number = _split_number(value)
    if number.is_integer():
        return int(number)
    return number


def _split_text_value(value: Any) -> str:
    number = _split_json_value(value)
    return str(number)


def _split_equivalent(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-6)


def _pick_policy_flag(
    flags: Mapping[str, Any], *names: str, default: Any = None
) -> Any:
    for name in names:
        if name in flags and flags[name] is not None:
            return flags[name]
    return default


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "allow", "allowed"}
    return bool(value)


def _allows_missing_memory_policy(flags: Mapping[str, Any]) -> bool:
    value = _pick_policy_flag(
        flags,
        POLICY_ALLOW_MISSING_MEMORY_EVIDENCE,
        "allow_memory_policy_assumption",
        "allow_policy_assumption",
        default=False,
    )
    return _truthy(value)


def _allowed_rpc_data_transports(flags: Mapping[str, Any]) -> frozenset[str]:
    value = _pick_policy_flag(
        flags,
        POLICY_RPC_DATA_TRANSPORTS,
        "allowed_rpc_data_transports",
    )
    if value is None:
        if _truthy(_pick_policy_flag(flags, POLICY_ALLOW_TAILSCALE_RPC_DATA, default=False)):
            return frozenset({TRANSPORT_LAN, TRANSPORT_TAILSCALE})
        return frozenset(DEFAULT_RPC_DATA_TRANSPORTS)
    if isinstance(value, str):
        raw = [part.strip().lower() for part in value.split(",") if part.strip()]
    else:
        raw = [str(part).strip().lower() for part in value if str(part).strip()]
    if not raw:
        raise PlanValidationError("rpc_data_transports policy must not be empty")
    allowed = frozenset(raw)
    unknown = allowed - TRANSPORTS
    if unknown:
        raise PlanValidationError(
            "rpc_data_transports supports concrete LAN/Tailscale transports only: "
            f"unsupported {sorted(unknown)}"
        )
    return allowed


def _assumed_free_mib_for(request: "PlacementRequest", backend_id: str) -> float | None:
    flags = request.policy_flags or {}
    value = _pick_policy_flag(
        flags,
        POLICY_ASSUMED_FREE_MIB,
        "memory_policy_assumption_mib",
        "assumed_free_mib",
    )
    if value is None:
        return None
    if isinstance(value, Mapping):
        if backend_id not in value:
            return None
        value = value[backend_id]
    if value is None:
        return None
    return _positive_number(value, f"assumed free memory for {backend_id}")


def _is_memory_policy_assumption(text: str) -> bool:
    lowered = str(text or "").strip().lower()
    if not lowered:
        return False
    if lowered == POLICY_ASSUMPTION_MEMORY_EVIDENCE.lower():
        return True
    return lowered.startswith("policy_assumption") and (
        "memory" in lowered or "free_mib" in lowered or "free-memory" in lowered
    )


@dataclass(frozen=True)
class PlacementRequest:
    """Explicit placement request; no environment or global state."""

    model_path: str
    model_id: str = ""
    quant: str | None = None
    ctx: int = 2048
    schedule_mode: str = "fastest"
    required_backend_ids: tuple[str, ...] = ()
    pinned_backend_ids: tuple[str, ...] = ()
    policy_flags: Mapping[str, Any] = field(default_factory=dict)
    context_budget: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_path", str(self.model_path or "").strip())
        object.__setattr__(self, "model_id", str(self.model_id or "").strip())
        if self.quant is not None:
            object.__setattr__(self, "quant", str(self.quant))
        object.__setattr__(
            self, "required_backend_ids", _as_tuple_strings(self.required_backend_ids)
        )
        object.__setattr__(
            self, "pinned_backend_ids", _as_tuple_strings(self.pinned_backend_ids)
        )
        object.__setattr__(self, "policy_flags", dict(self.policy_flags or {}))
        if self.context_budget is not None and not isinstance(self.context_budget, bool):
            try:
                object.__setattr__(self, "context_budget", int(self.context_budget))
            except (TypeError, ValueError):
                pass

    @property
    def path(self) -> str:
        return self.model_path

    @property
    def id(self) -> str:
        return self.model_id


@dataclass(frozen=True)
class PlacementObservation:
    """One backend's explicit resource/eligibility observation.

    Multiple observations may share ``endpoint_id`` and ``endpoint`` to model a
    host exposing multiple backends (for example CPU + GPU, or CUDA0/CUDA1).
    ``backend_id`` is persistent across probe re-orderings; local RPC ids are
    assigned only at command-compile time.
    """

    backend_id: str
    endpoint_id: str = ""
    endpoint: str = ""
    transport: str = TRANSPORT_LAN
    kind: str = "cpu"
    free_mib: float | None = None
    total_mib: float | None = None
    usable_mib: float | None = None
    online: bool = True
    eligible: bool = True
    sample_id: str = ""
    observed_at: str | float | None = None
    sample_source: str = "measured"
    measured: bool | None = None
    assumptions: tuple[str, ...] = ()
    layer_ms: float | None = None
    rtt_ms: float | None = None
    shared_group: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        backend_id = str(self.backend_id or "").strip()
        endpoint = normalize_endpoint(str(self.endpoint or "")) or str(self.endpoint or "").strip()
        endpoint_id = str(self.endpoint_id or "").strip() or endpoint
        object.__setattr__(self, "backend_id", backend_id)
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "endpoint_id", endpoint_id)
        object.__setattr__(self, "transport", str(self.transport or "").strip().lower())
        object.__setattr__(self, "kind", str(self.kind or "").strip() or "unknown")
        object.__setattr__(self, "sample_id", str(self.sample_id or ""))
        object.__setattr__(
            self, "sample_source", str(self.sample_source or "measured").strip() or "measured"
        )
        object.__setattr__(self, "assumptions", _as_tuple_strings(self.assumptions))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))
        if self.measured is not None and not isinstance(self.measured, bool):
            object.__setattr__(self, "measured", _truthy(self.measured))


# Friendly alias for callers that name the resource input explicitly.
ResourceObservation = PlacementObservation


@dataclass(frozen=True)
class PlannedSlot:
    """One ordered placement slot with persistent backend identity."""

    backend_id: str
    endpoint_id: str
    endpoint: str
    transport: str
    kind: str
    layers: int
    layer_range: tuple[int, int]
    split: int | float
    budget_mib: float | None = None
    sample_provenance: Mapping[str, Any] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend_id", str(self.backend_id or "").strip())
        object.__setattr__(self, "endpoint_id", str(self.endpoint_id or "").strip())
        object.__setattr__(self, "endpoint", str(self.endpoint or "").strip())
        object.__setattr__(self, "transport", str(self.transport or "").strip().lower())
        object.__setattr__(self, "kind", str(self.kind or "").strip())
        if isinstance(self.layer_range, (list, tuple)):
            object.__setattr__(self, "layer_range", tuple(self.layer_range))
        object.__setattr__(self, "sample_provenance", dict(self.sample_provenance or {}))
        object.__setattr__(self, "assumptions", _as_tuple_strings(self.assumptions))

    @property
    def address(self) -> str:
        return self.endpoint

    @property
    def endpoint_address(self) -> str:
        return self.endpoint


@dataclass(frozen=True)
class PlacementPlan:
    """Frozen placement plan; slots are ordered and define the launch order."""

    plan_id: str
    request: PlacementRequest
    slots: tuple[PlannedSlot, ...] = ()
    tensor_split: str = ""
    n_layers: int = 0
    budget_mib: float | None = None
    sample_provenance: Mapping[str, Any] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()
    promotion_eligible: bool = True
    serving_eligible: bool = True
    source: str = "planner"

    def __post_init__(self) -> None:
        object.__setattr__(self, "plan_id", str(self.plan_id or "").strip())
        object.__setattr__(self, "slots", tuple(self.slots or ()))
        object.__setattr__(self, "tensor_split", str(self.tensor_split or ""))
        object.__setattr__(self, "assumptions", _as_tuple_strings(self.assumptions))
        object.__setattr__(self, "sample_provenance", dict(self.sample_provenance or {}))
        object.__setattr__(self, "source", str(self.source or ""))
        if self.budget_mib is not None and not isinstance(self.budget_mib, bool):
            try:
                object.__setattr__(self, "budget_mib", float(self.budget_mib))
            except (TypeError, ValueError):
                pass

    @property
    def entries(self) -> tuple[PlannedSlot, ...]:
        return self.slots

    @property
    def devices(self) -> tuple[PlannedSlot, ...]:
        return self.slots


@dataclass(frozen=True)
class RpcCommandPlan:
    """Compiled llama-server argv and its exact placement mapping."""

    plan_id: str
    argv: tuple[str, ...]
    rpc_endpoints: tuple[str, ...]
    local_device_ids: tuple[str, ...]
    local_to_backend: Mapping[str, str]
    tensor_split: str
    expected_fingerprint: Mapping[str, Any]
    command_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "plan_id", str(self.plan_id or "").strip())
        object.__setattr__(self, "argv", tuple(str(arg) for arg in (self.argv or ())))
        object.__setattr__(self, "rpc_endpoints", tuple(self.rpc_endpoints or ()))
        object.__setattr__(self, "local_device_ids", tuple(self.local_device_ids or ()))
        object.__setattr__(self, "local_to_backend", dict(self.local_to_backend or {}))
        object.__setattr__(self, "tensor_split", str(self.tensor_split or ""))
        object.__setattr__(self, "expected_fingerprint", dict(self.expected_fingerprint or {}))
        object.__setattr__(self, "command_hash", str(self.command_hash or ""))

    @property
    def args(self) -> tuple[str, ...]:
        """Arguments after argv[0] (the executable)."""
        return self.argv[1:]

    @property
    def local_device_to_backend(self) -> Mapping[str, str]:
        return self.local_to_backend

    @property
    def backend_to_local(self) -> dict[str, str]:
        return {backend: local for local, backend in self.local_to_backend.items()}

    @property
    def fingerprint(self) -> Mapping[str, Any]:
        return self.expected_fingerprint


def _validate_request(request: PlacementRequest) -> None:
    if not isinstance(request, PlacementRequest):
        raise PlanValidationError("placement request is required")
    if not request.model_path:
        raise PlanValidationError("request.model_path is required")
    if isinstance(request.ctx, bool) or not isinstance(request.ctx, int) or request.ctx <= 0:
        raise PlanValidationError("request.ctx must be a positive integer")
    if request.context_budget is not None:
        if (
            isinstance(request.context_budget, bool)
            or not isinstance(request.context_budget, int)
            or request.context_budget <= 0
        ):
            raise PlanValidationError("request.context_budget must be a positive integer or None")
        if request.ctx > request.context_budget:
            raise PlanValidationError(
                f"request.ctx {request.ctx} exceeds context_budget {request.context_budget}"
            )
    mode = str(request.schedule_mode or "").strip().lower()
    if mode not in VALID_SCHEDULE_MODES:
        raise PlanValidationError(
            f"unsupported schedule_mode {request.schedule_mode!r}; expected one of "
            f"{sorted(VALID_SCHEDULE_MODES)}"
        )
    for label, ids in (
        ("required_backend_ids", request.required_backend_ids),
        ("pinned_backend_ids", request.pinned_backend_ids),
    ):
        if any(not str(bid or "").strip() for bid in ids):
            raise PlanValidationError(f"{label} must not contain empty backend ids")


def _slot_budget_valid(slot: PlannedSlot) -> bool:
    return (
        slot.budget_mib is not None
        and _is_number(slot.budget_mib)
        and math.isfinite(float(slot.budget_mib))
        and float(slot.budget_mib) >= 0
    )


def _slot_provenance_measured(slot: PlannedSlot) -> bool:
    provenance = slot.sample_provenance or {}
    free = provenance.get("free_mib")
    if not _is_number(free) or not math.isfinite(float(free)) or float(free) < 0:
        return False
    if provenance.get("measured") is False:
        return False
    source = str(provenance.get("source") or "").strip().lower()
    if source in UNMEASURED_SOURCES:
        return False
    return True


def slot_has_measured_memory_evidence(slot: PlannedSlot) -> bool:
    """True only when both a usable budget and measured free memory exist."""
    return _slot_budget_valid(slot) and _slot_provenance_measured(slot)


def validate_plan(plan: PlacementPlan) -> PlacementPlan:
    """Validate every invariant of a frozen placement plan.

    Raises ``PlanValidationError`` on the first violation and returns the plan
    unchanged on success.
    """
    if not isinstance(plan, PlacementPlan):
        raise PlanValidationError("expected a PlacementPlan")
    if not plan.plan_id:
        raise PlanValidationError("plan_id is required")
    _validate_request(plan.request)
    slots = plan.slots
    if not slots:
        raise PlanValidationError("placement plan must contain at least one ordered slot")

    allowed_transports = _allowed_rpc_data_transports(plan.request.policy_flags)
    seen_backend_ids: set[str] = set()
    endpoint_meta: dict[str, tuple[str, str]] = {}
    closed_endpoints: set[str] = set()
    last_endpoint = ""
    expected_start = 0

    for index, slot in enumerate(slots):
        if not isinstance(slot, PlannedSlot):
            raise PlanValidationError(f"slot {index} is not a PlannedSlot")
        if not slot.backend_id:
            raise PlanValidationError(f"slot {index} is missing persistent backend_id")
        if slot.backend_id in seen_backend_ids:
            raise PlanValidationError(f"duplicate persistent backend_id {slot.backend_id!r}")
        seen_backend_ids.add(slot.backend_id)

        if not slot.endpoint_id:
            raise PlanValidationError(f"slot {slot.backend_id!r} is missing endpoint_id")
        normalized_endpoint = normalize_endpoint(slot.endpoint)
        if not normalized_endpoint:
            raise PlanValidationError(f"slot {slot.backend_id!r} is missing endpoint address")
        if not valid_endpoint(slot.endpoint):
            raise PlanValidationError(
                f"slot {slot.backend_id!r} has invalid endpoint address {slot.endpoint!r}; "
                "expected host:port with port 1..65535"
            )

        if not slot.kind:
            raise PlanValidationError(f"slot {slot.backend_id!r} is missing device kind")

        if slot.transport not in TRANSPORTS:
            raise PlanValidationError(
                f"slot {slot.backend_id!r} must declare a concrete endpoint transport "
                f"(lan/tailscale), got {slot.transport!r}"
            )
        if slot.transport not in allowed_transports:
            raise PlanValidationError(
                f"rpc_data transport {slot.transport!r} for slot {slot.backend_id!r} is not "
                f"allowed; allowed transports: {sorted(allowed_transports)} (LAN-only by default)"
            )

        # Slots sharing an endpoint must be contiguous and agree on the selected
        # endpoint observation, otherwise local RPC0..RPCn-1 mapping is ambiguous.
        if normalized_endpoint != last_endpoint:
            if normalized_endpoint in closed_endpoints:
                raise PlanValidationError(
                    f"slots for endpoint {normalized_endpoint!r} must be contiguous to "
                    "avoid ambiguous backend->local RPC slot mapping"
                )
            if last_endpoint:
                closed_endpoints.add(last_endpoint)
            last_endpoint = normalized_endpoint
        meta = (slot.endpoint_id, slot.transport)
        previous_meta = endpoint_meta.get(normalized_endpoint)
        if previous_meta is not None and previous_meta != meta:
            raise PlanValidationError(
                f"conflicting observation metadata for endpoint {normalized_endpoint!r}"
            )
        endpoint_meta[normalized_endpoint] = meta

        if isinstance(slot.layers, bool) or not isinstance(slot.layers, int) or slot.layers <= 0:
            raise PlanValidationError(f"slot {slot.backend_id!r} layers must be a positive integer")
        if not isinstance(slot.layer_range, tuple) or len(slot.layer_range) != 2:
            raise PlanValidationError(
                f"slot {slot.backend_id!r} layer_range must be a (start, end) tuple"
            )
        start, end = slot.layer_range
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
        ):
            raise PlanValidationError(f"slot {slot.backend_id!r} layer_range must be integers")
        if start < 0 or end <= start or end - start != slot.layers:
            raise PlanValidationError(
                f"slot {slot.backend_id!r} layer_range {slot.layer_range!r} does not match "
                f"layers={slot.layers}"
            )
        if start != expected_start:
            raise PlanValidationError(
                f"slot {slot.backend_id!r} layer_range starts at {start}, expected {expected_start} "
                "(layer ranges must be contiguous from 0)"
            )
        expected_start = end

        # Validate the per-slot split is a finite positive number.
        _split_number(slot.split)

        if slot.budget_mib is not None and not _slot_budget_valid(slot):
            raise PlanValidationError(
                f"slot {slot.backend_id!r} budget_mib must be finite and >= 0"
            )

    if isinstance(plan.n_layers, bool) or not isinstance(plan.n_layers, int) or plan.n_layers <= 0:
        raise PlanValidationError("plan.n_layers must be a positive integer")
    if expected_start != plan.n_layers:
        raise PlanValidationError(
            f"slot layer ranges cover {expected_start} layers but plan.n_layers={plan.n_layers}"
        )

    if not plan.tensor_split.strip():
        raise PlanValidationError("tensor_split is required")
    split_parts = _parse_split_text(plan.tensor_split)
    if len(split_parts) != len(slots):
        raise PlanValidationError(
            f"tensor_split cardinality {len(split_parts)} does not match slot/device count "
            f"{len(slots)}"
        )
    for index, (slot, part) in enumerate(zip(slots, split_parts)):
        slot_split = _split_number(slot.split)
        if not _split_equivalent(slot_split, part):
            raise PlanValidationError(
                f"tensor_split part {index} ({part}) does not match slot {slot.backend_id!r} "
                f"split ({slot.split})"
            )

    slot_ids = {slot.backend_id for slot in slots}
    for label, ids in (
        ("required", plan.request.required_backend_ids),
        ("pinned", plan.request.pinned_backend_ids),
    ):
        for backend_id in ids:
            if backend_id not in slot_ids:
                raise PlanValidationError(
                    f"{label} backend {backend_id!r} is missing from the placement plan"
                )

    if plan.budget_mib is not None and not (
        _is_number(plan.budget_mib)
        and math.isfinite(float(plan.budget_mib))
        and float(plan.budget_mib) >= 0
    ):
        raise PlanValidationError("plan.budget_mib must be finite and >= 0")

    all_assumptions = set(plan.assumptions)
    for slot in slots:
        all_assumptions.update(slot.assumptions)
    has_memory_assumption = any(
        _is_memory_policy_assumption(item) for item in all_assumptions
    )
    if has_memory_assumption and (plan.promotion_eligible or plan.serving_eligible):
        raise PlanValidationError(
            "plan declares a memory policy assumption but must be marked ineligible for "
            "promotion and serving"
        )

    missing_evidence = [
        slot for slot in slots if not slot_has_measured_memory_evidence(slot)
    ]
    if missing_evidence:
        if not _allows_missing_memory_policy(plan.request.policy_flags):
            ids = ", ".join(slot.backend_id for slot in missing_evidence)
            raise PlanValidationError(
                "missing measured free-memory evidence for backend(s): "
                f"{ids}; rejecting unless policy_assumption is explicitly allowed"
            )
        plan_marked = any(
            _is_memory_policy_assumption(item) for item in plan.assumptions
        )
        for slot in missing_evidence:
            slot_marked = plan_marked or any(
                _is_memory_policy_assumption(item) for item in slot.assumptions
            )
            if not slot_marked:
                raise PlanValidationError(
                    f"missing measured free-memory evidence for backend {slot.backend_id!r} "
                    "is not marked as a policy_assumption"
                )
        if plan.promotion_eligible or plan.serving_eligible:
            raise PlanValidationError(
                "plan with missing measured free-memory evidence must be ineligible for "
                "promotion and serving"
            )

    return plan


def _derive_plan_id(
    request: PlacementRequest,
    slots: Sequence[PlannedSlot],
    assumptions: Sequence[str],
    promotion_eligible: bool,
    serving_eligible: bool,
) -> str:
    payload = {
        "schema": SCHEMA_VERSION,
        "request": {
            "model_path": request.model_path,
            "model_id": request.model_id,
            "quant": request.quant,
            "ctx": request.ctx,
            "schedule_mode": request.schedule_mode.strip().lower(),
            "context_budget": request.context_budget,
        },
        "slots": [
            {
                "backend_id": slot.backend_id,
                "endpoint_id": slot.endpoint_id,
                "endpoint": normalize_endpoint(slot.endpoint),
                "transport": slot.transport,
                "kind": slot.kind,
                "layers": slot.layers,
                "layer_range": list(slot.layer_range),
                "split": _split_json_value(slot.split),
            }
            for slot in slots
        ],
        "assumptions": sorted(assumptions),
        "promotion_eligible": bool(promotion_eligible),
        "serving_eligible": bool(serving_eligible),
    }
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    return f"plan-{digest[:16]}"


def expected_placement_fingerprint(plan: PlacementPlan) -> dict[str, Any]:
    """Canonical expected placement fingerprint for runtime matching/reuse."""
    validate_plan(plan)
    rpc_endpoints: list[str] = []
    for slot in plan.slots:
        normalized = normalize_endpoint(slot.endpoint)
        if normalized not in rpc_endpoints:
            rpc_endpoints.append(normalized)
    local_device_ids = [f"RPC{index}" for index in range(len(plan.slots))]
    local_to_backend = {
        local_id: slot.backend_id
        for local_id, slot in zip(local_device_ids, plan.slots)
    }
    return {
        "schema": SCHEMA_VERSION,
        "kind": "placement_plan",
        "plan_id": plan.plan_id,
        "model": {
            "path": plan.request.model_path,
            "id": plan.request.model_id,
            "quant": plan.request.quant,
            "ctx": int(plan.request.ctx),
            "schedule_mode": plan.request.schedule_mode.strip().lower(),
            "context_budget": plan.request.context_budget,
        },
        "n_layers": int(plan.n_layers),
        "tensor_split": _canonical_split_text(plan.tensor_split),
        "local_device_ids": local_device_ids,
        "local_to_backend": local_to_backend,
        "rpc_endpoints": rpc_endpoints,
        "devices": [
            {
                "slot_index": index,
                "local_device_id": f"RPC{index}",
                "backend_id": slot.backend_id,
                "endpoint_id": slot.endpoint_id,
                "endpoint": normalize_endpoint(slot.endpoint),
                "transport": slot.transport,
                "kind": slot.kind,
                "layers": slot.layers,
                "layer_range": list(slot.layer_range),
                "split": _split_json_value(slot.split),
            }
            for index, slot in enumerate(plan.slots)
        ],
        "assumptions": list(plan.assumptions),
        "promotion_eligible": bool(plan.promotion_eligible),
        "serving_eligible": bool(plan.serving_eligible),
    }


def placement_fingerprint(plan: PlacementPlan) -> dict[str, Any]:
    return expected_placement_fingerprint(plan)


def placement_fingerprint_digest(plan: PlacementPlan) -> str:
    return hashlib.sha256(
        _canonical_json(expected_placement_fingerprint(plan)).encode("utf-8")
    ).hexdigest()


def _assemble_plan(
    request: PlacementRequest,
    raw_slots: Sequence[PlannedSlot],
    *,
    source: str,
    n_layers: int | None = None,
    tensor_split: str | None = None,
    assumptions: Sequence[str] = (),
) -> PlacementPlan:
    slots = list(raw_slots)
    if not slots:
        raise PlacementPlanningError("placement produced no slots")

    base_assumptions: list[str] = list(_as_tuple_strings(assumptions))
    for slot in slots:
        for item in slot.assumptions:
            if item not in base_assumptions:
                base_assumptions.append(item)

    annotated_slots: list[PlannedSlot] = []
    missing: list[PlannedSlot] = []
    for slot in slots:
        if not slot_has_measured_memory_evidence(slot):
            missing.append(slot)
        annotated_slots.append(slot)

    if missing:
        if not _allows_missing_memory_policy(request.policy_flags):
            ids = ", ".join(slot.backend_id for slot in missing)
            raise PlanValidationError(
                "missing measured free-memory evidence for backend(s): "
                f"{ids}; rejecting unless policy_assumption is explicitly allowed"
            )
        if POLICY_ASSUMPTION_MEMORY_EVIDENCE not in base_assumptions:
            base_assumptions.append(POLICY_ASSUMPTION_MEMORY_EVIDENCE)
        updated: list[PlannedSlot] = []
        missing_ids = {slot.backend_id for slot in missing}
        for slot in slots:
            if slot.backend_id in missing_ids:
                slot_assumptions = list(slot.assumptions)
                if POLICY_ASSUMPTION_MEMORY_EVIDENCE not in slot_assumptions:
                    slot_assumptions.append(POLICY_ASSUMPTION_MEMORY_EVIDENCE)
                if POLICY_ASSUMPTION_MEMORY_EVIDENCE not in base_assumptions:
                    base_assumptions.append(POLICY_ASSUMPTION_MEMORY_EVIDENCE)
                updated.append(
                    replace(slot, assumptions=_as_tuple_strings(slot_assumptions))
                )
            else:
                updated.append(slot)
        annotated_slots = updated

    assumption_tuple = _as_tuple_strings(base_assumptions)
    has_memory_assumption = any(
        _is_memory_policy_assumption(item) for item in assumption_tuple
    ) or any(
        _is_memory_policy_assumption(item)
        for slot in annotated_slots
        for item in slot.assumptions
    )
    eligible = not has_memory_assumption

    if n_layers is None:
        n_layers = annotated_slots[-1].layer_range[1]
    if tensor_split is None:
        tensor_split = ",".join(_split_text_value(slot.split) for slot in annotated_slots)
    else:
        tensor_split = _canonical_split_text(tensor_split)

    budget_values = [slot.budget_mib for slot in annotated_slots]
    if all(_slot_budget_valid(slot) for slot in annotated_slots):
        total_budget: float | None = sum(float(value) for value in budget_values if value is not None)
    else:
        total_budget = None

    provenance_summary = {
        "backends": {
            slot.backend_id: dict(slot.sample_provenance) for slot in annotated_slots
        },
        "total_budget_mib": total_budget,
    }

    plan_id = _derive_plan_id(
        request, annotated_slots, assumption_tuple, eligible, eligible
    )
    plan = PlacementPlan(
        plan_id=plan_id,
        request=request,
        slots=tuple(annotated_slots),
        tensor_split=tensor_split,
        n_layers=int(n_layers),
        budget_mib=total_budget,
        sample_provenance=provenance_summary,
        assumptions=assumption_tuple,
        promotion_eligible=eligible,
        serving_eligible=eligible,
        source=source,
    )
    return validate_plan(plan)


def _coerce_observation(raw: PlacementObservation | Mapping[str, Any]) -> PlacementObservation:
    if isinstance(raw, PlacementObservation):
        return raw
    if not isinstance(raw, Mapping):
        raise PlacementPlanningError("placement observation must be a mapping or PlacementObservation")
    provenance = raw.get("sample_provenance")
    if provenance is not None and not isinstance(provenance, Mapping):
        raise PlacementPlanningError("observation sample_provenance must be a mapping")
    provenance = dict(provenance or {})
    metadata = raw.get("metadata")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise PlacementPlanningError("observation metadata must be a mapping")
    metadata = dict(metadata or {})

    def pick(key: str, *fallbacks: str) -> Any:
        if key in raw:
            return raw.get(key)
        for fallback in fallbacks:
            if fallback in raw:
                return raw.get(fallback)
        return None

    backend_id = pick("backend_id", "id")
    endpoint = pick("endpoint", "address", "endpoint_address")
    if not endpoint and provenance.get("endpoint"):
        endpoint = provenance.get("endpoint")
    endpoint_id = pick("endpoint_id", "endpoint_observation_id", "observation_id")
    if not endpoint_id:
        endpoint_id = provenance.get("endpoint_id") or normalize_endpoint(str(endpoint or ""))
    transport = pick("transport", "network", "rpc_data_transport")
    if transport is None:
        transport = provenance.get("transport") or TRANSPORT_LAN
    kind = pick("kind", "device_kind", "backend_kind") or "cpu"
    free_mib = pick("free_mib") if "free_mib" in raw else provenance.get("free_mib")
    total_mib = pick("total_mib") if "total_mib" in raw else provenance.get("total_mib")
    usable_mib = (
        pick("usable_mib", "budget_mib", "weight_budget_mib")
        if any(key in raw for key in ("usable_mib", "budget_mib", "weight_budget_mib"))
        else provenance.get("usable_mib")
    )
    online_raw = pick("online")
    eligible_raw = pick("eligible")
    online = True if online_raw is None else _truthy(online_raw)
    eligible = True if eligible_raw is None else _truthy(eligible_raw)
    if raw.get("worker") == "down":
        online = False
    source = pick("sample_source", "source")
    if source is None:
        source = provenance.get("source") or "measured"
    measured = pick("measured")
    if measured is None:
        measured = provenance.get("measured")
    if measured is not None and not isinstance(measured, bool):
        measured = _truthy(measured)
    sample_id = pick("sample_id")
    if sample_id is None:
        sample_id = provenance.get("sample_id") or ""
    observed_at = pick("observed_at")
    if observed_at is None:
        observed_at = provenance.get("observed_at")
    assumptions = pick("assumptions")
    if assumptions is None:
        assumptions = raw.get("assumption")
    layer_ms = pick("layer_ms")
    rtt_ms = pick("rtt_ms", "rpc_rtt_ms")
    shared_group = pick("shared_group")
    if shared_group is None:
        shared_group = ""
    return PlacementObservation(
        backend_id=str(backend_id or ""),
        endpoint_id=str(endpoint_id or ""),
        endpoint=str(endpoint or ""),
        transport=str(transport or ""),
        kind=str(kind or ""),
        free_mib=None if free_mib is None else free_mib,
        total_mib=None if total_mib is None else total_mib,
        usable_mib=None if usable_mib is None else usable_mib,
        online=online,
        eligible=eligible,
        sample_id=str(sample_id),
        observed_at=observed_at,
        sample_source=str(source),
        measured=measured,
        assumptions=_as_tuple_strings(assumptions),
        layer_ms=None if layer_ms is None else layer_ms,
        rtt_ms=None if rtt_ms is None else rtt_ms,
        shared_group=str(shared_group or ""),
        metadata=metadata,
    )


def _observation_has_measured_evidence(obs: PlacementObservation) -> bool:
    if obs.measured is False:
        return False
    source = str(obs.sample_source or "measured").strip().lower()
    if source in UNMEASURED_SOURCES:
        return False
    if obs.free_mib is None:
        return False
    return (
        _is_number(obs.free_mib)
        and math.isfinite(float(obs.free_mib))
        and float(obs.free_mib) >= 0
    )


def _observation_provenance(
    obs: PlacementObservation,
    *,
    measured: bool,
    assumed_free_mib: float | None = None,
    reserve_mib: float = 0.0,
) -> dict[str, Any]:
    provenance: dict[str, Any] = {
        "source": obs.sample_source or "measured",
        "sample_id": obs.sample_id,
        "observed_at": obs.observed_at,
        "free_mib": obs.free_mib,
        "total_mib": obs.total_mib,
        "measured": bool(measured),
    }
    if assumed_free_mib is not None:
        provenance["assumed_free_mib"] = float(assumed_free_mib)
    if reserve_mib:
        provenance["reserved_mib"] = float(reserve_mib)
    return provenance


def _observation_budget(
    request: PlacementRequest,
    obs: PlacementObservation,
    *,
    reserve_mib_by_kind: Mapping[str, float] | None,
    default_reserve_mib: float,
) -> tuple[float, bool, float | None]:
    """Return (usable_budget_mib, measured_evidence, assumed_free_mib)."""
    measured = _observation_has_measured_evidence(obs)
    reserve = float(default_reserve_mib or 0.0)
    if reserve_mib_by_kind and obs.kind in reserve_mib_by_kind:
        reserve = float(reserve_mib_by_kind[obs.kind])
    if not math.isfinite(reserve) or reserve < 0:
        raise PlanValidationError("reserve memory values must be finite and >= 0")

    assumed: float | None = None
    if measured:
        if obs.usable_mib is not None:
            base = _positive_number(obs.usable_mib, f"usable_mib for {obs.backend_id}")
            budget = base
        else:
            base = float(obs.free_mib)  # type: ignore[arg-type]
            budget = base - reserve
    else:
        if not _allows_missing_memory_policy(request.policy_flags):
            raise PlanValidationError(
                f"missing measured free-memory evidence for backend {obs.backend_id!r}; "
                "rejecting unless policy_assumption is explicitly allowed"
            )
        if obs.usable_mib is not None:
            budget = _positive_number(obs.usable_mib, f"usable_mib for {obs.backend_id}")
        else:
            assumed = _assumed_free_mib_for(request, obs.backend_id)
            if assumed is None:
                raise PlanValidationError(
                    f"missing measured free-memory evidence for backend {obs.backend_id!r} "
                    "and no explicit assumed_free_mib policy value was supplied"
                )
            budget = assumed - reserve
    if not math.isfinite(budget) or budget <= 0:
        raise PlacementPlanningError(
            f"backend {obs.backend_id!r} has no usable memory budget after reserves"
        )
    return budget, measured, assumed


def _allocate_layers(
    budgets: Sequence[float],
    layer_weights: Sequence[float],
    n_layers: int,
) -> list[int]:
    count = len(budgets)
    if count <= 0:
        raise PlacementPlanningError("no backends selected")
    if n_layers < count:
        raise PlacementPlanningError(
            f"cannot assign {n_layers} layers across {count} selected backends"
        )
    total_budget = sum(budgets)
    if total_budget <= 0:
        raise PlacementPlanningError("selected backends have no usable memory budget")
    if sum(layer_weights) > total_budget + 1e-6:
        raise PlacementPlanningError(
            f"model weight {sum(layer_weights):.1f} MiB exceeds selected budget "
            f"{total_budget:.1f} MiB"
        )

    counts = [1] * count
    remaining = n_layers - count
    if remaining > 0:
        quotas = [remaining * (budget / total_budget) for budget in budgets]
        floors = [int(math.floor(quota)) for quota in quotas]
        for index, extra in enumerate(floors):
            counts[index] += extra
        leftover = n_layers - sum(counts)
        order = sorted(
            range(count),
            key=lambda index: (-(quotas[index] - math.floor(quotas[index])), index),
        )
        for index in order[:leftover]:
            counts[index] += 1

    def bound_weights(candidate: Sequence[int]) -> list[float]:
        cursor = 0
        result: list[float] = []
        for amount in candidate:
            result.append(sum(layer_weights[cursor : cursor + amount]))
            cursor += amount
        return result

    weights = bound_weights(counts)
    max_iterations = max(1, count * count + n_layers)
    for _ in range(max_iterations):
        overloaded = [
            index
            for index, weight in enumerate(weights)
            if weight > budgets[index] + 1e-6
        ]
        if not overloaded:
            break
        index = overloaded[0]
        if counts[index] <= 1:
            break
        moved = False
        for neighbour in sorted(
            [idx for idx in (index - 1, index + 1) if 0 <= idx < count],
            key=lambda idx: (abs(idx - index), idx),
        ):
            trial = list(counts)
            trial[index] -= 1
            trial[neighbour] += 1
            trial_weights = bound_weights(trial)
            if trial_weights[neighbour] <= budgets[neighbour] + 1e-6:
                counts = trial
                weights = trial_weights
                moved = True
                break
        if not moved:
            break

    overloaded = [
        index
        for index, weight in enumerate(weights)
        if weight > budgets[index] + 1e-6
    ]
    if overloaded:
        ids = overloaded
        raise PlacementPlanningError(
            "layer allocation exceeds measured memory budget for selected slot(s) "
            f"{ids}"
        )
    return counts


def plan_placement(
    request: PlacementRequest,
    observations: Iterable[PlacementObservation | Mapping[str, Any]],
    *,
    model_weight_mib: float,
    n_layers: int,
    layer_sizes_mib: Sequence[float] | None = None,
    kv_mib: float = 0.0,
    reserve_mib_by_kind: Mapping[str, float] | None = None,
    default_reserve_mib: float = 0.0,
    min_devices: int = 1,
    max_devices: int | None = None,
    candidate_backend_ids: Iterable[str] | None = None,
) -> PlacementPlan:
    """Deterministically place contiguous layers from explicit observations.

    Selection and ordering depend only on explicit observation fields, never
    on input iteration order: required/pinned backends are always included;
    remaining eligible backends are ordered by ``(endpoint, endpoint_id,
    backend_id)``.  Ties and strided allocation are deterministic.
    """
    _validate_request(request)
    weight = _positive_number(model_weight_mib, "model_weight_mib")
    kv = float(kv_mib or 0.0)
    if not math.isfinite(kv) or kv < 0:
        raise PlanValidationError("kv_mib must be finite and >= 0")
    effective_weight = weight + kv
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers <= 0:
        raise PlanValidationError("n_layers must be a positive integer")
    if isinstance(min_devices, bool) or not isinstance(min_devices, int) or min_devices <= 0:
        raise PlanValidationError("min_devices must be a positive integer")
    if max_devices is not None and (
        isinstance(max_devices, bool) or not isinstance(max_devices, int) or max_devices <= 0
    ):
        raise PlanValidationError("max_devices must be a positive integer or None")

    if layer_sizes_mib is not None:
        if len(layer_sizes_mib) != n_layers:
            raise PlanValidationError(
                f"layer_sizes_mib length {len(layer_sizes_mib)} does not match n_layers {n_layers}"
            )
        layer_weights = [
            _positive_number(value, f"layer_sizes_mib[{index}]")
            for index, value in enumerate(layer_sizes_mib)
        ]
        profiled = sum(layer_weights)
        if not math.isclose(profiled, weight, rel_tol=1e-6, abs_tol=1e-3):
            raise PlanValidationError(
                "layer_sizes_mib do not reconcile with model_weight_mib: "
                f"{profiled:.3f} vs {weight:.3f}"
            )
    else:
        each = weight / n_layers
        layer_weights = [each] * n_layers

    obs_list = [_coerce_observation(raw) for raw in observations]
    if not obs_list:
        raise PlacementPlanningError("no placement observations supplied")

    by_backend: dict[str, PlacementObservation] = {}
    for obs in obs_list:
        if not obs.backend_id:
            raise PlacementPlanningError("observation is missing backend_id")
        if not obs.endpoint:
            raise PlacementPlanningError(
                f"observation {obs.backend_id!r} is missing endpoint address"
            )
        if obs.backend_id in by_backend:
            raise PlacementPlanningError(
                f"duplicate observation for persistent backend_id {obs.backend_id!r}"
            )
        by_backend[obs.backend_id] = obs

    required = list(dict.fromkeys(request.required_backend_ids))
    pinned = list(dict.fromkeys(request.pinned_backend_ids))
    explicit = list(dict.fromkeys([*required, *pinned]))
    for backend_id in explicit:
        if backend_id not in by_backend:
            raise PlacementPlanningError(
                f"required/pinned backend {backend_id!r} was not observed"
            )
        obs = by_backend[backend_id]
        if not obs.online:
            raise PlacementPlanningError(
                f"required/pinned backend {backend_id!r} is offline"
            )
        if not obs.eligible:
            raise PlacementPlanningError(
                f"required/pinned backend {backend_id!r} is not eligible"
            )

    candidates = [
        obs
        for obs in obs_list
        if obs.online and obs.eligible and obs.backend_id in by_backend
    ]
    if candidate_backend_ids is not None:
        allowed_ids = {
            str(item).strip() for item in candidate_backend_ids if str(item).strip()
        }
        missing_explicit = [bid for bid in explicit if bid not in allowed_ids]
        if missing_explicit:
            raise PlacementPlanningError(
                "candidate_backend_ids excludes required/pinned backend(s): "
                + ", ".join(missing_explicit)
            )
        candidates = [obs for obs in candidates if obs.backend_id in allowed_ids]

    selected = sorted(
        candidates,
        key=lambda obs: (
            normalize_endpoint(obs.endpoint),
            obs.endpoint_id,
            obs.backend_id,
        ),
    )
    explicit_set = set(explicit)
    if max_devices is not None and len(selected) > max_devices:
        if len(explicit) > max_devices:
            raise PlacementPlanningError(
                "max_devices is smaller than the number of required/pinned backends"
            )
        keep = set(explicit)
        for obs in selected:
            if len(keep) >= max_devices:
                break
            keep.add(obs.backend_id)
        selected = [obs for obs in selected if obs.backend_id in keep]
    if len(selected) < min_devices:
        raise PlacementPlanningError(
            f"only {len(selected)} eligible backend(s) available; need at least {min_devices}"
        )
    if len(selected) > n_layers:
        excess = len(selected) - n_layers
        for obs in reversed(list(selected)):
            if excess <= 0:
                break
            if obs.backend_id in explicit_set:
                continue
            selected.remove(obs)
            excess -= 1
        if len(selected) > n_layers:
            raise PlacementPlanningError(
                "more required/pinned backends than model layers"
            )

    allowed_transports = _allowed_rpc_data_transports(request.policy_flags)
    for obs in selected:
        if obs.transport not in TRANSPORTS:
            raise PlanValidationError(
                f"backend {obs.backend_id!r} must declare a concrete endpoint transport "
                f"(lan/tailscale), got {obs.transport!r}"
            )
        if obs.transport not in allowed_transports:
            raise PlanValidationError(
                f"rpc_data transport {obs.transport!r} for backend {obs.backend_id!r} is not "
                f"allowed; allowed transports: {sorted(allowed_transports)} (LAN-only by default)"
            )

    budgets: list[float] = []
    measured_flags: list[bool] = []
    assumed_values: list[float | None] = []
    reserves: list[float] = []
    for obs in selected:
        budget, measured, assumed = _observation_budget(
            request,
            obs,
            reserve_mib_by_kind=reserve_mib_by_kind,
            default_reserve_mib=default_reserve_mib,
        )
        budgets.append(budget)
        measured_flags.append(measured)
        assumed_values.append(assumed)
        reserve = float(default_reserve_mib or 0.0)
        if reserve_mib_by_kind and obs.kind in reserve_mib_by_kind:
            reserve = float(reserve_mib_by_kind[obs.kind])
        reserves.append(reserve)

    counts = _allocate_layers(budgets, layer_weights, n_layers)

    raw_slots: list[PlannedSlot] = []
    cursor = 0
    extra_assumptions: list[str] = []
    for obs, budget, measured, assumed, reserve, amount in zip(
        selected, budgets, measured_flags, assumed_values, reserves, counts
    ):
        start = cursor
        cursor += amount
        provenance = _observation_provenance(
            obs,
            measured=measured,
            assumed_free_mib=assumed,
            reserve_mib=reserve,
        )
        raw_slots.append(
            PlannedSlot(
                backend_id=obs.backend_id,
                endpoint_id=obs.endpoint_id,
                endpoint=obs.endpoint,
                transport=obs.transport,
                kind=obs.kind,
                layers=amount,
                layer_range=(start, cursor),
                split=amount,
                budget_mib=budget,
                sample_provenance=provenance,
                assumptions=obs.assumptions,
            )
        )
        for item in obs.assumptions:
            if item not in extra_assumptions:
                extra_assumptions.append(item)

    return _assemble_plan(
        request,
        raw_slots,
        source="planner",
        n_layers=n_layers,
        tensor_split=",".join(str(amount) for amount in counts),
        assumptions=extra_assumptions,
    )


def _observation_lookup(
    observations: Iterable[PlacementObservation | Mapping[str, Any]] | None,
) -> tuple[dict[str, PlacementObservation], dict[tuple[str, str], PlacementObservation]]:
    by_backend: dict[str, PlacementObservation] = {}
    by_endpoint_alias: dict[tuple[str, str], PlacementObservation] = {}
    if observations is None:
        return by_backend, by_endpoint_alias
    for raw in observations:
        obs = _coerce_observation(raw)
        if obs.backend_id:
            by_backend[obs.backend_id] = obs
        endpoint = normalize_endpoint(obs.endpoint)
        aliases = {obs.backend_id}
        for key in ("probe_id", "rpc_id", "placement_id", "id", "device_key"):
            value = obs.metadata.get(key)
            if value:
                aliases.add(str(value))
        for alias in aliases:
            if alias:
                by_endpoint_alias[(endpoint, alias)] = obs
    return by_backend, by_endpoint_alias


def _row_observation(
    row: Mapping[str, Any],
    *,
    by_backend: Mapping[str, PlacementObservation],
    by_endpoint_alias: Mapping[tuple[str, str], PlacementObservation],
) -> PlacementObservation | None:
    explicit_backend = str(row.get("backend_id") or "").strip()
    if explicit_backend and explicit_backend in by_backend:
        return by_backend[explicit_backend]
    row_endpoint = normalize_endpoint(str(row.get("endpoint") or ""))
    row_id = str(row.get("id") or "").strip()
    for alias in (
        explicit_backend,
        str(row.get("device_key") or "").strip(),
        row_id,
        str(row.get("probe_id") or "").strip(),
    ):
        if not alias:
            continue
        match = by_endpoint_alias.get((row_endpoint, alias))
        if match is not None:
            return match
    if row_id and row_id in by_backend:
        observation = by_backend[row_id]
        if not row_endpoint or normalize_endpoint(observation.endpoint) == row_endpoint:
            return observation
    return None


def _extract_row_free(row: Mapping[str, Any], observation: PlacementObservation | None, key: str) -> Any:
    if key in row:
        value = row.get(key)
        if value is not None:
            return value
    if observation is not None:
        return getattr(observation, key)
    return None


def placement_plan_from_dict(
    placement: Mapping[str, Any],
    request: PlacementRequest,
    *,
    observations: Iterable[PlacementObservation | Mapping[str, Any]] | None = None,
    n_layers: int | None = None,
    default_transport: str = TRANSPORT_LAN,
) -> PlacementPlan:
    """Adapt the existing schedule_layers/estimate_placement dict shape.

    The adapter never re-orders rows: row order is the frozen launch order and
    must match ``tensor_split`` cardinality/order.  Persistent backend ids are
    taken from row ``backend_id``, matched observation ``backend_id``, row
    ``device_key``, or a deterministic ``endpoint|probe_id`` fallback.
    """
    _validate_request(request)
    if not isinstance(placement, Mapping):
        raise PlacementPlanningError("placement must be a mapping")
    if placement.get("ok") is False:
        raise PlacementPlanningError(
            str(placement.get("error") or "placement is not ok")
        )

    raw_rows = placement.get("predicted_devices")
    if raw_rows is None:
        raw_rows = placement.get("devices")
    rows = [row for row in (raw_rows or []) if isinstance(row, Mapping)]
    if not rows:
        raise PlacementPlanningError("placement has no device slots")

    by_backend, by_endpoint_alias = _observation_lookup(observations)
    placement_split_raw = placement.get("tensor_split")
    placement_split_parts: list[float] | None = None
    if placement_split_raw:
        placement_split_parts = _parse_split_text(placement_split_raw)

    raw_slots: list[PlannedSlot] = []
    cursor = 0
    plan_assumptions: list[str] = []
    for index, row in enumerate(rows):
        obs = _row_observation(
            row,
            by_backend=by_backend,
            by_endpoint_alias=by_endpoint_alias,
        )
        endpoint = normalize_endpoint(
            str(row.get("endpoint") or (obs.endpoint if obs else ""))
        )
        if not endpoint:
            raise PlacementPlanningError(f"placement row {index} is missing endpoint")
        persistent_backend = str(row.get("backend_id") or "").strip()
        if not persistent_backend and obs is not None:
            persistent_backend = obs.backend_id
        if not persistent_backend:
            persistent_backend = str(row.get("device_key") or "").strip()
        if not persistent_backend:
            probe_id = str(row.get("id") or "").strip()
            persistent_backend = f"{endpoint}|{probe_id}" if probe_id else endpoint
        endpoint_id = str(
            row.get("endpoint_id")
            or row.get("endpoint_observation_id")
            or row.get("observation_id")
            or (obs.endpoint_id if obs is not None else "")
            or endpoint
        ).strip()
        row_transport = row.get("transport")
        if row_transport is None and obs is not None:
            row_transport = obs.transport
        if row_transport is None:
            row_transport = default_transport
        transport = str(row_transport or "").strip().lower()
        kind = str(
            row.get("kind")
            or (obs.kind if obs is not None else "")
            or row.get("device_kind")
            or "unknown"
        ).strip()

        free_mib = _extract_row_free(row, obs, "free_mib")
        total_mib = _extract_row_free(row, obs, "total_mib")
        budget_raw = row.get("usable_mib")
        if budget_raw is None:
            budget_raw = row.get("weight_budget_mib")
        if budget_raw is None:
            budget_raw = row.get("budget_mib")
        if budget_raw is None and obs is not None:
            budget_raw = obs.usable_mib
        if budget_raw is None:
            budget_raw = free_mib

        layer_raw = row.get("layers")
        split_raw = row.get("split")
        if layer_raw is None and split_raw is not None:
            layer_raw = split_raw
        if layer_raw is None and placement_split_parts is not None and len(placement_split_parts) == len(rows):
            layer_raw = placement_split_parts[index]
        if layer_raw is None:
            raise PlacementPlanningError(f"placement row {index} is missing layers/split")
        try:
            layers = int(float(layer_raw))
        except (TypeError, ValueError) as exc:
            raise PlacementPlanningError(
                f"placement row {index} has invalid layers value {layer_raw!r}"
            ) from exc

        if split_raw is None:
            if placement_split_parts is not None and len(placement_split_parts) == len(rows):
                split_raw = placement_split_parts[index]
            else:
                split_raw = layers
        split_value = split_raw
        try:
            numeric_split = float(split_raw)
            split_value = int(numeric_split) if numeric_split.is_integer() else numeric_split
        except (TypeError, ValueError) as exc:
            raise PlacementPlanningError(
                f"placement row {index} has invalid split value {split_raw!r}"
            ) from exc

        range_raw = row.get("layer_range")
        if range_raw is not None:
            if not isinstance(range_raw, (list, tuple)) or len(range_raw) != 2:
                raise PlacementPlanningError(
                    f"placement row {index} layer_range must have two entries"
                )
            try:
                start, end = int(range_raw[0]), int(range_raw[1])
            except (TypeError, ValueError) as exc:
                raise PlacementPlanningError(
                    f"placement row {index} has invalid layer_range {range_raw!r}"
                ) from exc
        else:
            start, end = cursor, cursor + layers
        cursor = end

        row_provenance = row.get("sample_provenance")
        if row_provenance is not None and not isinstance(row_provenance, Mapping):
            raise PlacementPlanningError(
                f"placement row {index} sample_provenance must be a mapping"
            )
        row_provenance = dict(row_provenance or {})
        row_measured = row.get("measured") if "measured" in row else row_provenance.get("measured")
        if row_measured is None and obs is not None:
            row_measured = obs.measured
        if row_measured is not None and not isinstance(row_measured, bool):
            row_measured = _truthy(row_measured)
        source = (
            row_provenance.get("source")
            or row.get("sample_source")
            or (obs.sample_source if obs is not None else None)
            or "placement_dict"
        )
        source_text = str(source).strip() or "placement_dict"
        numeric_free = (
            _is_number(free_mib)
            and math.isfinite(float(free_mib))
            and float(free_mib) >= 0
        )
        if row_measured is False:
            measured = False
        elif row_measured is True:
            measured = bool(numeric_free) and source_text.lower() not in UNMEASURED_SOURCES
        else:
            measured = bool(numeric_free) and source_text.lower() not in UNMEASURED_SOURCES
        provenance: dict[str, Any] = {
            "source": source_text,
            "sample_id": row_provenance.get("sample_id")
            or row.get("sample_id")
            or (obs.sample_id if obs is not None else ""),
            "observed_at": row_provenance.get("observed_at")
            if "observed_at" in row_provenance
            else (row.get("observed_at") if "observed_at" in row else (obs.observed_at if obs is not None else None)),
            "free_mib": free_mib,
            "total_mib": total_mib,
            "measured": bool(measured),
        }
        for extra_key, extra_value in row_provenance.items():
            if extra_key not in provenance:
                provenance[extra_key] = extra_value

        slot_assumptions = list(_as_tuple_strings(row.get("assumptions")))
        if obs is not None:
            for item in obs.assumptions:
                if item not in slot_assumptions:
                    slot_assumptions.append(item)
        for item in slot_assumptions:
            if item not in plan_assumptions:
                plan_assumptions.append(item)

        raw_slots.append(
            PlannedSlot(
                backend_id=persistent_backend,
                endpoint_id=endpoint_id,
                endpoint=endpoint,
                transport=transport,
                kind=kind,
                layers=layers,
                layer_range=(start, end),
                split=split_value,
                budget_mib=budget_raw,
                sample_provenance=provenance,
                assumptions=_as_tuple_strings(slot_assumptions),
            )
        )

    placement_assumptions = _as_tuple_strings(placement.get("assumptions"))
    for item in placement_assumptions:
        if item not in plan_assumptions:
            plan_assumptions.append(item)

    resolved_n_layers = n_layers
    if resolved_n_layers is None:
        resolved_n_layers = placement.get("n_layers")
    if resolved_n_layers is None:
        resolved_n_layers = cursor
    try:
        resolved_n_layers = int(resolved_n_layers)
    except (TypeError, ValueError) as exc:
        raise PlacementPlanningError(
            f"placement has invalid n_layers value {resolved_n_layers!r}"
        ) from exc

    tensor_split = (
        _canonical_split_text(placement_split_raw) if placement_split_raw else None
    )
    return _assemble_plan(
        request,
        raw_slots,
        source=str(placement.get("source") or "placement_dict"),
        n_layers=resolved_n_layers,
        tensor_split=tensor_split,
        assumptions=plan_assumptions,
    )


# Convenience aliases for integration code.
placement_plan_from_schedule_dict = placement_plan_from_dict
adapt_placement_dict = placement_plan_from_dict


def _command_hash(argv: Sequence[str]) -> str:
    payload = json.dumps(
        [str(arg) for arg in argv],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_flag_values(argv: Sequence[str], flag: str) -> list[str]:
    values: list[str] = []
    for index, token in enumerate(argv):
        if token == flag:
            if index + 1 >= len(argv):
                raise PlanValidationError(f"argv flag {flag} is missing its value")
            values.append(argv[index + 1])
    return values


def validate_rpc_command_plan(
    command_plan: RpcCommandPlan,
    plan: PlacementPlan | None = None,
) -> RpcCommandPlan:
    """Validate compiled argv against its exact plan/slot mapping."""
    if not isinstance(command_plan, RpcCommandPlan):
        raise PlanValidationError("expected an RpcCommandPlan")
    if not command_plan.plan_id:
        raise PlanValidationError("command plan is missing plan_id")
    if not command_plan.argv:
        raise PlanValidationError("command plan argv is empty")
    if not str(command_plan.argv[0]).strip():
        raise PlanValidationError("command plan argv[0] (server binary) is empty")

    if plan is not None:
        validate_plan(plan)
        if command_plan.plan_id != plan.plan_id:
            raise PlanValidationError(
                f"command plan_id {command_plan.plan_id!r} does not match plan {plan.plan_id!r}"
            )

    endpoints = tuple(command_plan.rpc_endpoints)
    if not endpoints:
        raise PlanValidationError("command plan has no RPC endpoints")
    normalized_endpoints: list[str] = []
    for endpoint in endpoints:
        normalized = normalize_endpoint(endpoint)
        if not normalized:
            raise PlanValidationError("command plan contains an empty RPC endpoint")
        if normalized in normalized_endpoints:
            raise PlanValidationError(
                f"command plan contains duplicate RPC endpoint {normalized!r}"
            )
        normalized_endpoints.append(normalized)

    local_ids = tuple(command_plan.local_device_ids)
    if not local_ids:
        raise PlanValidationError("command plan has no local device ids")
    expected_local_ids = tuple(f"RPC{index}" for index in range(len(local_ids)))
    if local_ids != expected_local_ids:
        raise PlanValidationError(
            "local device ids must be deterministic RPC0..RPCn-1 in order, got "
            f"{list(local_ids)}"
        )
    if len(set(local_ids)) != len(local_ids):
        raise PlanValidationError("duplicate local device id in command plan")

    mapping = dict(command_plan.local_to_backend)
    if set(mapping.keys()) != set(local_ids):
        raise PlanValidationError(
            "local_to_backend keys must exactly match the ordered local device ids"
        )
    mapped_backends = [mapping[local_id] for local_id in local_ids]
    if any(not str(backend_id or "").strip() for backend_id in mapped_backends):
        raise PlanValidationError("local device id maps to an empty persistent backend id")
    if len(set(mapped_backends)) != len(mapped_backends):
        raise PlanValidationError(
            "ambiguous backend->local RPC slot mapping: duplicate persistent backend id"
        )
    if plan is not None:
        plan_backends = [slot.backend_id for slot in plan.slots]
        if len(local_ids) != len(plan.slots):
            raise PlanValidationError(
                f"local device count {len(local_ids)} does not match plan slot count "
                f"{len(plan.slots)}"
            )
        if mapped_backends != plan_backends:
            raise PlanValidationError(
                "local_to_backend mapping does not match ordered plan slots"
            )
        expected_endpoints: list[str] = []
        for slot in plan.slots:
            normalized = normalize_endpoint(slot.endpoint)
            if normalized not in expected_endpoints:
                expected_endpoints.append(normalized)
        if list(normalized_endpoints) != expected_endpoints:
            raise PlanValidationError(
                "rpc_endpoints order does not match the frozen plan slot order"
            )

    split_text = _canonical_split_text(command_plan.tensor_split)
    if not split_text:
        raise PlanValidationError("command plan tensor_split is empty")
    split_parts = _parse_split_text(split_text)
    if len(split_parts) != len(local_ids):
        raise PlanValidationError(
            f"tensor_split cardinality {len(split_parts)} does not match local device count "
            f"{len(local_ids)}"
        )
    if plan is not None:
        plan_parts = _parse_split_text(plan.tensor_split)
        if len(plan_parts) != len(split_parts) or any(
            not _split_equivalent(a, b) for a, b in zip(plan_parts, split_parts)
        ):
            raise PlanValidationError("command plan tensor_split does not match plan slots")
        if command_plan.expected_fingerprint != expected_placement_fingerprint(plan):
            raise PlanValidationError(
                "command plan expected_fingerprint does not match the frozen plan"
            )

    argv = list(command_plan.argv)
    rpc_values = _parse_flag_values(argv, "--rpc")
    device_values = _parse_flag_values(argv, "--device")
    split_values = _parse_flag_values(argv, "--tensor-split")
    if len(rpc_values) != 1:
        raise PlanValidationError("argv must contain exactly one --rpc flag")
    if len(device_values) != 1:
        raise PlanValidationError("argv must contain exactly one --device flag")
    if len(split_values) != 1:
        raise PlanValidationError("argv must contain exactly one --tensor-split flag")
    if rpc_values[0] != ",".join(normalized_endpoints):
        raise PlanValidationError("argv --rpc value does not match compiled rpc_endpoints")
    if device_values[0] != ",".join(local_ids):
        raise PlanValidationError("argv --device value does not match compiled local device ids")
    if _canonical_split_text(split_values[0]) != split_text:
        raise PlanValidationError("argv --tensor-split value does not match compiled tensor_split")

    expected_hash = _command_hash(command_plan.argv)
    if command_plan.command_hash != expected_hash:
        raise PlanValidationError("command_hash does not match the deterministic argv hash")

    return command_plan


def compile_rpc_command(
    plan: PlacementPlan,
    *,
    server_binary: str | Path = "llama-server",
    model_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx: int | None = None,
    extra_args: Sequence[str] = (),
    batch: int = 128,
    ubatch: int = 64,
    n_parallel: int = 1,
    n_gpu_layers: int = 999,
    jinja: bool = True,
) -> RpcCommandPlan:
    """Compile llama-server argv from one validated frozen placement plan.

    ``--rpc``, ``--device`` and ``--tensor-split`` are emitted once, in the
    exact slot order of the plan.  No environment variables are consulted.
    """
    validate_plan(plan)
    binary = str(server_binary or "").strip()
    if not binary:
        raise PlanValidationError("server_binary is required")
    resolved_model = (
        str(model_path) if model_path is not None else plan.request.model_path
    ).strip()
    if not resolved_model:
        raise PlanValidationError("model_path is required")
    resolved_host = str(host or "").strip()
    if not resolved_host:
        raise PlanValidationError("host is required")
    if isinstance(port, bool) or not isinstance(port, int) or port <= 0 or port > 65535:
        raise PlanValidationError("port must be an integer in 1..65535")
    resolved_ctx = plan.request.ctx if ctx is None else ctx
    if (
        isinstance(resolved_ctx, bool)
        or not isinstance(resolved_ctx, int)
        or resolved_ctx <= 0
    ):
        raise PlanValidationError("ctx must be a positive integer")
    if (
        plan.request.context_budget is not None
        and resolved_ctx > plan.request.context_budget
    ):
        raise PlanValidationError(
            f"ctx {resolved_ctx} exceeds request.context_budget {plan.request.context_budget}"
        )
    for label, value in (
        ("batch", batch),
        ("ubatch", ubatch),
        ("n_parallel", n_parallel),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise PlanValidationError(f"{label} must be a positive integer")
    if isinstance(n_gpu_layers, bool) or not isinstance(n_gpu_layers, int):
        raise PlanValidationError("n_gpu_layers must be an integer")
    extra = [str(arg) for arg in (extra_args or ())]
    if any(not arg for arg in extra):
        raise PlanValidationError("extra_args must not contain empty arguments")

    slots = plan.slots
    local_device_ids = tuple(f"RPC{index}" for index in range(len(slots)))
    local_to_backend = {
        local_id: slot.backend_id for local_id, slot in zip(local_device_ids, slots)
    }
    rpc_endpoints_list: list[str] = []
    for slot in slots:
        normalized = normalize_endpoint(slot.endpoint)
        if normalized not in rpc_endpoints_list:
            rpc_endpoints_list.append(normalized)
    rpc_endpoints = tuple(rpc_endpoints_list)
    tensor_split = _canonical_split_text(plan.tensor_split)

    argv: list[str] = [
        binary,
        "-m",
        resolved_model,
        "--rpc",
        ",".join(rpc_endpoints),
        "--split-mode",
        "layer",
        "-ngl",
        str(n_gpu_layers),
        "-c",
        str(resolved_ctx),
        "-b",
        str(batch),
        "-ub",
        str(ubatch),
        "-np",
        str(n_parallel),
        "--host",
        resolved_host,
        "--port",
        str(port),
    ]
    if jinja:
        argv.append("--jinja")
    argv.extend(
        [
            "--device",
            ",".join(local_device_ids),
            "--tensor-split",
            tensor_split,
            *extra,
        ]
    )

    fingerprint = expected_placement_fingerprint(plan)
    command_plan = RpcCommandPlan(
        plan_id=plan.plan_id,
        argv=tuple(argv),
        rpc_endpoints=rpc_endpoints,
        local_device_ids=local_device_ids,
        local_to_backend=local_to_backend,
        tensor_split=tensor_split,
        expected_fingerprint=fingerprint,
        command_hash=_command_hash(argv),
    )
    return validate_rpc_command_plan(command_plan, plan)


def argv_from_plan(
    plan: PlacementPlan,
    **kwargs: Any,
) -> list[str]:
    """Adapter from PlacementPlan to the canonical argv list."""
    return list(compile_rpc_command(plan, **kwargs).argv)


plan_to_argv = argv_from_plan
compile_command = compile_rpc_command
from_placement_dict = placement_plan_from_dict

__all__ = [
    "DEFAULT_RPC_DATA_TRANSPORTS",
    "POLICY_ALLOW_MISSING_MEMORY_EVIDENCE",
    "POLICY_ALLOW_TAILSCALE_RPC_DATA",
    "POLICY_ASSUMED_FREE_MIB",
    "POLICY_ASSUMPTION_MEMORY_EVIDENCE",
    "POLICY_RPC_DATA_TRANSPORTS",
    "PlacementObservation",
    "PlacementPlan",
    "PlacementPlanningError",
    "PlacementRequest",
    "PlannedSlot",
    "PlanValidationError",
    "ResourceObservation",
    "RpcCommandPlan",
    "SCHEMA_VERSION",
    "TRANSPORTS",
    "TRANSPORT_LAN",
    "TRANSPORT_TAILSCALE",
    "adapt_placement_dict",
    "argv_from_plan",
    "compile_command",
    "compile_rpc_command",
    "endpoint_host",
    "expected_placement_fingerprint",
    "from_placement_dict",
    "normalize_endpoint",
    "placement_fingerprint",
    "placement_fingerprint_digest",
    "placement_plan_from_dict",
    "placement_plan_from_schedule_dict",
    "plan_placement",
    "plan_to_argv",
    "slot_has_measured_memory_evidence",
    "validate_plan",
    "validate_rpc_command_plan",
]
