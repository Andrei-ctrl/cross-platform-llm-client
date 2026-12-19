#!/usr/bin/env python3
"""Runtime coordinator session, evidence layers, reconciliation and qualification.

This module is intentionally independent from the live coordinator process and
from the dashboard server.  It is a durable contract for:

* one coordinator session tied to a ``plan_id`` (state machine, timestamps,
  planned slots, observed slots, raw evidence references);
* four clearly separated evidence facts:
    - health/readiness observations (readiness only),
    - launch/command-line evidence (intent only),
    - runtime placement observations (observed layers/buffers/backend mapping),
    - explicit ``unobservable`` facts when a build omits data;
* strict plan-vs-actual reconciliation returning ``match`` / ``mismatch`` /
  ``unavailable`` with reasons and missing evidence (health-only and argv-only
  evidence can never qualify placement);
* JSON-serializable qualification projections separating device capability
  qualification, exact-config placement qualification and live serving
  membership;
* persistence/restoration that marks previously active sessions orphaned or
  expired until they are explicitly revalidated.

Stdlib only.  Persistence uses atomic JSON writes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import tempfile
import threading
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# State machine / evidence constants
# ---------------------------------------------------------------------------

PLANNED = "planned"
VALIDATED = "validated"
LAUNCHING = "launching"
HEALTHY = "healthy"
PLACEMENT_VERIFIED = "placement_verified"
FAILED = "failed"
STOPPED = "stopped"
ORPHANED = "orphaned"
EXPIRED = "expired"

STATES: tuple[str, ...] = (
    PLANNED,
    VALIDATED,
    LAUNCHING,
    HEALTHY,
    PLACEMENT_VERIFIED,
    FAILED,
    STOPPED,
    ORPHANED,
    EXPIRED,
)
LIFECYCLE_STATES = frozenset(
    {PLANNED, VALIDATED, LAUNCHING, HEALTHY, PLACEMENT_VERIFIED}
)
ACTIVE_STATES = frozenset({LAUNCHING, HEALTHY, PLACEMENT_VERIFIED})
SERVING_STATES = frozenset({PLACEMENT_VERIFIED})
TERMINAL_STATES = frozenset({FAILED, STOPPED, EXPIRED})
RESTORE_ORPHAN_STATES = frozenset(
    {PLANNED, VALIDATED, LAUNCHING, HEALTHY, PLACEMENT_VERIFIED}
)

HEALTH = "health"
LAUNCH = "launch"
PLACEMENT = "placement"
UNOBSERVABLE = "unobservable"

EVIDENCE_LAYERS = (HEALTH, LAUNCH, PLACEMENT)

MATCH = "match"
MISMATCH = "mismatch"
UNAVAILABLE = "unavailable"

MEMBERSHIP_SERVING = "serving"
MEMBERSHIP_STANDBY = "standby"
MEMBERSHIP_UNQUALIFIED = "unqualified"

HEALTH_SOURCES = frozenset(
    {"health", "health_only", "health_poll", "health_verified", "healthz", "readiness", "ready"}
)
LAUNCH_SOURCES = frozenset(
    {
        "launch",
        "launch_evidence",
        "launch_intent",
        "launch_verified",
        "runtime_probe",
        "argv",
        "args",
        "command",
        "cmdline",
        "command_line",
        "proc_cmdline",
        "intent",
    }
)
RUNTIME_PLACEMENT_SOURCES = frozenset(
    {
        "runtime_log",
        "log",
        "runtime_placement",
        "runtime_observation",
        "runtime_observed",
        "runtime",
        "placement_observation",
        "observed_placement",
        "llama_log",
        "server_log",
    }
)
UNOBSERVABLE_SOURCES = frozenset(
    {"unobservable", "not_observable", "unsupported", "omitted"}
)
UNAVAILABLE_SOURCES = frozenset({"unavailable", "unobserved", "none", "missing"})

_STATE_TIMESTAMP_ATTR = {
    VALIDATED: "validated_at",
    LAUNCHING: "launching_at",
    HEALTHY: "healthy_at",
    PLACEMENT_VERIFIED: "placement_verified_at",
    FAILED: "failed_at",
    STOPPED: "stopped_at",
    ORPHANED: "orphaned_at",
    EXPIRED: "expired_at",
}

_REF_KEYS = ("raw_ref", "raw_refs", "evidence_ref", "evidence_refs", "ref")
_FINGERPRINT_IGNORED_KEYS = frozenset(
    {
        "raw_ref",
        "raw_refs",
        "evidence_ref",
        "evidence_refs",
        "ref",
        "captured_at",
        "observed_at",
        "timestamp",
        "source",
        "kind",
        "layer",
        "fingerprint",
    }
)


class RuntimeSessionError(ValueError):
    """Base error for runtime session contract violations."""


class InvalidStateTransition(RuntimeSessionError):
    """Raised for an illegal coordinator session state transition."""


class PlanValidationError(RuntimeSessionError):
    """Raised when a plan cannot be validated for launch/qualification."""

    def __init__(self, errors: Iterable[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) or "invalid plan")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _now(value: float | int | None = None) -> float:
    return float(time.time() if value is None else value)


def _json_safe(value: Any) -> Any:
    """Return a JSON-serializable copy without inventing missing values."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    return str(value)


def _as_number(value: Any) -> float | int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number: float | int = value
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    if isinstance(number, float) and not math.isfinite(number):
        return None
    if isinstance(number, float) and number.is_integer():
        return int(number)
    return number


def _as_int(value: Any) -> int | None:
    number = _as_number(value)
    if number is None:
        return None
    if isinstance(number, int):
        return number
    if float(number).is_integer():
        return int(number)
    return None


def _as_nonneg_int(value: Any) -> int | None:
    number = _as_int(value)
    if number is None or number < 0:
        return None
    return number


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def normalize_endpoint(endpoint: Any) -> str:
    """Canonical ``host:port`` form; mirrors core_profile.normalize_endpoint."""
    raw = _text(endpoint)
    if not raw:
        return ""
    host, sep, port = raw.rpartition(":")
    if not sep or not port.isdigit():
        return raw.lower()
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return f"{host}:{int(port)}"


def _stable_backend_id(raw: Mapping[str, Any]) -> str:
    """Stable logical backend identity, never a transport-local-only field."""
    for key in (
        "backend_id",
        "stable_backend_id",
        "stable_id",
        "device_key",
        "backend_key",
        "device_id",
    ):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _local_runtime_id(raw: Mapping[str, Any]) -> str:
    for key in ("id", "runtime_id", "local_id", "rpc_id"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _normalize_range(value: Any) -> list[int] | None:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        start = _as_int(value[0])
        end = _as_int(value[1])
        if start is not None and end is not None and start <= end:
            return [start, end]
    return None


def _normalize_buffers(raw: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    nested = raw.get("buffers")
    if isinstance(nested, Mapping):
        for key, value in nested.items():
            number = _as_number(value)
            out[str(key)] = number if number is not None else _json_safe(value)
    for key in ("model_mib", "model_buffer_mib", "kv_mib", "compute_mib"):
        if key in raw and key not in out:
            number = _as_number(raw[key])
            if number is not None:
                out[key] = number
    return out


def _slot_model_mib(raw: Mapping[str, Any], buffers: Mapping[str, Any] | None = None) -> float | int | None:
    for key in ("model_mib", "model_buffer_mib", "model_buffer"):
        if key in raw:
            number = _as_number(raw[key])
            if number is not None:
                return number
    buffs = buffers if buffers is not None else _normalize_buffers(raw)
    for key in ("model_mib", "model_buffer_mib", "model_buffer", "model"):
        if key in buffs:
            number = _as_number(buffs[key])
            if number is not None:
                return number
    return None


def _slot_layers(raw: Mapping[str, Any], layer_range: list[int] | None) -> int | None:
    if "layers" in raw:
        return _as_nonneg_int(raw.get("layers"))
    if "layer_count" in raw:
        return _as_nonneg_int(raw.get("layer_count"))
    if layer_range is not None:
        return layer_range[1] - layer_range[0]
    return None


def _normalize_planned_slot(raw: Mapping[str, Any]) -> dict[str, Any]:
    layer_range = _normalize_range(raw.get("layer_range"))
    buffers = _normalize_buffers(raw)
    layers = _slot_layers(raw, layer_range)
    return {
        "backend_id": _stable_backend_id(raw) or None,
        "endpoint": normalize_endpoint(raw.get("endpoint")) or None,
        "id": _local_runtime_id(raw) or None,
        "layers": layers,
        "layer_range": layer_range,
        "model_mib": _slot_model_mib(raw, buffers),
        "buffers": buffers,
    }


def _normalize_actual_slot(raw: Mapping[str, Any]) -> dict[str, Any]:
    layer_range = _normalize_range(raw.get("layer_range"))
    buffers = _normalize_buffers(raw)
    layers = _slot_layers(raw, layer_range)
    return {
        "backend_id": _stable_backend_id(raw) or None,
        "endpoint": normalize_endpoint(raw.get("endpoint")) or None,
        "id": _local_runtime_id(raw) or None,
        "layers": layers,
        "layer_range": layer_range,
        "model_mib": _slot_model_mib(raw, buffers),
        "buffers": buffers,
        "observed": raw.get("observed"),
    }


def _extract_slot_list(value: Any) -> list[Any]:
    if isinstance(value, Mapping):
        for key in ("planned_slots", "slots", "devices", "predicted_devices", "actual_slots"):
            nested = value.get(key)
            if isinstance(nested, (list, tuple)):
                return list(nested)
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _extract_plan_slots_raw(plan: Any) -> list[Any]:
    if isinstance(plan, (list, tuple)):
        return list(plan)
    if not isinstance(plan, Mapping):
        if hasattr(plan, "planned_slots"):
            return list(getattr(plan, "planned_slots") or [])
        return []
    for key in ("planned_slots", "slots", "devices", "predicted_devices"):
        if key in plan and plan.get(key) is not None:
            return _extract_slot_list(plan.get(key))
    predicted = plan.get("predicted")
    if isinstance(predicted, Mapping):
        return _extract_slot_list(predicted)
    return []


def _coerce_plan_document(plan: Any) -> dict[str, Any]:
    if hasattr(plan, "_plan_document") and callable(plan._plan_document):
        return plan._plan_document()
    if isinstance(plan, Mapping):
        document = _json_safe(dict(plan))
        if "planned_slots" not in document:
            document["planned_slots"] = _extract_plan_slots_raw(plan)
        return document
    if isinstance(plan, (list, tuple)):
        return {"planned_slots": _json_safe(list(plan))}
    return {"planned_slots": []}


def _extract_ref_values(raw: Any) -> list[Any]:
    if not isinstance(raw, Mapping):
        return []
    values: list[Any] = []
    for key in _REF_KEYS:
        if key not in raw:
            continue
        value = raw.get(key)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            values.extend(item for item in value if item is not None)
        else:
            values.append(value)
    return values


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent), text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


# ---------------------------------------------------------------------------
# Plan validation and configuration identity
# ---------------------------------------------------------------------------


def normalize_planned_slots(plan: Any) -> list[dict[str, Any]]:
    """Normalize planned slots without inventing missing backend identities."""
    rows: list[dict[str, Any]] = []
    for raw in _extract_plan_slots_raw(plan):
        if isinstance(raw, Mapping):
            rows.append(_normalize_planned_slot(raw))
    return rows


def validate_plan(plan: Any, *, planned_slots: Iterable[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Validate that a plan has unambiguous stable slots for qualification."""
    if planned_slots is not None:
        source = {"planned_slots": list(planned_slots)}
    else:
        source = plan
    raw_slots = _extract_plan_slots_raw(source)
    errors: list[str] = []
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    if not raw_slots:
        errors.append("plan has no planned slots")
    for index, raw in enumerate(raw_slots):
        if not isinstance(raw, Mapping):
            errors.append(f"planned slot {index} is not an object")
            continue
        slot = _normalize_planned_slot(raw)
        normalized.append(slot)
        backend_id = slot.get("backend_id")
        if not backend_id:
            errors.append(f"planned slot {index} missing stable backend_id")
        elif backend_id in seen:
            errors.append(f"planned slot {index} duplicate stable backend_id {backend_id}")
        else:
            seen.add(str(backend_id))
        if not slot.get("endpoint"):
            errors.append(f"planned slot {index} missing endpoint")
        if slot.get("layers") is None:
            errors.append(f"planned slot {index} missing or invalid layers")
        model_mib = slot.get("model_mib")
        if model_mib is not None and float(model_mib) < 0:
            errors.append(f"planned slot {index} has negative model buffer")
    return {"ok": not errors, "errors": errors, "planned_slots": normalized}


def configuration_identity(plan: Any) -> dict[str, Any]:
    """Return the exact configuration identity (no plan/session identifiers)."""
    document = _coerce_plan_document(plan)
    raw_slots = _extract_plan_slots_raw(document)
    normalized_slots = [
        _normalize_planned_slot(row) for row in raw_slots if isinstance(row, Mapping)
    ]

    raw_model = document.get("model")
    model: dict[str, Any] | None
    if isinstance(raw_model, Mapping):
        model = _json_safe(dict(raw_model))
    elif isinstance(raw_model, str) and raw_model.strip():
        model = {"id": raw_model.strip()}
    else:
        collected: dict[str, Any] = {}
        for key in (
            "model_id",
            "model_path",
            "model_filename",
            "model_sha256",
            "filename",
            "sha256",
        ):
            if key in document and document.get(key) is not None:
                collected[key] = _json_safe(document[key])
        model = collected or None

    runtime_config: Any
    if "runtime_config" in document and document.get("runtime_config") is not None:
        runtime_config = _json_safe(document.get("runtime_config"))
    elif "runtime_flags" in document and document.get("runtime_flags") is not None:
        runtime_config = _json_safe(document.get("runtime_flags"))
    elif "runtime" in document and document.get("runtime") is not None:
        runtime_config = _json_safe(document.get("runtime"))
    else:
        collected_runtime: dict[str, Any] = {}
        for key in (
            "ctx",
            "batch",
            "ubatch",
            "parallel",
            "ngl",
            "split_mode",
            "jinja",
            "flash_attn",
            "no_warmup",
            "fit",
            "load_mode",
        ):
            if key in document and document.get(key) is not None:
                collected_runtime[key] = _json_safe(document[key])
        runtime_config = collected_runtime or None

    path_class = document.get("path_class")
    if path_class is None and isinstance(document.get("model"), Mapping):
        path_class = document["model"].get("path_class")
    if path_class is None:
        path_class = document.get("model_path_class")
    path_class_value = _text(path_class) or None

    backend_set = sorted(
        {str(slot["backend_id"]) for slot in normalized_slots if slot.get("backend_id")}
    )
    if not backend_set and isinstance(document.get("backend_set"), (list, tuple)):
        backend_set = sorted(
            {_text(item) for item in document["backend_set"] if _text(item)}
        )

    return {
        "model": model,
        "runtime_config": runtime_config,
        "backend_set": backend_set,
        "path_class": path_class_value,
    }


def configuration_key(plan: Any) -> str:
    payload = configuration_identity(plan)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_launch_fingerprint(evidence: Any) -> dict[str, Any]:
    """Canonical fingerprint of launch intent (argv/command/config)."""
    if isinstance(evidence, (list, tuple)):
        raw: dict[str, Any] = {"argv": list(evidence)}
    elif isinstance(evidence, Mapping):
        raw = dict(evidence)
    elif isinstance(evidence, str):
        raw = {"command": evidence}
    else:
        raw = {}
    argv_raw = raw.get("argv", raw.get("args"))
    argv: list[str]
    if isinstance(argv_raw, str):
        try:
            argv = shlex.split(argv_raw)
        except ValueError:
            argv = [argv_raw]
    elif isinstance(argv_raw, (list, tuple)):
        argv = [str(item) for item in argv_raw]
    else:
        argv = []
    command_raw = raw.get("command", raw.get("cmdline", raw.get("command_line")))
    command = str(command_raw) if command_raw is not None else None
    if command and not argv:
        try:
            argv = shlex.split(command)
        except ValueError:
            argv = []
    fields = {
        str(key): _json_safe(value)
        for key, value in raw.items()
        if key not in _FINGERPRINT_IGNORED_KEYS and key not in {"argv", "args", "command", "cmdline", "command_line"}
    }
    payload: dict[str, Any] = {
        "kind": "launch_intent",
        "argv": argv,
        "command": command,
        "fields": fields,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    fingerprint = dict(payload)
    fingerprint["digest"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return _json_safe(fingerprint)


# ---------------------------------------------------------------------------
# Evidence classification and reconciliation
# ---------------------------------------------------------------------------


def classify_evidence_source(
    source: Any,
    *,
    device_observed: Any = None,
    slots_present: bool = False,
) -> str:
    """Classify an observation source into one evidence layer.

    Returns one of ``health``, ``launch_intent``, ``runtime_placement``,
    ``unobservable``, ``unavailable`` or ``unknown``.  Classification never
    promotes an observation; it only identifies what the evidence can prove.
    """
    text = _text(source).lower()
    if text in UNOBSERVABLE_SOURCES:
        return UNOBSERVABLE
    if text in HEALTH_SOURCES:
        return "health"
    if text in LAUNCH_SOURCES:
        return "launch_intent"
    if text in RUNTIME_PLACEMENT_SOURCES:
        return "runtime_placement"
    if text in UNAVAILABLE_SOURCES:
        return UNAVAILABLE
    if not text:
        # An explicit source is required; per-slot data alone must not be
        # promoted to runtime placement evidence.
        return "unknown"
    return "unknown"


def _empty_comparisons() -> dict[str, Any]:
    return {
        "backend_ids": {"match": None, "missing": [], "unexpected": []},
        "endpoints": {"match": None, "mismatches": []},
        "layers": {"match": None, "mismatches": []},
        "model_buffers": {"match": None, "mismatches": []},
        "tensor_split": {"match": None, "mismatch": None},
    }


def _unavailable_result(
    *,
    classification: str,
    reasons: Iterable[str],
    missing_evidence: Iterable[str],
    planned_slots: list[dict[str, Any]] | None = None,
    actual_slots: list[dict[str, Any]] | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    reasons_list = [str(item) for item in reasons if str(item)]
    missing_list: list[str] = []
    for item in missing_evidence:
        text = str(item)
        if text and text not in missing_list:
            missing_list.append(text)
    observability = (
        "unobservable"
        if classification == UNOBSERVABLE
        else "observed"
        if classification in {"match", "mismatch"}
        else "unavailable"
    )
    return {
        "status": UNAVAILABLE,
        "match": None,
        "promotable": False,
        "classification": classification,
        "observability": observability,
        "source": source,
        "reasons": reasons_list,
        "missing_evidence": missing_list,
        "planned_slots": planned_slots or [],
        "actual_slots": actual_slots,
        "comparisons": _empty_comparisons(),
    }


def _extract_actual_slots_raw(actual: Mapping[str, Any]) -> list[Any]:
    for key in ("slots", "devices", "actual_slots", "observed_slots", "allocation"):
        if key not in actual:
            continue
        value = actual.get(key)
        if isinstance(value, Mapping):
            nested = _extract_slot_list(value)
            if nested:
                return nested
        elif isinstance(value, (list, tuple)):
            return list(value)
    return []


def _missing_facts(raw: Mapping[str, Any]) -> list[str]:
    missing: list[str] = []
    for key in ("missing_evidence", "missing_facts", "unobservable_facts"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            missing.append(value.strip())
        elif isinstance(value, (list, tuple)):
            missing.extend(str(item) for item in value if str(item).strip())
    unobservable_value = raw.get("unobservable")
    if isinstance(unobservable_value, (list, tuple)):
        missing.extend(str(item) for item in unobservable_value if str(item).strip())
    return missing


def _is_unobservable_marker(raw: Mapping[str, Any]) -> bool:
    flag = raw.get("unobservable")
    if bool(flag):
        return True
    for key in ("observability", "observation_status", "status"):
        value = _text(raw.get(key)).lower()
        if value in UNOBSERVABLE_SOURCES:
            return True
    source = _text(raw.get("source") or raw.get("evidence_source")).lower()
    return source in UNOBSERVABLE_SOURCES


def _coerce_actual_observation(actual: Any) -> tuple[dict[str, Any] | None, bool]:
    if actual is None:
        return None, False
    if isinstance(actual, Mapping):
        return dict(actual), True
    if isinstance(actual, (list, tuple)):
        return {
            "source": "runtime_placement",
            "device_observed": True,
            "devices": [dict(item) if isinstance(item, Mapping) else item for item in actual],
        }, True
    return None, False


def _values_close(left: Any, right: Any, *, tol: float = 1e-6) -> bool:
    a = _as_number(left)
    b = _as_number(right)
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= max(tol, 1e-4 * max(abs(float(a)), abs(float(b))))


def _split_equivalent(left: str, right: str) -> bool:
    a_text = str(left or "").replace(" ", "")
    b_text = str(right or "").replace(" ", "")
    if not a_text and not b_text:
        return True
    if not a_text or not b_text:
        return False
    try:
        a = [float(item) for item in a_text.split(",") if item]
        b = [float(item) for item in b_text.split(",") if item]
    except ValueError:
        return a_text == b_text
    if len(a) != len(b) or not a:
        return False
    sum_a, sum_b = sum(a), sum(b)
    if sum_a <= 0 or sum_b <= 0:
        return a == b
    return all(abs(x / sum_a - y / sum_b) < 1e-3 for x, y in zip(a, b))


def reconcile_placement(plan: Any, actual: Any) -> dict[str, Any]:
    """Compare a plan against runtime placement evidence.

    Returns a JSON-serializable mapping with ``status`` equal to ``match``,
    ``mismatch`` or ``unavailable`` plus ``reasons`` and ``missing_evidence``.

    Only complete, unambiguous runtime placement observations can produce a
    match.  Health/readiness evidence, launch/command-line (argv) evidence and
    explicit ``unobservable`` reports always produce ``unavailable``.
    """
    document = _coerce_plan_document(plan)
    raw_plan_slots = _extract_plan_slots_raw(document)
    planned_slots = [
        _normalize_planned_slot(row) for row in raw_plan_slots if isinstance(row, Mapping)
    ]
    plan_errors: list[str] = []
    plan_by_id: dict[str, dict[str, Any]] = {}
    if not planned_slots:
        plan_errors.append("plan has no planned slots")
    for index, slot in enumerate(planned_slots):
        backend_id = slot.get("backend_id")
        if not backend_id:
            plan_errors.append(f"planned slot {index} missing stable backend_id")
        elif backend_id in plan_by_id:
            plan_errors.append(f"planned slot {index} duplicate stable backend_id {backend_id}")
        else:
            plan_by_id[str(backend_id)] = slot
        if not slot.get("endpoint"):
            plan_errors.append(f"planned slot {index} missing endpoint")
        if slot.get("layers") is None:
            plan_errors.append(f"planned slot {index} missing or invalid layers")
    if plan_errors:
        return _unavailable_result(
            classification="invalid_plan",
            reasons=plan_errors,
            missing_evidence=["stable_planned_backend_mapping"],
            planned_slots=planned_slots,
        )

    raw_actual, present = _coerce_actual_observation(actual)
    if not present or raw_actual is None:
        return _unavailable_result(
            classification="unavailable",
            reasons=["no runtime placement observation was provided"],
            missing_evidence=["runtime_placement_observation"],
            planned_slots=planned_slots,
        )

    source = _text(raw_actual.get("source") or raw_actual.get("evidence_source")).lower()
    raw_slots = _extract_actual_slots_raw(raw_actual)
    slots_present = bool(raw_slots)
    classification = classify_evidence_source(
        source,
        device_observed=raw_actual.get("device_observed"),
        slots_present=slots_present,
    )

    if _is_unobservable_marker(raw_actual):
        missing = _missing_facts(raw_actual) or ["runtime_placement_observation"]
        reason = _text(
            raw_actual.get("reason")
            or raw_actual.get("detail")
            or raw_actual.get("message")
        ) or "runtime placement facts are unobservable for this build"
        return _unavailable_result(
            classification=UNOBSERVABLE,
            reasons=[reason],
            missing_evidence=missing,
            planned_slots=planned_slots,
            source=source or None,
        )

    if classification == "health" or (
        not source
        and not slots_present
        and any(key in raw_actual for key in ("healthy", "ready", "ok"))
    ):
        return _unavailable_result(
            classification="health_only",
            reasons=[
                "health/readiness evidence proves readiness only and cannot qualify runtime placement"
            ],
            missing_evidence=["runtime_placement_observation"],
            planned_slots=planned_slots,
            source=source or None,
        )

    if classification == "launch_intent":
        return _unavailable_result(
            classification="launch_intent",
            reasons=[
                "launch/command-line evidence is intent only and cannot qualify runtime placement"
            ],
            missing_evidence=["runtime_placement_observation"],
            planned_slots=planned_slots,
            source=source or None,
        )

    if classification == UNAVAILABLE or (source and classification == "unknown"):
        reason = (
            f"evidence source {source!r} does not provide runtime placement observation"
            if source
            else "no runtime placement observation was provided"
        )
        return _unavailable_result(
            classification=classification if classification != "unknown" else "unavailable",
            reasons=[reason],
            missing_evidence=["runtime_placement_observation"],
            planned_slots=planned_slots,
            source=source or None,
        )

    if classification not in {"runtime_placement", "unknown"} and source:
        return _unavailable_result(
            classification="unavailable",
            reasons=[f"unsupported evidence source {source!r}"],
            missing_evidence=["runtime_placement_observation"],
            planned_slots=planned_slots,
            source=source,
        )

    if raw_actual.get("device_observed") is False:
        return _unavailable_result(
            classification="runtime_incomplete",
            reasons=["runtime observation explicitly reports per-device placement was not observed"],
            missing_evidence=["per_backend_device_observation"],
            planned_slots=planned_slots,
            source=source or None,
        )

    if not raw_slots:
        if source in {"runtime_log", "log"} or raw_actual.get("tensor_split") is not None:
            return _unavailable_result(
                classification="split_only",
                reasons=[
                    "runtime log reported only split-level facts; per-backend layers/model-buffer mapping is missing"
                ],
                missing_evidence=[
                    "per_backend_layer_mapping",
                    "per_backend_model_buffer_observation",
                ],
                planned_slots=planned_slots,
                source=source or None,
            )
        return _unavailable_result(
            classification="incomplete_mapping",
            reasons=["runtime observation contains no per-backend placement slots"],
            missing_evidence=[
                "per_backend_backend_mapping",
                "per_backend_layer_mapping",
                "per_backend_model_buffer_observation",
            ],
            planned_slots=planned_slots,
            source=source or None,
        )

    if classification == "unknown" and source:
        return _unavailable_result(
            classification="unavailable",
            reasons=[f"unrecognized evidence source {source!r}"],
            missing_evidence=["runtime_placement_observation"],
            planned_slots=planned_slots,
            source=source,
        )

    if classification == "unknown":
        return _unavailable_result(
            classification="unavailable",
            reasons=[
                "explicit runtime placement evidence source is required; "
                "slot data without provenance cannot qualify"
            ],
            missing_evidence=["runtime_placement_observation"],
            planned_slots=planned_slots,
            source=source or None,
        )

    normalized_actual: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_slots):
        if not isinstance(raw, Mapping):
            return _unavailable_result(
                classification="ambiguous_mapping",
                reasons=[f"actual slot {index} is not an object"],
                missing_evidence=[f"actual_slot_{index}"],
                planned_slots=planned_slots,
                source=source or None,
            )
        normalized_actual.append(_normalize_actual_slot(raw))

    endpoint_counts: dict[str, int] = {}
    for slot in normalized_actual:
        endpoint = str(slot.get("endpoint") or "")
        if endpoint:
            endpoint_counts[endpoint] = endpoint_counts.get(endpoint, 0) + 1

    mapped_actual: list[dict[str, Any]] = []
    seen_actual_ids: set[str] = set()
    mapping_errors: list[str] = []
    ambiguous = False
    missing_fields: list[str] = []
    for index, slot in enumerate(normalized_actual):
        backend_id = str(slot.get("backend_id") or "")
        mapped_by = "backend_id" if backend_id else None
        endpoint = slot.get("endpoint")
        local_id = slot.get("id")
        if not backend_id:
            if not endpoint:
                mapping_errors.append(
                    f"actual slot {index} has neither stable backend_id nor endpoint observation"
                )
            else:
                candidates = [
                    plan_slot
                    for plan_slot in planned_slots
                    if plan_slot.get("endpoint") == endpoint
                    and local_id
                    and plan_slot.get("id")
                    and plan_slot.get("id") == local_id
                ]
                if len(candidates) == 1:
                    backend_id = str(candidates[0]["backend_id"])
                    mapped_by = "endpoint+local_id"
                elif len(candidates) > 1:
                    ambiguous = True
                    mapping_errors.append(
                        f"actual slot {index} endpoint {endpoint} and local id {local_id} map to multiple planned backends"
                    )
                else:
                    endpoint_candidates = [
                        plan_slot
                        for plan_slot in planned_slots
                        if plan_slot.get("endpoint") == endpoint
                    ]
                    if (
                        len(endpoint_candidates) == 1
                        and endpoint_counts.get(str(endpoint), 0) == 1
                        and (
                            not endpoint_candidates[0].get("id")
                            or endpoint_candidates[0].get("id") == local_id
                        )
                        and (
                            not local_id
                            or not endpoint_candidates[0].get("id")
                            or endpoint_candidates[0].get("id") == local_id
                        )
                    ):
                        backend_id = str(endpoint_candidates[0]["backend_id"])
                        mapped_by = "endpoint"
                    else:
                        mapping_errors.append(
                            f"actual slot {index} cannot be mapped unambiguously to a planned stable backend id"
                        )
        if backend_id:
            if backend_id in seen_actual_ids:
                ambiguous = True
                mapping_errors.append(f"duplicate observed backend mapping {backend_id}")
            seen_actual_ids.add(backend_id)

        if not endpoint:
            missing_fields.append(f"endpoint:{backend_id or index}")
        if slot.get("layers") is None:
            missing_fields.append(f"layers:{backend_id or index}")
        if slot.get("model_mib") is None:
            missing_fields.append(f"model_buffer:{backend_id or index}")
        slot["backend_id"] = backend_id or None
        slot["mapped_by"] = mapped_by
        mapped_actual.append(slot)

    if mapping_errors or missing_fields:
        if mapping_errors and not missing_fields:
            classification = "ambiguous_mapping" if ambiguous else "incomplete_mapping"
            reasons = mapping_errors
            missing_evidence = ["stable_backend_mapping"]
        elif missing_fields:
            classification = "incomplete_mapping"
            reasons = mapping_errors + [
                "runtime placement observation is missing required facts: "
                + ", ".join(missing_fields)
            ]
            missing_evidence = missing_fields + (["stable_backend_mapping"] if mapping_errors else [])
        else:
            classification = "ambiguous_mapping"
            reasons = mapping_errors
            missing_evidence = ["stable_backend_mapping"]
        return _unavailable_result(
            classification=classification,
            reasons=reasons,
            missing_evidence=missing_evidence,
            planned_slots=planned_slots,
            actual_slots=None,
            source=source or None,
        )

    actual_by_id = {str(slot["backend_id"]): slot for slot in mapped_actual}
    planned_ids = sorted(plan_by_id)
    actual_ids = sorted(actual_by_id)
    missing_planned = [item for item in planned_ids if item not in actual_by_id]
    unexpected_actual = [item for item in actual_ids if item not in plan_by_id]

    comparisons = _empty_comparisons()
    mismatch_reasons: list[str] = []

    backend_match = not missing_planned and not unexpected_actual
    comparisons["backend_ids"]["match"] = backend_match
    comparisons["backend_ids"]["missing"] = missing_planned
    comparisons["backend_ids"]["unexpected"] = unexpected_actual
    for backend_id in missing_planned:
        mismatch_reasons.append(
            f"planned backend {backend_id} was not observed at runtime"
        )
    for backend_id in unexpected_actual:
        mismatch_reasons.append(f"unexpected runtime backend {backend_id} is not in the plan")

    common_ids = [item for item in planned_ids if item in actual_by_id]
    endpoint_mismatches: list[dict[str, Any]] = []
    layer_mismatches: list[dict[str, Any]] = []
    buffer_mismatches: list[dict[str, Any]] = []
    buffer_compared = False

    for backend_id in common_ids:
        planned = plan_by_id[backend_id]
        observed = actual_by_id[backend_id]
        planned_endpoint = planned.get("endpoint")
        actual_endpoint = observed.get("endpoint")
        if planned_endpoint != actual_endpoint:
            mismatch = {
                "backend_id": backend_id,
                "planned": planned_endpoint,
                "actual": actual_endpoint,
            }
            endpoint_mismatches.append(mismatch)
            mismatch_reasons.append(
                f"endpoint mismatch for {backend_id}: planned={planned_endpoint} actual={actual_endpoint}"
            )

        if planned.get("layers") != observed.get("layers"):
            mismatch = {
                "backend_id": backend_id,
                "planned": planned.get("layers"),
                "actual": observed.get("layers"),
            }
            layer_mismatches.append(mismatch)
            mismatch_reasons.append(
                f"layer mismatch for {backend_id}: planned={planned.get('layers')} actual={observed.get('layers')}"
            )
        planned_range = planned.get("layer_range")
        actual_range = observed.get("layer_range")
        if planned_range is not None and actual_range is not None and planned_range != actual_range:
            mismatch = {
                "backend_id": backend_id,
                "field": "layer_range",
                "planned": planned_range,
                "actual": actual_range,
            }
            layer_mismatches.append(mismatch)
            mismatch_reasons.append(
                f"layer range mismatch for {backend_id}: planned={planned_range} actual={actual_range}"
            )

        planned_model_mib = planned.get("model_mib")
        actual_model_mib = observed.get("model_mib")
        if planned_model_mib is not None:
            buffer_compared = True
            if not _values_close(planned_model_mib, actual_model_mib):
                mismatch = {
                    "backend_id": backend_id,
                    "planned": planned_model_mib,
                    "actual": actual_model_mib,
                }
                buffer_mismatches.append(mismatch)
                mismatch_reasons.append(
                    f"model buffer mismatch for {backend_id}: planned={planned_model_mib} actual={actual_model_mib}"
                )

    comparisons["endpoints"]["match"] = not endpoint_mismatches
    comparisons["endpoints"]["mismatches"] = endpoint_mismatches
    comparisons["layers"]["match"] = not layer_mismatches
    comparisons["layers"]["mismatches"] = layer_mismatches
    comparisons["model_buffers"]["match"] = (
        (not buffer_mismatches) if buffer_compared else None
    )
    comparisons["model_buffers"]["mismatches"] = buffer_mismatches

    plan_split = _text(document.get("tensor_split"))
    actual_split = _text(raw_actual.get("tensor_split"))
    if actual_split and plan_split:
        split_match = _split_equivalent(plan_split, actual_split)
        comparisons["tensor_split"]["match"] = split_match
        if not split_match:
            comparisons["tensor_split"]["mismatch"] = {
                "planned": plan_split,
                "actual": actual_split,
            }
            mismatch_reasons.append(
                f"tensor split mismatch: planned={plan_split} actual={actual_split}"
            )

    mapped_slots = []
    for slot in mapped_actual:
        mapped_slots.append(
            {
                "backend_id": slot.get("backend_id"),
                "endpoint": slot.get("endpoint"),
                "id": slot.get("id"),
                "layers": slot.get("layers"),
                "layer_range": slot.get("layer_range"),
                "model_mib": slot.get("model_mib"),
                "buffers": slot.get("buffers") or {},
                "mapped_by": slot.get("mapped_by"),
            }
        )

    if mismatch_reasons:
        return {
            "status": MISMATCH,
            "match": False,
            "promotable": False,
            "classification": "runtime_placement",
            "observability": "observed",
            "source": source or None,
            "reasons": mismatch_reasons,
            "missing_evidence": [],
            "planned_slots": planned_slots,
            "actual_slots": mapped_slots,
            "comparisons": comparisons,
        }

    return {
        "status": MATCH,
        "match": True,
        "promotable": True,
        "classification": "runtime_placement",
        "observability": "observed",
        "source": source or None,
        "reasons": [],
        "missing_evidence": [],
        "planned_slots": planned_slots,
        "actual_slots": mapped_slots,
        "comparisons": comparisons,
    }


reconcile = reconcile_placement
reconcile_evidence = reconcile_placement


# ---------------------------------------------------------------------------
# Coordinator session state machine
# ---------------------------------------------------------------------------


class CoordinatorSession:
    """Durable coordinator lifecycle tied to one ``plan_id``.

    Lifecycle::

        planned -> validated -> launching -> healthy -> placement_verified
                                               \\-> failed / stopped
        restoration marks previously active sessions orphaned (or expired);
        explicit ``revalidate`` restarts at validated and requires fresh evidence.
    """

    def __init__(
        self,
        plan_id: str | None = None,
        plan: Mapping[str, Any] | None = None,
        *,
        planned_slots: Iterable[Mapping[str, Any]] | None = None,
        model: Any = None,
        runtime_config: Any = None,
        path_class: str | None = None,
        launch_fingerprint: Mapping[str, Any] | None = None,
        ttl_seconds: float | None = None,
        expires_at: float | None = None,
        created_at: float | None = None,
        session_id: str | None = None,
    ) -> None:
        if isinstance(plan_id, Mapping) and plan is None:
            plan = plan_id
            plan_id = None
        raw_plan: dict[str, Any] = _json_safe(dict(plan)) if isinstance(plan, Mapping) else {}
        if model is not None:
            raw_plan["model"] = _json_safe(model)
        if runtime_config is not None:
            raw_plan["runtime_config"] = _json_safe(runtime_config)
        if path_class is not None:
            raw_plan["path_class"] = str(path_class)
        resolved_plan_id = _text(plan_id) or _text(raw_plan.get("plan_id")) or _text(raw_plan.get("id"))
        if not resolved_plan_id:
            raise ValueError("plan_id is required")
        self.plan_id = resolved_plan_id
        self.session_id = _text(session_id) or f"ses_{uuid.uuid4().hex}"
        self.plan = raw_plan
        if planned_slots is not None:
            raw_plan_slots = list(planned_slots)
        else:
            raw_plan_slots = _extract_plan_slots_raw(raw_plan)
        self.planned_slots: list[dict[str, Any]] = [
            _normalize_planned_slot(row) for row in raw_plan_slots if isinstance(row, Mapping)
        ]
        self.state = PLANNED
        ts = _now(created_at)
        self.created_at = ts
        self.updated_at = ts
        self.validated_at: float | None = None
        self.launching_at: float | None = None
        self.healthy_at: float | None = None
        self.placement_verified_at: float | None = None
        self.failed_at: float | None = None
        self.stopped_at: float | None = None
        self.orphaned_at: float | None = None
        self.expired_at: float | None = None
        self.revalidated_at: float | None = None
        self.last_health_at: float | None = None
        self.last_launch_at: float | None = None
        self.last_placement_at: float | None = None

        ttl = ttl_seconds if ttl_seconds is not None else raw_plan.get("ttl_seconds")
        resolved_expires = expires_at if expires_at is not None else raw_plan.get("expires_at")
        if resolved_expires is not None:
            number = _as_number(resolved_expires)
            self.expires_at = float(number) if number is not None else None
        elif ttl is not None:
            number = _as_number(ttl)
            self.expires_at = ts + float(number) if number is not None else None
        else:
            self.expires_at = None

        self.launch_fingerprint: dict[str, Any] | None = (
            _json_safe(dict(launch_fingerprint)) if isinstance(launch_fingerprint, Mapping) else None
        )
        self.launch_evidence_records: list[dict[str, Any]] = []
        self.health_observations: list[dict[str, Any]] = []
        self.placement_observations: list[dict[str, Any]] = []
        self.raw_evidence_refs: list[dict[str, Any]] = []
        self.actual_slots: list[dict[str, Any]] = []
        self.placement_evidence_status = "not_observed"
        self.last_reconciliation: dict[str, Any] | None = None
        self.current_health_ok = False
        self.placement_match_current = False
        self.transitions: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.exact_config_qualification: dict[str, Any] | None = None
        self.failure_reason: str | None = None
        self.stopped_reason: str | None = None
        self.orphaned_reason: str | None = None
        self.expired_reason: str | None = None
        self.restored_from_state: str | None = None

    # -- convenience / serialization ----------------------------------------

    @property
    def config_key(self) -> str:
        return configuration_key(self._plan_document())

    @property
    def config_identity(self) -> dict[str, Any]:
        return configuration_identity(self._plan_document())

    def _plan_document(self) -> dict[str, Any]:
        document = _json_safe(dict(self.plan)) if isinstance(self.plan, Mapping) else {}
        document["plan_id"] = self.plan_id
        document["planned_slots"] = _json_safe(self.planned_slots)
        return document

    def _record_refs(
        self,
        layer: str,
        values: Iterable[Any],
        *,
        now: float,
        source: str | None,
        observation: str | None = None,
    ) -> Any:
        first: Any = None
        for value in values:
            if first is None:
                first = _json_safe(value)
            if isinstance(value, Mapping):
                entry = _json_safe(dict(value))
                if "ref" not in entry:
                    for alias in ("path", "uri", "id", "name"):
                        if alias in entry and entry[alias] is not None:
                            entry["ref"] = entry[alias]
                            break
            else:
                entry = {"ref": _json_safe(value)}
            entry["layer"] = layer
            entry["captured_at"] = now
            if source:
                entry["source"] = source
            if observation:
                entry["observation"] = observation
            self.raw_evidence_refs.append(entry)
        return first

    def _transition(self, target: str, *, now: float, reason: str | None = None) -> None:
        if target not in STATES:
            raise ValueError(f"unknown state: {target}")
        previous = self.state
        self.state = target
        self.updated_at = now
        attr = _STATE_TIMESTAMP_ATTR.get(target)
        if attr:
            setattr(self, attr, now)
        self.transitions.append(
            {"from": previous, "to": target, "at": now, "reason": reason}
        )

    def to_dict(self, *, now: float | None = None) -> dict[str, Any]:
        serving = self.is_serving(now)
        document = {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "plan_id": self.plan_id,
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "validated_at": self.validated_at,
            "launching_at": self.launching_at,
            "healthy_at": self.healthy_at,
            "placement_verified_at": self.placement_verified_at,
            "verified_at": self.placement_verified_at,
            "failed_at": self.failed_at,
            "stopped_at": self.stopped_at,
            "orphaned_at": self.orphaned_at,
            "expired_at": self.expired_at,
            "revalidated_at": self.revalidated_at,
            "last_health_at": self.last_health_at,
            "last_launch_at": self.last_launch_at,
            "last_placement_at": self.last_placement_at,
            "expires_at": self.expires_at,
            "plan": _json_safe(self.plan),
            "planned_slots": _json_safe(self.planned_slots),
            "actual_slots": _json_safe(self.actual_slots),
            "launch_fingerprint": _json_safe(self.launch_fingerprint),
            "launch_evidence": _json_safe(self.launch_evidence_records),
            "health_observations": _json_safe(self.health_observations),
            "placement_observations": _json_safe(self.placement_observations),
            "placement_evidence_status": self.placement_evidence_status,
            "last_reconciliation": _json_safe(self.last_reconciliation),
            "raw_evidence_refs": _json_safe(self.raw_evidence_refs),
            "transitions": _json_safe(self.transitions),
            "validation_errors": _json_safe(self.validation_errors),
            "current_health_ok": self.current_health_ok,
            "placement_match_current": self.placement_match_current,
            "exact_config_qualification": _json_safe(self.exact_config_qualification),
            "config_key": self.config_key,
            "config_identity": self.config_identity,
            "failure_reason": self.failure_reason,
            "stopped_reason": self.stopped_reason,
            "orphaned_reason": self.orphaned_reason,
            "expired_reason": self.expired_reason,
            "restored_from_state": self.restored_from_state,
            "serving": serving,
            "serving_members": self.serving_members(now=now),
        }
        return _json_safe(document)

    as_dict = to_dict
    snapshot = to_dict

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        now: float | None = None,
        mark_orphaned: bool = True,
    ) -> "CoordinatorSession":
        if not isinstance(payload, Mapping):
            raise ValueError("session payload must be an object")
        state = _text(payload.get("state")) or PLANNED
        if state not in STATES:
            raise ValueError(f"unknown session state: {state!r}")
        ts = _now(now)
        plan = payload.get("plan") if isinstance(payload.get("plan"), Mapping) else {}
        planned_slots = payload.get("planned_slots")
        launch_fingerprint = payload.get("launch_fingerprint")
        obj = cls(
            plan_id=payload.get("plan_id"),
            plan=plan,
            planned_slots=planned_slots if isinstance(planned_slots, (list, tuple)) else None,
            launch_fingerprint=launch_fingerprint if isinstance(launch_fingerprint, Mapping) else None,
            expires_at=payload.get("expires_at"),
            created_at=payload.get("created_at"),
            session_id=payload.get("session_id"),
        )
        obj.state = state
        for attr in (
            "updated_at",
            "validated_at",
            "launching_at",
            "healthy_at",
            "placement_verified_at",
            "failed_at",
            "stopped_at",
            "orphaned_at",
            "expired_at",
            "revalidated_at",
            "last_health_at",
            "last_launch_at",
            "last_placement_at",
            "failure_reason",
            "stopped_reason",
            "orphaned_reason",
            "expired_reason",
            "restored_from_state",
        ):
            if attr in payload:
                setattr(obj, attr, _json_safe(payload.get(attr)))
        if obj.updated_at is None:
            obj.updated_at = obj.created_at

        def _list_of_dicts(key: str) -> list[dict[str, Any]]:
            value = payload.get(key)
            if not isinstance(value, (list, tuple)):
                return []
            return [_json_safe(dict(item)) for item in value if isinstance(item, Mapping)]

        obj.launch_evidence_records = _list_of_dicts("launch_evidence")
        if not obj.launch_evidence_records:
            obj.launch_evidence_records = _list_of_dicts("launch_evidence_records")
        obj.health_observations = _list_of_dicts("health_observations")
        obj.placement_observations = _list_of_dicts("placement_observations")
        obj.raw_evidence_refs = _list_of_dicts("raw_evidence_refs")
        obj.transitions = _list_of_dicts("transitions")
        actual_slots = payload.get("actual_slots")
        obj.actual_slots = [
            _json_safe(dict(item))
            for item in (actual_slots if isinstance(actual_slots, (list, tuple)) else [])
            if isinstance(item, Mapping)
        ]
        obj.placement_evidence_status = _text(payload.get("placement_evidence_status")) or "not_observed"
        last_reconciliation = payload.get("last_reconciliation")
        obj.last_reconciliation = (
            _json_safe(dict(last_reconciliation))
            if isinstance(last_reconciliation, Mapping)
            else None
        )
        errors = payload.get("validation_errors")
        obj.validation_errors = _json_safe(list(errors)) if isinstance(errors, (list, tuple)) else []
        exact = payload.get("exact_config_qualification")
        obj.exact_config_qualification = (
            _json_safe(dict(exact)) if isinstance(exact, Mapping) else None
        )
        # Runtime flags are never trusted across a restart.
        obj.current_health_ok = False
        obj.placement_match_current = False

        if mark_orphaned and obj.state in RESTORE_ORPHAN_STATES:
            obj.restored_from_state = obj.state
            if obj.expires_at is not None and ts >= float(obj.expires_at):
                obj.expired_reason = "session expired while coordinator was offline"
                obj._transition(
                    EXPIRED,
                    now=ts,
                    reason=obj.expired_reason,
                )
            else:
                obj.orphaned_reason = (
                    "restored from persistence; revalidation required before serving"
                )
                obj._transition(
                    ORPHANED,
                    now=ts,
                    reason=obj.orphaned_reason,
                )
        elif mark_orphaned and obj.state == ORPHANED and obj.expires_at is not None and ts >= float(obj.expires_at):
            obj.expired_reason = "session expired while coordinator was offline"
            obj._transition(EXPIRED, now=ts, reason=obj.expired_reason)
        return obj

    def save(self, path: str | Path, *, now: float | None = None) -> dict[str, Any]:
        """Persist this single session using the store file format."""
        payload = {
            "schema_version": SCHEMA_VERSION,
            "saved_at": _now(now),
            "current_session_id": self.session_id,
            "sessions": [self.to_dict(now=now)],
            "device_capabilities": {},
        }
        _atomic_write_json(Path(path), payload)
        return payload

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        session_id: str | None = None,
        now: float | None = None,
        mark_orphaned: bool = True,
    ) -> "CoordinatorSession | None":
        store = SessionStore(path, restore=False)
        loaded = store.load(now=now, mark_orphaned=mark_orphaned)
        del loaded
        target = session_id or store.current_session_id
        if target is None:
            if store._sessions:
                target = next(iter(store._sessions))
            else:
                return None
        return store._sessions.get(target)

    # -- state inspection ---------------------------------------------------

    def is_due(self, now: float | None = None) -> bool:
        if self.expires_at is None:
            return False
        return _now(now) >= float(self.expires_at)

    def is_serving(self, now: float | None = None) -> bool:
        if self.state != PLACEMENT_VERIFIED:
            return False
        if self.expires_at is not None and _now(now) >= float(self.expires_at):
            return False
        return True

    def serving_members(self, now: float | None = None) -> list[str]:
        if not self.is_serving(now):
            return []
        ids = {
            _text(slot.get("backend_id"))
            for slot in self.actual_slots
            if isinstance(slot, Mapping) and _text(slot.get("backend_id"))
        }
        return sorted(ids)

    @property
    def serving(self) -> bool:
        return self.is_serving()

    @property
    def active_membership(self) -> list[str]:
        return self.serving_members()

    # -- lifecycle / evidence APIs -----------------------------------------

    def validate(self, *, now: float | None = None, reason: str | None = None) -> dict[str, Any]:
        ts = _now(now)
        if self.state not in {PLANNED, VALIDATED}:
            raise InvalidStateTransition(
                f"cannot validate session in state {self.state!r}"
            )
        result = validate_plan(self._plan_document())
        self.validation_errors = list(result["errors"])
        if not result["ok"]:
            self.updated_at = ts
            raise PlanValidationError(result["errors"])
        if self.state == PLANNED:
            self._transition(VALIDATED, now=ts, reason=reason or "plan validated")
        else:
            self.updated_at = ts
        return self.to_dict(now=ts)

    apply_validation = validate

    def apply_launch_evidence(
        self,
        evidence: Any,
        *,
        now: float | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        ts = _now(now)
        if self.state == PLANNED:
            self.validate(now=ts, reason="plan validated for launch")
        if isinstance(evidence, Mapping):
            raw = dict(evidence)
        elif isinstance(evidence, (list, tuple, str)):
            raw = {"argv": list(evidence)} if not isinstance(evidence, str) else {"command": evidence}
        else:
            raw = {}
        source = _text(raw.get("source")) or "launch_command"
        argv_raw = raw.get("argv", raw.get("args"))
        if isinstance(argv_raw, (list, tuple)):
            argv = [str(item) for item in argv_raw]
        elif isinstance(argv_raw, str):
            argv = [argv_raw]
        else:
            argv = []
        command_raw = raw.get("command", raw.get("cmdline", raw.get("command_line")))
        command = str(command_raw) if command_raw is not None else None
        fingerprint = (
            _json_safe(dict(raw.get("fingerprint")))
            if isinstance(raw.get("fingerprint"), Mapping)
            else build_launch_fingerprint(raw)
        )
        refs = _extract_ref_values(raw)
        ref_first = self._record_refs(
            LAUNCH,
            refs,
            now=ts,
            source=source,
            observation="launch_intent",
        )
        record = {
            "layer": LAUNCH,
            "captured_at": ts,
            "source": source,
            "intent_only": True,
            "argv": argv,
            "command": command,
            "fingerprint": fingerprint,
            "raw_ref": ref_first,
        }
        self.launch_evidence_records.append(_json_safe(record))
        self.launch_fingerprint = fingerprint
        self.last_launch_at = ts
        self.updated_at = ts

        if self.state in {PLANNED, VALIDATED, LAUNCHING, HEALTHY, PLACEMENT_VERIFIED}:
            # A launch observation starts a fresh runtime cycle: no runtime
            # placement or readiness from a previous process can be reused.
            self.actual_slots = []
            self.placement_evidence_status = "not_observed"
            self.last_reconciliation = None
            self.current_health_ok = False
            self.placement_match_current = False
            if self.state != LAUNCHING:
                self._transition(
                    LAUNCHING,
                    now=ts,
                    reason=reason or "launch evidence recorded (intent only)",
                )
        # Orphaned/expired/failed/stopped sessions record the evidence for
        # audit only; they never transition back to launching automatically.
        return self.to_dict(now=ts)

    def apply_health_observation(
        self,
        observation: Any,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = _now(now)
        if isinstance(observation, bool):
            raw: dict[str, Any] = {"healthy": observation, "ready": observation, "ok": observation}
        elif isinstance(observation, Mapping):
            raw = dict(observation)
        else:
            raw = {"ok": bool(observation)}
        source = _text(raw.get("source")) or "health_observation"
        if "ok" in raw:
            ok = bool(raw.get("ok"))
            healthy = bool(raw.get("healthy", ok))
            ready = bool(raw.get("ready", ok))
        elif "healthy" in raw or "ready" in raw:
            healthy_raw = raw.get("healthy")
            ready_raw = raw.get("ready")
            healthy = bool(healthy_raw) if healthy_raw is not None else bool(ready_raw)
            ready = bool(ready_raw) if ready_raw is not None else healthy
            ok = healthy and ready
        else:
            status = _text(raw.get("status")).lower()
            healthy = bool(raw.get("running")) or status in {"ok", "healthy", "ready", "up", "200"}
            ready = healthy
            ok = healthy and ready
        refs = _extract_ref_values(raw)
        ref_first = self._record_refs(
            HEALTH,
            refs,
            now=ts,
            source=source,
            observation="health",
        )
        details = {
            key: _json_safe(value)
            for key, value in raw.items()
            if key not in set(_REF_KEYS) and key not in {"layer"}
        }
        record = {
            "layer": HEALTH,
            "captured_at": ts,
            "source": source,
            "ok": ok,
            "healthy": healthy,
            "ready": ready,
            "raw_ref": ref_first,
            "details": details,
        }
        self.health_observations.append(_json_safe(record))
        self.last_health_at = ts
        self.updated_at = ts
        self.current_health_ok = ok

        if ok:
            if self.state == LAUNCHING:
                self._transition(
                    HEALTHY,
                    now=ts,
                    reason="health/readiness observation passed",
                )
                self._maybe_verify(ts)
            elif self.state == HEALTHY:
                self._maybe_verify(ts)
            # Healthy observations never move healthy -> placement_verified on
            # their own; _maybe_verify requires a current placement match.
        elif self.state in ACTIVE_STATES:
            self.current_health_ok = False
            self.failure_reason = "health observation failed"
            self._transition(FAILED, now=ts, reason=self.failure_reason)
        return self.to_dict(now=ts)

    def apply_actual_observation(
        self,
        observation: Any,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = _now(now)
        raw_for_refs = observation if isinstance(observation, Mapping) else {}
        refs = _extract_ref_values(raw_for_refs)
        source = _text(
            raw_for_refs.get("source") or raw_for_refs.get("evidence_source")
        ) or None
        result = reconcile_placement(self._plan_document(), observation)
        classification = str(result.get("classification") or "unavailable")
        accepted = result.get("status") in {MATCH, MISMATCH} and result.get("actual_slots") is not None
        ref_first = self._record_refs(
            PLACEMENT,
            refs,
            now=ts,
            source=source,
            observation=classification,
        )
        record = {
            "layer": PLACEMENT,
            "captured_at": ts,
            "source": source,
            "classification": classification,
            "status": result.get("status"),
            "observability": result.get("observability"),
            "accepted": accepted,
            "promotable": result.get("promotable"),
            "reasons": _json_safe(result.get("reasons") or []),
            "missing_evidence": _json_safe(result.get("missing_evidence") or []),
            "actual_slots": _json_safe(result.get("actual_slots")),
            "raw_ref": ref_first,
        }
        self.placement_observations.append(_json_safe(record))
        self.last_placement_at = ts
        self.updated_at = ts
        self.last_reconciliation = result
        if classification == UNOBSERVABLE:
            self.placement_evidence_status = UNOBSERVABLE
        elif accepted:
            self.placement_evidence_status = "observed"
        else:
            self.placement_evidence_status = "unavailable"

        status = result.get("status")
        if accepted and status in {MATCH, MISMATCH}:
            self.actual_slots = _json_safe(result.get("actual_slots") or [])
            if status == MATCH:
                self.placement_match_current = True
                if self.state == PLACEMENT_VERIFIED:
                    self._record_verified_config(ts, update=True)
                else:
                    self._maybe_verify(ts)
            else:
                self.placement_match_current = False
                if self.state == PLACEMENT_VERIFIED:
                    reason = "placement mismatch: " + "; ".join(
                        str(item) for item in (result.get("reasons") or [])
                    )
                    self.failure_reason = reason
                    self.current_health_ok = False
                    self._transition(FAILED, now=ts, reason=reason)
        return self.to_dict(now=ts)

    def _maybe_verify(self, now: float) -> None:
        if (
            self.state == HEALTHY
            and self.current_health_ok
            and self.placement_match_current
        ):
            self._transition(
                PLACEMENT_VERIFIED,
                now=now,
                reason="runtime placement matched plan",
            )
            self._record_verified_config(now, update=False)

    def _record_verified_config(self, now: float, *, update: bool) -> None:
        identity = self.config_identity
        key = configuration_key(self._plan_document())
        slots = self.actual_slots if self.actual_slots else self.planned_slots
        backend_ids = sorted(
            {
                _text(slot.get("backend_id"))
                for slot in slots
                if isinstance(slot, Mapping) and _text(slot.get("backend_id"))
            }
        )
        endpoints = {
            _text(slot.get("backend_id")): slot.get("endpoint")
            for slot in slots
            if isinstance(slot, Mapping) and _text(slot.get("backend_id"))
        }
        refs = [
            ref
            for ref in self.raw_evidence_refs
            if isinstance(ref, Mapping) and ref.get("layer") == PLACEMENT
        ]
        qualification = {
            "qualification": "exact_config_placement",
            "config_key": key,
            "identity": _json_safe(identity),
            "model": _json_safe(identity.get("model")),
            "runtime_config": _json_safe(identity.get("runtime_config")),
            "backend_set": list(identity.get("backend_set") or []),
            "path_class": identity.get("path_class"),
            "backend_ids": backend_ids,
            "endpoints": endpoints,
            "plan_id": self.plan_id,
            "session_id": self.session_id,
            "verified_at": now,
            "first_verified_at": (
                (self.exact_config_qualification or {}).get("first_verified_at") or now
                if update and self.exact_config_qualification
                else now
            ),
            "evidence_refs": _json_safe(refs[-10:]),
        }
        if update and self.exact_config_qualification:
            previous = self.exact_config_qualification
            qualification["first_verified_at"] = previous.get("first_verified_at") or now
            if qualification["first_verified_at"] is None:
                qualification["first_verified_at"] = now
        self.exact_config_qualification = _json_safe(qualification)

    def apply_failure(
        self,
        reason: str = "failure",
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = _now(now)
        self.failure_reason = str(reason)
        self.current_health_ok = False
        self.placement_match_current = False
        self.updated_at = ts
        if self.state not in {FAILED, STOPPED, EXPIRED}:
            self._transition(FAILED, now=ts, reason=self.failure_reason)
        return self.to_dict(now=ts)

    def apply_unload(
        self,
        reason: str = "unloaded",
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = _now(now)
        self.stopped_reason = str(reason)
        self.current_health_ok = False
        self.placement_match_current = False
        self.updated_at = ts
        if self.state != STOPPED:
            self._transition(STOPPED, now=ts, reason=self.stopped_reason)
        return self.to_dict(now=ts)

    def apply_expiry(
        self,
        *,
        now: float | None = None,
        reason: str = "session expired",
        only_if_due: bool = False,
    ) -> bool:
        ts = _now(now)
        if only_if_due and not self.is_due(ts):
            return False
        if self.state in {FAILED, STOPPED, EXPIRED}:
            return False
        if self.state not in RESTORE_ORPHAN_STATES and self.state not in {ORPHANED}:
            return False
        self.expired_reason = str(reason)
        self.current_health_ok = False
        self.placement_match_current = False
        self._transition(EXPIRED, now=ts, reason=self.expired_reason)
        return True

    def revalidate(
        self,
        *,
        now: float | None = None,
        reason: str = "revalidation started",
    ) -> dict[str, Any]:
        """Explicitly restart an orphaned/expired/failed/stopped session.

        Requires the plan to validate again and requires fresh launch, health
        and runtime placement observations before serving can resume.
        """
        ts = _now(now)
        if self.state not in {ORPHANED, EXPIRED, FAILED, STOPPED}:
            raise InvalidStateTransition(
                f"cannot revalidate session in state {self.state!r}"
            )
        result = validate_plan(self._plan_document())
        self.validation_errors = list(result["errors"])
        if not result["ok"]:
            self.updated_at = ts
            raise PlanValidationError(result["errors"])
        self.actual_slots = []
        self.placement_evidence_status = "not_observed"
        self.last_reconciliation = None
        self.current_health_ok = False
        self.placement_match_current = False
        self.revalidated_at = ts
        self.restored_from_state = None
        self._transition(VALIDATED, now=ts, reason=reason)
        return self.to_dict(now=ts)


# ---------------------------------------------------------------------------
# Qualification projection
# ---------------------------------------------------------------------------


def _row_slots(row: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = row.get(key)
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _session_reason(row: Mapping[str, Any]) -> str | None:
    for key in ("failure_reason", "stopped_reason", "expired_reason", "orphaned_reason"):
        value = row.get(key)
        if value:
            return str(value)
    return None


def _session_summary(row: Mapping[str, Any], *, serving: bool, config_key: str | None) -> dict[str, Any]:
    state = str(row.get("state") or "")
    return {
        "session_id": row.get("session_id"),
        "plan_id": row.get("plan_id"),
        "state": state,
        "serving": bool(serving),
        "placement_verified": state == PLACEMENT_VERIFIED,
        "config_key": config_key,
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
        "placement_verified_at": row.get("placement_verified_at"),
        "expires_at": row.get("expires_at"),
        "reason": _session_reason(row),
    }


def _normalize_capabilities(raw_capabilities: Any) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if isinstance(raw_capabilities, Mapping):
        items = raw_capabilities.items()
    elif isinstance(raw_capabilities, (list, tuple)):
        items = []
        for row in raw_capabilities:
            if isinstance(row, Mapping):
                key = _text(row.get("backend_id") or row.get("device_id") or row.get("id"))
                if key:
                    items.append((key, row))
    else:
        items = []
    for raw_key, value in items:
        key = _text(raw_key)
        if not key:
            continue
        if isinstance(value, Mapping):
            entry = _json_safe(dict(value))
            entry["backend_id"] = _text(entry.get("backend_id")) or key
            entry["qualified"] = bool(entry.get("qualified"))
        else:
            entry = {"backend_id": key, "qualified": bool(value)}
        result[key] = entry
    return result


def project_qualification(
    sessions: Any,
    *,
    current_session_id: str | None = None,
    device_capabilities: Any = None,
    generated_at: float | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable qualification projection.

    The three qualification concepts stay separate:

    * ``device_capabilities``: capability qualification per stable backend id;
    * ``exact_config_qualifications``: model/runtime config/backend set/path
      class plus verified runtime placement, retained as history;
    * ``serving_members``: live membership derived only from the current
      verified session.  Unload/failure/expiry/restore revoke serving while
      previously qualified devices appear under ``standby_members``.
    """
    now_value = generated_at if generated_at is not None else _now(now)
    if isinstance(sessions, CoordinatorSession):
        rows = [sessions.to_dict(now=now_value)]
    elif isinstance(sessions, Mapping):
        if "sessions" in sessions:
            source_rows = sessions.get("sessions")
        elif "state" in sessions or "plan_id" in sessions:
            source_rows = [sessions]
        else:
            source_rows = list(sessions.values())
        rows = []
        for row in source_rows or []:
            if isinstance(row, CoordinatorSession):
                rows.append(row.to_dict(now=now_value))
            elif isinstance(row, Mapping):
                rows.append(_json_safe(dict(row)))
    else:
        rows = []
        for row in sessions or []:
            if isinstance(row, CoordinatorSession):
                rows.append(row.to_dict(now=now_value))
            elif isinstance(row, Mapping):
                rows.append(_json_safe(dict(row)))

    by_session_id = {
        str(row.get("session_id")): row
        for row in rows
        if row.get("session_id") is not None
    }

    current_row: dict[str, Any] | None = None
    if current_session_id is not None:
        current_row = by_session_id.get(str(current_session_id))
    else:
        verified_rows = [row for row in rows if row.get("state") == PLACEMENT_VERIFIED]
        current_row = max(
            verified_rows,
            key=lambda row: float(
                _as_number(row.get("placement_verified_at"))
                or _as_number(row.get("updated_at"))
                or 0
            ),
            default=None,
        )

    serving = False
    serving_config_key: str | None = None
    serving_details: list[dict[str, Any]] = []
    if current_row is not None and current_row.get("state") == PLACEMENT_VERIFIED:
        expires_at = current_row.get("expires_at")
        expiry_number = _as_number(expires_at)
        if expiry_number is None or now_value < float(expiry_number):
            serving = True
            exact = current_row.get("exact_config_qualification")
            if isinstance(exact, Mapping):
                serving_config_key = _text(exact.get("config_key")) or None
            if serving_config_key is None:
                serving_config_key = _text(current_row.get("config_key")) or None
            seen_serving: set[str] = set()
            for slot in _row_slots(current_row, "actual_slots"):
                backend_id = _text(slot.get("backend_id"))
                if not backend_id or backend_id in seen_serving:
                    continue
                seen_serving.add(backend_id)
                serving_details.append(
                    {
                        "backend_id": backend_id,
                        "endpoint": slot.get("endpoint"),
                        "id": slot.get("id"),
                        "layers": slot.get("layers"),
                        "model_mib": slot.get("model_mib"),
                    }
                )
            serving_details.sort(key=lambda item: str(item.get("backend_id")))
    serving_set = {str(item["backend_id"]) for item in serving_details} if serving else set()
    if not serving:
        serving_details = []
        serving_config_key = None

    capabilities = _normalize_capabilities(device_capabilities)

    exact_qualifications: dict[str, dict[str, Any]] = {}
    for row in rows:
        exact = row.get("exact_config_qualification")
        if not isinstance(exact, Mapping):
            continue
        key = _text(exact.get("config_key")) or _text(row.get("config_key"))
        if not key:
            continue
        identity = exact.get("identity") if isinstance(exact.get("identity"), Mapping) else {}
        backend_ids = exact.get("backend_ids")
        if not isinstance(backend_ids, (list, tuple)):
            backend_ids = identity.get("backend_set") if isinstance(identity, Mapping) else []
        normalized_ids = sorted({_text(item) for item in (backend_ids or []) if _text(item)})
        record = {
            "qualification": "exact_config_placement",
            "config_key": key,
            "identity": _json_safe(dict(identity)),
            "model": _json_safe(exact.get("model", identity.get("model") if isinstance(identity, Mapping) else None)),
            "runtime_config": _json_safe(
                exact.get(
                    "runtime_config",
                    identity.get("runtime_config") if isinstance(identity, Mapping) else None,
                )
            ),
            "backend_set": _json_safe(
                exact.get(
                    "backend_set",
                    identity.get("backend_set") if isinstance(identity, Mapping) else normalized_ids,
                )
            ),
            "path_class": exact.get("path_class", identity.get("path_class") if isinstance(identity, Mapping) else None),
            "backend_ids": normalized_ids,
            "endpoints": _json_safe(dict(exact.get("endpoints") or {})),
            "plan_id": exact.get("plan_id") or row.get("plan_id"),
            "session_id": exact.get("session_id") or row.get("session_id"),
            "verified_at": exact.get("verified_at") or row.get("placement_verified_at"),
            "evidence_refs": _json_safe(list(exact.get("evidence_refs") or [])),
            "active": bool(
                serving
                and current_row is not None
                and key == serving_config_key
                and (
                    exact.get("session_id") is None
                    or exact.get("session_id") == current_row.get("session_id")
                )
            ),
        }
        previous = exact_qualifications.get(key)
        if previous is None or float(_as_number(record.get("verified_at")) or 0) >= float(
            _as_number(previous.get("verified_at")) or 0
        ):
            exact_qualifications[key] = _json_safe(record)

    exact_qualified: set[str] = set()
    for record in exact_qualifications.values():
        for backend_id in record.get("backend_ids") or []:
            text_id = _text(backend_id)
            if text_id:
                exact_qualified.add(text_id)
    capability_qualified = {
        key for key, entry in capabilities.items() if bool(entry.get("qualified"))
    }
    standby_set = (exact_qualified | capability_qualified) - serving_set

    known_ids: set[str] = set(serving_set) | set(standby_set) | set(capabilities)
    endpoints_by_id: dict[str, set[str]] = {}

    def _note_endpoint(backend_id: Any, endpoint: Any) -> None:
        bid = _text(backend_id)
        ep = normalize_endpoint(endpoint)
        if bid and ep:
            endpoints_by_id.setdefault(bid, set()).add(ep)

    for detail in serving_details:
        _note_endpoint(detail.get("backend_id"), detail.get("endpoint"))
    for entry in capabilities.values():
        _note_endpoint(entry.get("backend_id"), entry.get("endpoint"))
    for record in exact_qualifications.values():
        endpoints = record.get("endpoints")
        if isinstance(endpoints, Mapping):
            for backend_id, endpoint in endpoints.items():
                _note_endpoint(backend_id, endpoint)
        else:
            for backend_id in record.get("backend_ids") or []:
                known_ids.add(_text(backend_id))
    for row in rows:
        for key in ("planned_slots", "actual_slots"):
            for slot in _row_slots(row, key):
                backend_id = _text(slot.get("backend_id"))
                if backend_id:
                    known_ids.add(backend_id)
                    _note_endpoint(backend_id, slot.get("endpoint"))

    known_ids.discard("")
    unqualified_set = known_ids - serving_set - standby_set

    exact_config_by_backend: dict[str, list[dict[str, Any]]] = {}
    for record in exact_qualifications.values():
        for backend_id in record.get("backend_ids") or []:
            exact_config_by_backend.setdefault(_text(backend_id), []).append(record)

    members: dict[str, dict[str, Any]] = {}
    for backend_id in sorted(known_ids):
        capability_entry = capabilities.get(backend_id)
        capability_ok = bool(capability_entry and capability_entry.get("qualified"))
        exact_records = exact_config_by_backend.get(backend_id, [])
        exact_ok = bool(exact_records)
        if backend_id in serving_set:
            state = MEMBERSHIP_SERVING
        elif backend_id in standby_set:
            state = MEMBERSHIP_STANDBY
        else:
            state = MEMBERSHIP_UNQUALIFIED
        chosen_exact = None
        if serving and serving_config_key:
            chosen_exact = next(
                (record for record in exact_records if record.get("config_key") == serving_config_key),
                None,
            )
        if chosen_exact is None and exact_records:
            chosen_exact = max(
                exact_records,
                key=lambda record: float(_as_number(record.get("verified_at")) or 0),
            )
        members[backend_id] = {
            "backend_id": backend_id,
            "state": state,
            "membership": state,
            "serving": state == MEMBERSHIP_SERVING,
            "standby": state == MEMBERSHIP_STANDBY,
            "qualified": state in {MEMBERSHIP_SERVING, MEMBERSHIP_STANDBY},
            "device_capability_qualified": capability_ok,
            "exact_config_placement_qualified": exact_ok,
            "config_key": chosen_exact.get("config_key") if chosen_exact else None,
            "plan_id": (
                current_row.get("plan_id")
                if state == MEMBERSHIP_SERVING and current_row is not None
                else chosen_exact.get("plan_id") if chosen_exact else None
            ),
            "endpoints": sorted(endpoints_by_id.get(backend_id, set())),
        }

    current_summary = (
        _session_summary(
            current_row,
            serving=serving,
            config_key=serving_config_key
            or (
                _text(current_row.get("config_key"))
                if isinstance(current_row.get("exact_config_qualification"), Mapping)
                else None
            ),
        )
        if current_row is not None
        else None
    )
    serving_summary = current_summary if serving else None

    projection = {
        "schema_version": SCHEMA_VERSION,
        "kind": "qualification_projection",
        "generated_at": now_value,
        "current_session": current_summary,
        "current_verified_session": serving_summary,
        "serving": {
            "session_id": current_row.get("session_id") if serving and current_row else None,
            "plan_id": current_row.get("plan_id") if serving and current_row else None,
            "config_key": serving_config_key,
            "backend_ids": sorted(serving_set),
            "members": serving_details,
        },
        "serving_members": sorted(serving_set),
        "standby_members": sorted(standby_set),
        "unqualified_members": sorted(unqualified_set),
        "device_capability_members": sorted(capability_qualified),
        "device_capabilities": _json_safe(capabilities),
        "exact_config_qualifications": _json_safe(exact_qualifications),
        "members": _json_safe(members),
    }
    return _json_safe(projection)


qualification_projection = project_qualification


# ---------------------------------------------------------------------------
# Durable session store
# ---------------------------------------------------------------------------


class SessionStore:
    """Durable collection of sessions plus capability qualifications.

    Every mutation is persisted atomically when ``path`` is configured.  On
    load, previously active sessions are marked ``orphaned`` (or ``expired`` if
    their expiry passed while offline); they do not serve until explicitly
    revalidated and observed again.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        restore: bool = True,
        now: float | None = None,
        mark_orphaned: bool = True,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._sessions: dict[str, CoordinatorSession] = {}
        self.current_session_id: str | None = None
        self.device_capabilities: dict[str, dict[str, Any]] = {}
        if self.path is not None and restore and self.path.is_file():
            self.load(now=now, mark_orphaned=mark_orphaned)

    # -- persistence -------------------------------------------------------

    def to_dict(self, *, now: float | None = None) -> dict[str, Any]:
        with self._lock:
            sessions = sorted(
                self._sessions.values(),
                key=lambda session: (float(session.created_at or 0), session.session_id),
            )
            payload = {
                "schema_version": SCHEMA_VERSION,
                "saved_at": _now(now),
                "current_session_id": self.current_session_id,
                "sessions": [session.to_dict(now=now) for session in sessions],
                "device_capabilities": _json_safe(self.device_capabilities),
            }
            return _json_safe(payload)

    snapshot = to_dict

    def save(self, *, now: float | None = None) -> dict[str, Any]:
        payload = self.to_dict(now=now)
        if self.path is not None:
            _atomic_write_json(self.path, payload)
        return payload

    def _persist_if_path(self, *, now: float | None = None) -> None:
        if self.path is not None:
            self.save(now=now)

    def load(
        self,
        *,
        now: float | None = None,
        mark_orphaned: bool = True,
    ) -> list[dict[str, Any]]:
        if self.path is None:
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return []
        if not isinstance(payload, Mapping):
            return []
        raw_sessions = payload.get("sessions")
        if not isinstance(raw_sessions, list):
            if "plan_id" in payload or "state" in payload:
                raw_sessions = [payload]
            else:
                raw_sessions = []
        loaded_sessions: dict[str, CoordinatorSession] = {}
        for row in raw_sessions:
            if not isinstance(row, Mapping):
                continue
            try:
                session = CoordinatorSession.from_dict(
                    row,
                    now=now,
                    mark_orphaned=mark_orphaned,
                )
            except (ValueError, TypeError):
                continue
            loaded_sessions[session.session_id] = session
        raw_capabilities = payload.get("device_capabilities")
        capabilities: dict[str, dict[str, Any]] = {}
        if isinstance(raw_capabilities, Mapping):
            for key, value in raw_capabilities.items():
                if isinstance(value, Mapping):
                    entry = _json_safe(dict(value))
                    entry["backend_id"] = _text(entry.get("backend_id")) or _text(key)
                    entry["qualified"] = bool(entry.get("qualified"))
                    capabilities[_text(key)] = entry
                else:
                    capabilities[_text(key)] = {
                        "backend_id": _text(key),
                        "qualified": bool(value),
                    }
        with self._lock:
            self._sessions = loaded_sessions
            self.device_capabilities = capabilities
            current = payload.get("current_session_id")
            self.current_session_id = (
                str(current) if current is not None and str(current) in loaded_sessions else None
            )
            if self.current_session_id is None and loaded_sessions:
                self.current_session_id = sorted(
                    loaded_sessions.values(),
                    key=lambda session: (float(session.created_at or 0), session.session_id),
                )[-1].session_id
            changed = mark_orphaned and bool(loaded_sessions)
            result = [
                session.to_dict(now=now)
                for session in sorted(
                    loaded_sessions.values(),
                    key=lambda session: (float(session.created_at or 0), session.session_id),
                )
            ]
        if changed:
            # Persist the orphaned/expired markers so a second restart cannot
            # re-read a stale placement_verified state.
            self.save(now=now)
        return result

    restore = load

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        now: float | None = None,
        mark_orphaned: bool = True,
    ) -> "SessionStore":
        store = cls(path, restore=False)
        store.load(now=now, mark_orphaned=mark_orphaned)
        return store

    # -- session access / mutation ----------------------------------------

    def _resolve(self, session_id: str | None = None) -> CoordinatorSession:
        target = _text(session_id) or self.current_session_id
        if not target:
            raise KeyError("no current session")
        session = self._sessions.get(target)
        if session is None:
            raise KeyError(f"unknown session: {target}")
        return session

    def session(self, session_id: str | None = None) -> CoordinatorSession:
        with self._lock:
            return self._resolve(session_id)

    get_session_object = session

    def get_session(self, session_id: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            target = _text(session_id) or self.current_session_id
            if not target or target not in self._sessions:
                return None
            return self._sessions[target].to_dict()

    def current_session(self) -> dict[str, Any] | None:
        return self.get_session(self.current_session_id)

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                session.to_dict()
                for session in sorted(
                    self._sessions.values(),
                    key=lambda session: (float(session.created_at or 0), session.session_id),
                )
            ]

    def create_session(
        self,
        plan_id: str | None = None,
        plan: Mapping[str, Any] | None = None,
        *,
        planned_slots: Iterable[Mapping[str, Any]] | None = None,
        model: Any = None,
        runtime_config: Any = None,
        path_class: str | None = None,
        ttl_seconds: float | None = None,
        expires_at: float | None = None,
        created_at: float | None = None,
        session_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        if isinstance(plan_id, Mapping) and plan is None:
            plan = plan_id
            plan_id = None
        with self._lock:
            session = CoordinatorSession(
                plan_id=plan_id,
                plan=plan,
                planned_slots=planned_slots,
                model=model,
                runtime_config=runtime_config,
                path_class=path_class,
                ttl_seconds=ttl_seconds,
                expires_at=expires_at,
                created_at=created_at if created_at is not None else now,
                session_id=session_id,
            )
            self._sessions[session.session_id] = session
            self.current_session_id = session.session_id
            ts = _now(now)
            self._persist_if_path(now=ts)
            return session.to_dict(now=ts)

    def apply_health_observation(
        self,
        observation: Any,
        *,
        session_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._resolve(session_id)
            session.apply_health_observation(observation, now=now)
            self._persist_if_path(now=now)
            return session.to_dict(now=now)

    def apply_launch_evidence(
        self,
        evidence: Any,
        *,
        session_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._resolve(session_id)
            session.apply_launch_evidence(evidence, now=now)
            self._persist_if_path(now=now)
            return session.to_dict(now=now)

    def apply_actual_observation(
        self,
        observation: Any,
        *,
        session_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._resolve(session_id)
            session.apply_actual_observation(observation, now=now)
            self._persist_if_path(now=now)
            return session.to_dict(now=now)

    def apply_failure(
        self,
        reason: str = "failure",
        *,
        session_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._resolve(session_id)
            session.apply_failure(reason, now=now)
            self._persist_if_path(now=now)
            return session.to_dict(now=now)

    def apply_unload(
        self,
        reason: str = "unloaded",
        *,
        session_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._resolve(session_id)
            session.apply_unload(reason, now=now)
            self._persist_if_path(now=now)
            return session.to_dict(now=now)

    def apply_expiry(
        self,
        session_id: str | None = None,
        *,
        now: float | None = None,
        reason: str = "session expired",
        only_if_due: bool = False,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Apply session expiry.

        With ``session_id`` the named session is expired (unless
        ``only_if_due=True``) and its snapshot is returned.  Without
        ``session_id`` all due sessions are expired and a list of snapshots of
        transitioned sessions is returned.
        """
        with self._lock:
            if session_id is not None:
                session = self._resolve(session_id)
                changed = session.apply_expiry(
                    now=now,
                    reason=reason,
                    only_if_due=only_if_due,
                )
                if changed:
                    self._persist_if_path(now=now)
                return session.to_dict(now=now)
            expired: list[dict[str, Any]] = []
            for session in list(self._sessions.values()):
                if session.apply_expiry(now=now, reason=reason, only_if_due=True):
                    expired.append(session.to_dict(now=now))
            if expired:
                self._persist_if_path(now=now)
            return expired

    def expire_due(self, *, now: float | None = None) -> list[dict[str, Any]]:
        result = self.apply_expiry(now=now, only_if_due=True)
        return list(result) if isinstance(result, list) else []

    def revalidate(
        self,
        session_id: str | None = None,
        *,
        now: float | None = None,
        reason: str = "revalidation started",
    ) -> dict[str, Any]:
        with self._lock:
            session = self._resolve(session_id)
            session.revalidate(now=now, reason=reason)
            self._persist_if_path(now=now)
            return session.to_dict(now=now)

    # -- device capability qualification ----------------------------------

    def record_device_capability(
        self,
        backend_id: str,
        *,
        qualified: bool = True,
        capabilities: Mapping[str, Any] | None = None,
        evidence_ref: Any = None,
        source: str | None = None,
        reason: str | None = None,
        endpoint: str | None = None,
        observed_at: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        key = _text(backend_id)
        if not key:
            raise ValueError("backend_id is required")
        with self._lock:
            entry = dict(self.device_capabilities.get(key) or {})
            entry["backend_id"] = key
            entry["qualified"] = bool(qualified)
            if capabilities is not None:
                entry["capabilities"] = _json_safe(dict(capabilities))
            if evidence_ref is not None:
                entry["evidence_ref"] = _json_safe(evidence_ref)
            if source is not None:
                entry["source"] = str(source)
            if reason is not None:
                entry["reason"] = str(reason)
            if endpoint is not None:
                entry["endpoint"] = normalize_endpoint(endpoint) or None
            entry["observed_at"] = _now(
                observed_at if observed_at is not None else now
            )
            self.device_capabilities[key] = _json_safe(entry)
            self._persist_if_path(now=now)
            return _json_safe(dict(self.device_capabilities[key]))

    qualify_device = record_device_capability
    apply_device_capability = record_device_capability

    def revoke_device_capability(
        self,
        backend_id: str,
        *,
        reason: str = "capability revoked",
        now: float | None = None,
    ) -> dict[str, Any]:
        return self.record_device_capability(
            backend_id,
            qualified=False,
            reason=reason,
            now=now,
        )

    # -- qualification projection -----------------------------------------

    def qualification_projection(self, *, now: float | None = None) -> dict[str, Any]:
        with self._lock:
            return project_qualification(
                list(self._sessions.values()),
                current_session_id=self.current_session_id,
                device_capabilities=_json_safe(self.device_capabilities),
                now=now,
            )


CoordinatorSessionStore = SessionStore
RuntimeSessionStore = SessionStore


__all__ = [
    "ACTIVE_STATES",
    "CoordinatorSession",
    "CoordinatorSessionStore",
    "EVIDENCE_LAYERS",
    "EXPIRED",
    "FAILED",
    "HEALTH",
    "HEALTHY",
    "InvalidStateTransition",
    "LAUNCH",
    "LAUNCHING",
    "MATCH",
    "MISMATCH",
    "ORPHANED",
    "PLACEMENT",
    "PLACEMENT_VERIFIED",
    "PLANNED",
    "PlanValidationError",
    "RESTORE_ORPHAN_STATES",
    "RuntimeSessionError",
    "RuntimeSessionStore",
    "SCHEMA_VERSION",
    "SERVING_STATES",
    "SessionStore",
    "STATES",
    "STOPPED",
    "TERMINAL_STATES",
    "UNAVAILABLE",
    "UNOBSERVABLE",
    "VALIDATED",
    "build_launch_fingerprint",
    "classify_evidence_source",
    "configuration_identity",
    "configuration_key",
    "normalize_endpoint",
    "normalize_planned_slots",
    "project_qualification",
    "qualification_projection",
    "reconcile",
    "reconcile_evidence",
    "reconcile_placement",
    "validate_plan",
]
