"""Pure explicit stage state machine for model loading.

The coordinator historically exposed a single ``job.running`` boolean plus a
free-form ``message``.  This module defines a deterministic, side-effect free
lifecycle model that can be used to publish explicit load stages, bounded
timeouts, cancellation requests, and actionable failure metadata from the
server API without coupling the state machine to threads, subprocesses, or
network I/O.

All timestamps are supplied by an injectable clock so tests and callers can
reason about transitions deterministically.  Projections are JSON-serializable.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping

STAGE_QUEUED = "QUEUED"
STAGE_VALIDATING_MODEL = "VALIDATING_MODEL"
STAGE_CHECKING_RESOURCES = "CHECKING_RESOURCES"
STAGE_PLANNING_ALLOCATION = "PLANNING_ALLOCATION"
STAGE_CONNECTING_WORKERS = "CONNECTING_WORKERS"
STAGE_ALLOCATING_BUFFERS = "ALLOCATING_BUFFERS"
STAGE_TRANSFERRING_WEIGHTS = "TRANSFERRING_WEIGHTS"
STAGE_INITIALIZING_CONTEXT = "INITIALIZING_CONTEXT"
STAGE_VERIFYING_PLACEMENT = "VERIFYING_PLACEMENT"
STAGE_RUNNING_CANARY = "RUNNING_CANARY"
STAGE_READY = "READY"
STAGE_FAILED = "FAILED"
STAGE_CANCELLED = "CANCELLED"

STAGES: tuple[str, ...] = (
    STAGE_QUEUED,
    STAGE_VALIDATING_MODEL,
    STAGE_CHECKING_RESOURCES,
    STAGE_PLANNING_ALLOCATION,
    STAGE_CONNECTING_WORKERS,
    STAGE_ALLOCATING_BUFFERS,
    STAGE_TRANSFERRING_WEIGHTS,
    STAGE_INITIALIZING_CONTEXT,
    STAGE_VERIFYING_PLACEMENT,
    STAGE_RUNNING_CANARY,
    STAGE_READY,
    STAGE_FAILED,
    STAGE_CANCELLED,
)
STAGE_ORDER: dict[str, int] = {stage: index for index, stage in enumerate(STAGES)}
TERMINAL_STAGES: frozenset[str] = frozenset(
    {STAGE_READY, STAGE_FAILED, STAGE_CANCELLED}
)
ACTIVE_STAGES: tuple[str, ...] = tuple(
    stage for stage in STAGES if stage not in TERMINAL_STAGES
)

# Explicit canonical transitions.  Skipping ahead is intentionally opt-in via
# ``allow_skip=True`` so accidental stage jumps are rejected by default.
ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    STAGE_QUEUED: frozenset(
        {STAGE_VALIDATING_MODEL, STAGE_FAILED, STAGE_CANCELLED}
    ),
    STAGE_VALIDATING_MODEL: frozenset(
        {STAGE_CHECKING_RESOURCES, STAGE_FAILED, STAGE_CANCELLED}
    ),
    STAGE_CHECKING_RESOURCES: frozenset(
        {STAGE_PLANNING_ALLOCATION, STAGE_FAILED, STAGE_CANCELLED}
    ),
    STAGE_PLANNING_ALLOCATION: frozenset(
        {STAGE_CONNECTING_WORKERS, STAGE_FAILED, STAGE_CANCELLED}
    ),
    STAGE_CONNECTING_WORKERS: frozenset(
        {STAGE_ALLOCATING_BUFFERS, STAGE_FAILED, STAGE_CANCELLED}
    ),
    STAGE_ALLOCATING_BUFFERS: frozenset(
        {STAGE_TRANSFERRING_WEIGHTS, STAGE_FAILED, STAGE_CANCELLED}
    ),
    STAGE_TRANSFERRING_WEIGHTS: frozenset(
        {STAGE_INITIALIZING_CONTEXT, STAGE_FAILED, STAGE_CANCELLED}
    ),
    STAGE_INITIALIZING_CONTEXT: frozenset(
        {STAGE_VERIFYING_PLACEMENT, STAGE_FAILED, STAGE_CANCELLED}
    ),
    STAGE_VERIFYING_PLACEMENT: frozenset(
        {STAGE_RUNNING_CANARY, STAGE_FAILED, STAGE_CANCELLED}
    ),
    STAGE_RUNNING_CANARY: frozenset(
        {STAGE_READY, STAGE_FAILED, STAGE_CANCELLED}
    ),
    STAGE_READY: frozenset(),
    STAGE_FAILED: frozenset(),
    STAGE_CANCELLED: frozenset(),
}

DEFAULT_STAGE_TIMEOUTS: dict[str, float | None] = {
    STAGE_QUEUED: 30.0,
    STAGE_VALIDATING_MODEL: 120.0,
    STAGE_CHECKING_RESOURCES: 60.0,
    STAGE_PLANNING_ALLOCATION: 60.0,
    STAGE_CONNECTING_WORKERS: 120.0,
    STAGE_ALLOCATING_BUFFERS: 120.0,
    STAGE_TRANSFERRING_WEIGHTS: 600.0,
    STAGE_INITIALIZING_CONTEXT: 180.0,
    STAGE_VERIFYING_PLACEMENT: 120.0,
    STAGE_RUNNING_CANARY: 180.0,
    STAGE_READY: None,
    STAGE_FAILED: None,
    STAGE_CANCELLED: None,
}
DEFAULT_TOTAL_TIMEOUT_S = 900.0

FAILURE_HINTS: dict[str, str] = {
    "timeout": (
        "The load stage timed out after exceeding its timeout budget. Check "
        "worker reachability and coordinator logs, then retry or choose a smaller model."
    ),
    "model_validation": (
        "Verify the GGUF path, file integrity and metadata, then retry the load."
    ),
    "resources": (
        "Free memory on RPC workers or select a smaller quant/model, then retry."
    ),
    "allocation_plan": (
        "Check worker device evidence and placement inputs, then re-plan the load."
    ),
    "worker_connection": (
        "Check RPC worker reachability and handshake state in Diagnostics."
    ),
    "buffer_allocation": (
        "Reduce context size or free worker memory before retrying."
    ),
    "weight_transfer": (
        "Check model file availability, disk space and RPC transport errors."
    ),
    "context_init": (
        "Reduce context length or verify runtime flags and model compatibility."
    ),
    "placement_verification": (
        "Compare predicted and actual device placement and inspect the runtime log."
    ),
    "canary": (
        "Inspect llama-server logs and the health/canary probe before promoting."
    ),
    "cancelled": "The load was cancelled. Retry when the cluster is ready.",
    "load_failed": "Inspect the dispatch log and retry the load.",
}

FAILURE_CATEGORY_BY_STAGE: dict[str, str] = {
    STAGE_VALIDATING_MODEL: "model_validation",
    STAGE_CHECKING_RESOURCES: "resources",
    STAGE_PLANNING_ALLOCATION: "allocation_plan",
    STAGE_CONNECTING_WORKERS: "worker_connection",
    STAGE_ALLOCATING_BUFFERS: "buffer_allocation",
    STAGE_TRANSFERRING_WEIGHTS: "weight_transfer",
    STAGE_INITIALIZING_CONTEXT: "context_init",
    STAGE_VERIFYING_PLACEMENT: "placement_verification",
    STAGE_RUNNING_CANARY: "canary",
}

_STAGE_SYNONYMS: dict[str, str] = {
    "COMPLETED": STAGE_READY,
    "COMPLETE": STAGE_READY,
    "SUCCEEDED": STAGE_READY,
    "SUCCESS": STAGE_READY,
    "ERROR": STAGE_FAILED,
    "FAILURE": STAGE_FAILED,
    "CANCELED": STAGE_CANCELLED,
    "LOADING": STAGE_TRANSFERRING_WEIGHTS,
    "VERIFYING": STAGE_VERIFYING_PLACEMENT,
    "ALLOCATING": STAGE_ALLOCATING_BUFFERS,
    "CONNECTING": STAGE_CONNECTING_WORKERS,
    "PLANNING": STAGE_PLANNING_ALLOCATION,
    "VALIDATING": STAGE_VALIDATING_MODEL,
    "QUEUED": STAGE_QUEUED,
}

_STAGE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (STAGE_VALIDATING_MODEL, ("validat", "gguf", "integrity", "checksum")),
    (
        STAGE_CHECKING_RESOURCES,
        ("checking resource", "check resources", "memory check", "capacity check", "resource check"),
    ),
    (
        STAGE_PLANNING_ALLOCATION,
        ("planning allocation", "planning placement", "allocation plan", "schedule plan", "optimiz"),
    ),
    (
        STAGE_CONNECTING_WORKERS,
        ("connecting worker", "connect workers", "handshake", "rpc worker", "worker connect"),
    ),
    (STAGE_ALLOCATING_BUFFERS, ("allocating buffer", "buffer", "kv cache", "kv allocation")),
    (
        STAGE_TRANSFERRING_WEIGHTS,
        ("transferring weight", "transfer", "weight", "shard", "loading model", "load model"),
    ),
    (STAGE_INITIALIZING_CONTEXT, ("initializing context", "context init", "initialize context")),
    (STAGE_VERIFYING_PLACEMENT, ("verifying placement", "placement", "verif")),
    (STAGE_RUNNING_CANARY, ("running canary", "canary", "smoke test", "health check", "probe")),
)


class LifecycleError(ValueError):
    """Base error for invalid lifecycle operations."""


class InvalidTransitionError(LifecycleError):
    """Raised when a stage transition is not explicitly allowed."""


def normalize_stage(value: Any) -> str | None:
    """Return a canonical stage name, or ``None`` when unknown."""
    if value is None:
        return None
    text = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    if not text:
        return None
    text = _STAGE_SYNONYMS.get(text, text)
    return text if text in STAGE_ORDER else None


def stage_progress(stage: str) -> float | None:
    """Fractional progress for an active stage; terminal failed/cancelled is None."""
    stage = normalize_stage(stage) or ""
    if stage == STAGE_READY:
        return 1.0
    if stage in (STAGE_FAILED, STAGE_CANCELLED):
        return None
    if stage in ACTIVE_STAGES:
        if len(ACTIVE_STAGES) <= 1:
            return 0.0
        return round(STAGE_ORDER[stage] / (len(ACTIVE_STAGES) - 1), 4)
    return None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def failure_metadata(
    message: Any,
    *,
    category: str = "load_failed",
    stage: str | None = None,
    hint: str | None = None,
    retryable: bool = True,
    details: Mapping[str, Any] | None = None,
    code: str | None = None,
    at: float | None = None,
) -> dict[str, Any]:
    """Build JSON-serializable, actionable failure metadata."""
    category = str(category or "load_failed").strip() or "load_failed"
    canonical_stage = normalize_stage(stage) or stage
    resolved_hint = hint or FAILURE_HINTS.get(category, FAILURE_HINTS["load_failed"])
    return {
        "message": str(message or "Model load failed."),
        "category": category,
        "stage": canonical_stage,
        "failed_stage": canonical_stage,
        "hint": str(resolved_hint),
        "actionable": str(resolved_hint),
        "retryable": bool(retryable),
        "code": str(code) if code is not None else None,
        "details": _json_safe(dict(details)) if isinstance(details, Mapping) else None,
        "at": float(at) if at is not None else None,
    }


class LoadLifecycle:
    """Explicit model-load lifecycle state machine."""

    def __init__(
        self,
        *,
        model: str = "",
        load_id: str | None = None,
        started_at: float | None = None,
        clock: Callable[[], float] | None = None,
        stage_timeouts: Mapping[str, float | None] | None = None,
        total_timeout_s: float | None = DEFAULT_TOTAL_TIMEOUT_S,
    ) -> None:
        self._clock = clock or time.time
        now = float(started_at if started_at is not None else self._clock())
        self.model = str(model or "")
        self.load_id = str(load_id) if load_id is not None else None
        self.started_at = now
        self.updated_at = now
        self.stage_started_at = now
        self.finished_at: float | None = None
        self.stage = STAGE_QUEUED
        self.cancel_requested = False
        self.cancel_requested_at: float | None = None
        self.cancel_reason: str | None = None
        self.failure: dict[str, Any] | None = None
        self._stage_timeouts: dict[str, float | None] = dict(DEFAULT_STAGE_TIMEOUTS)
        for raw_stage, timeout in (stage_timeouts or {}).items():
            key = normalize_stage(raw_stage)
            if key is None:
                continue
            if timeout is None:
                self._stage_timeouts[key] = None
            else:
                value = float(timeout)
                self._stage_timeouts[key] = value if value > 0 else None
        self.total_timeout_s: float | None = (
            None
            if total_timeout_s is None
            else (float(total_timeout_s) if float(total_timeout_s) > 0 else None)
        )
        self.transitions: list[dict[str, Any]] = [
            {
                "from": None,
                "to": STAGE_QUEUED,
                "at": now,
                "elapsed_s": 0.0,
                "stage_elapsed_s": 0.0,
                "reason": "created",
            }
        ]

    def _now(self, now: float | None = None) -> float:
        return float(now if now is not None else self._clock())

    @property
    def is_terminal(self) -> bool:
        return self.stage in TERMINAL_STAGES

    @property
    def active(self) -> bool:
        return not self.is_terminal

    def elapsed_s(self, now: float | None = None) -> float:
        at = self._now(now)
        end = self.finished_at if self.finished_at is not None else at
        return max(0.0, end - self.started_at)

    def stage_elapsed_s(self, now: float | None = None) -> float:
        at = self._now(now)
        end = self.finished_at if self.finished_at is not None else at
        return max(0.0, end - self.stage_started_at)

    def allowed_transitions(
        self, *, allow_skip: bool = False
    ) -> tuple[str, ...]:
        if self.is_terminal:
            return ()
        allowed = set(ALLOWED_TRANSITIONS[self.stage])
        if allow_skip:
            allowed.update(
                stage
                for stage in STAGES
                if STAGE_ORDER[stage] > STAGE_ORDER[self.stage]
            )
        return tuple(stage for stage in STAGES if stage in allowed)

    def transition(
        self,
        stage: str,
        *,
        now: float | None = None,
        reason: str = "",
        allow_skip: bool = False,
        error: Any = None,
        failure: Mapping[str, Any] | None = None,
        category: str | None = None,
        hint: str | None = None,
        retryable: bool = True,
        details: Mapping[str, Any] | None = None,
        code: str | None = None,
    ) -> "LoadLifecycle":
        """Transition to ``stage``, recording timestamp and elapsed values."""
        target = normalize_stage(stage)
        if target is None:
            raise LifecycleError(f"unknown lifecycle stage: {stage!r}")
        if self.is_terminal:
            raise InvalidTransitionError(
                f"cannot transition from terminal stage {self.stage} to {target}"
            )
        if target == self.stage:
            raise InvalidTransitionError(
                f"lifecycle is already in stage {target}"
            )
        allowed = set(ALLOWED_TRANSITIONS[self.stage])
        if allow_skip:
            allowed.update(
                candidate
                for candidate in STAGES
                if STAGE_ORDER[candidate] > STAGE_ORDER[self.stage]
            )
        if target not in allowed:
            raise InvalidTransitionError(
                f"transition {self.stage} -> {target} is not allowed"
            )

        at = self._now(now)
        elapsed = max(0.0, at - self.started_at)
        previous_stage_elapsed = max(0.0, at - self.stage_started_at)
        record = {
            "from": self.stage,
            "to": target,
            "at": at,
            "elapsed_s": round(elapsed, 3),
            "stage_elapsed_s": round(previous_stage_elapsed, 3),
            "reason": str(reason or ""),
        }
        self.transitions.append(record)
        self.stage = target
        self.stage_started_at = at
        self.updated_at = at

        if target == STAGE_FAILED:
            payload = dict(failure) if isinstance(failure, Mapping) else {}
            message = (
                payload.get("message")
                or error
                or reason
                or "Model load failed."
            )
            resolved_category = str(
                payload.get("category")
                or category
                or FAILURE_CATEGORY_BY_STAGE.get(self._previous_stage(record), "load_failed")
            )
            self.failure = failure_metadata(
                message,
                category=resolved_category,
                stage=payload.get("stage") or self._previous_stage(record),
                hint=payload.get("hint") or hint,
                retryable=payload.get("retryable", retryable),
                details=payload.get("details") if isinstance(payload.get("details"), Mapping) else details,
                code=payload.get("code", code),
                at=payload.get("at", at),
            )
            self.finished_at = at
        elif target == STAGE_CANCELLED:
            if not self.cancel_requested:
                self.cancel_requested = True
                self.cancel_requested_at = at
                self.cancel_reason = str(reason or "cancelled")
            self.finished_at = at
        elif target == STAGE_READY:
            self.finished_at = at
        return self

    @staticmethod
    def _previous_stage(record: Mapping[str, Any]) -> str | None:
        return record.get("from") if isinstance(record, Mapping) else None

    def fail(
        self,
        message: Any,
        *,
        category: str | None = None,
        hint: str | None = None,
        retryable: bool = True,
        details: Mapping[str, Any] | None = None,
        code: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Transition to FAILED with actionable metadata; returns that metadata."""
        at = self._now(now)
        previous = self.stage
        resolved_category = (
            category
            or FAILURE_CATEGORY_BY_STAGE.get(previous, "load_failed")
        )
        metadata = failure_metadata(
            message,
            category=resolved_category,
            stage=previous,
            hint=hint,
            retryable=retryable,
            details=details,
            code=code,
            at=at,
        )
        self.transition(
            STAGE_FAILED,
            now=at,
            reason=str(message or "load failed"),
            failure=metadata,
            category=resolved_category,
            hint=hint,
            retryable=retryable,
            details=details,
            code=code,
        )
        return self.failure or metadata

    def _timeout_for(self, stage: str | None = None) -> float | None:
        target = normalize_stage(stage) or self.stage
        return self._stage_timeouts.get(target)

    def check_timeout(self, now: float | None = None) -> dict[str, Any] | None:
        """Return bounded-timeout metadata if the current stage has expired."""
        if self.is_terminal:
            return None
        at = self._now(now)
        elapsed = max(0.0, at - self.started_at)
        stage_elapsed = max(0.0, at - self.stage_started_at)
        stage_limit = self._timeout_for()
        if stage_limit is not None and stage_elapsed >= stage_limit:
            return {
                "kind": "stage",
                "stage": self.stage,
                "elapsed_s": round(stage_elapsed, 3),
                "timeout_s": stage_limit,
                "overall_elapsed_s": round(elapsed, 3),
                "at": at,
            }
        if self.total_timeout_s is not None and elapsed >= self.total_timeout_s:
            return {
                "kind": "total",
                "stage": self.stage,
                "elapsed_s": round(elapsed, 3),
                "timeout_s": self.total_timeout_s,
                "overall_elapsed_s": round(elapsed, 3),
                "at": at,
            }
        return None

    def timed_out(self, now: float | None = None) -> bool:
        return self.check_timeout(now) is not None

    def enforce_timeout(
        self,
        now: float | None = None,
        *,
        hint: str | None = None,
    ) -> dict[str, Any] | None:
        """Transition to FAILED when a bounded timeout has expired."""
        info = self.check_timeout(now)
        if info is None:
            return None
        if info["kind"] == "total":
            message = (
                f"Model load exceeded the total timeout of "
                f"{info['timeout_s']:g}s while in {info['stage']}."
            )
        else:
            message = (
                f"Stage {info['stage']} exceeded its timeout of "
                f"{info['timeout_s']:g}s."
            )
        metadata = failure_metadata(
            message,
            category="timeout",
            stage=info["stage"],
            hint=hint or FAILURE_HINTS["timeout"],
            retryable=True,
            details=info,
            at=info["at"],
        )
        self.transition(
            STAGE_FAILED,
            now=info["at"],
            reason=message,
            failure=metadata,
            category="timeout",
            hint=metadata["hint"],
            details=info,
        )
        return info

    def request_cancel(
        self,
        now: float | None = None,
        *,
        reason: str = "operator requested cancellation",
    ) -> bool:
        """Record a cancellation request without forcing the terminal stage."""
        if self.is_terminal:
            return False
        at = self._now(now)
        if not self.cancel_requested:
            self.cancel_requested = True
            self.cancel_requested_at = at
            self.cancel_reason = str(reason or "cancelled")
            self.updated_at = at
        elif reason:
            self.cancel_reason = str(reason)
        return True

    def acknowledge_cancel(
        self,
        now: float | None = None,
        *,
        reason: str | None = None,
    ) -> bool:
        """Complete a requested cancellation by transitioning to CANCELLED."""
        if self.is_terminal:
            return False
        at = self._now(now)
        if not self.cancel_requested:
            self.request_cancel(at, reason=reason or "cancelled")
        self.transition(
            STAGE_CANCELLED,
            now=at,
            reason=reason or self.cancel_reason or "cancelled",
        )
        return True

    def cancel(
        self,
        now: float | None = None,
        *,
        reason: str = "operator requested cancellation",
    ) -> bool:
        """Request and acknowledge cancellation in one call."""
        if self.is_terminal:
            return False
        at = self._now(now)
        self.request_cancel(at, reason=reason)
        return self.acknowledge_cancel(at, reason=reason)

    def projection(self, now: float | None = None) -> dict[str, Any]:
        """JSON-serializable snapshot of the lifecycle."""
        at = self._now(now)
        end = self.finished_at if self.finished_at is not None else at
        elapsed = max(0.0, end - self.started_at)
        stage_elapsed = max(0.0, end - self.stage_started_at)
        timeout_info = self.check_timeout(at)
        progress = stage_progress(self.stage)
        return _json_safe(
            {
                "load_id": self.load_id,
                "model": self.model,
                "stage": self.stage,
                "terminal": self.is_terminal,
                "active": self.active,
                "started_at": self.started_at,
                "updated_at": self.updated_at,
                "stage_started_at": self.stage_started_at,
                "finished_at": self.finished_at,
                "elapsed_s": round(elapsed, 3),
                "stage_elapsed_s": round(stage_elapsed, 3),
                "stage_timeout_s": self._timeout_for(),
                "total_timeout_s": self.total_timeout_s,
                "timeout": timeout_info,
                "timed_out": timeout_info is not None,
                "cancel_requested": self.cancel_requested,
                "cancel_requested_at": self.cancel_requested_at,
                "cancel_reason": self.cancel_reason,
                "failure": self.failure,
                "progress": progress,
                "progress_pct": None if progress is None else round(progress * 100, 1),
                "progress_percent": None if progress is None else round(progress * 100, 1),
                "transitions": [dict(item) for item in self.transitions],
            }
        )

    # Convenient aliases used by API payload builders.
    to_dict = projection
    project = projection

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"LoadLifecycle(model={self.model!r}, stage={self.stage!r}, "
            f"elapsed_s={self.elapsed_s():.2f})"
        )


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _first_text(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _stage_from_text(*values: Any) -> str | None:
    text = " ".join(
        str(value).strip().lower()
        for value in values
        if value is not None and str(value).strip()
    )
    if not text:
        return None
    for stage, keywords in _STAGE_KEYWORDS:
        if any(keyword in text for keyword in keywords):
            return stage
    return None


def _explicit_stage(*sources: Mapping[str, Any]) -> str | None:
    keys = (
        "stage",
        "lifecycle_stage",
        "phase",
        "load_stage",
    )
    for source in sources:
        if not source:
            continue
        for key in keys:
            candidate = normalize_stage(source.get(key))
            if candidate:
                return candidate
        nested = source.get("lifecycle")
        if isinstance(nested, Mapping):
            candidate = normalize_stage(nested.get("stage"))
            if candidate:
                return candidate
        for key in ("deployment", "status"):
            nested = source.get(key)
            if isinstance(nested, Mapping):
                candidate = normalize_stage(
                    nested.get("stage") or nested.get("phase")
                )
                if candidate:
                    return candidate
    return None


def _parse_timestamp(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if number <= 0:
            return None
        return number / 1000.0 if number > 1e12 else number
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return number / 1000.0 if number > 1e12 else number


def _elapsed_from_sources(
    sources: Iterable[Mapping[str, Any]],
    *,
    now: float,
) -> float | None:
    for source in sources:
        if not source:
            continue
        for key in ("elapsed_s", "elapsed_seconds", "duration_s", "load_elapsed_s"):
            if source.get(key) is None:
                continue
            try:
                value = float(source[key])
            except (TypeError, ValueError):
                continue
            if value >= 0:
                return round(value, 3)
        started = _parse_timestamp(
            source.get("started_at") or source.get("stage_started_at")
        )
        if started is not None:
            return round(max(0.0, now - started), 3)
    return None


def infer_stage(
    job: Mapping[str, Any] | None = None,
    llama: Mapping[str, Any] | None = None,
    status: Mapping[str, Any] | None = None,
) -> str | None:
    """Infer a lifecycle stage from existing job/status/llama fields.

    Explicit stage/phase fields win.  Otherwise the helper recognises
    cancellations, failures, active load jobs with descriptive messages, and
    running llama deployments.  Returns ``None`` when no load signal exists.
    """
    status_map = _mapping(status)
    job_map = _mapping(job) or _mapping(status_map.get("job"))
    llama_map = _mapping(llama) or _mapping(status_map.get("llama"))
    deployment = _mapping(llama_map.get("deployment"))
    lifecycle = _mapping(status_map.get("lifecycle")) or _mapping(job_map.get("lifecycle"))

    explicit = _explicit_stage(job_map, status_map, llama_map, deployment, lifecycle)
    if explicit:
        return explicit

    job_running = job_map.get("running") is True or status_map.get("running") is True
    job_action = str(job_map.get("action") or status_map.get("action") or "").lower()
    job_message = _first_text(
        job_map.get("message"),
        job_map.get("error"),
        status_map.get("message"),
    )
    job_failed = (
        job_map.get("ok") is False
        or status_map.get("ok") is False
        or bool(job_map.get("error"))
    )
    cancel_requested = (
        job_map.get("cancelled") is True
        or job_map.get("cancel_requested") is True
        or status_map.get("cancelled") is True
        or status_map.get("cancel_requested") is True
        or bool(lifecycle.get("cancel_requested"))
    )
    message_lower = " ".join(
        str(value).lower()
        for value in (
            job_message,
            job_map.get("phase"),
            job_map.get("step"),
            status_map.get("phase"),
            status_map.get("step"),
            llama_map.get("message"),
            deployment.get("phase"),
            deployment.get("step"),
            deployment.get("message"),
        )
        if value is not None
    )
    cancel_message = "cancel" in message_lower
    llama_running = llama_map.get("running")
    deploy_state = str(deployment.get("state") or "").upper()

    if cancel_requested and not job_running and llama_running is not True:
        return STAGE_CANCELLED
    if cancel_message and not job_running and not llama_running:
        return STAGE_CANCELLED

    if job_running:
        inferred = _stage_from_text(message_lower)
        if inferred:
            return inferred
        if job_action in ("llama_unload", "unload"):
            return STAGE_INITIALIZING_CONTEXT
        return STAGE_QUEUED

    if job_failed and job_action not in ("llama_unload", "unload"):
        return STAGE_FAILED
    if job_failed and not job_action:
        return STAGE_FAILED

    llama_error = _first_text(llama_map.get("error"), deployment.get("last_error"))
    if deploy_state == "FAILED" or (llama_error and llama_running is not True):
        if job_action not in ("llama_unload", "unload"):
            return STAGE_FAILED

    if llama_running is True:
        unhealthy = (
            llama_map.get("healthy") is False
            or llama_map.get("ready") is False
            or llama_map.get("orphan") is True
        )
        if unhealthy or deploy_state == "DEGRADED":
            return STAGE_VERIFYING_PLACEMENT
        actual = _mapping(llama_map.get("actual"))
        placement = _mapping(llama_map.get("placement"))
        verification = _first_text(
            llama_map.get("placement_verification"),
            actual.get("verification"),
            placement.get("verification"),
        ).lower()
        if (
            verification == "runtime_verified"
            or llama_map.get("placement_match") is True
        ):
            return STAGE_READY
        if verification == "runtime_mismatch" or llama_map.get("placement_match") is False:
            return STAGE_FAILED
        inferred = _stage_from_text(message_lower)
        return inferred or STAGE_RUNNING_CANARY

    if llama_running is False:
        if job_map.get("ok") is True and job_action in ("llama_load", "load"):
            return STAGE_READY
        return None

    if job_map.get("ok") is True and job_action in ("llama_load", "load"):
        return STAGE_READY
    if job_action in ("llama_load", "load") and not job_running:
        return None
    return None


def _first_timestamp_value(
    sources: Iterable[Mapping[str, Any]], keys: tuple[str, ...]
) -> float | None:
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        for key in keys:
            if key not in source or source.get(key) is None:
                continue
            parsed = _parse_timestamp(source.get(key))
            if parsed is not None:
                return parsed
    return None


def _first_numeric_value(
    sources: Iterable[Mapping[str, Any]],
    keys: tuple[str, ...],
    *,
    minimum: float | None = None,
) -> float | None:
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        for key in keys:
            value = source.get(key)
            if value is None or isinstance(value, bool):
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if numeric != numeric:  # NaN
                continue
            if minimum is not None and numeric < minimum:
                continue
            return numeric
    return None


def _first_present(
    sources: Iterable[Mapping[str, Any]], keys: tuple[str, ...]
) -> tuple[bool, Any]:
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        for key in keys:
            if key in source:
                return True, source.get(key)
    return False, None


def _timeout_value(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric != numeric or numeric <= 0:
        return None
    return numeric


def _extract_canary(
    sources: Iterable[Mapping[str, Any]],
) -> dict[str, Any] | None:
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        raw = source.get("canary")
        if isinstance(raw, Mapping):
            return dict(_json_safe(dict(raw)))
        if isinstance(raw, bool):
            return {"ok": raw}
    flat: dict[str, Any] = {}
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        for name in (
            "ok",
            "model",
            "latency_ms",
            "completion_tokens",
            "detail",
            "error",
            "http_status",
            "reason",
        ):
            key = f"canary_{name}"
            if name not in flat and source.get(key) is not None:
                flat[name] = source.get(key)
    return dict(_json_safe(flat)) if flat else None


def _nested_layers_from_containers(
    containers: Iterable[Mapping[str, Any]],
) -> Any:
    for container in containers:
        if not isinstance(container, Mapping):
            continue
        for nested_key in ("actual", "placement", "predicted"):
            nested = container.get(nested_key)
            if not isinstance(nested, Mapping):
                continue
            for key in ("loaded_layers", "layers_loaded", "layers"):
                if nested.get(key) is not None:
                    return nested.get(key)
            devices = nested.get("devices")
            if isinstance(devices, list) and devices:
                total = 0
                valid = True
                for device in devices:
                    if not isinstance(device, Mapping) or device.get("layers") is None:
                        valid = False
                        break
                    try:
                        total += int(float(device.get("layers")))
                    except (TypeError, ValueError):
                        valid = False
                        break
                if valid and total > 0:
                    return total
            if nested.get("n_layers") is not None:
                try:
                    return int(nested.get("n_layers"))
                except (TypeError, ValueError):
                    pass
    return None


def _extract_layers(
    sources: list[Mapping[str, Any]],
) -> tuple[Any, Any]:
    loaded: Any = None
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        for key in ("loaded_layers", "layers_loaded"):
            if source.get(key) is not None:
                loaded = source.get(key)
                break
        if loaded is not None:
            break
    layers: Any = None
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        if source.get("layers") is not None:
            layers = source.get("layers")
            break
    if layers is None and loaded is None:
        nested = _nested_layers_from_containers(sources)
        if nested is not None:
            layers = nested
            loaded = nested
    elif layers is None:
        layers = loaded
    elif loaded is None:
        loaded = layers
    return layers, loaded


def infer_progress(
    job: Mapping[str, Any] | None = None,
    llama: Mapping[str, Any] | None = None,
    status: Mapping[str, Any] | None = None,
    *,
    now: float | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Return a JSON-serializable progress projection inferred from state fields."""
    status_map = _mapping(status)
    job_map = _mapping(job) or _mapping(status_map.get("job"))
    llama_map = _mapping(llama) or _mapping(status_map.get("llama"))
    lifecycle = _mapping(status_map.get("lifecycle")) or _mapping(job_map.get("lifecycle"))
    deployment = _mapping(llama_map.get("deployment")) or _mapping(
        status_map.get("deployment")
    )
    sources = [job_map, lifecycle, llama_map, status_map, deployment]
    stage = infer_stage(job_map, llama_map, status_map)
    at = float(now if now is not None else (clock or time.time)())
    elapsed = _elapsed_from_sources(sources, now=at)

    failure: dict[str, Any] | None = None
    failure_source: Mapping[str, Any] | None = None
    for source in sources:
        candidate = source.get("failure") if isinstance(source, Mapping) else None
        if isinstance(candidate, Mapping) and candidate:
            failure_source = candidate
            failure = dict(_json_safe(dict(candidate)))
            break

    error = None
    hint = None
    if stage == STAGE_FAILED:
        error = _first_text(
            job_map.get("error"),
            job_map.get("message") if job_map.get("ok") is False else "",
            llama_map.get("error"),
            deployment.get("last_error"),
            failure_source.get("message") if failure_source else "",
        ) or "Model load failed."
        if failure_source:
            hint = _first_text(
                failure_source.get("hint"), failure_source.get("actionable")
            ) or None
        hint = hint or _first_text(
            job_map.get("hint"),
            job_map.get("actionable"),
            lifecycle.get("hint"),
        ) or FAILURE_HINTS["load_failed"]
        if failure is None:
            failure = failure_metadata(error, hint=hint, at=at)
        else:
            if not failure.get("message"):
                failure["message"] = error
            if not failure.get("hint"):
                failure["hint"] = hint
            if not failure.get("actionable"):
                failure["actionable"] = failure.get("hint") or hint
    elif hint is None:
        hint = _first_text(
            job_map.get("hint"),
            job_map.get("actionable"),
            lifecycle.get("hint"),
            failure_source.get("hint") if failure_source else "",
            failure_source.get("actionable") if failure_source else "",
        ) or None

    progress = stage_progress(stage) if stage else None
    raw_job_progress = job_map.get("progress")
    raw_lifecycle_progress = lifecycle.get("progress")
    if raw_job_progress is not None:
        try:
            numeric = float(raw_job_progress)
        except (TypeError, ValueError):
            numeric = None
        if numeric is not None:
            unit = str(job_map.get("progress_unit") or "").strip().lower()
            if unit == "ratio" and 0 <= numeric <= 1:
                progress = round(numeric, 4)
            elif 0 <= numeric <= 100:
                progress = round(numeric / 100.0, 4)
    elif raw_lifecycle_progress is not None:
        try:
            numeric = float(raw_lifecycle_progress)
        except (TypeError, ValueError):
            numeric = None
        if numeric is not None:
            if 0 <= numeric <= 1:
                progress = round(numeric, 4)
            elif 0 <= numeric <= 100:
                progress = round(numeric / 100.0, 4)
    else:
        raw_other_progress = _first_numeric_value(
            (llama_map, status_map, deployment),
            ("progress", "progress_ratio"),
            minimum=0,
        )
        if raw_other_progress is not None:
            if raw_other_progress <= 1:
                progress = round(raw_other_progress, 4)
            elif raw_other_progress <= 100:
                progress = round(raw_other_progress / 100.0, 4)
    progress_pct = None if progress is None else round(progress * 100, 1)

    cancel_requested = bool(
        job_map.get("cancelled") is True
        or job_map.get("cancel_requested") is True
        or status_map.get("cancelled") is True
        or status_map.get("cancel_requested") is True
        or lifecycle.get("cancel_requested")
    )
    cancel_requested_at = _first_timestamp_value(
        sources, ("cancel_requested_at",)
    )
    cancel_reason = _first_text(
        lifecycle.get("cancel_reason"),
        job_map.get("cancel_reason"),
        status_map.get("cancel_reason"),
        llama_map.get("cancel_reason"),
    ) or None

    started_at = _first_timestamp_value(sources, ("started_at",))
    if started_at is None and elapsed is not None:
        started_at = round(max(0.0, at - elapsed), 3)
    stage_started_at = _first_timestamp_value(sources, ("stage_started_at",))
    if stage_started_at is None:
        stage_started_at = started_at
    updated_at = _first_timestamp_value(sources, ("updated_at",))
    if updated_at is None:
        updated_at = at
    finished_at = _first_timestamp_value(sources, ("finished_at",))
    terminal = stage in TERMINAL_STAGES if stage else False

    stage_elapsed_s = _first_numeric_value(
        sources,
        ("stage_elapsed_s", "stage_elapsed_seconds"),
        minimum=0,
    )
    if stage_elapsed_s is None and stage_started_at is not None:
        end = finished_at if terminal and finished_at is not None else at
        stage_elapsed_s = round(max(0.0, end - stage_started_at), 3)
    elif stage_elapsed_s is None and elapsed is not None:
        stage_elapsed_s = elapsed

    found_stage_timeout, raw_stage_timeout = _first_present(
        sources, ("stage_timeout_s", "stage_timeout")
    )
    if found_stage_timeout:
        stage_timeout_s = _timeout_value(raw_stage_timeout)
    else:
        stage_timeout_s = DEFAULT_STAGE_TIMEOUTS.get(stage) if stage else None
    found_total_timeout, raw_total_timeout = _first_present(
        sources, ("total_timeout_s", "total_timeout")
    )
    if found_total_timeout:
        total_timeout_s = _timeout_value(raw_total_timeout)
    else:
        total_timeout_s = DEFAULT_TOTAL_TIMEOUT_S

    timeout_info = None
    active = stage in ACTIVE_STAGES if stage else False
    if active:
        if (
            stage_timeout_s is not None
            and stage_elapsed_s is not None
            and stage_elapsed_s >= stage_timeout_s
        ):
            timeout_info = {
                "kind": "stage",
                "stage": stage,
                "elapsed_s": stage_elapsed_s,
                "timeout_s": stage_timeout_s,
                "overall_elapsed_s": elapsed if elapsed is not None else stage_elapsed_s,
                "at": at,
            }
        elif (
            total_timeout_s is not None
            and elapsed is not None
            and elapsed >= total_timeout_s
        ):
            timeout_info = {
                "kind": "total",
                "stage": stage,
                "elapsed_s": elapsed,
                "timeout_s": total_timeout_s,
                "overall_elapsed_s": elapsed,
                "at": at,
            }
        if timeout_info is None:
            for source in sources:
                candidate = source.get("timeout") if isinstance(source, Mapping) else None
                if isinstance(candidate, Mapping):
                    timeout_info = dict(_json_safe(dict(candidate)))
                    break
    timed_out = bool(timeout_info is not None)
    if not timed_out and active:
        timed_out = any(
            source.get("timed_out") is True
            for source in sources
            if isinstance(source, Mapping)
        )

    canary = _extract_canary(sources)
    layers, loaded_layers = _extract_layers(sources)
    canary_ok = canary.get("ok") if isinstance(canary, Mapping) else None
    canary_model = canary.get("model") if isinstance(canary, Mapping) else None
    canary_latency_ms = (
        canary.get("latency_ms") if isinstance(canary, Mapping) else None
    )
    canary_completion_tokens = (
        canary.get("completion_tokens") if isinstance(canary, Mapping) else None
    )
    canary_detail = canary.get("detail") if isinstance(canary, Mapping) else None
    canary_error = canary.get("error") if isinstance(canary, Mapping) else None
    canary_http_status = (
        canary.get("http_status") if isinstance(canary, Mapping) else None
    )

    model = _first_text(
        job_map.get("model"),
        llama_map.get("model"),
        _mapping(llama_map.get("model_info")).get("name"),
        lifecycle.get("model"),
    )
    return _json_safe(
        {
            "stage": stage,
            "active": active,
            "terminal": terminal,
            "started_at": started_at,
            "stage_started_at": stage_started_at,
            "updated_at": updated_at,
            "finished_at": finished_at,
            "elapsed_s": elapsed,
            "stage_elapsed_s": stage_elapsed_s,
            "stage_timeout_s": stage_timeout_s,
            "total_timeout_s": total_timeout_s,
            "timeout": timeout_info,
            "timed_out": timed_out,
            "progress": progress,
            "progress_pct": progress_pct,
            "progress_percent": progress_pct,
            "model": model or None,
            "error": error,
            "hint": hint,
            "failure": failure,
            "canary": canary,
            "canary_ok": canary_ok,
            "canary_model": canary_model,
            "canary_latency_ms": canary_latency_ms,
            "canary_completion_tokens": canary_completion_tokens,
            "canary_detail": canary_detail,
            "canary_error": canary_error,
            "canary_http_status": canary_http_status,
            "layers": layers,
            "loaded_layers": loaded_layers,
            "cancel_requested": cancel_requested,
            "cancel_requested_at": cancel_requested_at,
            "cancel_reason": cancel_reason,
            "source": "inferred" if stage else "idle",
            "at": at,
        }
    )


__all__ = [
    "ACTIVE_STAGES",
    "ALLOWED_TRANSITIONS",
    "DEFAULT_STAGE_TIMEOUTS",
    "DEFAULT_TOTAL_TIMEOUT_S",
    "FAILURE_CATEGORY_BY_STAGE",
    "FAILURE_HINTS",
    "InvalidTransitionError",
    "LifecycleError",
    "LoadLifecycle",
    "STAGES",
    "STAGE_ALLOCATING_BUFFERS",
    "STAGE_CANCELLED",
    "STAGE_CHECKING_RESOURCES",
    "STAGE_CONNECTING_WORKERS",
    "STAGE_FAILED",
    "STAGE_INITIALIZING_CONTEXT",
    "STAGE_ORDER",
    "STAGE_PLANNING_ALLOCATION",
    "STAGE_QUEUED",
    "STAGE_READY",
    "STAGE_RUNNING_CANARY",
    "STAGE_TRANSFERRING_WEIGHTS",
    "STAGE_VALIDATING_MODEL",
    "STAGE_VERIFYING_PLACEMENT",
    "TERMINAL_STAGES",
    "failure_metadata",
    "infer_progress",
    "infer_stage",
    "normalize_stage",
    "stage_progress",
]
