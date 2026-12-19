#!/usr/bin/env python3
"""Transport-independent worker registration and telemetry registry.

The registry is intentionally separate from inference membership. Registration
and heartbeats describe availability only. Promotion to an inference member
continues to require the existing worker_states qualification ladder.
"""

from __future__ import annotations

import json
import math
import os
import hashlib
import hmac
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping

from device_inventory import TelemetrySample, validate_telemetry_sample


SCHEMA_VERSION = 1
DEFAULT_HEARTBEAT_TTL_S = 30.0
MAX_FUTURE_SKEW_S = 30.0


def _text(value: Any) -> str:
    return str(value or "").strip()


def _endpoint(value: Any) -> str | None:
    text = _text(value)
    if not text or ":" not in text:
        return None
    host, _, port = text.rpartition(":")
    if not host or not port.isdigit() or not 1 <= int(port) <= 65535:
        return None
    return text


def _now() -> float:
    return time.time()


def _finite_timestamp(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _client_observed_at(
    value: Any,
    *,
    received_at: float,
    label: str = "observed_at",
) -> float:
    """Normalize a client timestamp without trusting clearly invalid/future data.

    Missing timestamps default to server receipt time.  Old timestamps are kept
    (existing tests and delayed uploads use them) but non-numeric, non-finite,
    negative or more-than-skew future timestamps fail closed with ValueError.
    """
    if value is None:
        return received_at
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    observed = float(value)
    if not math.isfinite(observed):
        raise ValueError(f"{label} must be finite")
    if observed < 0:
        raise ValueError(f"{label} must be non-negative")
    if observed > received_at + MAX_FUTURE_SKEW_S:
        raise ValueError(f"{label} is future-dated")
    return observed


class WorkerRegistry:
    """Thread-safe registry with optional atomic JSON persistence."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        heartbeat_ttl_s: float = DEFAULT_HEARTBEAT_TTL_S,
        metrics_ttl_s: float | None = None,
    ) -> None:
        if isinstance(heartbeat_ttl_s, bool) or not isinstance(heartbeat_ttl_s, (int, float)):
            raise ValueError("heartbeat_ttl_s must be positive")
        if heartbeat_ttl_s <= 0 or not math.isfinite(float(heartbeat_ttl_s)):
            raise ValueError("heartbeat_ttl_s must be positive")
        if metrics_ttl_s is not None:
            if isinstance(metrics_ttl_s, bool) or not isinstance(metrics_ttl_s, (int, float)):
                raise ValueError("metrics_ttl_s must be positive")
            if metrics_ttl_s <= 0 or not math.isfinite(float(metrics_ttl_s)):
                raise ValueError("metrics_ttl_s must be positive")
        self.path = Path(path) if path else None
        self.heartbeat_ttl_s = float(heartbeat_ttl_s)
        self.metrics_ttl_s = (
            self.heartbeat_ttl_s if metrics_ttl_s is None else float(metrics_ttl_s)
        )
        self._lock = threading.RLock()
        self._workers: dict[str, dict[str, Any]] = {}
        if self.path:
            self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return
        rows = payload.get("workers") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return
        with self._lock:
            for row in rows:
                if isinstance(row, dict) and _text(row.get("device_id")):
                    self._workers[_text(row["device_id"])] = dict(row)

    def _persist(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": SCHEMA_VERSION, "workers": list(self._workers.values())}
        fd, temp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=str(self.path.parent), text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self.path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    @staticmethod
    def _canonical_timestamp_sample(
        device_id: str,
        *,
        metric: str,
        value: Any,
        observed_at: float,
        received_at: float,
        ttl_s: float,
    ) -> TelemetrySample:
        return TelemetrySample(
            sample_id=f"{device_id}:{metric}:{received_at}",
            device_id=device_id,
            metric=metric,
            value=value,
            unit="state",
            method="worker_reported",
            source="worker_registry",
            observed_at=observed_at,
            received_at=received_at,
            expires_at=max(observed_at, received_at) + float(ttl_s),
            quality="measured",
        )

    def _validate_heartbeat_timestamp(
        self,
        device_id: str,
        observed_at: float,
        received_at: float,
    ) -> float:
        try:
            sample = self._canonical_timestamp_sample(
                device_id,
                metric="heartbeat",
                value=1.0,
                observed_at=observed_at,
                received_at=received_at,
                ttl_s=self.heartbeat_ttl_s,
            )
            validate_telemetry_sample(
                sample,
                now=received_at,
                max_future_skew_s=MAX_FUTURE_SKEW_S,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid heartbeat observed_at: {exc}") from exc
        return observed_at

    def _validate_metrics_mapping(
        self,
        device_id: str,
        values: Mapping[str, Any],
        *,
        observed_at: float,
        received_at: float,
    ) -> dict[str, Any]:
        validated: dict[str, Any] = {}
        expires_at = max(observed_at, received_at) + self.metrics_ttl_s
        for raw_key, raw_value in values.items():
            metric = _text(raw_key)
            if not metric:
                raise ValueError("metric name is required")
            try:
                sample = TelemetrySample(
                    sample_id=f"{device_id}:{metric}:{received_at}",
                    device_id=device_id,
                    metric=metric,
                    value=raw_value,
                    unit="unknown",
                    method="worker_reported",
                    source="worker_registry",
                    observed_at=observed_at,
                    received_at=received_at,
                    expires_at=expires_at,
                    quality="measured",
                )
                validate_telemetry_sample(
                    sample,
                    now=received_at,
                    max_future_skew_s=MAX_FUTURE_SKEW_S,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid metric {metric!r}: {exc}") from exc
            # Keep the original JSON scalar/value while storing the validated set.
            validated[metric] = raw_value
        return validated

    def _metrics_are_stale(self, row: Mapping[str, Any], current: float) -> bool:
        """Return True unless stored telemetry is present and fresh at server time."""
        metrics = row.get("metrics")
        if not isinstance(metrics, Mapping) or not metrics:
            return True
        observed = _finite_timestamp(row.get("metrics_observed_at"))
        if observed is None or observed < 0:
            return True
        received_raw = row.get("metrics_received_at")
        if received_raw is None:
            # Legacy rows persisted before server receive timestamps existed.
            received = observed
        else:
            received = _finite_timestamp(received_raw)
            if received is None or received < 0:
                return True
        if observed > current + MAX_FUTURE_SKEW_S:
            return True
        ttl = self.metrics_ttl_s
        if current - observed > ttl:
            return True
        if current - received > ttl:
            return True
        return False

    def register(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        device_id = _text(payload.get("device_id") or payload.get("id"))
        if not device_id:
            raise ValueError("device_id is required")
        platform = _text(payload.get("platform")) or "unknown"
        endpoints = payload.get("endpoints") if isinstance(payload.get("endpoints"), Mapping) else {}
        lan = _endpoint(endpoints.get("lan") or payload.get("lan_endpoint"))
        tailscale = _endpoint(endpoints.get("tailscale") or payload.get("tailscale_endpoint"))
        rpc = _endpoint(payload.get("rpc_endpoint"))
        if not any((lan, tailscale, rpc)):
            raise ValueError("at least one valid endpoint is required")
        now = _now()
        supplied_token = _text(payload.get("registration_token"))
        with self._lock:
            previous = self._workers.get(device_id, {})
            previous_hash = _text(previous.get("token_hash"))
            if previous_hash and not self._token_matches(previous_hash, supplied_token):
                raise PermissionError("registration token is invalid")
            issued_token = supplied_token or secrets.token_urlsafe(24)
            row = {
                **previous,
                "device_id": device_id,
                "platform": platform,
                "name": _text(payload.get("name")) or previous.get("name") or device_id,
                "endpoints": {
                    "lan": lan or previous.get("endpoints", {}).get("lan"),
                    "tailscale": tailscale or previous.get("endpoints", {}).get("tailscale"),
                    "rpc": rpc or previous.get("endpoints", {}).get("rpc"),
                },
                "capabilities": dict(payload.get("capabilities") or previous.get("capabilities") or {}),
                "registered_at": previous.get("registered_at") or now,
                "last_heartbeat_at": now,
                "agent_state": "registered",
                "stale": False,
                "metrics_stale": self._metrics_are_stale(previous, now),
                "token_hash": self._hash_token(issued_token),
            }
            self._workers[device_id] = row
            self._persist()
            response = dict(row)
            response["registration_token"] = issued_token
            response.pop("token_hash", None)
            return response

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    @classmethod
    def _token_matches(cls, token_hash: str, token: str) -> bool:
        if not token:
            return False
        return hmac.compare_digest(token_hash, cls._hash_token(token))

    def authenticate(self, device_id: str, token: str) -> bool:
        with self._lock:
            row = self._workers.get(_text(device_id))
            return bool(row and self._token_matches(_text(row.get("token_hash")), token))

    def heartbeat(self, device_id: str, *, token: str, observed_at: float | None = None, state: str = "ready") -> dict[str, Any]:
        key = _text(device_id)
        received_at = _now()
        with self._lock:
            row = self._workers.get(key)
            if row is None:
                raise KeyError(key)
            if not self._token_matches(_text(row.get("token_hash")), token):
                raise PermissionError("registration token is invalid")
            observed = _client_observed_at(observed_at, received_at=received_at)
            observed = self._validate_heartbeat_timestamp(key, observed, received_at)
            row["last_heartbeat_at"] = observed
            row["agent_state"] = _text(state) or "ready"
            row["stale"] = False
            # A heartbeat proves availability, never telemetry freshness.
            row["metrics_stale"] = self._metrics_are_stale(row, received_at)
            self._persist()
            response = dict(row)
            response.pop("token_hash", None)
            return response

    def metrics(self, device_id: str, values: Mapping[str, Any], *, token: str, observed_at: float | None = None) -> dict[str, Any]:
        key = _text(device_id)
        if not isinstance(values, Mapping):
            raise ValueError("metrics must be an object")
        received_at = _now()
        with self._lock:
            row = self._workers.get(key)
            if row is None:
                raise KeyError(key)
            if not self._token_matches(_text(row.get("token_hash")), token):
                raise PermissionError("registration token is invalid")
            observed = _client_observed_at(observed_at, received_at=received_at)
            validated = self._validate_metrics_mapping(
                key,
                values,
                observed_at=observed,
                received_at=received_at,
            )
            row["metrics"] = validated
            row["metrics_observed_at"] = observed
            row["metrics_received_at"] = received_at
            row["metrics_stale"] = self._metrics_are_stale(row, received_at)
            self._persist()
            response = dict(row)
            response.pop("token_hash", None)
            return response

    def unregister(self, device_id: str, *, token: str) -> dict[str, Any]:
        key = _text(device_id)
        with self._lock:
            row = self._workers.get(key)
            if row is None:
                raise KeyError(key)
            if not self._token_matches(_text(row.get("token_hash")), token):
                raise PermissionError("registration token is invalid")
            row["agent_state"] = "offline"
            row["stale"] = True
            self._persist()
            response = dict(row)
            response.pop("token_hash", None)
            return response

    def expire_stale(self, *, now: float | None = None) -> list[dict[str, Any]]:
        current = float(now if now is not None else _now())
        expired: list[dict[str, Any]] = []
        changed = False
        with self._lock:
            for row in self._workers.values():
                metrics_stale = self._metrics_are_stale(row, current)
                if row.get("metrics_stale") is not metrics_stale:
                    row["metrics_stale"] = metrics_stale
                    changed = True
                last = _finite_timestamp(row.get("last_heartbeat_at"))
                stale = last is None or current - last > self.heartbeat_ttl_s
                if stale and not row.get("stale"):
                    row["stale"] = True
                    row["agent_state"] = "stale"
                    expired.append(dict(row))
                    changed = True
            if expired or changed:
                self._persist()
        return expired

    def snapshot(self, *, now: float | None = None) -> list[dict[str, Any]]:
        current = float(now if now is not None else _now())
        with self._lock:
            rows = []
            for row in self._workers.values():
                public = dict(row)
                has_credential = bool(_text(row.get("token_hash")))
                public.pop("token_hash", None)
                public["authenticated"] = has_credential
                public["binding"] = "registration_token" if has_credential else None
                public["metrics_stale"] = self._metrics_are_stale(public, current)
                rows.append(public)
            return rows
