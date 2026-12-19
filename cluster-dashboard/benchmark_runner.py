#!/usr/bin/env python3
"""Thread-safe live benchmark engine for the loaded llama.cpp endpoint.

The runner is intentionally decoupled from the HTTP server so routes can wire
``start`` / ``status`` / ``cancel`` / ``history`` without blocking a request
thread.  Measurements are only persisted when runtime placement evidence is
verified (``placement_verification == "runtime_verified"`` and
``placement_match is True``) and the model/config fingerprint matches the
loaded runtime.  Unknown metrics stay ``None`` — never invented.
"""

from __future__ import annotations

import copy
import json
import math
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import benchmark_db
import schedule_profiles

STATES: tuple[str, ...] = ("idle", "running", "completed", "failed", "cancelled")
MAX_TIMEOUT_S = 600.0
DEFAULT_TIMEOUT_S = 120.0
ALLOWED_ENDPOINTS: tuple[str, ...] = ("/v1/chat/completions", "/completion")


class PlacementVerificationError(ValueError):
    """Raised when a measurement is refused because evidence is unverified."""

    def __init__(self, reasons: Iterable[str]) -> None:
        self.reasons = [str(reason) for reason in reasons] or ["unknown refusal"]
        super().__init__("benchmark measurement refused: " + "; ".join(self.reasons))


class BenchmarkJobAlreadyRunningError(RuntimeError):
    """Raised when a second job is started while one is already running."""

    def __init__(self, job_id: str | None = None) -> None:
        self.job_id = job_id
        suffix = f" ({job_id})" if job_id else ""
        super().__init__("a benchmark job is already running" + suffix)


# ---------------------------------------------------------------------------
# Small parsing / numeric helpers
# ---------------------------------------------------------------------------


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _positive_rate(value: Any) -> float | None:
    number = _finite_number(value)
    if number is None or number <= 0:
        return None
    return number


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _first_int(*values: Any) -> int | None:
    for value in values:
        parsed = _as_int(value)
        if parsed is not None:
            return parsed
    return None


def _rate_from_timings(
    explicit_rate: Any,
    tokens: Any,
    elapsed_ms: Any,
) -> float | None:
    rate = _positive_rate(explicit_rate)
    if rate is not None:
        return rate
    count = _as_int(tokens)
    duration_ms = _finite_number(elapsed_ms)
    if count is None or count <= 0 or duration_ms is None or duration_ms <= 0:
        return None
    return float(count) / (duration_ms / 1000.0)


def _first_visible_offset(text: str) -> int | None:
    for index, char in enumerate(text):
        if not char.isspace():
            return index
    return None


# ---------------------------------------------------------------------------
# Configuration / request objects
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkConfig:
    """Inputs for one live benchmark against the loaded llama.cpp server."""

    base_url: str = "http://127.0.0.1:8080"
    endpoint: str = "/v1/chat/completions"
    model_id: str | None = None
    request_model: str | None = None
    quant: str | None = None
    model_hash: str | None = None
    ctx: int | None = None
    batch: int | None = None
    ubatch: int | None = None
    n_parallel: int | None = None
    device_config: Any = None
    layer_split: str | None = None
    engine_version: str | None = None
    network_key: str | None = None
    host_mode: str | None = None
    matrix_id: str | None = None
    matrix_label: str | None = None
    category: str = "live"
    prompt: str = "Benchmark run: reply with a clear, detailed paragraph."
    max_tokens: int = 128
    temperature: float | None = 0.0
    timeout_s: float = DEFAULT_TIMEOUT_S
    load_time_s: float | None = None
    peak_ram_mib: float | None = None
    peak_vram_mib: float | None = None
    network_rtt_ms: float | None = None
    extra_body: dict[str, Any] | None = None
    status: dict[str, Any] | None = None

    @classmethod
    def from_mapping(cls, data: Any) -> "BenchmarkConfig":
        if isinstance(data, BenchmarkConfig):
            return replace(data)
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise TypeError("benchmark config must be a mapping or BenchmarkConfig")
        raw = dict(data)
        nested_model = raw.get("model")
        if isinstance(nested_model, Mapping):
            nested: dict[str, Any] = {}
            aliases = {
                "id": "model_id",
                "name": "request_model",
            }
            valid = {f.name for f in fields(cls)}
            for key, value in nested_model.items():
                target = aliases.get(key, key)
                if target in valid and target not in raw:
                    nested[target] = value
            raw = {**nested, **{k: v for k, v in raw.items() if k != "model"}}
        elif isinstance(nested_model, str):
            raw.setdefault("request_model", nested_model)
            raw.pop("model", None)
        if "placement_status" in raw:
            placement = raw.pop("placement_status")
            raw.setdefault("status", placement)
        if "n_predict" in raw and "max_tokens" not in raw:
            raw["max_tokens"] = raw.pop("n_predict")
        valid = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in raw.items() if key in valid})


@dataclass(frozen=True)
class InferenceRequest:
    base_url: str
    endpoint: str
    model: str
    prompt: str
    max_tokens: int
    temperature: float | None
    timeout_s: float
    extra_body: Mapping[str, Any] | None = None

    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + self.endpoint


@dataclass(frozen=True)
class VerifiedPlacement:
    model_hash: str
    model_id: str | None
    ctx: int
    batch: int | None
    ubatch: int | None
    n_parallel: int | None
    runtime_version: str
    network_key: str
    hardware_key: str
    device_config: Any
    actual_layer_alloc: dict[str, Any]
    layer_split: str | None
    placement_verification: str = "runtime_verified"
    placement_match: bool = True
    load_time_s: float | None = None


@dataclass
class MeasurementResult:
    """Observed live-inference metrics; unavailable values remain None."""

    ok: bool = False
    cancelled: bool = False
    ttft_ms: float | None = None
    prefill_tok_s: float | None = None
    decode_tok_s: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    decode_tokens: int | None = None
    e2e_s: float | None = None
    wall_s: float | None = None
    load_time_s: float | None = None
    peak_ram_mib: float | None = None
    peak_vram_mib: float | None = None
    engine_version: str | None = None
    output_text: str = ""
    errors: list[str] = field(default_factory=list)
    status_code: int | None = None


# ---------------------------------------------------------------------------
# Placement / fingerprint verification
# ---------------------------------------------------------------------------


def _validate_config(cfg: BenchmarkConfig) -> BenchmarkConfig:
    base_url = cfg.base_url.strip() if isinstance(cfg.base_url, str) else ""
    if not base_url or not base_url.startswith(("http://", "https://")):
        raise ValueError("base_url must be an http(s) URL")
    endpoint = cfg.endpoint.strip() if isinstance(cfg.endpoint, str) else ""
    if endpoint and not endpoint.startswith("/"):
        endpoint = "/" + endpoint
    if endpoint not in ALLOWED_ENDPOINTS:
        raise ValueError(
            f"unsupported endpoint {cfg.endpoint!r}; expected one of {list(ALLOWED_ENDPOINTS)}"
        )
    if not isinstance(cfg.prompt, str) or not cfg.prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    max_tokens = _as_int(cfg.max_tokens)
    if max_tokens is None or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if cfg.temperature is not None:
        temp = _finite_number(cfg.temperature)
        if temp is None:
            raise ValueError("temperature must be a finite number or None")
    timeout = _finite_number(cfg.timeout_s)
    if timeout is None or timeout <= 0:
        raise ValueError("timeout_s must be a positive number")
    effective_timeout = min(timeout, MAX_TIMEOUT_S)
    for name in ("load_time_s", "peak_ram_mib", "peak_vram_mib", "network_rtt_ms"):
        value = getattr(cfg, name)
        if value is None:
            continue
        parsed = _finite_number(value)
        if parsed is None or parsed < 0:
            raise ValueError(f"{name} must be a non-negative finite number or None")
        setattr(cfg, name, parsed)
    cfg.base_url = base_url.rstrip("/")
    cfg.endpoint = endpoint
    cfg.max_tokens = max_tokens
    cfg.timeout_s = effective_timeout
    return cfg


def _coerce_config(model: Any, config: Any) -> tuple[BenchmarkConfig, str | None]:
    model_input = model if isinstance(model, str) else None
    model_map: dict[str, Any] = {}
    if isinstance(model, BenchmarkConfig):
        cfg = replace(model)
        if config is not None:
            if isinstance(config, Mapping):
                merged = {
                    f.name: copy.deepcopy(getattr(cfg, f.name)) for f in fields(BenchmarkConfig)
                }
                merged.update(config)
                cfg = BenchmarkConfig.from_mapping(merged)
            else:
                raise TypeError("config must be a mapping or BenchmarkConfig")
    else:
        if isinstance(model, Mapping):
            model_map = dict(model)
        if isinstance(config, BenchmarkConfig):
            base_map = {
                f.name: copy.deepcopy(getattr(config, f.name))
                for f in fields(BenchmarkConfig)
            }
        elif isinstance(config, Mapping):
            base_map = dict(config)
        elif config is None:
            base_map = {}
        else:
            raise TypeError("config must be a mapping or BenchmarkConfig")
        cfg = BenchmarkConfig.from_mapping({**model_map, **base_map})
    if model_input is not None and not cfg.request_model:
        cfg.request_model = model_input
    return cfg, model_input


def _identity_complete(
    *,
    model_id: Any,
    quant: Any,
    ctx: Any,
    batch: Any,
    ubatch: Any,
    n_parallel: Any,
) -> bool:
    return (
        isinstance(model_id, str)
        and bool(model_id.strip())
        and isinstance(quant, str)
        and bool(quant.strip())
        and all(
            _as_int(value) is not None
            for value in (ctx, batch, ubatch, n_parallel)
        )
    )


def _active_status_info(status: Mapping[str, Any]) -> Mapping[str, Any] | None:
    model_info = status.get("model_info")
    return model_info if isinstance(model_info, Mapping) else None


def verify_measurement_evidence(
    status: Mapping[str, Any] | None,
    config: BenchmarkConfig | Mapping[str, Any],
    *,
    model: str | None = None,
    runtime_version: str | None = None,
) -> VerifiedPlacement:
    """Validate runtime placement and model/config fingerprint.

    Raises ``PlacementVerificationError`` with clear reasons otherwise.
    """
    cfg = (
        config
        if isinstance(config, BenchmarkConfig)
        else BenchmarkConfig.from_mapping(config)
    )
    if not isinstance(status, Mapping):
        raise PlacementVerificationError(["runtime placement status unavailable"])

    reasons: list[str] = []
    verification = status.get("placement_verification")
    if verification != "runtime_verified":
        reasons.append(
            f"placement_verification={verification!r}; requires 'runtime_verified'"
        )
    match = status.get("placement_match")
    if match is not True:
        reasons.append(f"placement_match={match!r}; requires True")
    for flag in ("running", "ready", "healthy"):
        if status.get(flag) is not True:
            reasons.append(f"runtime {flag} is not True")
    if status.get("orphan") is True:
        reasons.append("runtime coordinator is orphaned")

    observed_runtime = runtime_version or status.get("runtime_version") or status.get("engine_version")
    if not isinstance(observed_runtime, str) or not observed_runtime.strip():
        observed_runtime = None
        reasons.append("runtime version unavailable")
    else:
        observed_runtime = observed_runtime.strip()

    allocation = status.get("actual_allocation") or status.get("actual")
    if not isinstance(allocation, Mapping) or not allocation:
        reasons.append("actual runtime layer allocation unavailable")

    status_fp: dict[str, Any] | None = None
    if observed_runtime is not None:
        status_fp = schedule_profiles.current_fingerprint_from_status(
            dict(status), runtime_version=observed_runtime
        )
        if status_fp is None and not reasons:
            reasons.append(
                "runtime placement fingerprint unavailable: model/context/network/device metadata incomplete"
            )
    elif not reasons:
        reasons.append("runtime placement fingerprint unavailable")

    if status_fp is not None:
        model_info = _active_status_info(status) or {}
        status_model_id = model_info.get("id")
        expected_hash: str | None = None
        if isinstance(cfg.model_hash, str) and cfg.model_hash.strip():
            expected_hash = cfg.model_hash.strip()
        elif _identity_complete(
            model_id=cfg.model_id,
            quant=cfg.quant,
            ctx=cfg.ctx,
            batch=cfg.batch,
            ubatch=cfg.ubatch,
            n_parallel=cfg.n_parallel,
        ):
            expected_hash = benchmark_db.model_hash_for_config(
                model_id=str(cfg.model_id),
                quant=str(cfg.quant),
                ctx=int(cfg.ctx),  # type: ignore[arg-type]
                batch=int(cfg.batch),  # type: ignore[arg-type]
                ubatch=int(cfg.ubatch),  # type: ignore[arg-type]
                n_parallel=int(cfg.n_parallel),  # type: ignore[arg-type]
            )
        elif (
            isinstance(model, str)
            and model.strip()
            and isinstance(status_model_id, str)
            and (
                model.strip() == status_model_id
                or model.strip() == Path(str(model_info.get("path") or "")).name
                or model.strip() == status_model_id
            )
            and _identity_complete(
                model_id=model_info.get("id"),
                quant=model_info.get("quant"),
                ctx=model_info.get("ctx"),
                batch=model_info.get("batch"),
                ubatch=model_info.get("ubatch"),
                n_parallel=model_info.get("n_parallel"),
            )
        ):
            expected_hash = benchmark_db.model_hash_for_config(
                model_id=str(model_info["id"]),
                quant=str(model_info["quant"]),
                ctx=int(model_info["ctx"]),
                batch=int(model_info["batch"]),
                ubatch=int(model_info["ubatch"]),
                n_parallel=int(model_info["n_parallel"]),
            )
        if expected_hash is None:
            reasons.append(
                "model/config fingerprint unavailable: provide model_hash or complete "
                "model_id/quant/ctx/batch/ubatch/n_parallel"
            )

        comparisons = (
            ("model_id", cfg.model_id, model_info.get("id")),
            ("quant", cfg.quant, model_info.get("quant")),
            ("ctx", _as_int(cfg.ctx) if cfg.ctx is not None else None, _as_int(model_info.get("ctx"))),
            ("batch", _as_int(cfg.batch) if cfg.batch is not None else None, _as_int(model_info.get("batch"))),
            ("ubatch", _as_int(cfg.ubatch) if cfg.ubatch is not None else None, _as_int(model_info.get("ubatch"))),
            (
                "n_parallel",
                _as_int(cfg.n_parallel) if cfg.n_parallel is not None else None,
                _as_int(model_info.get("n_parallel")),
            ),
        )
        for label, configured, observed in comparisons:
            if configured is not None and observed is not None and configured != observed:
                reasons.append(f"model/config fingerprint mismatch: {label}")
            elif configured is not None and observed is None:
                reasons.append(f"model/config fingerprint mismatch: {label} unavailable")

        status_model_hash = status_fp.get("model_hash")
        if expected_hash is not None and expected_hash != status_model_hash:
            reasons.append("model/config fingerprint mismatch: model_hash")

        status_ctx = _as_int(status_fp.get("ctx"))
        if cfg.ctx is not None and status_ctx is not None and _as_int(cfg.ctx) != status_ctx:
            reasons.append("model/config fingerprint mismatch: ctx")

        if (
            cfg.engine_version is not None
            and str(cfg.engine_version) != str(observed_runtime)
        ):
            reasons.append("model/config fingerprint mismatch: runtime_version")

        status_network = status_fp.get("network_key")
        if not isinstance(status_network, str) or not status_network:
            reasons.append("network fingerprint unavailable")
        elif cfg.network_key is not None and str(cfg.network_key) != status_network:
            reasons.append("model/config fingerprint mismatch: network_key")

        status_hardware = status_fp.get("hardware_key")
        if not isinstance(status_hardware, str) or not status_hardware:
            reasons.append("device fingerprint unavailable")
        elif (
            cfg.device_config is not None
            and benchmark_db.make_device_config_key(cfg.device_config) != status_hardware
        ):
            reasons.append("model/config fingerprint mismatch: device_config")

        if reasons:
            raise PlacementVerificationError(list(dict.fromkeys(reasons)))

        device_config = cfg.device_config
        if device_config is None:
            membership = status.get("membership")
            if isinstance(membership, Mapping):
                device_config = copy.deepcopy(membership.get("devices"))
        layer_split = (
            cfg.layer_split.strip()
            if isinstance(cfg.layer_split, str) and cfg.layer_split.strip()
            else None
        )
        if layer_split is None:
            tensor_split = allocation.get("tensor_split")
            if isinstance(tensor_split, str) and tensor_split.strip():
                layer_split = tensor_split.strip()
        load_time_s = cfg.load_time_s
        if load_time_s is None:
            candidate_load = _finite_number(status.get("load_time_s"))
            if candidate_load is not None and candidate_load >= 0:
                load_time_s = candidate_load
        return VerifiedPlacement(
            model_hash=str(status_model_hash),
            model_id=str(status_model_id) if isinstance(status_model_id, str) else cfg.model_id,
            ctx=int(status_ctx if status_ctx is not None else cfg.ctx),
            batch=_as_int(model_info.get("batch")),
            ubatch=_as_int(model_info.get("ubatch")),
            n_parallel=_as_int(model_info.get("n_parallel")),
            runtime_version=str(observed_runtime),
            network_key=str(status_network),
            hardware_key=str(status_hardware),
            device_config=device_config,
            actual_layer_alloc=copy.deepcopy(dict(allocation)),
            layer_split=layer_split,
            placement_verification="runtime_verified",
            placement_match=True,
            load_time_s=load_time_s,
        )

    raise PlacementVerificationError(list(dict.fromkeys(reasons)))


# ---------------------------------------------------------------------------
# Streaming inference transport and measurement
# ---------------------------------------------------------------------------


def build_request_payload(request: InferenceRequest) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if isinstance(request.extra_body, Mapping):
        payload.update(request.extra_body)
    if request.endpoint == "/v1/chat/completions":
        payload.update(
            {
                "model": request.model,
                "messages": [{"role": "user", "content": request.prompt}],
                "max_tokens": request.max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        )
    else:
        payload.update(
            {
                "model": request.model,
                "prompt": request.prompt,
                "n_predict": request.max_tokens,
                "stream": True,
            }
        )
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    return payload


def urllib_stream_transport(
    request: InferenceRequest,
    *,
    cancel_event: threading.Event,
    timeout_s: float,
    sleeper: Callable[[float], None] = time.sleep,
) -> Iterable[bytes]:
    """Default stdlib transport streaming SSE lines from llama.cpp."""
    del sleeper  # transport-level sleeping is only needed by test doubles
    if cancel_event.is_set():
        return
    payload = build_request_payload(request)
    data = json.dumps(payload).encode("utf-8")
    http_request = urllib.request.Request(
        request.url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    with urllib.request.urlopen(http_request, timeout=timeout_s) as response:
        for raw_line in response:
            if cancel_event.is_set():
                return
            yield raw_line


def _extract_chunk_text(chunk: Mapping[str, Any]) -> str:
    choices = chunk.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0] if isinstance(choices[0], Mapping) else {}
        delta = choice.get("delta")
        if isinstance(delta, Mapping) and isinstance(delta.get("content"), str):
            return delta["content"]
        message = choice.get("message")
        if isinstance(message, Mapping) and isinstance(message.get("content"), str):
            return message["content"]
        if isinstance(choice.get("text"), str):
            return choice["text"]
    if isinstance(chunk.get("content"), str):
        return chunk["content"]
    if isinstance(chunk.get("response"), str):
        return chunk["response"]
    return ""


def _parse_stream_raw(raw: bytes | bytearray | str) -> tuple[list[dict[str, Any]], bool]:
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)
    chunks: list[dict[str, Any]] = []
    saw_done = False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith(("event:", "id:", "retry:")):
            continue
        if line.startswith("data:"):
            payload = line[5:].strip()
        elif line.startswith("{"):
            payload = line
        else:
            continue
        if not payload:
            continue
        if payload == "[DONE]":
            saw_done = True
            break
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            chunks.append(parsed)
    return chunks, saw_done


def _merge_metrics(target: dict[str, Any], source: Any) -> None:
    if not isinstance(source, Mapping):
        return
    for key, value in source.items():
        if value is not None:
            target[key] = value


def measure_streaming_inference(
    request: InferenceRequest,
    *,
    transport: Callable[..., Iterable[bytes | str]],
    cancel_event: threading.Event,
    clock: Callable[[], float] = time.perf_counter,
    sleeper: Callable[[float], None] = time.sleep,
    timeout_s: float | None = None,
) -> MeasurementResult:
    """Stream one request and collect observed timings/tokens (no invented values)."""
    timeout = min(
        float(request.timeout_s if timeout_s is None else timeout_s), MAX_TIMEOUT_S
    )
    result = MeasurementResult()
    if cancel_event.is_set():
        result.cancelled = True
        result.errors = ["benchmark cancelled"]
        return result

    start = clock()
    content_parts: list[str] = []
    ttft_ms: float | None = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    top_level: dict[str, Any] = {}
    errors: list[str] = []
    cancelled = False
    timed_out = False
    stream = None
    try:
        stream = transport(
            request,
            cancel_event=cancel_event,
            timeout_s=timeout,
            sleeper=sleeper,
        )
        for raw in stream:
            if cancel_event.is_set():
                cancelled = True
                break
            now = clock()
            if now - start > timeout:
                timed_out = True
                break
            chunks, saw_done = _parse_stream_raw(raw)
            for chunk in chunks:
                if cancel_event.is_set():
                    cancelled = True
                    break
                chunk_error = chunk.get("error")
                if chunk_error:
                    detail = (
                        chunk_error
                        if isinstance(chunk_error, str)
                        else json.dumps(chunk_error, sort_keys=True)
                    )
                    errors.append(f"completion error: {detail}")
                    break
                _merge_metrics(usage, chunk.get("usage"))
                _merge_metrics(timings, chunk.get("timings"))
                for key in (
                    "tokens_evaluated",
                    "tokens_predicted",
                    "prompt_tokens",
                    "completion_tokens",
                ):
                    if chunk.get(key) is not None:
                        top_level[key] = chunk[key]
                text = _extract_chunk_text(chunk)
                if text:
                    content_parts.append(text)
                    if ttft_ms is None and _first_visible_offset("".join(content_parts)) is not None:
                        ttft_ms = max(0.0, (now - start) * 1000.0)
            if cancelled or errors:
                break
            if saw_done:
                break
    except urllib.error.HTTPError as exc:
        result.status_code = int(exc.code)
        detail = ""
        try:
            detail = exc.read(300).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 — error body is best-effort diagnostic
            detail = ""
        errors.append(
            f"completion HTTP {exc.code}" + (f": {detail}" if detail else "")
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        errors.append(f"completion transport error: {exc}")
    except Exception as exc:  # noqa: BLE001 — report unexpected transport failures
        errors.append(f"completion failed: {type(exc).__name__}: {exc}")
    finally:
        if stream is not None and hasattr(stream, "close"):
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass

    if cancel_event.is_set():
        cancelled = True
    elapsed = max(0.0, clock() - start)
    result.wall_s = elapsed
    result.e2e_s = elapsed

    if cancelled:
        result.cancelled = True
        result.ok = False
        result.errors = ["benchmark cancelled"]
        return result

    if timed_out or (not errors and elapsed > timeout):
        timed_out = True
        errors.append(f"benchmark timeout after {timeout:g}s")

    prompt_tokens = _first_int(
        usage.get("prompt_tokens"),
        timings.get("prompt_n"),
        top_level.get("tokens_evaluated"),
        top_level.get("prompt_tokens"),
    )
    output_tokens = _first_int(
        usage.get("completion_tokens"),
        timings.get("predicted_n"),
        top_level.get("tokens_predicted"),
        top_level.get("completion_tokens"),
    )
    decode_tokens = _first_int(
        timings.get("predicted_n"),
        top_level.get("tokens_predicted"),
        output_tokens,
    )
    result.prompt_tokens = prompt_tokens
    result.output_tokens = output_tokens
    result.decode_tokens = decode_tokens
    result.ttft_ms = ttft_ms
    result.prefill_tok_s = _rate_from_timings(
        timings.get("prompt_per_second"), prompt_tokens, timings.get("prompt_ms")
    )
    result.decode_tok_s = _rate_from_timings(
        timings.get("predicted_per_second"),
        decode_tokens,
        timings.get("predicted_ms"),
    )
    visible = "".join(content_parts)
    result.output_text = visible

    if not errors:
        if _first_visible_offset(visible) is None:
            errors.append("completion contained no visible text")
        elif ttft_ms is None:
            errors.append("time to first token was not observed")
    if errors:
        result.errors = list(dict.fromkeys(errors))
        result.ok = False
    else:
        result.errors = []
        result.ok = True
    return result


# ---------------------------------------------------------------------------
# Persistence / history projection (load events stay separate from measurements)
# ---------------------------------------------------------------------------


def _notes_metadata(notes: Any) -> dict[str, Any]:
    if isinstance(notes, Mapping):
        return dict(notes)
    if not isinstance(notes, str):
        return {}
    text = notes.strip()
    if not text.startswith("{"):
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _parse_errors_value(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        if not value.strip():
            return []
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return [value]
    else:
        parsed = value
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    if isinstance(parsed, Mapping):
        return [json.dumps(dict(parsed), sort_keys=True)]
    if parsed in (None, ""):
        return []
    return [str(parsed)]


def persist_measurement_run(
    config: BenchmarkConfig,
    verified: VerifiedPlacement,
    measurement: MeasurementResult,
    *,
    success: bool,
    job_id: str | None = None,
    db_path: Path | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Write a benchmark result row through benchmark_db.record_run.

    Failed attempts store ``errors_json`` and partial observed metrics with
    unknown fields left null.  Load-only events are never written here.
    """
    metadata = {
        "kind": "benchmark_measurement" if success else "benchmark_failure",
        "category": config.category,
        "state": "completed" if success else "failed",
        "job_id": job_id,
        "prompt_tokens": measurement.prompt_tokens,
        "decode_tokens": measurement.decode_tokens,
        "output_tokens": measurement.output_tokens,
        "timeout_s": config.timeout_s,
    }
    notes = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    errors = None if success else (
        list(measurement.errors) or ["benchmark failed"]
    )
    return benchmark_db.record_run(
        verified.model_hash,
        verified.device_config,
        layer_split=verified.layer_split,
        ctx=verified.ctx if verified.ctx is not None else config.ctx,
        decode_tok_s=measurement.decode_tok_s,
        prefill_tok_s=measurement.prefill_tok_s,
        peak_memory_mib=measurement.peak_ram_mib,
        network_rtt_ms=config.network_rtt_ms,
        temperature=None,
        engine_version=verified.runtime_version,
        notes=notes,
        matrix_id=config.matrix_id,
        matrix_label=config.matrix_label,
        load_time_s=measurement.load_time_s,
        ttft_ms=measurement.ttft_ms,
        wall_s=measurement.wall_s,
        e2e_s=measurement.e2e_s,
        output_tokens=measurement.output_tokens,
        peak_ram_mib=measurement.peak_ram_mib,
        peak_vram_mib=measurement.peak_vram_mib,
        errors_json=errors,
        actual_layer_alloc=verified.actual_layer_alloc,
        batch=config.batch if config.batch is not None else verified.batch,
        ubatch=config.ubatch if config.ubatch is not None else verified.ubatch,
        n_parallel=(
            config.n_parallel
            if config.n_parallel is not None
            else verified.n_parallel
        ),
        host_mode=config.host_mode,
        network_key=verified.network_key,
        created_at=created_at,
        db_path=db_path,
    )


def record_load_event(
    model_hash: str,
    device_config: Any,
    *,
    db_path: Path | None = None,
    layer_split: str | None = None,
    ctx: int | None = None,
    load_time_s: float | None = None,
    engine_version: str | None = None,
    network_key: str | None = None,
    note: str | None = None,
    category: str = "model_load",
    created_at: str | None = None,
) -> dict[str, Any]:
    """Record a load-only event without performance metrics (never overwrites)."""
    metadata: dict[str, Any] = {
        "kind": "load_only",
        "category": category,
        "state": "load_only",
    }
    if note:
        metadata["note"] = str(note)
    load_value = _finite_number(load_time_s)
    if load_value is not None and load_value < 0:
        raise ValueError("load_time_s must be non-negative")
    return benchmark_db.record_run(
        model_hash,
        device_config,
        layer_split=layer_split,
        ctx=ctx,
        load_time_s=load_value,
        engine_version=engine_version,
        network_key=network_key,
        notes=json.dumps(metadata, sort_keys=True, separators=(",", ":")),
        created_at=created_at,
        db_path=db_path,
    )


def read_recent_runs(
    db_path: Path | None = None,
    *,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Read recent runs newest-first without creating or migrating the DB."""
    max_rows = max(0, int(limit))
    if max_rows == 0:
        return []
    path = Path(db_path) if db_path is not None else benchmark_db.DEFAULT_DB_PATH
    if not path.is_file():
        return []
    try:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(runs)").fetchall()
            }
            if not {"id", "created_at", "model_hash", "device_config_key"} <= columns:
                return []
            has_series_column = "series_id" in columns
            has_series_table = bool(
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='benchmark_series'"
                ).fetchone()
            )
            if has_series_column and has_series_table:
                rows = connection.execute(
                    "SELECT runs.*, benchmark_series.status AS series_status "
                    "FROM runs LEFT JOIN benchmark_series "
                    "ON benchmark_series.series_id = runs.series_id "
                    "WHERE runs.series_id IS NULL OR benchmark_series.status = 'completed' "
                    "ORDER BY runs.created_at DESC, runs.id DESC LIMIT ?",
                    (max_rows,),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM runs ORDER BY created_at DESC, id DESC LIMIT ?",
                    (max_rows,),
                ).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()
    except (OSError, sqlite3.Error, ValueError):
        return []


def _classify_run(
    row: Mapping[str, Any],
    metadata: Mapping[str, Any],
    has_errors: bool,
) -> str:
    raw_kind = str(metadata.get("kind") or "").strip().lower()
    if raw_kind in {"benchmark_measurement", "measurement", "measured", "benchmark"}:
        return "failed" if has_errors else "measured"
    if raw_kind in {"benchmark_failure", "failure", "failed"}:
        return "failed"
    if raw_kind in {"load_only", "model_load", "load", "load_event"}:
        return "load_only"
    if has_errors:
        return "failed"
    for field_name in ("ttft_ms", "prefill_tok_s", "decode_tok_s", "e2e_s", "wall_s"):
        if _finite_number(row.get(field_name)) is not None:
            return "measured"
    return "load_only"


def project_history(
    runs: Iterable[Mapping[str, Any]],
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Project DB rows into API-compatible history entries with kind flags."""
    projected: list[dict[str, Any]] = []
    for row in runs:
        if limit is not None and len(projected) >= int(limit):
            break
        if row.get("series_id") is not None and row.get("series_status") not in (None, "completed"):
            continue
        metadata = _notes_metadata(row.get("notes"))
        has_errors = benchmark_db.has_run_errors(row.get("errors_json"))
        kind = _classify_run(row, metadata, has_errors)
        run_id = row.get("id")
        config_id = row.get("matrix_id") or row.get("device_config_key")
        if not config_id and run_id is not None:
            config_id = f"run-{run_id}"
        e2e_value = row.get("e2e_s")
        if e2e_value is None:
            e2e_value = row.get("wall_s")
        if kind == "measured":
            status = "completed"
        elif kind == "failed":
            status = "failed"
        else:
            status = "load_only"
        projected.append(
            {
                "created_at": row.get("created_at"),
                "config_id": str(config_id) if config_id is not None else None,
                "ttft_ms": _finite_number(row.get("ttft_ms")),
                "prefill_tok_s": _finite_number(row.get("prefill_tok_s")),
                "decode_tok_s": _finite_number(row.get("decode_tok_s")),
                "e2e_s": _finite_number(e2e_value),
                "kind": kind,
                "measured": kind == "measured",
                "load_only": kind == "load_only",
                "status": status,
                "run_id": run_id,
                "model_hash": row.get("model_hash"),
                "device_config_key": row.get("device_config_key"),
                "ctx": row.get("ctx"),
                "layer_split": row.get("layer_split"),
                "engine_version": row.get("engine_version"),
                "network_key": row.get("network_key"),
                "output_tokens": row.get("output_tokens"),
                "load_time_s": _finite_number(row.get("load_time_s")),
                "peak_ram_mib": _finite_number(row.get("peak_ram_mib")),
                "peak_vram_mib": _finite_number(row.get("peak_vram_mib")),
                "errors": _parse_errors_value(row.get("errors_json")),
                "category": metadata.get("category")
                or ("model_load" if kind == "load_only" else None),
                "job_id": metadata.get("job_id"),
                "prompt_tokens": metadata.get("prompt_tokens"),
                "decode_tokens": metadata.get("decode_tokens"),
                "matrix_id": row.get("matrix_id"),
                "series_id": row.get("series_id"),
                "notes": row.get("notes"),
            }
        )
    return projected


# ---------------------------------------------------------------------------
# Runner state machine
# ---------------------------------------------------------------------------


class BenchmarkRunner:
    """One-at-a-time benchmark job runner with injectable transport/clock."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        transport: Callable[..., Iterable[bytes | str]] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleeper: Callable[[float], None] = time.sleep,
        status_provider: Callable[[], Mapping[str, Any] | None] | None = None,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else None
        self._transport = transport or urllib_stream_transport
        self._clock = clock
        self._sleeper = sleeper
        self._status_provider = status_provider
        self._lock = threading.RLock()
        self._state = "idle"
        self._job: dict[str, Any] | None = None
        self._worker: threading.Thread | None = None
        self._done_event = threading.Event()
        self._done_event.set()

    # -- public API --------------------------------------------------------

    def start(
        self,
        model: Any = None,
        config: Any = None,
        *,
        placement_status: Mapping[str, Any] | None = None,
        runtime_version: str | None = None,
        status_provider: Callable[[], Mapping[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._state == "running":
                raise BenchmarkJobAlreadyRunningError(
                    self._job.get("job_id") if self._job else None
                )

        cfg, model_input = _coerce_config(model, config)
        _validate_config(cfg)
        provider = status_provider or self._status_provider
        status = placement_status
        if status is None and cfg.status is not None:
            status = cfg.status
        used_provider = False
        if status is None and provider is not None:
            status = provider()
            used_provider = True
        verified = verify_measurement_evidence(
            status,
            cfg,
            model=model_input,
            runtime_version=runtime_version,
        )
        observed_runtime = verified.runtime_version

        request = InferenceRequest(
            base_url=cfg.base_url,
            endpoint=cfg.endpoint,
            model=cfg.request_model or model_input or cfg.model_id or "local",
            prompt=cfg.prompt,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
            timeout_s=cfg.timeout_s,
            extra_body=copy.deepcopy(cfg.extra_body),
        )
        job_id = f"bench-{uuid.uuid4().hex[:12]}"
        done_event = threading.Event()
        job: dict[str, Any] = {
            "job_id": job_id,
            "cfg": cfg,
            "request": request,
            "verified": verified,
            "model_input": model_input,
            "observed_runtime_version": observed_runtime,
            "provider": provider,
            "used_provider": used_provider,
            "cancel_event": threading.Event(),
            "done_event": done_event,
            "started_clock": self._clock(),
            "started_at": _utcnow_iso(),
            "finished_at": None,
            "finished_clock": None,
            "cancel_requested": False,
            "progress": {"phase": "queued", "visible_chars": 0, "output_tokens": None},
            "error": None,
            "errors": [],
            "result": None,
            "run_id": None,
            "placement": {
                "placement_verification": verified.placement_verification,
                "placement_match": verified.placement_match,
                "model_hash": verified.model_hash,
                "hardware_key": verified.hardware_key,
                "network_key": verified.network_key,
                "runtime_version": verified.runtime_version,
                "layer_split": verified.layer_split,
                "ctx": verified.ctx,
            },
            "config": {
                "base_url": cfg.base_url,
                "endpoint": cfg.endpoint,
                "model_id": cfg.model_id,
                "model_hash": verified.model_hash,
                "ctx": verified.ctx,
                "category": cfg.category,
                "max_tokens": cfg.max_tokens,
                "timeout_s": cfg.timeout_s,
                "layer_split": verified.layer_split,
            },
        }
        with self._lock:
            if self._state == "running":
                raise BenchmarkJobAlreadyRunningError(
                    self._job.get("job_id") if self._job else None
                )
            self._state = "running"
            self._job = job
            self._done_event = done_event
            worker = threading.Thread(
                target=self._run_job,
                args=(job,),
                name=f"benchmark-{job_id}",
                daemon=True,
            )
            self._worker = worker
            worker.start()
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            job = self._job
            if job is None:
                return {
                    "state": self._state,
                    "job_id": None,
                    "model_id": None,
                    "model_hash": None,
                    "started_at": None,
                    "finished_at": None,
                    "elapsed_s": None,
                    "timeout_s": None,
                    "cancel_requested": False,
                    "progress": None,
                    "error": None,
                    "errors": [],
                    "result": None,
                    "run_id": None,
                    "placement": None,
                    "config": None,
                }
            elapsed = None
            if job.get("started_clock") is not None:
                end_clock = job.get("finished_clock")
                if end_clock is None and self._state == "running":
                    end_clock = self._clock()
                if end_clock is not None:
                    elapsed = max(0.0, end_clock - job["started_clock"])
            return copy.deepcopy(
                {
                    "state": self._state,
                    "job_id": job["job_id"],
                    "model_id": job["config"].get("model_id"),
                    "model_hash": job["config"].get("model_hash"),
                    "started_at": job["started_at"],
                    "finished_at": job["finished_at"],
                    "elapsed_s": elapsed,
                    "timeout_s": job["config"].get("timeout_s"),
                    "cancel_requested": bool(job.get("cancel_requested")),
                    "progress": job.get("progress"),
                    "error": job.get("error"),
                    "errors": list(job.get("errors") or []),
                    "result": job.get("result"),
                    "run_id": job.get("run_id"),
                    "placement": job.get("placement"),
                    "config": job.get("config"),
                }
            )

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            job = self._job
            if self._state == "running" and job is not None:
                job["cancel_requested"] = True
                job["cancel_event"].set()
        return self.status()

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        with self._lock:
            event = self._done_event
        event.wait(timeout)
        return self.status()

    def history(self, *, limit: int = 100) -> list[dict[str, Any]]:
        runs = read_recent_runs(self._db_path, limit=limit)
        return project_history(runs)

    def record_load_event(
        self,
        model_hash: str,
        device_config: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        kwargs.setdefault("db_path", self._db_path)
        return record_load_event(model_hash, device_config, **kwargs)

    # -- worker internals --------------------------------------------------

    def _reverify(self, job: dict[str, Any]) -> VerifiedPlacement:
        provider = job.get("provider")
        if not job.get("used_provider") or provider is None:
            return job["verified"]
        status = provider()
        observed = None
        if isinstance(status, Mapping):
            observed = status.get("runtime_version") or status.get("engine_version")
        observed = observed or job.get("observed_runtime_version")
        try:
            fresh = verify_measurement_evidence(
                status,
                job["cfg"],
                model=job["model_input"],
                runtime_version=observed,
            )
        except PlacementVerificationError as exc:
            raise PlacementVerificationError(
                [
                    "runtime placement evidence no longer verified before recording: "
                    + reason
                    for reason in exc.reasons
                ]
            ) from exc
        old = job["verified"]
        changed = [
            attr
            for attr in (
                "model_hash",
                "ctx",
                "runtime_version",
                "network_key",
                "hardware_key",
                "layer_split",
            )
            if getattr(fresh, attr) != getattr(old, attr)
        ]
        if changed:
            raise PlacementVerificationError(
                [
                    "runtime placement fingerprint changed during benchmark: "
                    + ", ".join(changed)
                ]
            )
        return fresh

    def _run_job(self, job: dict[str, Any]) -> None:
        cfg: BenchmarkConfig = job["cfg"]
        cancel_event: threading.Event = job["cancel_event"]
        job["cancel_event"] = cancel_event
        verified: VerifiedPlacement = job["verified"]
        try:
            with self._lock:
                job["progress"] = {
                    "phase": "streaming",
                    "visible_chars": 0,
                    "output_tokens": None,
                }
            result = measure_streaming_inference(
                job["request"],
                transport=self._transport,
                cancel_event=cancel_event,
                clock=self._clock,
                sleeper=self._sleeper,
                timeout_s=cfg.timeout_s,
            )
            result.load_time_s = (
                cfg.load_time_s
                if cfg.load_time_s is not None
                else verified.load_time_s
            )
            result.peak_ram_mib = cfg.peak_ram_mib
            result.peak_vram_mib = cfg.peak_vram_mib
            result.engine_version = verified.runtime_version

            if result.cancelled or cancel_event.is_set():
                with self._lock:
                    job["state"] = "cancelled"
                    job["progress"] = {
                        "phase": "cancelled",
                        "visible_chars": len(result.output_text or ""),
                        "output_tokens": result.output_tokens,
                    }
                    job["errors"] = ["benchmark cancelled"]
                    job["error"] = "benchmark cancelled"
                    job["finished_at"] = _utcnow_iso()
                    job["finished_clock"] = self._clock()
                    self._state = "cancelled"
                return

            try:
                active_verified = self._reverify(job)
            except PlacementVerificationError as exc:
                errors = [str(exc)]
                with self._lock:
                    job["state"] = "failed"
                    job["progress"]["phase"] = "failed"
                    job["errors"] = errors
                    job["error"] = errors[0]
                    job["result"] = self._build_result(
                        None, result, cfg, verified, errors=errors
                    )
                    job["finished_at"] = _utcnow_iso()
                    job["finished_clock"] = self._clock()
                    self._state = "failed"
                return

            if not result.ok:
                errors = list(result.errors or ["benchmark failed"])
                run_id = None
                persisted: dict[str, Any] | None = None
                try:
                    persisted = persist_measurement_run(
                        cfg,
                        active_verified,
                        result,
                        success=False,
                        job_id=job["job_id"],
                        db_path=self._db_path,
                    )
                    run_id = persisted.get("id")
                except Exception as exc:  # noqa: BLE001 — surface persistence failure
                    errors.append(f"persistence failed: {exc}")
                with self._lock:
                    job["state"] = "failed"
                    job["progress"]["phase"] = "failed"
                    job["errors"] = errors
                    job["error"] = "; ".join(errors)
                    job["run_id"] = run_id
                    job["result"] = self._build_result(
                        run_id,
                        result,
                        cfg,
                        active_verified,
                        errors=errors,
                        persisted=persisted,
                    )
                    job["finished_at"] = _utcnow_iso()
                    job["finished_clock"] = self._clock()
                    self._state = "failed"
                return

            with self._lock:
                job["progress"]["phase"] = "persisting"
            try:
                persisted = persist_measurement_run(
                    cfg,
                    active_verified,
                    result,
                    success=True,
                    job_id=job["job_id"],
                    db_path=self._db_path,
                )
            except Exception as exc:  # noqa: BLE001
                errors = [f"persistence failed: {exc}"]
                with self._lock:
                    job["state"] = "failed"
                    job["progress"]["phase"] = "failed"
                    job["errors"] = errors
                    job["error"] = errors[0]
                    job["result"] = self._build_result(
                        None,
                        result,
                        cfg,
                        active_verified,
                        errors=errors,
                    )
                    job["finished_at"] = _utcnow_iso()
                    job["finished_clock"] = self._clock()
                    self._state = "failed"
                return

            run_id = persisted.get("id")
            with self._lock:
                job["state"] = "completed"
                job["progress"] = {
                    "phase": "completed",
                    "visible_chars": len(result.output_text or ""),
                    "output_tokens": result.output_tokens,
                }
                job["run_id"] = run_id
                job["result"] = self._build_result(
                    run_id,
                    result,
                    cfg,
                    active_verified,
                    errors=[],
                    persisted=persisted,
                )
                job["finished_at"] = _utcnow_iso()
                job["finished_clock"] = self._clock()
                self._state = "completed"
        except Exception as exc:  # noqa: BLE001 — never leave a stuck running job
            with self._lock:
                job["state"] = "failed"
                if isinstance(job.get("progress"), dict):
                    job["progress"]["phase"] = "failed"
                job["errors"] = [f"internal benchmark error: {type(exc).__name__}: {exc}"]
                job["error"] = job["errors"][0]
                job["finished_at"] = _utcnow_iso()
                job["finished_clock"] = self._clock()
                self._state = "failed"
        finally:
            job["done_event"].set()

    def _build_result(
        self,
        run_id: Any,
        result: MeasurementResult,
        cfg: BenchmarkConfig,
        verified: VerifiedPlacement,
        *,
        errors: list[str] | None = None,
        persisted: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        resolved_errors = list(errors if errors is not None else result.errors)
        return {
            "run_id": run_id,
            "device_config_key": (
                persisted.get("device_config_key")
                if isinstance(persisted, Mapping)
                else verified.hardware_key
            ),
            "state": "completed" if result.ok and not resolved_errors else "failed",
            "metrics": {
                "ok": bool(result.ok and not resolved_errors),
                "cancelled": bool(result.cancelled),
                "load_time_s": result.load_time_s,
                "ttft_ms": result.ttft_ms,
                "prefill_tok_s": result.prefill_tok_s,
                "decode_tok_s": result.decode_tok_s,
                "prompt_tokens": result.prompt_tokens,
                "output_tokens": result.output_tokens,
                "decode_tokens": result.decode_tokens,
                "e2e_s": result.e2e_s,
                "wall_s": result.wall_s,
                "peak_ram_mib": result.peak_ram_mib,
                "peak_vram_mib": result.peak_vram_mib,
                "engine_version": verified.runtime_version,
                "model_hash": verified.model_hash,
                "ctx": verified.ctx,
                "layer_split": verified.layer_split,
                "actual_layer_alloc": copy.deepcopy(verified.actual_layer_alloc),
                "network_key": verified.network_key,
                "category": cfg.category,
                "output_chars": len(result.output_text or ""),
                "errors": list(result.errors),
            },
            "errors": resolved_errors,
        }
