#!/usr/bin/env python3
"""Distributed GGUF inference via local llama-server and ggml RPC."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from copy import deepcopy
from dataclasses import dataclass
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping

from envfile import env
import launch_plan as _launch_plan
from layer_split import schedule_layers
import load_lifecycle as _load_lifecycle
import memory_admission as _memory_admission
from model_manager import ModelManager
import placement_evidence as _placement_evidence
from placement_evidence import DEVICE_LAYERS_RE, LAYER_RANGE_RE, TENSOR_SPLIT_LOG_RE

if TYPE_CHECKING:
    from core_profile import LaunchProfile as LaunchProfileAnnotation
    from server_diagnostics import DiagnosticsSession as DiagnosticsSessionAnnotation
else:
    LaunchProfileAnnotation = Any
    DiagnosticsSessionAnnotation = Any

try:
    from core_profile import (
        CORE_PROFILE_NAME,
        SERVER_ONLY_PROFILE_NAME,
        LaunchProfile,
        filter_to_core_devices,
        filter_to_server_only_devices,
        get_core_profile,
        get_server_only_profile,
        missing_required_endpoints,
        normalize_endpoint,
        order_devices_by_endpoints,
    )
except ImportError:  # optional during partial checkouts
    CORE_PROFILE_NAME = "core"
    SERVER_ONLY_PROFILE_NAME = "server-only"
    LaunchProfile = None  # type: ignore[misc, assignment]
    filter_to_core_devices = None  # type: ignore[assignment]
    filter_to_server_only_devices = None  # type: ignore[assignment]
    get_core_profile = None  # type: ignore[assignment]
    get_server_only_profile = None  # type: ignore[assignment]
    missing_required_endpoints = None  # type: ignore[assignment]
    normalize_endpoint = lambda e: (e or "").strip().lower()  # type: ignore[misc, assignment]
    order_devices_by_endpoints = None  # type: ignore[assignment]

try:
    from model_profile import profile_gguf as _profile_gguf
except ImportError:  # optional; may appear later
    _profile_gguf = None

try:
    from device_profiles import get_layer_ms_map as _get_layer_ms_map
    from device_profiles import get_layer_ms_by_device as _get_layer_ms_by_device
    from device_profiles import get_rtt_map as _get_rtt_map
    from device_profiles import get_rtt_by_device as _get_rtt_by_device
except ImportError:
    _get_layer_ms_map = None
    _get_layer_ms_by_device = None
    _get_rtt_map = None
    _get_rtt_by_device = None

try:
    from benchmark_db import record_run as _record_run
except ImportError:
    _record_run = None

try:
    from server_diagnostics import (
        begin_session as _begin_diag_session,
        diagnostics_root as _diagnostics_root,
        llama_debug_verbose_args,
        llama_runtime_args,
        runtime_flags_snapshot,
        safe_tensor_split_override,
    )
except ImportError:
    _begin_diag_session = None
    _diagnostics_root = None
    llama_debug_verbose_args = lambda: []  # type: ignore[misc, assignment]
    llama_runtime_args = lambda: []  # type: ignore[misc, assignment]
    runtime_flags_snapshot = lambda: {  # type: ignore[misc, assignment]
        "flash_attn": None,
        "no_warmup": False,
    }
    safe_tensor_split_override = lambda: None  # type: ignore[misc, assignment]

MODELS_DIR = Path(env("MODELS_DIR", "/var/lib/compute-kombinat/models" if os.name != "nt" else r"D:\models"))
_LOCAL_LLAMA_DEFAULT = (
    "/opt/compute-kombinat/bin/llama-server"
    if os.name != "nt"
    else r"C:\Users\andru\llama-b13501-win-cuda\llama-server.exe"
)
LOCAL_LLAMA_SERVER = Path(env("LOCAL_LLAMA_SERVER", _LOCAL_LLAMA_DEFAULT))
LLAMA_SERVER_HOST = env("LLAMA_SERVER_HOST", "127.0.0.1")
LLAMA_SERVER_PORT = int(env("LLAMA_SERVER_PORT", "8080") or "8080")

# Extra headroom on top of layer_split.MEMORY_OVERHEAD_MIB when fitting weights + KV.
PLACEMENT_MARGIN_MIB = float(env("PLACEMENT_MARGIN_MIB", "256") or "256")
SCHEDULE_MODE = (env("SCHEDULE_MODE", "fastest") or "fastest").strip().lower()
LOAD_RETRIES = max(0, int(env("LOAD_RETRIES", "1") or "1"))

READINESS_RE = re.compile(
    r"listening|HTTP server is listening|server listening|listening on",
    re.IGNORECASE,
)
ALLOCATION_RE = re.compile(
    r"split|tensor|RPC\d|offload|assigned|layer|device",
    re.IGNORECASE,
)
# Best-effort actual placement from llama-server / ggml logs.
TENSOR_SPLIT_LOG_RE = re.compile(
    r"(?:tensor[_\s-]?split|tsplit)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?(?:\s*,\s*[0-9]+(?:\.[0-9]+)?)+)",
    re.IGNORECASE,
)
DEVICE_LAYERS_RE = re.compile(
    r"(RPC\d+|CUDA\d+|GPU\d+|CPU)\s*[:=].*?(?:layers?\s*[:=]?\s*|offload(?:ing|ed)?\s+)(\d+)",
    re.IGNORECASE,
)
LAYER_RANGE_RE = re.compile(
    r"(?:layers?|assign(?:ing|ed)?)\s+(\d+)\s*[-–]\s*(\d+)\s+(?:to|on|→|->)\s+(RPC\d+|CUDA\d+|GPU\d+|CPU)",
    re.IGNORECASE,
)
VALID_SCHEDULE_MODES = frozenset({"fastest", "max_capacity", "balanced", "all_workers"})

KNOWN_MODELS: list[dict] = [
    {
        "id": "stories15M-q4_0",
        "name": "stories15M Q4_0",
        "filename": "stories15M-q4_0.gguf",
        "url": "",
        "approx_params": 15_000_000,
        "quant": "Q4_0",
        "size_bytes": int(18.2 * 1024 * 1024),
    },
    {
        "id": "qwen2.5-14b-instruct-q4_k_m",
        "name": "Qwen2.5 14B Instruct Q4_K_M",
        "filename": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "url": (
            "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/"
            "resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
        ),
        "approx_params": 14_000_000_000,
        "quant": "Q4_K_M",
        "size_bytes": 8_988_110_976,
    },
    {
        "id": "qwen2.5-32b-instruct-q4_k_m",
        "name": "Qwen2.5 32B Instruct Q4_K_M",
        "filename": "Qwen2.5-32B-Instruct-Q4_K_M.gguf",
        "url": (
            "https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/"
            "resolve/main/Qwen2.5-32B-Instruct-Q4_K_M.gguf"
        ),
        "approx_params": 32_000_000_000,
        "quant": "Q4_K_M",
        "size_bytes": 19_851_336_576,
    },
    {
        "id": "qwen3.5-35b-a3b-q4_k_m",
        "name": "Qwen3.5 35B A3B Q4_K_M",
        "filename": "Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf",
        "url": (
            "https://huggingface.co/bartowski/Qwen_Qwen3.5-35B-A3B-GGUF/"
            "resolve/main/Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf"
        ),
        "approx_params": 35_000_000_000,
        "quant": "Q4_K_M",
        "size_bytes": 22_285_080_384,
    },
    {
        "id": "qwen3.5-35b-a3b-q3_k_m",
        "name": "Qwen3.5 35B A3B Q3_K_M",
        "filename": "Qwen_Qwen3.5-35B-A3B-Q3_K_M.gguf",
        "url": (
            "https://huggingface.co/bartowski/Qwen_Qwen3.5-35B-A3B-GGUF/"
            "resolve/main/Qwen_Qwen3.5-35B-A3B-Q3_K_M.gguf"
        ),
        "approx_params": 35_000_000_000,
        "quant": "Q3_K_M",
        "size_bytes": 17_117_951_808,
        "sha256": "eaef9194110fa86144b003e22f5058a3fb2810be0828c805ff0bec21601d2db8",
    },
]

_lock = threading.Lock()
_proc: subprocess.Popen | None = None
_log_thread: threading.Thread | None = None
_log_lines: list[str] = []
_allocation_lines: list[str] = []
_ready = False
_error: str | None = None
_loaded: dict | None = None
_placement: dict | None = None
_actual_allocation: dict | None = None
_tensor_split: str | None = None
_rpc_used: str | None = None
_schedule_mode: str | None = None
_launch_membership: dict | None = None
_admission_evidence: dict | None = None
_canary_evidence: dict | None = None
_persisted_pid: int | None = None
_diag_session: DiagnosticsSessionAnnotation | None = None
_refresh_rpc_cb: Callable[..., list[dict]] | None = None

_model_manager = ModelManager(MODELS_DIR, lambda: KNOWN_MODELS)

MAX_RESTART_ATTEMPTS = max(1, int(env("LLAMA_RESTART_MAX", "3") or "3"))
RESTART_BACKOFF_BASE = float(env("LLAMA_RESTART_BACKOFF", "2") or "2")
# Conservative cap: auto-reload only for tiny smoke models (no 14B/30B).
AUTO_RELOAD_MAX_BYTES = int(env("LLAMA_AUTO_RELOAD_MAX_BYTES", str(64 * 1024 * 1024)) or str(64 * 1024 * 1024))

# A dashboard restart must not erase the last accepted deployment description.
# The snapshot is advisory and is only exposed as attached state while the
# configured llama-server health endpoint is responding.
COORDINATOR_STATE_PATH = Path(
    env("COORDINATOR_STATE_PATH", str(MODELS_DIR / ".compute-kombinat-coordinator.json"))
)


def _persist_coordinator_state() -> None:
    with _lock:
        if not (_loaded and _placement and _actual_allocation):
            return
        process = _proc
        payload = {
            "schema_version": 1,
            "saved_at": time.time(),
            "pid": process.pid if process is not None and process.poll() is None else None,
            "loaded": deepcopy(_loaded),
            "placement": deepcopy(_placement),
            "actual_allocation": deepcopy(_actual_allocation),
            "tensor_split": _tensor_split,
            "rpc": _rpc_used,
            "schedule_mode": _schedule_mode,
            "membership": deepcopy(_launch_membership),
        }
    try:
        COORDINATOR_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = COORDINATOR_STATE_PATH.with_name(COORDINATOR_STATE_PATH.name + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(COORDINATOR_STATE_PATH)
    except (OSError, TypeError, ValueError):
        # Telemetry persistence must never make a successful load fail.
        return


def _restore_coordinator_state() -> None:
    global _loaded, _placement, _actual_allocation, _tensor_split, _rpc_used
    global _schedule_mode, _launch_membership, _persisted_pid
    try:
        payload = json.loads(COORDINATOR_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        return
    loaded = payload.get("loaded")
    placement = payload.get("placement")
    actual = payload.get("actual_allocation")
    if not all(isinstance(value, dict) for value in (loaded, placement, actual)):
        return
    _loaded = loaded
    _placement = placement
    if isinstance(actual, dict) and actual.get("source") == "health_verified":
        # Snapshots written by older dashboard builds used the old inner
        # verification label. Normalize it so API consumers cannot mistake
        # readiness evidence for observed device placement.
        actual = dict(actual)
        actual["verification"] = "health_verified"
    _actual_allocation = actual
    _tensor_split = payload.get("tensor_split")
    _rpc_used = payload.get("rpc")
    _schedule_mode = payload.get("schedule_mode")
    persisted_pid = payload.get("pid")
    _persisted_pid = persisted_pid if isinstance(persisted_pid, int) else None
    membership = payload.get("membership")
    _launch_membership = membership if isinstance(membership, dict) else None


_restore_coordinator_state()

_deployment_lock = threading.Lock()
_deployment: dict[str, Any] = {
    "state": "HEALTHY",
    "last_error": None,
    "restart_attempts": 0,
    "max_restart_attempts": MAX_RESTART_ATTEMPTS,
    "circuit_open": False,
    "next_restart_at": 0.0,
    "last_failure_at": 0.0,
    "backoff_sec": 0.0,
}
_inference_active = 0
_last_exit_noted: int | None = None
_joint_list_devices_cb: Callable[[str], list[dict]] | None = None


LOAD_FAILURE_OBSERVATION_SOURCE = "individual_tcp_rpc_probe"


@dataclass(frozen=True)
class LoadFailureObservation:
    """Endpoint-scoped diagnostics; never used to define inference membership."""

    source: str
    core_endpoints: tuple[str, ...]
    endpoint_reachability: tuple[tuple[str, bool | None], ...]


@dataclass(frozen=True)
class LastKnownGoodSnapshot:
    """Validated deployment state captured before a candidate load can unload it."""

    path: str
    model_id: str
    ctx: int
    profile: dict[str, Any]
    loaded: dict[str, Any]
    placement: dict[str, Any]
    actual_allocation: dict[str, Any]


class LoadCancelled(RuntimeError):
    """The operator cancelled an in-flight model load."""


class LoadRecoveryError(RuntimeError):
    """Candidate load failed after a bounded attempt to restore the prior model."""

    def __init__(
        self,
        load_error: str,
        recovery_result: dict[str, Any],
    ) -> None:
        self.load_error = load_error
        self.recovery_result = recovery_result
        if recovery_result.get("accepting_requests"):
            outcome = "last-known-good model was restored; requested load was not applied"
        else:
            outcome = (
                "last-known-good recovery stopped: "
                f"{recovery_result.get('reason') or 'recovery failed'}"
            )
        super().__init__(f"{load_error}; {outcome}")


def llama_base_url() -> str:
    return f"http://{LLAMA_SERVER_HOST}:{LLAMA_SERVER_PORT}"


def catalog_by_id() -> dict[str, dict]:
    return {row["id"]: row for row in KNOWN_MODELS}


def scan_local_ggufs(directory: Path | None = None) -> list[dict]:
    root = directory or MODELS_DIR
    if not root.is_dir():
        return []
    by_name = {row["filename"]: row for row in KNOWN_MODELS}
    found: list[dict] = []
    for path in sorted(root.glob("*.gguf")):
        if not path.is_file():
            continue
        known = by_name.get(path.name)
        size = path.stat().st_size
        if known:
            found.append(
                {
                    "id": known["id"],
                    "name": known["name"],
                    "filename": path.name,
                    "path": str(path),
                    "size_bytes": size,
                    "approx_params": known.get("approx_params"),
                    "quant": known.get("quant"),
                    "catalog": True,
                    "ready": True,
                }
            )
        else:
            found.append(
                {
                    "id": path.stem,
                    "name": path.stem,
                    "filename": path.name,
                    "path": str(path),
                    "size_bytes": size,
                    "approx_params": None,
                    "quant": None,
                    "catalog": False,
                    "ready": True,
                }
            )
    return found


def list_gguf_models() -> list[dict]:
    """Catalog entries merged with files present under MODELS_DIR."""
    local = {row["filename"]: row for row in scan_local_ggufs()}
    merged: list[dict] = []
    seen: set[str] = set()
    for row in KNOWN_MODELS:
        filename = row["filename"]
        seen.add(filename)
        on_disk = local.get(filename)
        merged.append(
            {
                **row,
                "path": on_disk["path"] if on_disk else None,
                "present": on_disk is not None,
                "ready": on_disk is not None,
                "size_bytes": on_disk["size_bytes"] if on_disk else row.get("size_bytes"),
            }
        )
    for filename, row in local.items():
        if filename in seen:
            continue
        merged.append({**row, "present": True, "ready": True})
    return merged


def resolve_model_path(spec: str) -> tuple[Path, dict]:
    text = (spec or "").strip()
    if not text:
        raise ValueError("Choose a model first.")
    path = Path(text)
    if path.is_file():
        meta = _meta_for_path(path)
        return path, meta
    for row in KNOWN_MODELS:
        if text == row["id"] or text == row["filename"] or text == row["name"]:
            candidate = MODELS_DIR / row["filename"]
            if not candidate.is_file():
                raise FileNotFoundError(f"{row['filename']} is not in {MODELS_DIR}.")
            return candidate, row
    candidate = MODELS_DIR / text
    if candidate.is_file():
        return candidate, _meta_for_path(candidate)
    if not text.lower().endswith(".gguf"):
        candidate = MODELS_DIR / f"{text}.gguf"
        if candidate.is_file():
            return candidate, _meta_for_path(candidate)
    raise FileNotFoundError(f"Model {text!r} was not found.")


def _meta_for_path(path: Path) -> dict:
    for row in KNOWN_MODELS:
        if row["filename"] == path.name:
            return row
    return {
        "id": path.stem,
        "name": path.stem,
        "filename": path.name,
        "approx_params": None,
        "quant": None,
        "size_bytes": path.stat().st_size,
    }


def model_file_mib(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def estimate_kv_mib(ctx: int, approx_params: int | None) -> float:
    """Rough KV cache footprint for placement (not exact)."""
    params = approx_params or 1_000_000_000
    scale = max(0.02, params / 1_000_000_000)
    return (ctx / 2048.0) * 64.0 * scale


def resolve_schedule_mode(mode: str | None = None) -> str:
    text = (mode or SCHEDULE_MODE or "fastest").strip().lower()
    if text not in VALID_SCHEDULE_MODES:
        return "fastest"
    return text


def heuristic_n_layers(weight_mib: float) -> int:
    """Block count when GGUF profile is unavailable (matches layer_split.with_shares)."""
    if weight_mib <= 0:
        return 1
    return max(1, int(round(weight_mib / 80.0)))


def _device_is_online(dev: dict, online_endpoints: set[str] | None) -> bool:
    if dev.get("online") is False or dev.get("worker") == "down":
        return False
    if online_endpoints is None:
        return True
    endpoint = str(dev.get("endpoint") or "")
    host = endpoint.rsplit(":", 1)[0] if endpoint else ""
    online_hosts = {e.rsplit(":", 1)[0] for e in online_endpoints}
    return endpoint in online_endpoints or (host and host in online_hosts)


def partition_rpc_devices(
    rpc_devices: list[dict],
    online_endpoints: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Split into online devices (for scheduling) and explicitly marked offline."""
    online: list[dict] = []
    offline: list[dict] = []
    for raw in rpc_devices:
        row = dict(raw)
        if _device_is_online(row, online_endpoints):
            row["online"] = True
            online.append(row)
        else:
            row["online"] = False
            if "worker" not in row or row.get("worker") is None:
                row["worker"] = "down"
            offline.append(row)
    return online, offline


def load_model_profile(path: Path | None) -> dict[str, Any] | None:
    if path is None or _profile_gguf is None:
        return None
    try:
        profile = _profile_gguf(path)
    except Exception:  # noqa: BLE001 — defensive optional helper
        return None
    if not isinstance(profile, dict):
        return None
    return profile


def optional_layer_ms_map(_endpoints: Iterable[str] | None = None) -> dict[str, float] | None:
    """Load measured layer_ms map when device_profiles is available.

    Current device_profiles.get_layer_ms_map() takes an optional store path and
    returns all known endpoints; ``_endpoints`` is reserved for future filtering.
    """
    del _endpoints
    if _get_layer_ms_map is None:
        return None
    try:
        mapping = _get_layer_ms_map()
    except TypeError:
        try:
            mapping = _get_layer_ms_map(None)
        except Exception:  # noqa: BLE001
            return None
    except Exception:  # noqa: BLE001
        return None
    return mapping if isinstance(mapping, dict) else None


def optional_rtt_map(_endpoints: Iterable[str] | None = None) -> dict[str, float] | None:
    del _endpoints
    if _get_rtt_map is None:
        return None
    try:
        mapping = _get_rtt_map()
    except TypeError:
        try:
            mapping = _get_rtt_map(None)
        except Exception:  # noqa: BLE001
            return None
    except Exception:  # noqa: BLE001
        return None
    return mapping if isinstance(mapping, dict) else None


def optional_layer_ms_device_map() -> dict[str, float] | None:
    if _get_layer_ms_by_device is None:
        return None
    try:
        mapping = _get_layer_ms_by_device()
    except Exception:  # noqa: BLE001
        return None
    return mapping if isinstance(mapping, dict) else None


def optional_rtt_device_map() -> dict[str, float] | None:
    if _get_rtt_by_device is None:
        return None
    try:
        mapping = _get_rtt_by_device()
    except Exception:  # noqa: BLE001
        return None
    return mapping if isinstance(mapping, dict) else None


def _placement_failure(
    mode: str,
    error: str,
    *,
    n_layers: int = 0,
    min_devices: int = 2,
    weight_mib: float = 0.0,
    kv_mib: float = 0.0,
) -> dict[str, Any]:
    """Structured fail-closed placement result (never invents a split)."""
    return {
        "ok": False,
        "mode": mode,
        "tensor_split": "",
        "predicted_devices": [],
        "devices": [],
        "excluded": [],
        "n_layers": int(n_layers),
        "estimated_time_ms": None,
        "rpc_overhead_ms": None,
        "need_mib": 0.0,
        "weight_mib": float(weight_mib),
        "kv_mib": float(kv_mib),
        "margin_mib": PLACEMENT_MARGIN_MIB,
        "have_mib": 0.0,
        "min_devices": int(min_devices),
        "error": str(error or "Placement is unavailable."),
        "predicted": True,
        "available": False,
    }


def estimate_placement(
    rpc_devices: list[dict],
    model_mib: float,
    ctx: int,
    approx_params: int | None,
    phone_hosts: set[str] | None,
    *,
    mode: str | None = None,
    n_layers: int | None = None,
    layer_sizes_mib: list[float] | None = None,
    online_endpoints: set[str] | None = None,
    model_path: Path | str | None = None,
    kv_mib: float | None = None,
    min_devices: int = 2,
) -> dict:
    """Predict layer placement via Adaptive Layer Scheduler (schedule_layers)."""
    schedule_mode = resolve_schedule_mode(mode)
    path = Path(model_path) if model_path else None
    gguf_info = None
    if path is not None and path.is_file():
        # A readable GGUF is authoritative. Malformed/truncated metadata must
        # fail closed rather than silently falling back to heuristics.
        try:
            import gguf_inspect as _gguf_inspect

            gguf_info = _gguf_inspect.inspect_gguf(path)
        except Exception as exc:  # noqa: BLE001 — fail closed on inspector errors
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid or malformed: {path}: {exc}",
                min_devices=min_devices,
            )
        if gguf_info is None:
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid or malformed: {path}: inspector unavailable",
                min_devices=min_devices,
            )
        if not gguf_info.ok:
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid or malformed: {path}: "
                f"{gguf_info.error or 'unknown error'}",
                min_devices=min_devices,
            )
        if gguf_info.data_truncated:
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid (truncated tensor payload): {path}",
                min_devices=min_devices,
            )
        if int(gguf_info.n_layers) <= 0:
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid: {path} declares no layers",
                min_devices=min_devices,
            )
        if len(gguf_info.layer_bytes) != int(gguf_info.n_layers):
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid: {path} layer byte table is inconsistent",
                min_devices=min_devices,
            )

    profile = load_model_profile(path)

    weight_mib = float(model_mib)
    layers = n_layers
    sizes = layer_sizes_mib
    if profile:
        if profile.get("weight_mib") is not None:
            weight_mib = float(profile["weight_mib"])
        elif profile.get("size_mib") is not None:
            weight_mib = float(profile["size_mib"])
        if layers is None and profile.get("n_layers") is not None:
            layers = int(profile["n_layers"])
        if sizes is None and profile.get("layer_sizes_mib"):
            sizes = list(profile["layer_sizes_mib"])

    # Prefer exact GGUF tensor metadata over heuristics/profile stubs so
    # placement and admission agree on real layer count (including uneven
    # MoE layers) and exact tensor weight bytes (excluding file padding).
    if gguf_info is not None:
        layers = int(gguf_info.n_layers)
        sizes = list(gguf_info.layer_sizes_mib)
        # Match the admission controller's deterministic policy for
        # non-layer tensors: embedding on the first slot, output and global
        # norms on the last slot. This keeps the scheduler's layer budget
        # reconciled with actual GGUF bytes.
        if sizes:
            sizes[0] += gguf_info.embedding_bytes / (1024 * 1024)
            sizes[-1] += (
                gguf_info.output_bytes
                + gguf_info.norm_bytes
                + gguf_info.other_bytes
            ) / (1024 * 1024)
        weight_mib = gguf_info.total_bytes / (1024 * 1024)

    if layers is None:
        layers = heuristic_n_layers(weight_mib)

    if kv_mib is None:
        if profile and profile.get("kv_mib") is not None:
            kv_mib = float(profile["kv_mib"])
        else:
            kv_mib = estimate_kv_mib(ctx, approx_params)

    online_devs, offline_devs = partition_rpc_devices(rpc_devices, online_endpoints)
    # Mark offline explicitly so schedule_layers / build_budgets exclude them.
    for row in offline_devs:
        row["online"] = False
        row["worker"] = row.get("worker") or "down"

    # Pass only online devices into the scheduler; attach offline as excluded later.
    endpoints = [str(d["endpoint"]) for d in online_devs if d.get("endpoint")]
    layer_ms = optional_layer_ms_map(endpoints)
    rtt = optional_rtt_map(endpoints)
    layer_ms_by_device = optional_layer_ms_device_map()
    rtt_by_device = optional_rtt_device_map()

    # When ≥2 online workers, distributed placement is mandatory (min_devices≥2).
    effective_min = min_devices
    if len(online_devs) >= 2:
        effective_min = max(2, min_devices)

    plan = schedule_layers(
        online_devs,
        model_mib=weight_mib,
        n_layers=int(layers),
        layer_sizes_mib=sizes,
        mode=schedule_mode,  # type: ignore[arg-type]
        ctx=ctx,
        kv_mib=float(kv_mib),
        phone_hosts=phone_hosts,
        online_endpoints=None,  # already filtered to online
        layer_ms_by_endpoint=layer_ms,
        rtt_by_endpoint=rtt,
        layer_ms_by_device=layer_ms_by_device,
        rtt_by_device=rtt_by_device,
        min_devices=effective_min,
    )
    payload = plan.as_dict()
    predicted = list(payload.get("devices") or [])
    excluded = list(payload.get("excluded") or [])
    for row in offline_devs:
        excluded.append(
            {
                "endpoint": str(row.get("endpoint") or ""),
                "kind": str(row.get("kind") or ""),
                "reason": "RPC worker offline",
                "id": str(row.get("id") or ""),
            }
        )

    need_mib = weight_mib + float(kv_mib) + PLACEMENT_MARGIN_MIB
    result = {
        "ok": bool(payload.get("ok")),
        "mode": schedule_mode,
        "tensor_split": payload.get("tensor_split") or "",
        "predicted_devices": predicted,
        "devices": predicted,  # compat alias
        "excluded": excluded,
        "n_layers": payload.get("n_layers") or layers,
        "estimated_time_ms": payload.get("estimated_time_ms"),
        "rpc_overhead_ms": payload.get("rpc_overhead_ms"),
        "need_mib": payload.get("need_mib") if payload.get("need_mib") else need_mib,
        "weight_mib": weight_mib,
        "kv_mib": float(kv_mib),
        "margin_mib": PLACEMENT_MARGIN_MIB,
        "have_mib": payload.get("have_mib"),
        "min_devices": effective_min,
        "error": payload.get("error") or "",
        "predicted": True,
    }
    if not result["ok"] and not result["error"]:
        result["error"] = "Model does not fit the cluster under the current schedule."
    return result


def _metadata_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not (number == number) or number in (float("inf"), float("-inf")):
        return None
    return number


def inspect_model_metadata(
    spec_or_path: str | Path,
    meta: dict | None = None,
) -> dict[str, Any]:
    """Return JSON-safe model metadata, GGUF-inspected when readable.

    Readable malformed/truncated GGUF files fail closed with
    ``ok=False, available=False`` and an actionable error. Unknown values are
    ``None`` rather than fabricated sizes.
    """
    provided_meta = dict(meta) if isinstance(meta, Mapping) else {}
    raw_text = str(spec_or_path).strip() if spec_or_path is not None else ""
    direct = (
        spec_or_path
        if isinstance(spec_or_path, Path)
        else (Path(raw_text) if raw_text else None)
    )
    path: Path | None = None
    resolved_meta: dict[str, Any] = {}
    resolve_error: str | None = None
    if direct is not None and raw_text and direct.is_file():
        path = direct
        try:
            resolved_meta = dict(_meta_for_path(path) or {})
        except Exception:  # noqa: BLE001 — metadata lookup must not raise
            resolved_meta = {}
        resolved_meta.update(provided_meta)
    elif not raw_text:
        resolve_error = "Choose a model first."
        resolved_meta = dict(provided_meta)
    else:
        try:
            path, resolved = resolve_model_path(raw_text)
            resolved_meta = dict(resolved or {})
        except Exception as exc:  # noqa: BLE001 — return structured error
            resolve_error = str(exc) or f"Model {raw_text!r} was not found."
            resolved_meta = dict(provided_meta)
        else:
            resolved_meta.update(provided_meta)

    def _base(
        *,
        ok: bool,
        available: bool,
        error: str | None,
        metadata_source: str | None,
        path_value: str | None,
        file_size_bytes: int | None,
    ) -> dict[str, Any]:
        filename = resolved_meta.get("filename") or (
            Path(path_value).name if path_value else None
        )
        model_id = resolved_meta.get("id") or resolved_meta.get("model_id")
        if model_id is None and filename:
            model_id = Path(str(filename)).stem
        name = resolved_meta.get("name") or (
            Path(str(filename)).stem if filename else None
        )
        size_mib = (
            float(file_size_bytes) / (1024.0 * 1024.0)
            if file_size_bytes is not None
            else None
        )
        return {
            "ok": bool(ok),
            "available": bool(available),
            "error": error,
            "metadata_source": metadata_source,
            "model_id": str(model_id) if model_id is not None else None,
            "name": str(name) if name is not None else None,
            "filename": str(filename) if filename is not None else None,
            "path": path_value,
            "file_size_bytes": (
                int(file_size_bytes) if file_size_bytes is not None else None
            ),
            "file_size_mib": size_mib,
            "tensor_weight_bytes": None,
            "tensor_weight_mib": None,
            "architecture": None,
            "quant": resolved_meta.get("quant"),
            "n_layers": None,
            "transformer_blocks": None,
            "prediction_blocks": None,
            "prediction_layers": None,
            "context_length": None,
            "moe": None,
            "expert_count": None,
            "block_count": None,
            "approx_params": resolved_meta.get("approx_params"),
        }

    if path is None or not path.is_file():
        hint_path = str(direct) if isinstance(direct, Path) and raw_text else None
        return _base(
            ok=False,
            available=False,
            error=resolve_error or f"Model file was not found: {raw_text!r}",
            metadata_source=None,
            path_value=hint_path,
            file_size_bytes=None,
        )

    try:
        actual_size = int(path.stat().st_size)
    except OSError:
        actual_size = None

    try:
        import gguf_inspect as _gguf_inspect

        info = _gguf_inspect.inspect_gguf(path)
    except Exception as exc:  # noqa: BLE001 — fail closed on inspector errors
        result = _base(
            ok=False,
            available=False,
            error=f"GGUF model metadata is invalid or malformed: {path}: {exc}",
            metadata_source=None,
            path_value=str(path),
            file_size_bytes=actual_size,
        )
        return result

    if info is None or not info.ok:
        reason = info.error if info is not None else "inspector unavailable"
        return _base(
            ok=False,
            available=False,
            error=(
                f"GGUF model metadata is invalid or malformed: {path}: "
                f"{reason or 'unknown error'}"
            ),
            metadata_source=None,
            path_value=str(path),
            file_size_bytes=actual_size,
        )

    if info.data_truncated:
        return _base(
            ok=False,
            available=False,
            error=f"GGUF model metadata is invalid (truncated tensor payload): {path}",
            metadata_source=None,
            path_value=str(path),
            file_size_bytes=actual_size,
        )

    if int(info.n_layers) <= 0:
        return _base(
            ok=False,
            available=False,
            error=f"GGUF model metadata is invalid: {path} declares no layers",
            metadata_source=None,
            path_value=str(path),
            file_size_bytes=actual_size,
        )

    file_size_bytes = actual_size if actual_size is not None else int(info.file_size_bytes)
    result = _base(
        ok=True,
        available=True,
        error=None,
        metadata_source="gguf",
        path_value=str(path),
        file_size_bytes=file_size_bytes,
    )
    tensor_bytes = int(info.total_bytes)
    result.update(
        {
            "tensor_weight_bytes": tensor_bytes,
            "tensor_weight_mib": float(tensor_bytes) / (1024.0 * 1024.0),
            "architecture": info.architecture,
            "quant": info.quant if info.quant is not None else resolved_meta.get("quant"),
            "n_layers": int(info.n_layers),
            "transformer_blocks": int(info.transformer_blocks),
            "prediction_blocks": int(info.prediction_blocks),
            "prediction_layers": [int(layer) for layer in info.prediction_layers],
            "context_length": info.context_length,
            "moe": info.moe,
            "expert_count": info.expert_count,
            "block_count": info.block_count,
        }
    )
    return result


def _fingerprint_device_rows(
    devices: Iterable[Mapping[str, Any]] | None,
    *,
    phone_hosts: set[str] | None = None,
    plan: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    plan_kind: dict[tuple[str, str], str] = {}
    plan_usable: dict[tuple[str, str], Any] = {}
    if isinstance(plan, Mapping):
        for key in ("predicted_devices", "devices", "excluded"):
            for row in plan.get(key) or []:
                if not isinstance(row, Mapping):
                    continue
                endpoint = str(row.get("endpoint") or "")
                rid = str(row.get("id") or "")
                if row.get("kind") not in (None, ""):
                    kind = str(row.get("kind"))
                    plan_kind[(endpoint, rid)] = kind
                    plan_kind.setdefault((endpoint, ""), kind)
                if row.get("usable_mib") is not None:
                    plan_usable[(endpoint, rid)] = row.get("usable_mib")
                    plan_usable.setdefault((endpoint, ""), row.get("usable_mib"))
    normalized: list[dict[str, Any]] = []
    for row in devices or []:
        if not isinstance(row, Mapping):
            continue
        endpoint = str(row.get("endpoint") or "")
        rid = str(row.get("id") or "")
        kind = row.get("kind")
        if kind in (None, ""):
            kind = plan_kind.get((endpoint, rid)) or plan_kind.get((endpoint, "")) or ""
        total = _metadata_number(row.get("total_mib"))
        free = _metadata_number(row.get("free_mib"))
        if not kind and endpoint:
            try:
                from layer_split import classify as _classify

                kind = _classify(endpoint, int(total or 0), 0, phone_hosts)[0]
            except Exception:  # noqa: BLE001 — best-effort identity enrichment
                kind = ""
        usable = _metadata_number(row.get("usable_mib"))
        if usable is None:
            usable = _metadata_number(row.get("weight_budget_mib"))
        if usable is None:
            usable = _metadata_number(
                plan_usable.get((endpoint, rid), plan_usable.get((endpoint, "")))
            )
        # Volatile RPC free-memory jitter (a few tens of MiB) must not make
        # an otherwise identical placement preview look stale. Bucket memory
        # to 1 GiB; plan layer ranges/splits are included exactly below, so a
        # real placement change still invalidates the fingerprint.
        def _bucket(value: Any) -> int | None:
            number = _metadata_number(value)
            return None if number is None else int(round(float(number) / 1024.0))

        entry: dict[str, Any] = {
            "endpoint": endpoint,
            "id": rid,
            "kind": str(kind or ""),
            "total_mib": total,
            "free_mib_bucket": _bucket(free),
            "usable_mib_bucket": _bucket(usable),
        }
        for extra_key in ("layers", "split", "layer_range"):
            if row.get(extra_key) is not None:
                entry[extra_key] = row.get(extra_key)
        normalized.append(entry)
    normalized.sort(key=lambda item: (item["endpoint"], item["id"]))
    return normalized


def placement_preview_fingerprint(
    preview_or_model: Mapping[str, Any] | str | Path | None = None,
    *,
    model: Mapping[str, Any] | str | Path | None = None,
    ctx: int | None = None,
    mode: str | None = None,
    auto_distribute: bool | None = None,
    devices: Iterable[Mapping[str, Any]] | None = None,
    rpc_devices: Iterable[Mapping[str, Any]] | None = None,
    model_path: str | Path | None = None,
    model_metadata: Mapping[str, Any] | None = None,
    phone_hosts: set[str] | None = None,
) -> str:
    """Stable sha256 fingerprint of model, strategy/context and device memory."""
    preview: Mapping[str, Any] | None = None
    if isinstance(preview_or_model, Mapping):
        if "model" in preview_or_model or (
            "ctx" in preview_or_model
            and "devices" in preview_or_model
            and "plan" in preview_or_model
        ):
            preview = preview_or_model
        elif model is None and model_metadata is None:
            model = preview_or_model
    elif preview_or_model is not None and model is None and model_metadata is None:
        if model_path is None:
            model = preview_or_model
    if model_metadata is not None and model is None:
        model = model_metadata
    if model is None and model_path is not None:
        model = model_path
    if preview is not None:
        if model is None:
            model = preview.get("model")
        if ctx is None:
            ctx = preview.get("ctx")
        if mode is None:
            mode = preview.get("mode")
        if auto_distribute is None:
            auto_distribute = preview.get("auto_distribute")
        if devices is None and rpc_devices is None:
            devices = preview.get("devices") or []

    if isinstance(model, Mapping):
        model_info = dict(model)
    elif model is not None:
        model_info = inspect_model_metadata(model)
    else:
        model_info = {}

    prediction_layers = model_info.get("prediction_layers")
    if isinstance(prediction_layers, (list, tuple)):
        prediction_layers = [int(layer) for layer in prediction_layers]
    elif prediction_layers is None:
        prediction_layers = []
    model_payload: dict[str, Any] = {
        "path": model_info.get("path"),
        "model_id": model_info.get("model_id") or model_info.get("id"),
        "filename": model_info.get("filename"),
        "file_size_bytes": model_info.get(
            "file_size_bytes", model_info.get("size_bytes")
        ),
        "file_size_mib": model_info.get("file_size_mib"),
        "tensor_weight_bytes": model_info.get(
            "tensor_weight_bytes", model_info.get("total_bytes")
        ),
        "tensor_weight_mib": model_info.get("tensor_weight_mib"),
        "architecture": model_info.get("architecture"),
        "quant": model_info.get("quant"),
        "n_layers": model_info.get("n_layers"),
        "transformer_blocks": model_info.get("transformer_blocks"),
        "prediction_blocks": model_info.get("prediction_blocks"),
        "prediction_layers": prediction_layers,
        "context_length": model_info.get("context_length"),
        "moe": model_info.get("moe"),
        "expert_count": model_info.get("expert_count"),
    }
    model_path_value = model_payload.get("path")
    if isinstance(model_path_value, str) and model_path_value:
        try:
            candidate = Path(model_path_value)
            if candidate.is_file():
                model_payload["mtime_ns"] = int(candidate.stat().st_mtime_ns)
        except OSError:
            pass

    device_source = devices if devices is not None else rpc_devices
    snapshot = _fingerprint_device_rows(device_source, phone_hosts=phone_hosts)
    payload = {
        "version": 1,
        "model": model_payload,
        "ctx": int(ctx) if ctx is not None else 2048,
        "mode": resolve_schedule_mode(mode),
        "auto_distribute": bool(True if auto_distribute is None else auto_distribute),
        "devices": snapshot,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _preview_capacity(
    plan: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    plan = plan if isinstance(plan, Mapping) else {}
    meta = metadata if isinstance(metadata, Mapping) else {}
    weight_mib = _metadata_number(plan.get("weight_mib"))
    if weight_mib is None:
        weight_mib = _metadata_number(meta.get("tensor_weight_mib")) or 0.0
    kv_mib = _metadata_number(plan.get("kv_mib")) or 0.0
    margin_mib = _metadata_number(plan.get("margin_mib"))
    if margin_mib is None:
        margin_mib = float(PLACEMENT_MARGIN_MIB)
    have_mib = _metadata_number(plan.get("have_mib")) or 0.0
    need_mib = _metadata_number(plan.get("need_mib"))
    if need_mib is None or need_mib <= 0:
        need_mib = weight_mib + kv_mib + margin_mib
    sufficient = bool(plan.get("ok"))
    # ``have_mib`` comes from layer_split's weight budgets, which are already
    # net of per-device KV/compute/RPC/safety reserves. A schedulable plan is
    # therefore sufficient with zero deficit; comparing gross ``need_mib``
    # against net ``have_mib`` would report a contradictory deficit.
    deficit_mib = 0.0 if sufficient else max(0.0, need_mib - have_mib)
    if sufficient:
        headroom = max(0.0, have_mib - weight_mib)
        message = (
            f"Model fits: weights {weight_mib:.1f} MiB, {have_mib:.1f} MiB "
            f"allocatable after reserves ({headroom:.1f} MiB headroom)."
        )
    elif deficit_mib > 0 and weight_mib > 0:
        message = (
            f"Insufficient capacity: need {need_mib:.1f} MiB "
            f"(weights {weight_mib:.1f} MiB + KV {kv_mib:.1f} MiB) but only "
            f"{have_mib:.1f} MiB is allocatable; free at least "
            f"{deficit_mib:.1f} MiB of device memory, reduce context, "
            "or choose a smaller quant."
        )
    else:
        reason = str(plan.get("error") or "placement could not be scheduled")
        message = f"Insufficient capacity: {reason}"
    return {
        "sufficient": sufficient,
        "need_mib": need_mib,
        "allocatable_mib": have_mib,
        "have_mib": have_mib,
        "deficit_mib": deficit_mib,
        "message": message,
        "weight_mib": weight_mib,
        "kv_mib": kv_mib,
        "margin_mib": margin_mib,
    }


def build_placement_preview(
    model_spec_or_path: str | Path,
    *,
    rpc_devices: Iterable[Mapping[str, Any]],
    online_endpoints: Iterable[str] | None = None,
    phone_hosts: set[str] | None = None,
    mode: str = "fastest",
    ctx: int = 2048,
    auto_distribute: bool = True,
    approx_params: int | None = None,
    min_devices: int | None = None,
) -> dict[str, Any]:
    """Preview placement using the exact estimate_placement/GGUF planner."""
    computed_at = time.time()
    schedule_mode = resolve_schedule_mode(mode)
    auto_flag = bool(auto_distribute)
    devices_input = [
        dict(row) for row in (rpc_devices or []) if isinstance(row, Mapping)
    ]
    online_set = (
        None
        if online_endpoints is None
        else {str(endpoint) for endpoint in online_endpoints if str(endpoint)}
    )
    phone_set = set(phone_hosts) if phone_hosts else None
    metadata = inspect_model_metadata(model_spec_or_path)
    warnings: list[str] = []

    ctx_value = ctx
    ctx_error: str | None = None
    try:
        parsed_ctx = int(ctx)
    except (TypeError, ValueError):
        parsed_ctx = 2048
        ctx_error = "ctx must be a positive integer."
    if ctx_error is None and parsed_ctx <= 0:
        ctx_error = "ctx must be a positive integer."
    if ctx_error is not None:
        ctx_value = ctx
    else:
        ctx_value = parsed_ctx

    online_devices, _offline_devices = partition_rpc_devices(
        [dict(row) for row in devices_input], online_set
    )

    def _finish(
        ok: bool,
        available: bool,
        error: str | None,
        plan: dict[str, Any],
    ) -> dict[str, Any]:
        devices_top = list(
            plan.get("predicted_devices") or plan.get("devices") or []
        ) if isinstance(plan, Mapping) else []
        excluded_top = list(plan.get("excluded") or []) if isinstance(plan, Mapping) else []
        capacity = _preview_capacity(plan, metadata)
        fingerprint = placement_preview_fingerprint(
            model=metadata,
            ctx=ctx_value if isinstance(ctx_value, int) else 2048,
            mode=schedule_mode,
            auto_distribute=auto_flag,
            devices=devices_top,
            phone_hosts=phone_set,
        )
        return {
            "ok": bool(ok),
            "available": bool(available),
            "error": error,
            "warnings": list(warnings),
            "model": metadata,
            "ctx": ctx_value,
            "mode": schedule_mode,
            "auto_distribute": auto_flag,
            "plan": plan,
            "devices": devices_top,
            "excluded": excluded_top,
            "capacity": capacity,
            "fingerprint": fingerprint,
            "computed_at": computed_at,
        }

    if not metadata.get("ok"):
        error = str(metadata.get("error") or "Model metadata is unavailable.")
        plan = _placement_failure(
            schedule_mode,
            error,
            min_devices=2 if min_devices is None else max(1, int(min_devices)),
        )
        return _finish(False, False, error, plan)

    if ctx_error is not None:
        plan = _placement_failure(
            schedule_mode,
            ctx_error,
            n_layers=int(metadata.get("n_layers") or 0),
            min_devices=2 if min_devices is None else max(1, int(min_devices)),
            weight_mib=float(metadata.get("tensor_weight_mib") or 0.0),
        )
        return _finish(False, False, ctx_error, plan)

    effective_approx = (
        approx_params
        if approx_params is not None
        else metadata.get("approx_params")
    )

    if not online_devices:
        error = "No online RPC devices are available for placement."
        plan = _placement_failure(
            schedule_mode,
            error,
            n_layers=int(metadata.get("n_layers") or 0),
            min_devices=1 if min_devices is None else max(1, int(min_devices)),
            weight_mib=float(metadata.get("tensor_weight_mib") or 0.0),
            kv_mib=estimate_kv_mib(parsed_ctx, effective_approx),
        )
        return _finish(False, False, error, plan)

    if min_devices is None:
        desired_min = 1 if len(online_devices) < 2 else 2
    else:
        desired_min = max(1, int(min_devices))

    plan = estimate_placement(
        [dict(row) for row in devices_input],
        float(metadata.get("tensor_weight_mib") or 0.0),
        parsed_ctx,
        effective_approx,
        phone_set,
        mode=schedule_mode,
        online_endpoints=online_set,
        model_path=metadata.get("path"),
        min_devices=desired_min,
    )
    if plan.get("ok"):
        return _finish(True, True, None, plan)
    error = str(
        plan.get("error")
        or "Model does not fit the cluster under the current schedule."
    )
    return _finish(False, True, error, plan)


def _server_binary() -> Path:
    if LOCAL_LLAMA_SERVER.is_file():
        return LOCAL_LLAMA_SERVER
    for sub in ("llama-b13501-win-cuda", "llama-b11200-win-cuda", "llama-b11200-win-vulkan", "llama-b11200-win"):
        candidate = Path.home() / sub / "llama-server.exe"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"llama-server was not found at {LOCAL_LLAMA_SERVER}.")


def _rpc_has_loopback(rpc: str) -> bool:
    for part in (rpc or "").split(","):
        host = part.strip().rsplit(":", 1)[0].strip().strip("[]").lower()
        if host in {"127.0.0.1", "localhost", "::1"}:
            return True
    return False


def validate_device_ids(devices: list[dict]) -> list[str]:
    """Return ordered RPC device ids; reject missing or duplicate ids."""
    ids: list[str] = []
    seen: set[str] = set()
    for index, raw in enumerate(devices):
        rid = str(raw.get("id") or "").strip()
        if not rid:
            raise ValueError(f"RPC device at index {index} is missing an id.")
        key = rid.upper()
        if key in seen:
            raise ValueError(f"Duplicate RPC device id {rid!r}.")
        seen.add(key)
        ids.append(rid)
    return ids


def _parse_rpc_endpoints(rpc: str) -> tuple[str, ...]:
    raw = str(rpc or "").strip()
    if not raw:
        raise _launch_plan.PlanValidationError("ordered --rpc endpoint list is required")
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise _launch_plan.PlanValidationError("ordered --rpc endpoint list is required")
    endpoints: list[str] = []
    for part in parts:
        normalized = normalize_endpoint(part)
        if not normalized or not _launch_plan.valid_endpoint(normalized):
            raise _launch_plan.PlanValidationError(f"invalid RPC endpoint {part!r}")
        if normalized in endpoints:
            raise _launch_plan.PlanValidationError(
                f"duplicate RPC endpoint {normalized!r}"
            )
        endpoints.append(normalized)
    return tuple(endpoints)


def offload_device_csv(
    rpc: str,
    devices: list[dict] | None,
    *,
    device_enumeration: list[dict] | None = None,
    selected_device_keys: Iterable[str] | None = None,
) -> str | None:
    """Build --device from strictly resolved global runtime RPC ids.

    ``rpc`` is the exact ordered endpoint list emitted in argv. ``devices`` are
    the selected ordered slots; ``device_enumeration`` is the complete
    enumeration of every device exposed by those endpoints (including omitted
    devices). If no explicit enumeration is supplied the provided devices are
    the complete enumeration. Never invents local RPC0.. placeholders.
    """
    if not devices:
        return None
    endpoints = _parse_rpc_endpoints(rpc)
    selected_rows = [dict(row) for row in devices if isinstance(row, Mapping)]
    if device_enumeration is not None:
        enumeration_rows = [dict(row) for row in device_enumeration if isinstance(row, Mapping)]
        if selected_device_keys is not None:
            keys = {str(key).strip() for key in selected_device_keys if str(key).strip()}
            selected_rows = []
            for row in enumeration_rows:
                endpoint = _launch_plan.device_row_endpoint(row)
                try:
                    key = _launch_plan.persistent_device_key(row, endpoint)
                except _launch_plan.PlanValidationError:
                    key = ""
                if key in keys:
                    selected_rows.append(dict(row))
    else:
        enumeration_rows = [dict(row) for row in (devices or []) if isinstance(row, Mapping)]
        if selected_device_keys is not None:
            keys = {str(key).strip() for key in selected_device_keys if str(key).strip()}
            def _matches(row: Mapping) -> bool:
                endpoint = _launch_plan.device_row_endpoint(row)
                try:
                    return _launch_plan.persistent_device_key(row, endpoint) in keys
                except _launch_plan.PlanValidationError:
                    return False
            selected_rows = [dict(row) for row in enumeration_rows if _matches(row)]
    resolution = _launch_plan.resolve_rpc_device_ids(
        selected_rows, enumeration_rows, endpoints
    )
    return ",".join(resolution.runtime_device_ids)


def runtime_flags_fingerprint(ctx: int) -> dict[str, Any]:
    """Stable runtime flags baked into llama-server argv (reuse / diagnostics)."""
    return {
        "ctx": int(ctx),
        "batch": 128,
        "ubatch": 64,
        "parallel": 1,
        "ngl": 999,
        "split_mode": "layer",
        "jinja": True,
        **runtime_flags_snapshot(),
    }


def _profile_name_and_endpoints(
    profile: LaunchProfileAnnotation | dict | None,
) -> tuple[str, list[str]]:
    if profile is None and get_core_profile is not None:
        profile = get_core_profile()
    if isinstance(profile, dict):
        name = str(profile.get("name") or CORE_PROFILE_NAME)
        endpoints = [normalize_endpoint(str(e)) for e in (profile.get("endpoints") or []) if e]
        return name, endpoints
    if profile is not None and hasattr(profile, "endpoints"):
        name = str(getattr(profile, "name", CORE_PROFILE_NAME))
        endpoints = [normalize_endpoint(str(e)) for e in profile.endpoints if e]
        return name, endpoints
    return CORE_PROFILE_NAME, []


def freeze_launch_membership(
    devices: list[dict],
    *,
    profile: LaunchProfileAnnotation | dict | None = None,
    joint_ok: bool = True,
    require_all: bool = True,
) -> dict[str, Any]:
    """Freeze an ordered endpoint/device snapshot for one launch.

    Joint probe must succeed for inference membership. Per-peer list-devices
    results are diagnostic only — callers must not pass ``joint_ok=True`` for them.
    """
    if not joint_ok:
        raise RuntimeError(
            "Joint --list-devices probe failed for the launch endpoint list. "
            "Per-peer answers are diagnostic only and cannot define inference membership."
        )
    profile_name, endpoints = _profile_name_and_endpoints(profile)

    if profile_name == CORE_PROFILE_NAME and filter_to_core_devices is not None:
        scoped = filter_to_core_devices(devices, endpoints or None)
    elif profile_name == SERVER_ONLY_PROFILE_NAME and filter_to_server_only_devices is not None:
        selected = (
            profile
            if LaunchProfile is not None and isinstance(profile, LaunchProfile)
            else None
        )
        scoped = filter_to_server_only_devices(devices, selected)
    else:
        scoped = [dict(d) for d in devices]

    if order_devices_by_endpoints is not None and endpoints:
        ordered = order_devices_by_endpoints(scoped, endpoints)
    else:
        ordered = scoped

    if require_all and endpoints and missing_required_endpoints is not None:
        missing = missing_required_endpoints(ordered, endpoints)
        if missing:
            raise RuntimeError(
                "Required launch endpoints missing from joint probe: " + ", ".join(missing)
            )

    if not ordered:
        raise RuntimeError("No RPC devices in the frozen launch membership.")

    normalized_rows: list[dict[str, Any]] = []
    launch_endpoints: list[str] = []
    seen_endpoints: set[str] = set()
    for raw_device in ordered:
        device = dict(raw_device)
        endpoint = normalize_endpoint(str(device.get("endpoint") or "")) or str(
            device.get("endpoint") or ""
        )
        if not endpoint:
            raise RuntimeError("Frozen launch device is missing an endpoint.")
        device["endpoint"] = endpoint
        persistent = _persistent_device_id(device, endpoint)
        if not persistent:
            raise RuntimeError("Frozen launch device is missing a persistent device key.")
        device["device_key"] = persistent
        if not device.get("probe_id"):
            original_id = str(device.get("id") or "").strip()
            if original_id:
                device["probe_id"] = original_id
        normalized_rows.append(device)
        if endpoint not in seen_endpoints:
            seen_endpoints.add(endpoint)
            launch_endpoints.append(endpoint)
    _validate_launch_device_ids(normalized_rows, require_ids=False)
    resolution = _launch_plan.resolve_rpc_device_ids(
        normalized_rows,
        normalized_rows,
        launch_endpoints,
    )
    resolved_devices: list[dict[str, Any]] = []
    for index, (row, resolved) in enumerate(zip(normalized_rows, resolution.devices)):
        item = dict(row)
        item["device_key"] = str(resolved["device_key"])
        item["runtime_device_id"] = str(resolved["runtime_device_id"])
        item["placement_index"] = index
        item["id"] = str(resolved["runtime_device_id"])
        resolved_devices.append(item)
    launch_rpc = ",".join(resolution.included_endpoints)
    device_csv = ",".join(resolution.runtime_device_ids)
    return {
        "profile": profile_name,
        "endpoints": list(resolution.included_endpoints),
        "device_ids": list(resolution.runtime_device_ids),
        "runtime_device_ids": list(resolution.runtime_device_ids),
        "device_keys": list(resolution.device_keys),
        "persistent_device_keys": list(resolution.device_keys),
        "placement_indices": list(resolution.placement_indices),
        "devices": resolved_devices,
        "mapping": [
            {
                "device_key": str(row["device_key"]),
                "runtime_device_id": str(row["runtime_device_id"]),
                "endpoint": str(row["endpoint"]),
                "placement_index": int(row["placement_index"]),
            }
            for row in resolved_devices
        ],
        "rpc": launch_rpc,
        "device_csv": device_csv,
    }


def actual_placement_fingerprint(actual: dict | None) -> dict[str, Any] | None:
    if not actual:
        return None
    devices = [d for d in (actual.get("devices") or []) if isinstance(d, Mapping)]
    runtime_ids = [
        str(d.get("runtime_device_id") or d.get("id") or "") for d in devices
    ]
    device_keys = [
        str(d.get("device_key") or d.get("backend_id") or "") for d in devices
    ]
    placement_indices: list[int | None] = []
    for index, device in enumerate(devices):
        raw_index = device.get("placement_index")
        try:
            placement_indices.append(
                int(raw_index) if raw_index is not None else index
            )
        except (TypeError, ValueError):
            placement_indices.append(None)
    endpoints: list[str] = []
    for device in devices:
        endpoint = normalize_endpoint(str(device.get("endpoint") or ""))
        if endpoint and endpoint not in endpoints:
            endpoints.append(endpoint)
    return {
        "tensor_split": (actual.get("tensor_split") or "").replace(" ", ""),
        "device_ids": runtime_ids,
        "runtime_device_ids": runtime_ids,
        "device_keys": device_keys,
        "placement_indices": placement_indices,
        "rpc_endpoints": list(actual.get("rpc_endpoints") or endpoints),
        "devices": [
            {
                "placement_index": placement_indices[index] if index < len(placement_indices) else index,
                "device_key": device_keys[index] if index < len(device_keys) else "",
                "runtime_device_id": runtime_ids[index] if index < len(runtime_ids) else "",
                "endpoint": normalize_endpoint(str(device.get("endpoint") or "")),
                "layers": _device_layer_count(dict(device)),
            }
            for index, device in enumerate(devices)
        ],
        "layers": [_device_layer_count(d) for d in devices],
    }


def reuse_fingerprint(
    *,
    path: str | Path,
    ctx: int,
    schedule_mode: str,
    membership: dict[str, Any],
    tensor_split: str | None,
    actual: dict | None = None,
) -> dict[str, Any]:
    """Identity for model reuse: workers, order, split, flags, placement."""
    return {
        "path": str(path),
        "ctx": int(ctx),
        "schedule_mode": schedule_mode,
        "profile": membership.get("profile") or CORE_PROFILE_NAME,
        "endpoints": list(membership.get("endpoints") or []),
        "device_ids": list(membership.get("device_ids") or []),
        "device_keys": list(membership.get("device_keys") or []),
        "tensor_split": (tensor_split or "").replace(" ", ""),
        "runtime_flags": runtime_flags_fingerprint(ctx),
        "actual_placement": actual_placement_fingerprint(actual),
    }


def model_reuse_compatible(
    loaded: dict | None,
    candidate: dict[str, Any],
    *,
    ready: bool,
) -> bool:
    """True when the running server matches the candidate reuse fingerprint."""
    if not ready or not loaded:
        return False
    keys = (
        "path",
        "ctx",
        "schedule_mode",
        "profile",
        "endpoints",
        "device_ids",
        "device_keys",
        "tensor_split",
        "runtime_flags",
    )
    for key in keys:
        if loaded.get(key) != candidate.get(key):
            return False
    # When both sides have verified placement, require it to match too.
    left = loaded.get("actual_placement")
    right = candidate.get("actual_placement")
    if left is not None and right is not None and left != right:
        return False
    return True


def _capture_last_known_good() -> LastKnownGoodSnapshot | None:
    """Snapshot only a ready, owned deployment with verified actual placement."""
    with _lock:
        proc = _proc
        if proc is None or proc.poll() is not None or not _ready:
            return None
        loaded = deepcopy(_loaded) if _loaded else None
        profile = deepcopy(_launch_membership) if _launch_membership else None
        placement = deepcopy(_placement) if _placement else None
        actual = deepcopy(_actual_allocation) if _actual_allocation else None

    if not loaded or not profile or not placement or not actual:
        return None
    path = str(loaded.get("path") or "")
    model_id = str(loaded.get("id") or "")
    try:
        ctx = int(loaded.get("ctx"))
    except (TypeError, ValueError):
        return None
    profile_name, endpoints = _profile_name_and_endpoints(profile)
    if (
        not path
        or not model_id
        or ctx < 64
        or profile_name not in {CORE_PROFILE_NAME, SERVER_ONLY_PROFILE_NAME}
        or str(profile.get("profile") or "") not in {
            CORE_PROFILE_NAME,
            SERVER_ONLY_PROFILE_NAME,
        }
        or not endpoints
        or len(endpoints) != len(set(endpoints))
        or placement_match(placement, actual) is not True
        or loaded.get("actual_placement") != actual_placement_fingerprint(actual)
    ):
        return None
    return LastKnownGoodSnapshot(
        path=path,
        model_id=model_id,
        ctx=ctx,
        profile=profile,
        loaded=loaded,
        placement=placement,
        actual_allocation=actual,
    )


def _launch_endpoint(device: dict) -> str:
    raw = str(device.get("endpoint") or "").strip()
    return normalize_endpoint(raw) or raw


def _persistent_device_id(device: dict, endpoint: str) -> str:
    """Stable persistent device key; never derived from placement index."""
    normalized = normalize_endpoint(endpoint) or str(endpoint or "").strip()
    key = _launch_plan.persistent_device_key(device, normalized)
    if not key:
        raise _launch_plan.PlanValidationError(
            "RPC device is missing a persistent device key"
        )
    if "|" in key:
        prefix = key.split("|", 1)[0]
        prefix_normalized = normalize_endpoint(prefix)
        if (
            prefix_normalized
            and _launch_plan.valid_endpoint(prefix_normalized)
            and normalized
            and prefix_normalized != normalized
        ):
            raise _launch_plan.PlanValidationError(
                f"conflicting persistent device key {key!r} for endpoint {normalized!r}"
            )
    runtime_id = str(
        device.get("runtime_device_id") or device.get("runtime_id") or ""
    ).strip()
    plain_id = str(device.get("id") or "").strip()
    if runtime_id and plain_id and runtime_id.upper() != plain_id.upper():
        raise _launch_plan.PlanValidationError(
            f"conflicting runtime device ids {plain_id!r} and {runtime_id!r}"
        )
    return key


def _validate_launch_device_ids(devices: list[dict], *, require_ids: bool) -> None:
    """Reject missing, duplicate or conflicting launch device identities."""
    seen_keys: dict[str, str] = {}
    seen_ids: dict[str, str] = {}
    for index, device in enumerate(devices):
        endpoint = normalize_endpoint(
            str(device.get("endpoint") or device.get("address") or "")
        ) or str(device.get("endpoint") or "").strip()
        raw_key = _launch_plan.persistent_device_key(device, endpoint)
        if raw_key and raw_key in seen_keys:
            raise _launch_plan.PlanValidationError(
                f"duplicate persistent device key {raw_key!r} across launch slots"
            )
        key = _persistent_device_id(device, endpoint)
        if key in seen_keys:
            raise _launch_plan.PlanValidationError(
                f"duplicate persistent device key {key!r} across launch slots"
            )
        seen_keys[key] = str(index)
        rid = str(device.get("id") or "").strip()
        if not rid:
            if require_ids:
                raise _launch_plan.PlanValidationError(
                    f"RPC device at index {index} is missing an id."
                )
            continue
        normalized_id = rid.upper()
        if normalized_id in seen_ids:
            raise _launch_plan.PlanValidationError(
                f"Duplicate RPC device id {rid!r}."
            )
        seen_ids[normalized_id] = str(index)


def _placement_candidate_rows(placement: dict | None) -> list[dict]:
    if not isinstance(placement, dict):
        return []
    rows: list[dict] = []
    fields = (
        ("predicted_devices",)
        if placement.get("predicted_devices")
        else ("devices",)
    )
    for field in fields:
        for raw in placement.get(field) or []:
            if isinstance(raw, dict):
                rows.append(raw)
    return rows


def _merge_device_rows_with_placement(
    devices: list[dict], placement: dict | None
) -> list[dict]:
    """Merge placement metadata onto the ordered selected device snapshot.

    The selected device order is authoritative. Placement rows only supply
    missing fields (layers/split/memory evidence) and are never allowed to
    reorder the launch or overwrite persistent identities. Conflicting
    id/key/endpoint mappings fail closed.
    """
    placement_rows = _placement_candidate_rows(placement)
    if not placement_rows:
        merged: list[dict] = []
        for device in devices:
            row = dict(device)
            endpoint = _launch_endpoint(row)
            key = _persistent_device_id(row, endpoint)
            row["device_key"] = key
            merged.append(row)
        return merged
    by_key: dict[str, list[dict]] = {}
    by_endpoint: dict[str, list[dict]] = {}
    by_id_endpoint: dict[tuple[str, str], list[dict]] = {}
    by_id_no_endpoint: dict[str, list[dict]] = {}
    for index, row in enumerate(placement_rows):
        endpoint = _launch_endpoint(row)
        rid = str(row.get("id") or "").strip().casefold()
        if endpoint:
            if rid:
                by_id_endpoint.setdefault((endpoint, rid), []).append(row)
            try:
                key = _persistent_device_id(row, endpoint)
            except _launch_plan.PlanValidationError:
                raise
            if key:
                by_key.setdefault(key, []).append(row)
            by_endpoint.setdefault(endpoint, []).append(row)
        else:
            if rid:
                by_id_no_endpoint.setdefault(rid, []).append(row)
            else:
                raise _launch_plan.PlanValidationError(
                    f"placement row {index} is missing both endpoint and id"
                )

    merged: list[dict] = []
    for device in devices:
        base = dict(device)
        endpoint = _launch_endpoint(base)
        if not endpoint:
            raise _launch_plan.PlanValidationError(
                "launch device row is missing an endpoint"
            )
        key = _persistent_device_id(base, endpoint)
        match: dict | None = None
        candidates = by_key.get(key) or []
        if len(candidates) > 1:
            raise _launch_plan.PlanValidationError(
                f"ambiguous placement rows for persistent device key {key!r}"
            )
        if len(candidates) == 1:
            candidate = candidates[0]
            candidate_endpoint = _launch_endpoint(candidate)
            if candidate_endpoint and candidate_endpoint != endpoint:
                raise _launch_plan.PlanValidationError(
                    f"endpoint mismatch for persistent device key {key!r}: "
                    f"{endpoint!r} vs {candidate_endpoint!r}"
                )
            match = candidate
        rid = str(base.get("id") or "").strip().casefold()
        if match is None and rid:
            endpoint_candidates = by_id_endpoint.get((endpoint, rid)) or []
            if len(endpoint_candidates) > 1:
                raise _launch_plan.PlanValidationError(
                    f"ambiguous placement rows for device id {rid!r} at {endpoint!r}"
                )
            if len(endpoint_candidates) == 1:
                candidate = endpoint_candidates[0]
                candidate_key = _persistent_device_id(candidate, endpoint)
                if candidate_key != key:
                    raise _launch_plan.PlanValidationError(
                        f"conflicting id/key mapping for device id {rid!r}: "
                        f"{candidate_key!r} vs {key!r}"
                    )
                match = candidate
        if match is None and rid:
            no_endpoint = by_id_no_endpoint.get(rid) or []
            if len(no_endpoint) > 1:
                raise _launch_plan.PlanValidationError(
                    f"ambiguous placement rows for device id {rid!r}"
                )
            if len(no_endpoint) == 1:
                candidate = no_endpoint[0]
                candidate_key = _persistent_device_id(candidate, endpoint)
                if candidate_key != key:
                    raise _launch_plan.PlanValidationError(
                        f"conflicting id/key mapping for device id {rid!r}: "
                        f"{candidate_key!r} vs {key!r}"
                    )
                match = candidate
        if match is None:
            endpoint_candidates = by_endpoint.get(endpoint) or []
            if len(endpoint_candidates) == 1:
                candidate = endpoint_candidates[0]
                candidate_key = _persistent_device_id(candidate, endpoint)
                if candidate_key == key:
                    match = candidate
                elif any(
                    str(candidate.get(field) or "").strip()
                    for field in ("id", "backend_id", "device_key")
                ):
                    raise _launch_plan.PlanValidationError(
                        f"conflicting mapping for endpoint {endpoint!r}: "
                        f"{candidate_key!r} vs {key!r}"
                    )
        if match is not None:
            match_endpoint = _launch_endpoint(match)
            if match_endpoint and match_endpoint != endpoint:
                raise _launch_plan.PlanValidationError(
                    f"endpoint mismatch for persistent device key {key!r}: "
                    f"{endpoint!r} vs {match_endpoint!r}"
                )
            match_key = _persistent_device_id(match, endpoint)
            if match_key != key:
                raise _launch_plan.PlanValidationError(
                    f"conflicting persistent device key mapping: {match_key!r} vs {key!r}"
                )
            base_runtime = str(
                base.get("runtime_device_id") or base.get("runtime_id") or ""
            ).strip()
            match_runtime = str(
                match.get("runtime_device_id") or match.get("runtime_id") or ""
            ).strip()
            if base_runtime and match_runtime and base_runtime.upper() != match_runtime.upper():
                raise _launch_plan.PlanValidationError(
                    f"conflicting runtime device ids for persistent key {key!r}: "
                    f"{match_runtime!r} vs {base_runtime!r}"
                )
            combined = dict(match)
            combined.update(base)
            combined["endpoint"] = endpoint
            combined["device_key"] = key
            if combined.get("backend_id") and str(combined.get("backend_id")).strip() != key:
                raise _launch_plan.PlanValidationError(
                    f"conflicting backend_id {combined.get('backend_id')!r} for key {key!r}"
                )
            merged.append(combined)
        else:
            base["endpoint"] = endpoint
            base["device_key"] = key
            merged.append(base)
    return merged


def _normalize_enumeration_rows(
    rows: Iterable[Mapping[str, Any] | _launch_plan.PlacementObservation],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for raw in rows or ():
        if isinstance(raw, _launch_plan.PlacementObservation):
            row = dict(raw.metadata or {})
            row.update(
                {
                    "endpoint": normalize_endpoint(raw.endpoint),
                    "endpoint_id": raw.endpoint_id,
                    "backend_id": raw.backend_id,
                    "device_key": raw.backend_id,
                    "kind": raw.kind,
                    "transport": raw.transport,
                    "free_mib": raw.free_mib,
                    "total_mib": raw.total_mib,
                    "usable_mib": raw.usable_mib,
                }
            )
            probe_id = (
                (raw.metadata or {}).get("probe_id")
                or (raw.metadata or {}).get("rpc_id")
                or (raw.metadata or {}).get("id")
            )
            if probe_id:
                row["probe_id"] = str(probe_id)
                row["id"] = str(probe_id)
        elif isinstance(raw, Mapping):
            row = dict(raw)
        else:
            continue
        endpoint = _launch_endpoint(row)
        if not endpoint:
            raise _launch_plan.PlanValidationError(
                "complete device enumeration row is missing an endpoint"
            )
        key = _persistent_device_id(row, endpoint)
        row["endpoint"] = endpoint
        row["device_key"] = key
        row["backend_id"] = key
        normalized.append(row)
    return normalized


def _prepare_launch_plan_rows(
    devices: list[dict],
    *,
    ctx: int,
    model_path: Path | str,
    tensor_split: str | None,
    placement: dict | None = None,
    schedule_mode: str = "fastest",
    model_id: str = "",
    quant: str | None = None,
    device_enumeration: Iterable[Mapping[str, Any]] | None = None,
    rpc_endpoints: Iterable[str] | None = None,
) -> tuple[_launch_plan.PlacementPlan, str, list[str], list[dict]]:
    """Adapt ordered launch devices into one validated frozen placement plan."""
    _validate_launch_device_ids([dict(device) for device in devices], require_ids=False)
    merged_rows = _merge_device_rows_with_placement(devices, placement)
    split_text = str(tensor_split or "").strip()
    adapter_rows = [dict(row) for row in merged_rows]
    if not split_text:
        parts: list[str] = []
        for row in adapter_rows:
            candidate = row.get("split")
            if candidate is None or candidate == "":
                candidate = row.get("layers")
            if candidate is None or candidate == "":
                candidate = 1
            parts.append(str(candidate))
        split_text = ",".join(parts)
    else:
        split_parts = [part.strip() for part in split_text.split(",")]
        if len(split_parts) != len(adapter_rows):
            # Let validate_plan report the cardinality mismatch explicitly
            # rather than failing earlier on an incomplete adapter row.
            for row in adapter_rows:
                if row.get("layers") is None or row.get("layers") == "":
                    row["layers"] = 1
                if row.get("split") is None or row.get("split") == "":
                    row["split"] = row["layers"]

    persistent_ids: list[str] = []
    for index, row in enumerate(adapter_rows):
        endpoint = _launch_endpoint(row)
        if not endpoint:
            raise _launch_plan.PlanValidationError(
                f"RPC device at index {index} is missing an endpoint."
            )
        persistent = _persistent_device_id(row, endpoint)
        if not persistent:
            raise _launch_plan.PlanValidationError(
                f"RPC device at index {index} is missing a persistent backend id."
            )
        plan_row = dict(row)
        plan_row["endpoint"] = endpoint
        plan_row["backend_id"] = persistent
        plan_row["device_key"] = persistent
        persistent_ids.append(persistent)
        adapter_rows[index] = plan_row

    explicit_enumeration = device_enumeration
    if explicit_enumeration is None and isinstance(placement, Mapping):
        explicit_enumeration = (
            placement.get("device_enumeration")
            or placement.get("rpc_enumeration")
            or placement.get("enumerated_devices")
        )
    if explicit_enumeration is None:
        enumeration_rows = [dict(row) for row in adapter_rows]
    else:
        enumeration_rows = _normalize_enumeration_rows(explicit_enumeration)

    included_endpoints = rpc_endpoints
    if included_endpoints is None and isinstance(placement, Mapping):
        included_endpoints = (
            placement.get("rpc_endpoints")
            or placement.get("included_endpoints")
        )
    if included_endpoints is None:
        included_list: list[str] = []
        for row in adapter_rows:
            endpoint = _launch_endpoint(row)
            if endpoint and endpoint not in included_list:
                included_list.append(endpoint)
        included_endpoints = included_list

    adapter_placement: dict[str, Any] = {
        "ok": True,
        "tensor_split": split_text,
        "predicted_devices": adapter_rows,
    }
    if isinstance(placement, dict):
        if placement.get("ok") is False:
            raise _launch_plan.PlacementPlanningError(
                str(placement.get("error") or "placement is not ok")
            )
        assumptions = placement.get("assumptions")
        if assumptions:
            adapter_placement["assumptions"] = assumptions

    try:
        resolved_ctx = int(ctx)
    except (TypeError, ValueError) as exc:
        raise _launch_plan.PlanValidationError(
            "ctx must be a positive integer"
        ) from exc
    mode = str(schedule_mode or "fastest").strip().lower()
    if mode not in VALID_SCHEDULE_MODES:
        mode = "fastest"
    request = _launch_plan.PlacementRequest(
        model_path=str(model_path),
        model_id=str(model_id or ""),
        quant=quant,
        ctx=resolved_ctx,
        schedule_mode=mode,
        # The launch adapter may be called with the compact device snapshot
        # used by existing callers, which carries ordering/split but not a
        # measured free-memory sample. Real planner rows keep their evidence;
        # the adapter marks this fallback as an explicit policy assumption.
        policy_flags={
            _launch_plan.POLICY_ALLOW_MISSING_MEMORY_EVIDENCE: True,
        },
    )
    plan = _launch_plan.placement_plan_from_dict(
        adapter_placement,
        request,
        device_enumeration=enumeration_rows,
        rpc_endpoints=included_endpoints,
    )
    return plan, split_text, persistent_ids, adapter_rows


def _compile_launch_plan_command(
    plan: _launch_plan.PlacementPlan,
    *,
    server_binary: Path | str,
    model_path: Path | str,
    ctx: int,
    extra_args: Iterable[str] = (),
) -> tuple[list[str], _launch_plan.RpcCommandPlan]:
    command_plan = _launch_plan.compile_rpc_command(
        plan,
        server_binary=str(server_binary),
        model_path=str(model_path),
        host=LLAMA_SERVER_HOST,
        port=LLAMA_SERVER_PORT,
        ctx=int(ctx),
        extra_args=[str(arg) for arg in extra_args],
    )
    _launch_plan.validate_rpc_command_plan(command_plan, plan)
    return list(command_plan.argv), command_plan


def _set_argv_flag(argv: list[str], flag: str, value: str | None) -> None:
    try:
        index = argv.index(flag)
    except ValueError:
        return
    if value is None:
        if index + 1 < len(argv):
            del argv[index:index + 2]
        else:
            del argv[index]
        return
    if index + 1 >= len(argv):
        raise _launch_plan.PlanValidationError(f"argv flag {flag} is missing its value")
    argv[index + 1] = str(value)


def _legacy_server_command_argv(
    exe: Path,
    model_path: Path,
    rpc: str,
    ctx: int,
    tensor_split: str | None,
    devices: list[dict] | None,
    debug_args: list[str],
    runtime_args: list[str],
) -> list[str]:
    """Retain the historical no-device command shape."""
    ordered = [dict(device) for device in (devices or [])]
    args = [
        str(exe),
        "-m",
        str(model_path),
        "--rpc",
        rpc,
        "--split-mode",
        "layer",
        "-ngl",
        "999",
        "-c",
        str(ctx),
        "-b",
        "128",
        "-ub",
        "64",
        "-np",
        "1",
        "--host",
        LLAMA_SERVER_HOST,
        "--port",
        str(LLAMA_SERVER_PORT),
        "--jinja",
    ]
    device_csv = offload_device_csv(rpc, ordered or None)
    if device_csv:
        args.extend(["--device", device_csv])
    if tensor_split:
        args.extend(["--tensor-split", tensor_split])
    args.extend(debug_args)
    args.extend(runtime_args)
    return args


def build_server_command(
    model_path: Path,
    rpc: str,
    ctx: int,
    tensor_split: str | None,
    devices: list[dict] | None = None,
    *,
    renumber_devices: bool = False,
    preserve_rpc: bool = False,
    device_enumeration: list[dict] | None = None,
    selected_device_keys: Iterable[str] | None = None,
) -> list[str]:
    """Build llama-server argv from one ordered device snapshot.

    ``rpc`` is the exact ordered endpoint list emitted in argv. Runtime
    ``--device`` ids come from the strict complete-enumeration resolver against
    that endpoint list; selected subsets never get fabricated local RPC0..
    ids. ``renumber_devices`` is retained only as a compatibility keyword.
    """
    del renumber_devices, preserve_rpc
    exe = _server_binary()
    ordered = [dict(device) for device in (devices or [])]
    debug_args = list(llama_debug_verbose_args())
    runtime_args = list(llama_runtime_args())
    if not ordered:
        return _legacy_server_command_argv(
            exe,
            model_path,
            rpc,
            ctx,
            tensor_split,
            None,
            debug_args,
            runtime_args,
        )

    _validate_launch_device_ids(ordered, require_ids=False)
    endpoints = _parse_rpc_endpoints(rpc)
    if device_enumeration is not None:
        enumeration_rows = [dict(row) for row in device_enumeration if isinstance(row, Mapping)]
        if selected_device_keys is not None:
            keys = {str(key).strip() for key in selected_device_keys if str(key).strip()}
            ordered = [
                row
                for row in enumeration_rows
                if _persistent_device_id(row, _launch_endpoint(row)) in keys
            ]
    else:
        enumeration_rows = [dict(row) for row in ordered]
    plan, _split_text, _persistent_ids, _adapter_rows = _prepare_launch_plan_rows(
        ordered,
        ctx=ctx,
        model_path=model_path,
        tensor_split=tensor_split,
        placement=None,
        schedule_mode="fastest",
        model_id="",
        quant=None,
        device_enumeration=enumeration_rows,
        rpc_endpoints=endpoints,
    )
    argv, _command_plan = _compile_launch_plan_command(
        plan,
        server_binary=exe,
        model_path=model_path,
        ctx=ctx,
        extra_args=[*debug_args, *runtime_args],
    )
    if not str(tensor_split or "").strip():
        _set_argv_flag(argv, "--tensor-split", None)
    return argv


def _record_admission_evidence(evidence: dict | None) -> None:
    global _admission_evidence
    with _lock:
        _admission_evidence = dict(evidence) if isinstance(evidence, dict) else evidence


def _plan_admission_rows(plan: dict[str, Any]) -> list[dict[str, Any]]:
    placement = plan.get("placement") if isinstance(plan.get("placement"), dict) else {}
    raw = (
        placement.get("predicted_devices")
        or placement.get("devices")
        or plan.get("devices")
        or []
    )
    return [dict(row) for row in raw if isinstance(row, dict)]


def _plan_has_explicit_model_sizes(plan: dict[str, Any]) -> bool:
    placement = plan.get("placement") if isinstance(plan.get("placement"), dict) else {}
    keys = (
        "model_sizes",
        "layer_bytes",
        "layer_sizes_mib",
        "tensor_sizes",
        "gguf_info",
    )
    return any(plan.get(key) is not None or placement.get(key) is not None for key in keys)


def _validate_plan_admission(
    plan: dict[str, Any],
    *,
    path: Path,
    ctx: int,
    meta: dict | None,
    phone_hosts: set[str] | None,
    allow_missing_model: bool,
) -> dict[str, Any]:
    """Run final placement admission outside any coordinator lock."""
    placement = plan.get("placement") if isinstance(plan.get("placement"), dict) else {}
    rows = _plan_admission_rows(plan)
    meta = meta or {}
    # Derive the command RPC list from the selected placement rows, not the
    # full joint-probe membership; a subset launch legitimately uses only the
    # endpoints in its predicted placement.
    selected_rpc = ""
    selected_endpoints: list[str] = []
    for row in rows:
        endpoint = normalize_endpoint(str(row.get("endpoint") or ""))
        if endpoint and endpoint not in selected_endpoints:
            selected_endpoints.append(endpoint)
    selected_rpc = ",".join(selected_endpoints)
    kwargs: dict[str, Any] = {
        "devices": rows,
        "placement": placement,
        "model_path": path,
        "tensor_split": plan.get("tensor_split") or placement.get("tensor_split"),
        "rpc": selected_rpc or None,
        "ctx": int(ctx),
        "kv_mib": placement.get("kv_mib"),
        "approx_params": meta.get("approx_params"),
        "phone_hosts": phone_hosts,
        "allow_missing_model": allow_missing_model,
    }
    for key in (
        "model_sizes",
        "gguf_info",
        "layer_bytes",
        "layer_sizes_mib",
        "tensor_sizes",
    ):
        value = plan.get(key)
        if value is None:
            value = placement.get(key)
        if value is not None:
            kwargs[key] = value
    return _memory_admission.validate_launch_admission(**kwargs)


# Keep the historical distributed.* API stable while routing calls through the
# focused evidence module.
validate_launch_admission = _memory_admission.validate_launch_admission
AdmissionError = _memory_admission.AdmissionError
parse_actual_allocation = _placement_evidence.parse_actual_allocation
placement_match = _placement_evidence.placement_match
placement_verification = _placement_evidence.placement_verification
_coerce_split_part = _placement_evidence._coerce_split_part
_device_layer_count = _placement_evidence._device_layer_count
_splits_equivalent = _placement_evidence._splits_equivalent


def refresh_actual_allocation() -> dict | None:
    """Re-parse allocation logs into _actual_allocation (call under or outside lock).

    Never erase stronger runtime evidence (for example runtime_process_allocation
    evidence from /proc command line + model buffers) just because the legacy
    log-line parser found nothing on a newer llama.cpp build.
    """
    global _actual_allocation
    with _lock:
        lines = list(_allocation_lines) + list(_log_lines)
        placement = dict(_placement) if isinstance(_placement, dict) else None
    parsed = parse_actual_allocation(lines, placement=placement)
    with _lock:
        current = _actual_allocation
        if parsed is not None:
            current_source = str((current or {}).get("source") or "")
            if current is None or current_source != "runtime_log":
                _actual_allocation = parsed
                current = parsed
        elif current is not None:
            parsed = current
        return current


def runtime_process_allocation(pid: int | None, predicted: dict | None) -> dict | None:
    """Read the live coordinator command line as runtime placement evidence.

    The command line is only promoted when every generated flag (--rpc,
    --device, --tensor-split) agrees with the strict complete-enumeration
    resolution of the predicted persistent device slots. Model/KV/compute
    buffer log lines use per-endpoint LOCAL RPC indices and are mapped through
    the complete enumeration (endpoint + local index -> global runtime id ->
    persistent device key). Tensor-split weights are retained only as planned
    configuration and never copied into observed layer counts. Exact layer
    placement is recorded only when explicit runtime layer-assignment lines are
    present for every selected device.
    """
    if not isinstance(pid, int) or pid <= 0 or not isinstance(predicted, dict):
        return None
    try:
        if os.name == "nt":
            probe = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            command = (probe.stdout or "").strip()
        else:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    rpc_match = re.search(r"(?:^|\s)--rpc\s+([^\s]+)", command)
    device_match = re.search(r"(?:^|\s)--device\s+([^\s]+)", command)
    split_match = re.search(r"(?:^|\s)--tensor-split\s+([^\s]+)", command)
    if not rpc_match or not device_match or not split_match:
        return None
    try:
        rpc_endpoints = _parse_rpc_endpoints(rpc_match.group(1))
    except _launch_plan.PlanValidationError:
        return None
    device_ids = [item.strip() for item in device_match.group(1).split(",") if item.strip()]
    split_values = [item.strip() for item in split_match.group(1).split(",") if item.strip()]
    if not device_ids or len(device_ids) != len(split_values):
        return None
    try:
        planned_parts = [
            _placement_evidence._coerce_split_part(value) for value in split_values
        ]
    except ValueError:
        return None
    raw_predicted_devices = (
        predicted.get("predicted_devices") or predicted.get("devices") or []
    )
    predicted_devices = [
        dict(row) for row in raw_predicted_devices if isinstance(row, Mapping)
    ]
    if not predicted_devices:
        return None
    raw_enumeration = (
        predicted.get("device_enumeration")
        or predicted.get("rpc_enumeration")
        or predicted.get("enumerated_devices")
    )
    if not raw_enumeration:
        return None
    enumeration_rows = [
        dict(row) for row in raw_enumeration if isinstance(row, Mapping)
    ]
    predicted_rpc = predicted.get("rpc_endpoints") or predicted.get("included_endpoints")
    if isinstance(predicted_rpc, str):
        predicted_rpc_values = [
            normalize_endpoint(part.strip())
            for part in predicted_rpc.split(",")
            if part.strip()
        ]
    elif isinstance(predicted_rpc, Iterable):
        predicted_rpc_values = [
            normalize_endpoint(str(item))
            for item in predicted_rpc
            if str(item).strip()
        ]
    else:
        predicted_rpc_values = []
    if predicted_rpc_values and tuple(predicted_rpc_values) != rpc_endpoints:
        return None
    try:
        resolution = _launch_plan.resolve_rpc_device_ids(
            predicted_devices, enumeration_rows, rpc_endpoints
        )
    except _launch_plan.PlanValidationError:
        return None
    predicted_runtime = predicted.get("runtime_device_ids")
    if isinstance(predicted_runtime, (list, tuple)) and predicted_runtime:
        if tuple(str(item) for item in predicted_runtime) != resolution.runtime_device_ids:
            return None
    for pred_row, resolved in zip(predicted_devices, resolution.devices):
        declared = str(pred_row.get("runtime_device_id") or "").strip()
        if declared and declared != str(resolved["runtime_device_id"]):
            return None
    predicted_split = str(predicted.get("tensor_split") or "").replace(" ", "")
    observed_split = ",".join(str(value) for value in split_values)
    if tuple(device_ids) != resolution.runtime_device_ids:
        return None
    if predicted_split != observed_split:
        if not _placement_evidence._splits_equivalent(
            predicted_split, observed_split
        ):
            return None

    with _lock:
        log_lines = list(_allocation_lines) + list(_log_lines)

    # Explicit layer observations (if any) come only from runtime layer log
    # lines, never from --tensor-split weights or buffer sizes.
    layer_rows_by_key: dict[str, dict[str, Any]] = {}
    parsed_layers = _placement_evidence.parse_actual_allocation(
        log_lines, placement=predicted
    )
    if isinstance(parsed_layers, dict):
        for row in parsed_layers.get("devices") or []:
            if not isinstance(row, Mapping):
                continue
            key = str(row.get("device_key") or "").strip()
            if key:
                layer_rows_by_key[key] = dict(row)

    buffer_re = re.compile(
        r"(?:load_tensors|llama_kv_cache|sched_reserve):\s+(RPC\d+)\[([^\]]+)\]\s+"
        r"(model|KV|compute) buffer size\s*=\s*([0-9.]+)\s*MiB",
        re.IGNORECASE,
    )
    rows_by_endpoint: dict[str, list[dict[str, Any]]] = {}
    for row in resolution.enumeration:
        endpoint = normalize_endpoint(str(row.get("endpoint") or ""))
        rows_by_endpoint.setdefault(endpoint, []).append(dict(row))
    observed_buffers: dict[str, dict[str, Any]] = {}
    for line in log_lines:
        match = buffer_re.search(line)
        if not match:
            continue
        local_id, endpoint_raw, kind, amount = match.groups()
        endpoint = normalize_endpoint(endpoint_raw)
        if endpoint not in rows_by_endpoint:
            return None
        index_match = re.match(r"^RPC(\d+)$", local_id, re.IGNORECASE)
        if not index_match:
            return None
        local_index = int(index_match.group(1))
        endpoint_rows = rows_by_endpoint[endpoint]
        if local_index < 0 or local_index >= len(endpoint_rows):
            return None
        enum_row = endpoint_rows[local_index]
        device_key = str(enum_row.get("device_key") or "")
        if not device_key:
            return None
        entry = observed_buffers.setdefault(
            device_key,
            {"local_id": local_id, "endpoint": endpoint},
        )
        field = {
            "model": "observed_model_mib",
            "kv": "observed_kv_mib",
            "compute": "observed_compute_mib",
        }[str(kind).strip().lower()]
        if entry.get(field) is not None and abs(float(entry[field]) - float(amount)) > 1e-9:
            return None
        entry[field] = float(amount)
    expected_keys = list(resolution.device_keys)
    if set(observed_buffers.keys()) != set(expected_keys):
        return None
    devices: list[dict[str, Any]] = []
    for placement_index, (resolved, planned_part) in enumerate(
        zip(resolution.devices, planned_parts)
    ):
        device_key = str(resolved["device_key"])
        runtime_id = str(resolved["runtime_device_id"])
        if runtime_id != device_ids[placement_index]:
            return None
        buffers = observed_buffers[device_key]
        layer_row = layer_rows_by_key.get(device_key) or {}
        observed_layers = (
            layer_row.get("observed_layers")
            if layer_row.get("layers_observed") is True
            else None
        )
        row: dict[str, Any] = {
            "id": runtime_id,
            "runtime_device_id": runtime_id,
            "device_key": device_key,
            "backend_id": device_key,
            "endpoint": normalize_endpoint(str(resolved["endpoint"])),
            "placement_index": placement_index,
            "local_device_id": str(buffers.get("local_id") or ""),
            "planned_split": planned_part,
            "observed_layers": observed_layers,
            "layers_observed": observed_layers is not None,
            # Compatibility alias; stays None unless explicitly observed.
            "layers": observed_layers,
            "observed_model_mib": buffers.get("observed_model_mib"),
            "observed_kv_mib": buffers.get("observed_kv_mib"),
            "observed_compute_mib": buffers.get("observed_compute_mib"),
        }
        if row["observed_model_mib"] is not None:
            row["model_mib"] = row["observed_model_mib"]
        if observed_layers is not None:
            if layer_row.get("layer_range") is not None:
                row["layer_range"] = list(layer_row["layer_range"])
        devices.append(row)
    layers_observed = bool(devices) and all(
        row["layers_observed"] for row in devices
    )
    memory_observed = any(
        row.get(field) is not None
        for row in devices
        for field in (
            "observed_model_mib",
            "observed_kv_mib",
            "observed_compute_mib",
        )
    )
    return {
        "tensor_split": observed_split,
        "planned_split": planned_parts,
        "devices": devices,
        "source": "runtime_log",
        "device_observed": True,
        "layers_observed": layers_observed,
        "memory_observed": memory_observed,
        "evidence": "live_coordinator_command_line_and_device_buffers",
        "rpc_endpoints": list(rpc_endpoints),
        "command": command,
    }


def _finalize_diag_session(
    exit_code: int | None,
    *,
    reason: str = "exit",
    rpc_devices: list[dict] | None = None,
) -> None:
    global _diag_session
    session = _diag_session
    if session is None:
        return
    devices = rpc_devices
    if devices is None and _refresh_rpc_cb is not None:
        try:
            devices = _refresh_rpc_cb(force=True)
        except Exception:  # noqa: BLE001
            devices = None
    try:
        session.finalize(exit_code, log_tail(200), rpc_devices=devices, reason=reason)
    except OSError:
        pass
    _diag_session = None


def _append_log(line: str) -> None:
    global _ready, _actual_allocation
    stripped = line.rstrip()
    if not stripped:
        return
    diag = _diag_session
    if diag is not None:
        try:
            diag.append_log_line(stripped)
        except OSError:
            pass
    with _lock:
        _log_lines.append(stripped)
        if len(_log_lines) > 200:
            _log_lines[:] = _log_lines[-200:]
        if ALLOCATION_RE.search(stripped):
            _allocation_lines.append(stripped)
            if len(_allocation_lines) > 80:
                _allocation_lines[:] = _allocation_lines[-80:]
            # Incremental best-effort refresh when allocation-ish lines appear.
            parsed = parse_actual_allocation(
                _allocation_lines,
                placement=dict(_placement) if isinstance(_placement, dict) else None,
            )
            if parsed:
                _actual_allocation = parsed
        if READINESS_RE.search(stripped):
            _ready = True


def _log_reader(stream) -> None:
    try:
        for raw in iter(stream.readline, ""):
            _append_log(raw)
    except OSError:
        return
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _poll_health(
    timeout: float,
    cancel_check: Callable[[], bool] | None = None,
) -> bool:
    global _ready
    deadline = time.monotonic() + timeout
    url = f"{llama_base_url()}/health"
    while time.monotonic() < deadline:
        if cancel_check is not None and cancel_check():
            return False
        with _lock:
            if _ready:
                return True
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    with _lock:
                        _ready = True
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        with _lock:
            proc = _proc
            if proc is None or proc.poll() is not None:
                return False
        time.sleep(0.4)
    return False


def server_healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{llama_base_url()}/health", timeout=2) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def reset_deployment_for_tests() -> None:
    global _inference_active, _last_exit_noted, _joint_list_devices_cb
    global _admission_evidence, _canary_evidence
    with _lock:
        _admission_evidence = None
        _canary_evidence = None
    with _deployment_lock:
        _deployment.clear()
        _deployment.update(
            {
                "state": "HEALTHY",
                "last_error": None,
                "restart_attempts": 0,
                "max_restart_attempts": MAX_RESTART_ATTEMPTS,
                "circuit_open": False,
                "next_restart_at": 0.0,
                "last_failure_at": 0.0,
                "backoff_sec": 0.0,
            }
        )
    _inference_active = 0
    _last_exit_noted = None
    _joint_list_devices_cb = None


def _reset_deployment_healthy() -> None:
    with _deployment_lock:
        _deployment["state"] = "HEALTHY"
        _deployment["last_error"] = None
        _deployment["restart_attempts"] = 0
        _deployment["circuit_open"] = False
        _deployment["next_restart_at"] = 0.0
        _deployment["backoff_sec"] = 0.0


def inference_active_count() -> int:
    return _inference_active


def _inference_enter() -> None:
    global _inference_active
    with _lock:
        _inference_active += 1


def _inference_exit() -> None:
    global _inference_active
    with _lock:
        _inference_active = max(0, _inference_active - 1)


class inference_session:
    """Mark cluster inference active for watchdog COMPUTING state."""

    def __enter__(self) -> inference_session:
        _inference_enter()
        return self

    def __exit__(self, *_args: object) -> None:
        _inference_exit()


def _sync_deployment_process_state() -> None:
    global _last_exit_noted
    with _lock:
        proc = _proc
        loaded = dict(_loaded) if _loaded else None
        was_ready = _ready
    if proc is None:
        return
    code = proc.poll()
    if code is None:
        return
    if _last_exit_noted == proc.pid:
        return
    _last_exit_noted = proc.pid
    note_llama_process_exit(exit_code=code, was_ready=was_ready, loaded=loaded)


def _schedule_restart_backoff_locked() -> None:
    """Caller must hold _deployment_lock."""
    attempt = int(_deployment.get("restart_attempts") or 0)
    backoff = min(120.0, RESTART_BACKOFF_BASE * (2 ** max(0, attempt - 1)))
    _deployment["backoff_sec"] = backoff
    _deployment["next_restart_at"] = time.time() + backoff


def note_inference_failure(reason: str) -> None:
    """Record chat/load failure; never triggers Ollama fallback."""
    healthy = server_healthy()
    with _deployment_lock:
        _deployment["last_error"] = reason
        _deployment["last_failure_at"] = time.time()
        if healthy:
            _deployment["state"] = "DEGRADED"
        else:
            _deployment["restart_attempts"] = int(_deployment.get("restart_attempts") or 0) + 1
            if _deployment["restart_attempts"] >= MAX_RESTART_ATTEMPTS:
                _deployment["state"] = "FAILED"
                _deployment["circuit_open"] = True
            else:
                _deployment["state"] = "DEGRADED"
        _schedule_restart_backoff_locked()


def quarantined_worker_endpoint() -> str | None:
    """Return a quarantined worker from the currently loaded launch snapshot."""
    try:
        import worker_states
    except ImportError:
        return None
    with _lock:
        membership = dict(_launch_membership) if _launch_membership else {}
    endpoints = list(membership.get("endpoints") or [])
    for row in worker_states.snapshot():
        endpoint = str(row.get("endpoint") or "")
        if row.get("state") == worker_states.QUARANTINED and (
            not endpoints or endpoint in endpoints
        ):
            return endpoint
    return None


def build_recovery_deps(
    last_known_good: LastKnownGoodSnapshot | None = None,
):
    """Bind the recovery state machine to the active llama.cpp deployment."""
    import recovery

    if last_known_good is not None:
        loaded = deepcopy(last_known_good.loaded)
        membership = deepcopy(last_known_good.profile)
        devices = [dict(row) for row in membership.get("devices") or []]
        placement_snapshot = deepcopy(last_known_good.placement)
    else:
        with _lock:
            loaded = dict(_loaded) if _loaded else {}
            membership = dict(_launch_membership) if _launch_membership else {}
            devices = [dict(row) for row in membership.get("devices") or []]
            placement_snapshot = dict(_placement) if _placement else {}
    with _lock:
        refresh_rpc = _refresh_rpc_cb
        joint_probe = _joint_list_devices_cb
    model_path = str(loaded.get("path") or "")
    model_id = str(loaded.get("id") or "")
    ctx = int(loaded.get("ctx") or 2048)
    schedule_mode = str(loaded.get("schedule_mode") or SCHEDULE_MODE)

    def fresh_devices(endpoints: list[str]) -> list[dict]:
        current = devices
        if refresh_rpc is not None:
            try:
                try:
                    refreshed = refresh_rpc(force=True)
                except TypeError:
                    refreshed = refresh_rpc()
                if isinstance(refreshed, list) and refreshed:
                    current = [dict(row) for row in refreshed if isinstance(row, dict)]
            except Exception:
                pass
        allowed = {normalize_endpoint(ep) for ep in endpoints}
        return [
            row
            for row in current
            if normalize_endpoint(str(row.get("endpoint") or "")) in allowed
            and row.get("worker") != "down"
            and row.get("online") is not False
        ]

    def calculate(endpoints: list[str], rows: list[dict] | None = None) -> dict[str, Any]:
        current = fresh_devices(endpoints) if rows is None else rows
        if not current:
            return {"ok": False, "error": "no online devices remain in the validated core"}
        try:
            weight = model_file_mib(Path(model_path))
        except OSError:
            weight = float(placement_snapshot.get("weight_mib") or 0.0)
        meta = _meta_for_path(Path(model_path)) if model_path else {}
        result = estimate_placement(
            current,
            weight,
            ctx,
            meta.get("approx_params"),
            set(),
            mode=schedule_mode,
            online_endpoints={
                normalize_endpoint(str(row.get("endpoint") or ""))
                for row in current
                if row.get("endpoint")
            },
            model_path=model_path or None,
            min_devices=1,
        )
        return result

    def capture_diagnostics(**kwargs: Any) -> dict[str, Any]:
        with _lock:
            proc = _proc
            pid = proc.pid if proc is not None else None
        return {
            "ok": True,
            "failed_endpoint": kwargs.get("failed_endpoint"),
            "loss_phase": kwargs.get("loss_phase"),
            "model_path": model_path or None,
            "coordinator_pid": pid,
            "log_tail": log_tail(50),
        }

    def check_capacity(*, endpoints: list[str], **_kwargs: Any) -> dict[str, Any]:
        return calculate(endpoints)

    def recalculate_placement(*, endpoints: list[str], **_kwargs: Any) -> dict[str, Any]:
        return calculate(endpoints)

    def reload_coordinator(
        *,
        endpoints: list[str],
        placement: dict[str, Any],
        ctx: int,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if not model_path or refresh_rpc is None or joint_probe is None:
            return {
                "ok": False,
                "error": "active model or joint RPC probe is unavailable for recovery",
            }
        try:
            unload()
            name, _original_endpoints = _profile_name_and_endpoints(membership)
            reduced_profile = {
                "name": name,
                "endpoints": list(endpoints),
            }
            load_model(
                model_path,
                ctx,
                rpc_targets=lambda: ",".join(endpoints),
                refresh_rpc=refresh_rpc,
                phone_hosts=set(),
                wait_timeout=600,
                schedule_mode=schedule_mode,
                max_retries=0,
                joint_list_devices=joint_probe,
                profile=reduced_profile,
            )
            # load_model recalculates placement from fresh device memory; it
            # can legitimately pick a different split than the pre-reload
            # estimate. Verify the reload against the plan actually launched.
            with _lock:
                launched_placement = deepcopy(_placement) if _placement else None
            if (
                isinstance(placement, dict)
                and isinstance(launched_placement, dict)
                and (launched_placement.get("predicted_devices") or launched_placement.get("devices"))
            ):
                placement.clear()
                placement.update(launched_placement)
            return {"ok": True, "message": "validated core reload completed"}
        except Exception as exc:  # noqa: BLE001 — recovery reports actionable stop
            return {"ok": False, "error": str(exc)}

    def run_canary(**_kwargs: Any) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{llama_base_url()}/completion",
            data=json.dumps(
                {"prompt": "Reply with one word.", "n_predict": 1, "temperature": 0}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode(errors="replace"))
            text = str(payload.get("content") or "").strip()
            return {
                "ok": response.status == 200 and bool(text),
                "detail": "canary completion received" if text else "empty canary completion",
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "detail": str(exc)}

    def verify_placement(candidate: dict[str, Any]) -> bool:
        refresh_actual_allocation()
        with _lock:
            actual = dict(_actual_allocation) if _actual_allocation else None
        return placement_match(candidate, actual) is True

    return recovery.RecoveryDeps(
        capture_diagnostics=capture_diagnostics,
        check_capacity=check_capacity,
        recalculate_placement=recalculate_placement,
        reload_coordinator=reload_coordinator,
        run_canary=run_canary,
        health_check=server_healthy,
        verify_placement=verify_placement,
    )


def recover_worker_loss(
    *,
    failed_endpoint: str,
    loss_phase: str,
    deps: Any = None,
    failed_name: str | None = None,
    generation_active: bool = False,
    session_id: str | None = None,
    conversation_messages: list[dict[str, Any]] | None = None,
    partial_assistant_text: str | None = None,
    last_known_good: LastKnownGoodSnapshot | None = None,
) -> dict[str, Any]:
    """Run bounded worker recovery and synchronize coordinator health state."""
    import recovery

    if last_known_good is not None:
        loaded = deepcopy(last_known_good.loaded)
        membership = deepcopy(last_known_good.profile)
        devices = [dict(row) for row in membership.get("devices") or []]
        active_endpoints = list(membership.get("endpoints") or [])
        profile_name, profile_endpoints = _profile_name_and_endpoints(membership)
        if LaunchProfile is not None:
            core_profile = LaunchProfile(
                name=profile_name,
                endpoints=tuple(profile_endpoints),
                members=tuple(membership.get("members") or ()),
            )
        else:
            core_profile = profile_endpoints
        deps = deps or build_recovery_deps(last_known_good)
    else:
        with _lock:
            loaded = dict(_loaded) if _loaded else {}
            membership = dict(_launch_membership) if _launch_membership else {}
            devices = [dict(row) for row in membership.get("devices") or []]
            active_endpoints = list(
                membership.get("endpoints") or loaded.get("endpoints") or []
            )
        core_profile = get_core_profile() if get_core_profile is not None else None
        deps = deps or build_recovery_deps()
    result = recovery.handle_worker_loss(
        failed_endpoint=failed_endpoint,
        loss_phase=loss_phase,
        deps=deps,
        failed_name=failed_name,
        model_id=(
            last_known_good.model_id
            if last_known_good is not None
            else str(loaded.get("id") or "") or None
        ),
        model_path=(
            last_known_good.path
            if last_known_good is not None
            else str(loaded.get("path") or "") or None
        ),
        ctx=(
            last_known_good.ctx
            if last_known_good is not None
            else int(loaded.get("ctx") or 2048)
        ),
        core_profile=core_profile,
        active_endpoints=active_endpoints,
        devices=devices,
        generation_active=generation_active,
        session_id=session_id,
        conversation_messages=conversation_messages,
        partial_assistant_text=partial_assistant_text,
    )
    if result.get("accepting_requests"):
        _reset_deployment_healthy()
    else:
        with _deployment_lock:
            _deployment["state"] = "FAILED"
            _deployment["circuit_open"] = True
            _deployment["last_error"] = result.get("reason")
            _deployment["last_failure_at"] = time.time()
    return result


def note_llama_process_exit(
    *,
    exit_code: int | None,
    was_ready: bool,
    loaded: dict | None,
) -> None:
    detail = f"llama-server exited ({exit_code})"
    if was_ready and loaded:
        detail = f"llama-server died during deployment ({exit_code})"
    with _deployment_lock:
        _deployment["last_error"] = detail
        _deployment["last_failure_at"] = time.time()
        _deployment["restart_attempts"] = int(_deployment.get("restart_attempts") or 0) + 1
        if _deployment["restart_attempts"] >= MAX_RESTART_ATTEMPTS:
            _deployment["state"] = "FAILED"
            _deployment["circuit_open"] = True
        else:
            _deployment["state"] = "DEGRADED"
        _schedule_restart_backoff_locked()


def restart_plan() -> dict[str, Any]:
    """Bounded restart helper stub — describes the next step without auto-loading large models."""
    with _lock:
        loaded = dict(_loaded) if _loaded else None
        rpc_fn = _rpc_used
    with _deployment_lock:
        dep = dict(_deployment)
    if dep.get("circuit_open"):
        return {"action": "none", "reason": "circuit_open", **dep}
    now = time.time()
    next_at = float(dep.get("next_restart_at") or 0.0)
    if next_at > now:
        return {
            "action": "wait",
            "reason": "backoff",
            "retry_in_sec": round(next_at - now, 1),
            **dep,
        }
    if not loaded:
        return {"action": "none", "reason": "nothing_loaded", **dep}
    path = str(loaded.get("path") or "")
    auto_ok = False
    if path:
        try:
            auto_ok = Path(path).stat().st_size <= AUTO_RELOAD_MAX_BYTES
        except OSError:
            auto_ok = False
    return {
        "action": "reload_stub" if auto_ok else "manual_reload_required",
        "reason": "safe_tiny_model" if auto_ok else "large_model_needs_operator",
        "model_path": path or None,
        "rpc": rpc_fn,
        "auto_reload_enabled": auto_ok,
        **dep,
    }


def deployment_status() -> dict[str, Any]:
    _sync_deployment_process_state()
    with _deployment_lock:
        return dict(_deployment)


def _orphan_props() -> dict | None:
    """Read /props from a llama-server we did not spawn (e.g. test script)."""
    try:
        with urllib.request.urlopen(f"{llama_base_url()}/props", timeout=3) as resp:
            raw = resp.read().decode(errors="replace")
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None


def _model_label(meta: dict | None, path_hint: str = "") -> str:
    if not meta:
        return path_hint
    return str(meta.get("name") or meta.get("id") or meta.get("filename") or path_hint or "")


def _cleanup_incomplete_process() -> None:
    """Terminate a failed/partial llama-server without wiping placement diagnostics."""
    global _proc, _log_thread, _ready
    with _lock:
        proc = _proc
        _proc = None
        ready_was = _ready
        _ready = False
    if proc is None:
        return
    exit_code: int | None = None
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                exit_code = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                exit_code = proc.wait(timeout=5)
        else:
            exit_code = proc.poll()
    except OSError:
        pass
    _finalize_diag_session(exit_code, reason="cleanup")
    if _log_thread and _log_thread.is_alive():
        _log_thread.join(timeout=2)
    with _lock:
        _log_thread = None
        if not ready_was:
            # Keep logs from the failed attempt for the next status payload.
            pass


def unload() -> str:
    global _proc, _log_thread, _ready, _error, _loaded, _placement
    global _tensor_split, _rpc_used, _actual_allocation, _schedule_mode, _launch_membership
    global _canary_evidence
    with _lock:
        proc = _proc
        _proc = None
    if proc is None:
        with _lock:
            _ready = False
            _loaded = None
            _placement = None
            _actual_allocation = None
            _tensor_split = None
            _rpc_used = None
            _schedule_mode = None
            _launch_membership = None
            _canary_evidence = None
            _error = None
        return "llama-server is not running."
    exit_code: int | None = None
    try:
        proc.terminate()
        exit_code = proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        exit_code = proc.wait(timeout=5)
    except OSError:
        pass
    _finalize_diag_session(exit_code, reason="unload")
    if _log_thread and _log_thread.is_alive():
        _log_thread.join(timeout=2)
    with _lock:
        _log_thread = None
        _ready = False
        _loaded = None
        _placement = None
        _actual_allocation = None
        _tensor_split = None
        _rpc_used = None
        _schedule_mode = None
        _launch_membership = None
        _canary_evidence = None
        _error = None
        _log_lines.clear()
        _allocation_lines.clear()
    return "llama-server stopped."


def _start_server_process(
    path: Path,
    rpc: str,
    ctx: int,
    tensor_split: str | None,
    placement: dict,
    meta: dict,
    schedule_mode: str,
    devices: list[dict] | None = None,
    membership: dict | None = None,
    phone_hosts: set[str] | None = None,
) -> None:
    global _proc, _log_thread, _ready, _error, _loaded, _placement
    global _tensor_split, _rpc_used, _actual_allocation, _schedule_mode
    global _launch_membership, _diag_session, _admission_evidence
    if _diag_session is not None:
        _finalize_diag_session(None, reason="superseded")
    raw_snapshot = [
        dict(device)
        for device in (devices or (membership or {}).get("devices") or [])
    ]
    # Complete enumeration covers every device at every included endpoint
    # (including unselected backends) in endpoint/within-endpoint order. For a
    # joint launch membership devices are authoritative; placement may carry
    # the same complete enumeration explicitly.
    complete_enumeration: list[dict] | None = None
    if isinstance(placement, dict):
        raw_enum = (
            placement.get("device_enumeration")
            or placement.get("rpc_enumeration")
        )
        if raw_enum:
            complete_enumeration = [
                dict(row) for row in raw_enum if isinstance(row, Mapping)
            ]
    if complete_enumeration is None and isinstance(membership, dict):
        membership_devices = membership.get("devices")
        if membership_devices:
            complete_enumeration = [
                dict(row) for row in membership_devices if isinstance(row, Mapping)
            ]
    if complete_enumeration is None and isinstance(placement, dict):
        placement_rows = [
            dict(row)
            for row in (placement.get("predicted_devices") or placement.get("devices") or [])
            if isinstance(row, Mapping)
        ]
        if placement_rows:
            endpoints_by_id = {
                str(row.get("id") or "").strip(): _launch_endpoint(row)
                for row in raw_snapshot
                if str(row.get("id") or "").strip() and _launch_endpoint(row)
            }
            filled_rows: list[dict] = []
            for row in placement_rows:
                if not _launch_endpoint(row):
                    rid = str(row.get("id") or "").strip()
                    if rid in endpoints_by_id:
                        row["endpoint"] = endpoints_by_id[rid]
                if _launch_endpoint(row):
                    filled_rows.append(row)
            if len(filled_rows) == len(placement_rows):
                complete_enumeration = filled_rows
    if not raw_snapshot:
        raise _launch_plan.PlanValidationError(
            "Cannot launch without an ordered RPC device snapshot."
        )
    if complete_enumeration is None:
        complete_enumeration = [dict(row) for row in raw_snapshot]
    _validate_launch_device_ids(raw_snapshot, require_ids=False)
    meta = meta or {}
    plan, _split_text, _persistent_ids, _adapter_rows = _prepare_launch_plan_rows(
        raw_snapshot,
        ctx=ctx,
        model_path=path,
        tensor_split=tensor_split,
        placement=placement,
        schedule_mode=schedule_mode,
        model_id=str(meta.get("id") or ""),
        quant=meta.get("quant"),
        device_enumeration=complete_enumeration,
    )
    debug_args = list(llama_debug_verbose_args())
    runtime_args = list(llama_runtime_args())
    cmd, command_plan = _compile_launch_plan_command(
        plan,
        server_binary=_server_binary(),
        model_path=path,
        ctx=ctx,
        extra_args=[*debug_args, *runtime_args],
    )
    has_tensor_split = bool(str(tensor_split or "").strip())
    if not has_tensor_split:
        _set_argv_flag(cmd, "--tensor-split", None)

    merged_rows = _merge_device_rows_with_placement(raw_snapshot, placement)
    if len(merged_rows) != len(plan.slots):
        raise _launch_plan.PlanValidationError(
            "merged launch rows do not match frozen placement slots"
        )
    resolution = _launch_plan.resolve_plan_rpc_devices(plan)
    snapshot: list[dict] = []
    for index, (row, slot, resolved) in enumerate(
        zip(merged_rows, plan.slots, resolution.devices)
    ):
        runtime_id = str(resolved["runtime_device_id"])
        if runtime_id != command_plan.runtime_device_ids[index]:
            raise _launch_plan.PlanValidationError(
                "compiled runtime device id disagrees with resolved placement mapping"
            )
        persistent = slot.backend_id
        local = dict(row)
        local["endpoint"] = normalize_endpoint(slot.endpoint)
        local["device_key"] = persistent
        local["backend_id"] = persistent
        local["id"] = runtime_id
        local["runtime_device_id"] = runtime_id
        local["placement_index"] = index
        local["layers"] = slot.layers
        local["layer_range"] = list(slot.layer_range)
        local["split"] = slot.split
        snapshot.append(local)

    launch_rpc = ",".join(command_plan.rpc_endpoints) or rpc
    launch_placement = dict(placement) if isinstance(placement, dict) else {}
    launch_placement["predicted_devices"] = [dict(row) for row in snapshot]
    launch_placement["devices"] = [dict(row) for row in snapshot]
    launch_placement["tensor_split"] = command_plan.tensor_split
    launch_placement["rpc_endpoints"] = list(command_plan.rpc_endpoints)
    launch_placement["runtime_device_ids"] = list(command_plan.runtime_device_ids)
    launch_placement["device_keys"] = list(resolution.device_keys)
    launch_placement["placement_indices"] = list(resolution.placement_indices)
    launch_placement["device_enumeration"] = [
        dict(row) for row in resolution.enumeration
    ]
    launch_placement["device_mapping"] = [
        {
            "placement_index": int(resolved["placement_index"]),
            "device_key": str(resolved["device_key"]),
            "runtime_device_id": str(resolved["runtime_device_id"]),
            "endpoint": str(resolved["endpoint"]),
        }
        for resolved in resolution.devices
    ]
    # Final fail-closed admission gate: validate the exact generated command
    # and ordered local device snapshot before any process/diagnostics state is
    # created.  Never run inside _lock.
    try:
        admission = _memory_admission.validate_launch_admission(
            argv=cmd,
            devices=snapshot,
            placement=launch_placement,
            model_path=path,
            ctx=ctx,
            kv_mib=placement.get("kv_mib") if isinstance(placement, dict) else None,
            approx_params=meta.get("approx_params"),
            phone_hosts=phone_hosts,
            allow_missing_model=not Path(path).is_file(),
        )
    except _memory_admission.AdmissionError as exc:
        with _lock:
            _error = str(exc)
            _admission_evidence = exc.as_dict()
        raise
    launch_placement["admission"] = admission
    _record_admission_evidence(admission)
    # The caller uses this placement again when health-only evidence is the
    # strongest evidence available. Keep that object aligned with the local
    # launch ids, rather than falling back to the global joint-probe ids.
    if isinstance(placement, dict):
        placement.clear()
        placement.update(launch_placement)
    if _begin_diag_session is not None:
        hint = str(meta.get("id") or meta.get("filename") or path.stem)
        _diag_session = _begin_diag_session(
            MODELS_DIR,
            hint,
            cmd,
            launch_placement,
            snapshot,
            meta=meta,
        )
    else:
        _diag_session = None
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    reader = proc.stdout
    assert reader is not None
    thread = threading.Thread(target=_log_reader, args=(reader,), daemon=True)
    launch_tensor_split = (
        command_plan.tensor_split if has_tensor_split else tensor_split
    )
    fingerprint = reuse_fingerprint(
        path=path,
        ctx=ctx,
        schedule_mode=schedule_mode,
        membership=membership or {
            "profile": CORE_PROFILE_NAME,
            "endpoints": list(command_plan.rpc_endpoints),
            "device_ids": list(command_plan.runtime_device_ids),
            "device_keys": list(command_plan.device_keys),
        },
        tensor_split=launch_tensor_split,
        actual=None,
    )
    with _lock:
        _proc = proc
        _log_thread = thread
        _ready = False
        _error = None
        _loaded = {
            "id": meta.get("id"),
            "name": meta.get("name"),
            "filename": meta.get("filename") or path.name,
            "quant": meta.get("quant"),
            "batch": 128,
            "ubatch": 64,
            "n_parallel": 1,
            **fingerprint,
        }
        _placement = launch_placement
        _actual_allocation = None
        _tensor_split = launch_tensor_split
        _rpc_used = launch_rpc
        _schedule_mode = schedule_mode
        _launch_membership = dict(membership) if membership else None
        _log_lines.clear()
        _allocation_lines.clear()
    thread.start()
    if _diag_session is not None:
        _diag_session.start_memory_watch(proc.pid)
        try:
            from server_diagnostics import watch_process_exit

            def _rpc_snapshot() -> list[dict] | None:
                if _refresh_rpc_cb is None:
                    return None
                return _refresh_rpc_cb(force=True)

            watch_process_exit(proc, _diag_session, log_tail, _rpc_snapshot, reason="process_exit")
        except ImportError:
            pass


def _qualify_loaded_workers(
    membership: dict | None,
    *,
    placement: dict | None = None,
) -> None:
    """Promote the actually placed launch endpoints after a healthy load.

    A per-peer probe is diagnostic only, and membership alone is not enough
    either: only endpoints present in the launched placement and confirmed by
    runtime placement evidence become active inference members.
    """
    if not membership:
        return
    try:
        import worker_states
    except ImportError:
        return
    endpoints: list[str] = []
    if isinstance(placement, dict):
        for row in (placement.get("predicted_devices") or placement.get("devices") or []):
            if not isinstance(row, dict):
                continue
            endpoint = str(row.get("endpoint") or "").strip()
            if endpoint and endpoint not in endpoints:
                endpoints.append(endpoint)
    if not endpoints:
        for raw in membership.get("endpoints") or []:
            endpoint = str(raw or "").strip()
            if endpoint and endpoint not in endpoints:
                endpoints.append(endpoint)
    for endpoint in endpoints:
        try:
            row = worker_states.get_worker(endpoint)
            name = str((row or {}).get("name") or endpoint)
            if worker_states.is_quarantined(endpoint):
                worker_states.requalify(endpoint, name=name, detail="joint load requalification")
            worker_states.note_individually_verified(
                endpoint, name=name, detail="joint load probe verified"
            )
            worker_states.note_jointly_verified(
                endpoint, name=name, detail="joint coordinator load verified"
            )
            worker_states.mark_inference_qualified(
                endpoint, name=name, detail="healthy coordinator load"
            )
            worker_states.mark_active_worker(
                endpoint, name=name, detail="serving in active RPC set"
            )
        except (ValueError, RuntimeError):
            # Keep load successful even if a diagnostic membership store is
            # unavailable; health and inference remain authoritative.
            continue
    # Workers that were active in an earlier deployment but are not part of
    # the frozen launch membership go back to standby (still individually
    # verified, no longer counted as inference members).
    launched = {normalize_endpoint(ep) for ep in endpoints}
    for existing in worker_states.snapshot():
        ep = str(existing.get("endpoint") or "")
        if not ep:
            continue
        if normalize_endpoint(ep) in launched:
            continue
        if existing.get("inference_member") or existing.get("serving"):
            try:
                worker_states.standby(ep, name=existing.get("name"), detail="standby: not in active launch membership")
            except (ValueError, RuntimeError):
                continue


def prepare_launch_plan(
    path: Path,
    meta: dict,
    ctx: int,
    mode: str,
    *,
    rpc_targets: Callable[[], str],
    refresh_rpc: Callable[..., list[dict]],
    phone_hosts: set[str] | None,
    joint_list_devices: Callable[[str], list[dict]] | None = None,
    profile: LaunchProfileAnnotation | dict | None = None,
) -> dict[str, Any]:
    """Validate core membership + placement without touching a running server.

    Uses a joint probe on the frozen endpoint list for inference membership.
    ``refresh_rpc`` / per-peer listings remain diagnostic only.
    """
    del rpc_targets  # core profile owns the launch endpoint list
    profile_obj: LaunchProfileAnnotation | dict | None = profile
    if profile_obj is None and get_core_profile is not None:
        profile_obj = get_core_profile()
    profile_name, endpoints = _profile_name_and_endpoints(profile_obj)

    rpc = ",".join(endpoints)
    if not rpc:
        raise RuntimeError("Core profile has no launch endpoints configured.")

    # Diagnostic refresh is allowed for side caches; it never certifies membership.
    try:
        refresh_rpc(force=True)
    except TypeError:
        refresh_rpc()
    except Exception:  # noqa: BLE001 — diagnostic only
        pass

    if joint_list_devices is None:
        raise RuntimeError(
            "Joint --list-devices callback is required for inference membership. "
            "Pass joint_list_devices for the frozen core endpoint list; "
            "per-peer list-devices is diagnostic only."
        )
    try:
        joint_devices = list(joint_list_devices(rpc) or [])
    except Exception as exc:  # noqa: BLE001 — surface as membership failure
        raise RuntimeError(f"Joint --list-devices probe failed: {exc}") from exc
    if not joint_devices:
        raise RuntimeError(
            "Joint --list-devices probe failed for the core endpoint list. "
            "Per-peer list-devices results are diagnostic only."
        )

    membership = freeze_launch_membership(
        joint_devices,
        profile=profile_obj,
        joint_ok=True,
        require_all=True,
    )
    devices = list(membership["devices"])
    online_eps = {
        str(d["endpoint"])
        for d in devices
        if d.get("endpoint") and _device_is_online(d, None)
    }
    placement = estimate_placement(
        devices,
        model_file_mib(path),
        ctx,
        meta.get("approx_params"),
        phone_hosts,
        mode=mode,
        online_endpoints=online_eps or None,
        model_path=path,
    )
    if not placement.get("ok"):
        raise RuntimeError(placement.get("error") or "Model does not fit the cluster.")

    # A measured diagnostic split can be supplied for a known heterogeneous
    # canary. Keep it inside the plan so command, evidence and reuse identity
    # agree; never silently rewrite normal/adaptive scheduling.
    override = safe_tensor_split_override()
    predicted_before_override = list(
        placement.get("predicted_devices") or placement.get("devices") or []
    )
    if override and len(predicted_before_override) == len(override.split(",")):
        parts = [int(part) for part in override.split(",")]
        expected_layers = int(placement.get("n_layers") or 0)
        if expected_layers and sum(parts) != expected_layers:
            # A pinned diagnostic split is model-specific; never apply it to
            # a model with a different actual layer count (this caused
            # stories15M to be planned as 41 layers instead of 6).
            override = None
    if override and len(predicted_before_override) == len(override.split(",")):
        parts = [int(part) for part in override.split(",")]
        cursor = 0
        updated_rows: list[dict[str, Any]] = []
        for row, layers in zip(predicted_before_override, parts):
            item = dict(row)
            item["split"] = layers
            item["layers"] = layers
            item["layer_range"] = [cursor, cursor + layers]
            item["safe_tensor_split_override"] = True
            updated_rows.append(item)
            cursor += layers
        placement = dict(placement)
        placement["tensor_split"] = override
        placement["n_layers"] = cursor
        placement["safe_tensor_split_override"] = True
        placement["predicted_devices"] = updated_rows
        placement["devices"] = list(updated_rows)

    # Align predicted device order with frozen membership when possible.
    predicted = placement.get("predicted_devices") or placement.get("devices") or []
    if predicted and order_devices_by_endpoints is not None:
        ordered_pred = order_devices_by_endpoints(predicted, membership["endpoints"])
        if ordered_pred:
            placement = dict(placement)
            placement["predicted_devices"] = ordered_pred

    placement = dict(placement)
    selected_before_resolution = [
        dict(row)
        for row in (
            placement.get("predicted_devices") or placement.get("devices") or []
        )
        if isinstance(row, Mapping)
    ]
    if selected_before_resolution:
        normalized_selected: list[dict[str, Any]] = []
        selected_endpoints: list[str] = []
        for row in selected_before_resolution:
            item = dict(row)
            endpoint = _launch_endpoint(item)
            key = _persistent_device_id(item, endpoint)
            item["endpoint"] = endpoint
            item["device_key"] = key
            item["backend_id"] = key
            normalized_selected.append(item)
            if endpoint and endpoint not in selected_endpoints:
                selected_endpoints.append(endpoint)
        enumeration_rows = [
            dict(row) for row in membership.get("devices") or []
        ]
        resolution = _launch_plan.resolve_rpc_device_ids(
            normalized_selected,
            enumeration_rows,
            selected_endpoints,
        )
        resolved_predicted = [dict(row) for row in resolution.devices]
        placement["predicted_devices"] = resolved_predicted
        placement["devices"] = [dict(row) for row in resolved_predicted]
        placement["rpc_endpoints"] = list(resolution.included_endpoints)
        placement["runtime_device_ids"] = list(resolution.runtime_device_ids)
        placement["device_keys"] = list(resolution.device_keys)
        placement["placement_indices"] = list(resolution.placement_indices)
        placement["device_enumeration"] = [
            dict(row) for row in resolution.enumeration
        ]
        placement["device_mapping"] = [
            {
                "placement_index": int(row["placement_index"]),
                "device_key": str(row["device_key"]),
                "runtime_device_id": str(row["runtime_device_id"]),
                "endpoint": str(row["endpoint"]),
            }
            for row in resolution.devices
        ]
    else:
        placement["device_enumeration"] = [
            dict(row) for row in membership.get("devices") or []
        ]
    if membership.get("device_keys"):
        placement["membership_device_keys"] = list(membership["device_keys"])
    tensor_split = placement.get("tensor_split") or None
    candidate = reuse_fingerprint(
        path=path,
        ctx=ctx,
        schedule_mode=mode,
        membership=membership,
        tensor_split=tensor_split,
        actual=None,
    )
    plan_result: dict[str, Any] = {
        "profile": profile_name,
        "membership": membership,
        "placement": placement,
        "tensor_split": tensor_split,
        "rpc": membership["rpc"],
        "devices": devices,
        "candidate": candidate,
        "meta": meta,
        "path": path,
        "mode": mode,
        "ctx": ctx,
    }
    # Mandatory GGUF-aware admission before this candidate can displace a
    # healthy server.  Missing placeholder paths are tolerated only so legacy
    # structural tests keep working; real resolved model files always fail
    # closed on malformed/capacity-invalid metadata.
    try:
        admission = _validate_plan_admission(
            plan_result,
            path=path,
            ctx=ctx,
            meta=meta,
            phone_hosts=phone_hosts,
            allow_missing_model=not Path(path).is_file(),
        )
    except _memory_admission.AdmissionError as exc:
        _record_admission_evidence(exc.as_dict())
        raise
    plan_result["admission"] = admission
    if isinstance(placement, dict):
        placement = dict(placement)
        placement["admission"] = admission
        plan_result["placement"] = placement
    _record_admission_evidence(admission)
    return plan_result


def _identified_load_failure(
    observation: LoadFailureObservation | None,
    last_known_good: LastKnownGoodSnapshot,
) -> str | None:
    if not isinstance(observation, LoadFailureObservation):
        return None
    profile_name, profile_endpoints = _profile_name_and_endpoints(
        last_known_good.profile
    )
    expected = tuple(normalize_endpoint(endpoint) for endpoint in profile_endpoints)
    observed_endpoints = tuple(
        normalize_endpoint(endpoint) for endpoint in observation.core_endpoints
    )
    observed_statuses = tuple(
        (normalize_endpoint(endpoint), status)
        for endpoint, status in observation.endpoint_reachability
    )
    if (
        observation.source != LOAD_FAILURE_OBSERVATION_SOURCE
        or profile_name not in {CORE_PROFILE_NAME, SERVER_ONLY_PROFILE_NAME}
        or str(last_known_good.profile.get("profile") or "") not in {
            CORE_PROFILE_NAME,
            SERVER_ONLY_PROFILE_NAME,
        }
        or not expected
        or len(expected) != len(set(expected))
        or observed_endpoints != expected
        or tuple(endpoint for endpoint, _ in observed_statuses) != expected
    ):
        return None
    failed = [
        endpoint
        for endpoint, reachable in observed_statuses
        if reachable is False
    ]
    if len(failed) != 1 or any(
        reachable is not True
        for endpoint, reachable in observed_statuses
        if endpoint != failed[0]
    ):
        return None
    return failed[0]


def _attempt_load_time_recovery(
    *,
    load_error: str,
    observer: Callable[[list[str]], LoadFailureObservation | None] | None,
    last_known_good: LastKnownGoodSnapshot | None,
) -> LoadRecoveryError | None:
    if observer is None or last_known_good is None:
        return None
    _, endpoints = _profile_name_and_endpoints(last_known_good.profile)
    try:
        observation = observer(list(endpoints))
    except Exception:
        return None
    failed_endpoint = _identified_load_failure(observation, last_known_good)
    if failed_endpoint is None:
        return None
    try:
        import recovery

        result = recover_worker_loss(
            failed_endpoint=failed_endpoint,
            loss_phase=recovery.LOSS_LOAD_TIME,
            last_known_good=last_known_good,
        )
    except Exception as exc:  # noqa: BLE001 - preserve candidate load failure
        error = f"recovery invocation failed: {exc}"
        with _deployment_lock:
            _deployment["state"] = "FAILED"
            _deployment["circuit_open"] = True
            _deployment["last_error"] = error
            _deployment["last_failure_at"] = time.time()
        result = {
            "ok": False,
            "accepting_requests": False,
            "reason": error,
        }
    return LoadRecoveryError(load_error, result)


def load_model(
    spec: str,
    ctx: int,
    *,
    rpc_targets: Callable[[], str],
    refresh_rpc: Callable[..., list[dict]],
    phone_hosts: set[str] | None,
    wait_timeout: float = 600,
    schedule_mode: str | None = None,
    max_retries: int | None = None,
    joint_list_devices: Callable[[str], list[dict]] | None = None,
    profile: LaunchProfileAnnotation | dict | None = None,
    load_failure_observer: (
        Callable[[list[str]], LoadFailureObservation | None] | None
    ) = None,
    stage_observer: Callable[[str, str | None], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    canary_runner: Callable[..., Mapping[str, Any]] | None = None,
) -> str:
    """Load a GGUF on llama-server with Adaptive Layer Scheduler placement.

    Default launch membership is the named **core** profile (PC + andruserver).
    Candidate validation (joint probe, ids, placement) runs before unloading a
    working server. Distributed RPC is mandatory when ≥2 online workers exist.
    """
    if ctx < 64 or ctx > 131072:
        raise ValueError("Context must be between 64 and 131072.")
    path, meta = resolve_model_path(spec)
    mode = resolve_schedule_mode(schedule_mode or os.environ.get("SCHEDULE_MODE"))
    retries = LOAD_RETRIES if max_retries is None else max(0, int(max_retries))
    last_known_good = _capture_last_known_good()
    global _refresh_rpc_cb, _joint_list_devices_cb, _error, _actual_allocation
    global _canary_evidence
    _refresh_rpc_cb = refresh_rpc
    _joint_list_devices_cb = joint_list_devices
    with _lock:
        _canary_evidence = None

    def _emit_stage(stage: str, message: str | None = None) -> None:
        if stage_observer is None:
            return
        try:
            stage_observer(stage, message)
        except Exception:  # noqa: BLE001 - observers must never break a load
            pass

    def _is_cancelled() -> bool:
        return bool(cancel_check is not None and cancel_check())

    def _raise_if_cancelled() -> None:
        if _is_cancelled():
            raise LoadCancelled("Load cancelled by operator.")

    _emit_stage(
        _load_lifecycle.STAGE_VALIDATING_MODEL,
        "Validating model path and GGUF metadata…",
    )
    _raise_if_cancelled()

    def _record_failed_admission(exc: _memory_admission.AdmissionError) -> None:
        global _error
        with _lock:
            _error = str(exc)
        _record_admission_evidence(exc.as_dict())
        with _deployment_lock:
            _deployment["last_error"] = str(exc)
            _deployment["last_failure_at"] = time.time()

    def _admit_plan(candidate_plan: dict[str, Any]) -> None:
        candidate_path = Path(candidate_plan.get("path") or path)
        if not (
            candidate_path.is_file()
            or _plan_has_explicit_model_sizes(candidate_plan)
        ):
            return
        try:
            admission = _validate_plan_admission(
                candidate_plan,
                path=candidate_path,
                ctx=ctx,
                meta=candidate_plan.get("meta") or meta,
                phone_hosts=phone_hosts,
                allow_missing_model=True,
            )
        except _memory_admission.AdmissionError as exc:
            _record_failed_admission(exc)
            raise
        candidate_plan["admission"] = admission
        candidate_placement = candidate_plan.get("placement")
        if isinstance(candidate_placement, dict):
            candidate_placement["admission"] = admission
        _record_admission_evidence(admission)

    # Validate the candidate before touching a healthy server.
    _emit_stage(
        _load_lifecycle.STAGE_PLANNING_ALLOCATION,
        "Planning layer allocation and validating memory admission…",
    )
    _raise_if_cancelled()
    try:
        plan = prepare_launch_plan(
            path,
            meta,
            ctx,
            mode,
            rpc_targets=rpc_targets,
            refresh_rpc=refresh_rpc,
            phone_hosts=phone_hosts,
            joint_list_devices=joint_list_devices,
            profile=profile,
        )
    except _memory_admission.AdmissionError as exc:
        # Capacity/GGUF admission failures are deterministic; fail fast with a
        # structured error instead of waiting on health or worker recovery.
        _record_failed_admission(exc)
        raise
    except Exception as exc:
        # Preserve the working server when the new candidate cannot be validated.
        recovery_error = _attempt_load_time_recovery(
            load_error=str(exc),
            observer=load_failure_observer,
            last_known_good=last_known_good,
        )
        if recovery_error is not None:
            raise recovery_error from exc
        raise
    _admit_plan(plan)
    _emit_stage(
        _load_lifecycle.STAGE_CONNECTING_WORKERS,
        "Connecting RPC workers with the validated launch plan…",
    )
    _raise_if_cancelled()

    with _lock:
        running = _proc is not None and _proc.poll() is None
        loaded_snap = dict(_loaded) if _loaded else None
        ready = bool(_ready)
        actual_snap = dict(_actual_allocation) if _actual_allocation else None

    candidate = dict(plan["candidate"])
    if actual_snap is not None and model_reuse_compatible(
        {**loaded_snap, "actual_placement": actual_placement_fingerprint(actual_snap)}
        if loaded_snap
        else None,
        {**candidate, "actual_placement": actual_placement_fingerprint(actual_snap)},
        ready=ready,
    ):
        return f"{meta.get('name') or path.name} is already loaded on {llama_base_url()}."
    if running and model_reuse_compatible(loaded_snap, candidate, ready=ready):
        return f"{meta.get('name') or path.name} is already loaded on {llama_base_url()}."
    if running:
        unload()

    last_error = "load failed"
    for attempt in range(retries + 1):
        if attempt > 0:
            try:
                plan = prepare_launch_plan(
                    path,
                    meta,
                    ctx,
                    mode,
                    rpc_targets=rpc_targets,
                    refresh_rpc=refresh_rpc,
                    phone_hosts=phone_hosts,
                    joint_list_devices=joint_list_devices,
                    profile=profile,
                )
            except _memory_admission.AdmissionError as exc:
                _record_failed_admission(exc)
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                break
            _admit_plan(plan)

        membership = plan["membership"]
        placement = plan["placement"]
        tensor_split = plan["tensor_split"]
        rpc = plan["rpc"]
        # Launch only the devices selected by the placement plan. Membership
        # still records every device returned by the joint probe, while the
        # tensor split and --device list must have matching cardinality.
        devices = list(placement.get("predicted_devices") or plan["devices"])
        _emit_stage(
            _load_lifecycle.STAGE_CONNECTING_WORKERS,
            "Connecting RPC workers and launching llama-server…",
        )
        _raise_if_cancelled()
        try:
            _start_server_process(
                path,
                rpc,
                ctx,
                tensor_split,
                placement,
                meta,
                mode,
                devices,
                membership=membership,
                phone_hosts=phone_hosts,
            )
        except _memory_admission.AdmissionError as exc:
            _record_failed_admission(exc)
            _cleanup_incomplete_process()
            raise
        except (OSError, ValueError) as exc:
            last_error = str(exc)
            _cleanup_incomplete_process()
            continue
        _emit_stage(
            _load_lifecycle.STAGE_ALLOCATING_BUFFERS,
            "Allocating RPC buffers and transferring model weights…",
        )

        # Give logs a moment; health poll also watches readiness regex.
        per_attempt_timeout = (
            wait_timeout if retries == 0 else min(wait_timeout, max(30.0, wait_timeout / (retries + 1)))
        )
        if _poll_health(per_attempt_timeout, cancel_check):
            _emit_stage(
                _load_lifecycle.STAGE_TRANSFERRING_WEIGHTS,
                "Model weights loaded; initializing inference context…",
            )
            _emit_stage(
                _load_lifecycle.STAGE_INITIALIZING_CONTEXT,
                "Initializing runtime context…",
            )
            _emit_stage(
                _load_lifecycle.STAGE_VERIFYING_PLACEMENT,
                "Verifying runtime placement evidence…",
            )
            _reset_deployment_healthy()
            refresh_actual_allocation()
            # runtime_process_allocation() takes _lock internally, so it must
            # never be called from inside a _lock critical section.
            with _lock:
                runtime_pid = _proc.pid if _proc is not None else None
                need_runtime_allocation = _actual_allocation is None and runtime_pid is not None
            if need_runtime_allocation:
                runtime_actual = runtime_process_allocation(runtime_pid, placement)
                if runtime_actual is not None:
                    with _lock:
                        if _actual_allocation is None:
                            _actual_allocation = runtime_actual
            with _lock:
                if _actual_allocation is None:
                    # Newer llama.cpp builds may omit per-layer allocation
                    # lines while still proving a successful model load. A
                    # health poll is readiness evidence only. Keep it
                    # distinct so qualification cannot mistake a launch plan
                    # for observed device-level placement.
                    selected = list(placement.get("predicted_devices") or [])
                    _actual_allocation = {
                        "tensor_split": tensor_split or "",
                        "devices": [
                            {
                                "id": str(row.get("id") or ""),
                                "layers": int(row.get("layers") or 0),
                                "layer_range": row.get("layer_range"),
                            }
                            for row in selected
                        ],
                        "source": "health_verified",
                        "verification": "health_verified",
                        "evidence": "health_poll_after_accepted_launch",
                    }
                if _loaded is not None:
                    _loaded["actual_placement"] = actual_placement_fingerprint(_actual_allocation)
                actual_for_qualification = dict(_actual_allocation) if _actual_allocation else None
            match_for_qualification = placement_match(placement, actual_for_qualification)
            verification_for_qualification = placement_verification(
                actual_for_qualification, match_for_qualification
            )
            if canary_runner is not None:
                _emit_stage(
                    _load_lifecycle.STAGE_RUNNING_CANARY,
                    "Running a short generation canary before declaring readiness…",
                )
                _raise_if_cancelled()
                canary_model = str(
                    (_loaded or {}).get("name")
                    or meta.get("name")
                    or meta.get("id")
                    or path.name
                )
                canary_timeout = min(60.0, max(15.0, float(wait_timeout) / 4.0))
                try:
                    canary_result = canary_runner(
                        llama_base_url(),
                        canary_model,
                        timeout=canary_timeout,
                    )
                except Exception as exc:  # noqa: BLE001 - canary failure is structured
                    canary_result = {
                        "ok": False,
                        "model": canary_model,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                canary_map = (
                    dict(canary_result)
                    if isinstance(canary_result, Mapping)
                    else {"ok": bool(canary_result)}
                )
                canary_map.setdefault("model", canary_model)
                with _lock:
                    _canary_evidence = dict(canary_map)
                if not canary_map.get("ok"):
                    last_error = "Inference canary failed: " + str(
                        canary_map.get("error") or "no completion was returned"
                    )
                    with _lock:
                        _error = last_error
                    _cleanup_incomplete_process()
                    if attempt < retries:
                        time.sleep(0.5)
                        continue
                    break
            if (
                actual_for_qualification is not None
                and match_for_qualification is True
                and verification_for_qualification == "runtime_verified"
            ):
                _qualify_loaded_workers(membership, placement=placement)
            _persist_coordinator_state()
            if _record_run is not None:
                try:
                    devices_cfg = placement.get("predicted_devices") or placement.get("devices") or []
                    _record_run(
                        str(meta.get("id") or path.name),
                        devices_cfg,
                        layer_split=tensor_split,
                        ctx=ctx,
                        notes=(
                            f"schedule_mode={mode};profile={membership.get('profile')};"
                            f"placement_match={placement_match(placement, _actual_allocation)}"
                        ),
                    )
                except Exception:  # noqa: BLE001 — never fail load on telemetry
                    pass
            _emit_stage(_load_lifecycle.STAGE_READY, "Model is ready.")
            return (
                f"{meta.get('name') or path.name} is served at {llama_base_url()} "
                f"(RPC layer split, mode={mode}, profile={membership.get('profile')})."
            )

        if _is_cancelled():
            _cleanup_incomplete_process()
            raise LoadCancelled("Load cancelled by operator.")
        tail = log_tail(12)
        with _lock:
            code = _proc.poll() if _proc else None
            _error = f"llama-server did not become ready (exit {code})."
            last_error = _error
        refresh_actual_allocation()
        _cleanup_incomplete_process()
        detail = "\n".join(tail)
        last_error = last_error + (f"\n{detail}" if detail else "")
        # Bounded retry with a fresh plan; no Ollama fallback / quant change.
        if attempt < retries:
            time.sleep(0.5)
            continue
        break

    with _lock:
        _error = last_error
    recovery_error = _attempt_load_time_recovery(
        load_error=last_error,
        observer=load_failure_observer,
        last_known_good=last_known_good,
    )
    if recovery_error is not None:
        raise recovery_error
    raise RuntimeError(last_error)


def log_tail(limit: int = 20) -> list[str]:
    with _lock:
        return list(_log_lines[-limit:])


def status_dict() -> dict:
    with _lock:
        proc = _proc
        alive = proc is not None and proc.poll() is None
        pid = proc.pid if alive and proc else None
        placement = dict(_placement) if _placement else None
        actual = dict(_actual_allocation) if _actual_allocation else None
        loaded = dict(_loaded) if _loaded else None
        membership = dict(_launch_membership) if _launch_membership else None
        persisted_pid = _persisted_pid
        ready = bool(_ready and alive)
        rpc = _rpc_used
        tensor_split = _tensor_split
        schedule_mode = _schedule_mode
        error = _error
        admission = dict(_admission_evidence) if _admission_evidence else None
        canary = dict(_canary_evidence) if _canary_evidence else None
        log_tail = list(_log_lines[-24:])
        allocation_log = list(_allocation_lines[-24:])
        download = _model_manager.status()
        # Re-parse if we have logs but no actual yet.
        if actual is None and (_allocation_lines or _log_lines):
            actual = parse_actual_allocation(
                list(_allocation_lines) + list(_log_lines),
                placement=placement,
            )
        match = placement_match(placement, actual)
        verification = placement_verification(actual, match)
        predicted = None
        if placement:
            predicted = {
                "mode": placement.get("mode") or _schedule_mode,
                "tensor_split": placement.get("tensor_split"),
                "devices": placement.get("predicted_devices") or placement.get("devices"),
                "excluded": placement.get("excluded"),
                "estimated_time_ms": placement.get("estimated_time_ms"),
                "n_layers": placement.get("n_layers"),
                "admission": placement.get("admission"),
            }
        try:
            binary = str(_server_binary())
        except FileNotFoundError:
            binary = str(LOCAL_LLAMA_SERVER)
        diag_session = str(_diag_session.path) if _diag_session else None
        try:
            diag_root = str(_diagnostics_root(MODELS_DIR)) if _diagnostics_root else str(MODELS_DIR / "diagnostics")
        except TypeError:
            diag_root = str(MODELS_DIR / "diagnostics")

    healthy = server_healthy()
    orphan = False
    # Adopt an externally started llama-server on the configured port.
    if not alive and healthy:
        orphan = True
        alive = True
        ready = True
        props = _orphan_props() or {}
        path = str(props.get("model_path") or props.get("model_alias") or "")
        if path:
            try:
                loaded = _meta_for_path(Path(path))
                loaded = {**loaded, "path": path}
            except OSError:
                loaded = {"id": Path(path).stem, "name": Path(path).name, "path": path}
        if pid is None:
            # Best-effort: Windows listener PID is owned by dashboard elsewhere.
            pid = None

    persisted_loaded = deepcopy(loaded) if loaded else None
    persisted_stale = bool(persisted_loaded) and not alive
    if persisted_stale:
        # A persisted snapshot is useful for recovery diagnostics, but must
        # not be presented as an active model after its coordinator is gone.
        loaded = None
        placement = None
        actual = None
        membership = None
        tensor_split = None
        rpc = None
        schedule_mode = None
    model_name = _model_label(loaded, (loaded or {}).get("path", "") if loaded else "")
    # A live, healthy coordinator with verified runtime placement is the
    # authoritative truth. Do not let an earlier failed recovery attempt keep
    # the deployment circuit open and quarantine its own serving workers.
    if (
        alive
        and healthy
        and ready
        and match is True
        and verification == "runtime_verified"
    ):
        _reset_deployment_healthy()
    deployment = deployment_status()
    restart = restart_plan()
    import recovery

    return {
        "binary": binary,
        "host": LLAMA_SERVER_HOST,
        "port": LLAMA_SERVER_PORT,
        "url": llama_base_url(),
        "running": alive,
        "ready": ready,
        "healthy": healthy if alive else False,
        "deployment": deployment,
        "restart": restart,
        "recovery": recovery.recovery_status(),
        "orphan": orphan,
        "pid": pid,
        "persisted_pid": persisted_pid,
        "state_source": (
            "live_process" if pid is not None
            else "persisted_snapshot_stale" if persisted_stale
            else "persisted_snapshot" if loaded
            else "none"
        ),
        # UI expects a string id/name for chat + status line.
        "model": model_name or None,
        "model_info": loaded,
        "persisted_model_info": persisted_loaded if persisted_stale else None,
        "profile": (loaded or {}).get("profile") or (membership or {}).get("profile"),
        "membership": membership,
        "rpc": rpc,
        "tensor_split": tensor_split,
        "schedule_mode": schedule_mode or (placement or {}).get("mode"),
        "placement": placement,
        "predicted": predicted,
        "actual": actual,
        "actual_allocation": actual,
        "placement_match": match,
        "placement_verification": verification,
        "admission": admission,
        "canary": canary,
        "error": error,
        "log_tail": log_tail,
        "allocation_log": allocation_log,
        "models_dir": str(MODELS_DIR),
        "download": download,
        "diagnostics_dir": diag_root,
        "diagnostics_session": diag_session,
    }


def start_download(model_id: str) -> None:
    """Start a resumable, verified server-side model download."""
    _model_manager.start(model_id)


def openai_sse_to_ndjson_lines(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """Convert OpenAI chat completion SSE into dashboard NDJSON (Ollama-shaped)."""
    buffer = ""
    eval_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    for chunk in chunks:
        buffer += chunk.decode(errors="replace")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                final = {
                    "done": True,
                    "message": {"role": "assistant", "content": ""},
                    "eval_count": completion_tokens or eval_count,
                    "prompt_eval_count": prompt_tokens,
                }
                yield (json.dumps(final) + "\n").encode()
                return
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            usage = event.get("usage") or {}
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            text = delta.get("content") or ""
            if delta.get("reasoning_content"):
                text += delta["reasoning_content"]
            if text:
                eval_count += 1
                out = {
                    "done": False,
                    "message": {"role": "assistant", "content": text},
                }
                yield (json.dumps(out) + "\n").encode()
    final = {
        "done": True,
        "message": {"role": "assistant", "content": ""},
        "eval_count": completion_tokens or eval_count,
        "prompt_eval_count": prompt_tokens,
    }
    yield (json.dumps(final) + "\n").encode()


def parse_readiness_line(line: str) -> bool:
    return bool(READINESS_RE.search(line))


def parse_allocation_line(line: str) -> bool:
    return bool(ALLOCATION_RE.search(line))
