#!/usr/bin/env python3
"""Local dashboard for the PrivateLM tailnet: machines, memory, and Ollama."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
import hmac
from datetime import datetime, timezone
import os
import platform
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.etree import ElementTree

HOST = os.environ.get("COMPUTE_KOMBINAT_BIND_HOST", "127.0.0.1")
PORT = int(os.environ.get("COMPUTE_KOMBINAT_PORT", "8787") or "8787")
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_ATTACHMENT_BYTES = 6 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 16 * 1024 * 1024
AUTH_TOKEN = os.environ.get("COMPUTE_KOMBINAT_AUTH_TOKEN", "")
TLS_CERT = os.environ.get("COMPUTE_KOMBINAT_TLS_CERT", "")
TLS_KEY = os.environ.get("COMPUTE_KOMBINAT_TLS_KEY", "")
TRUSTED_NETWORKS = os.environ.get("COMPUTE_KOMBINAT_TRUSTED_NETWORKS", "")
AUTOLOAD_MODEL = os.environ.get("COMPUTE_KOMBINAT_AUTOLOAD_MODEL", "").strip()
AUTOLOAD_CONTEXT = int(os.environ.get("COMPUTE_KOMBINAT_AUTOLOAD_CONTEXT", "2048") or "2048")
AUTOLOAD_MODE = os.environ.get("COMPUTE_KOMBINAT_AUTOLOAD_MODE", "fastest").strip()
AUTOLOAD_DELAY = float(os.environ.get("COMPUTE_KOMBINAT_AUTOLOAD_DELAY", "8") or "8")
MAX_EXTRACT_SECONDS = 5
MAX_CONCURRENT_JOBS = 2
_work_slots = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)
MAX_MESSAGES = 40
MAX_MESSAGE_CHARS = 100_000
CHAT_TOKEN_ESTIMATE_CHARS = 3
CHAT_MESSAGE_OVERHEAD_TOKENS = 4
CHAT_REQUEST_OVERHEAD_TOKENS = 8
CHAT_CONTEXT_SAFETY_MARGIN = 8
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
ROOT = Path(__file__).resolve().parent
_SOURCE_PATH = Path(__file__).resolve()
_BACKEND_STARTED_AT = datetime.now(timezone.utc).isoformat()
try:
    _LOADED_SOURCE_MTIME_NS = _SOURCE_PATH.stat().st_mtime_ns
    _LOADED_SOURCE_ERROR = None
except OSError as exc:
    _LOADED_SOURCE_MTIME_NS = -1
    _LOADED_SOURCE_ERROR = f"stat failed: {type(exc).__name__}: {exc}"


def _read_git_revision(path: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    revision = (proc.stdout or "").strip()
    return revision or None


def _read_release_version(path: Path) -> str | None:
    try:
        value = (path / "RELEASE_VERSION").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    return value or None


# Release metadata is read once at import so /api/state never spawns git.
_GIT_REVISION = _read_git_revision(ROOT)
_RELEASE_VERSION = _read_release_version(ROOT)
try:
    _SOURCE_BUILD_TIMESTAMP = (
        datetime.fromtimestamp(_LOADED_SOURCE_MTIME_NS / 1_000_000_000, timezone.utc).isoformat()
        if _LOADED_SOURCE_MTIME_NS >= 0
        else None
    )
except (OverflowError, OSError, ValueError):
    _SOURCE_BUILD_TIMESTAMP = None
_BACKEND_RUNTIME_VERSION = platform.python_version()
MUSIC_DIR = ROOT.parent / "music"
_AUDIO_TYPES = {
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
}


def music_file() -> Path | None:
    if not MUSIC_DIR.is_dir():
        return None
    # Prefer march.* when present; ignore backups (.bak) and empty placeholders.
    tracks = sorted(
        path for path in MUSIC_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in _AUDIO_TYPES
        and path.stat().st_size > 0
        and not path.name.lower().endswith(".bak")
    )
    preferred = [path for path in tracks if path.stem.lower() == "march"]
    if preferred:
        return preferred[0]
    return tracks[0] if tracks else None


sys.path.insert(0, str(ROOT))
from core_profile import (  # noqa: E402
    CORE_PROFILE_NAME,
    SERVER_ONLY_PROFILE_NAME,
    get_core_profile,
    get_server_only_profile,
)
from distributed import (  # noqa: E402
    LOAD_FAILURE_OBSERVATION_SOURCE,
    LoadCancelled,
    LoadFailureObservation,
    build_placement_preview,
    inference_session,
    inference_active_count,
    inspect_model_metadata,
    list_gguf_models,
    llama_base_url,
    load_model as load_llama_model,
    note_inference_failure,
    openai_sse_to_ndjson_lines,
    quarantined_worker_endpoint,
    recover_worker_loss,
    start_download as start_llama_download,
    server_healthy as llama_server_healthy,
    status_dict as llama_status,
    unload as unload_llama,
)
from watchdog import (  # noqa: E402
    HANDSHAKE_FAILED as WATCHDOG_HANDSHAKE_FAILED,
    build_workers_status,
    collect_candidates,
)
import worker_states  # noqa: E402
from recovery import LOSS_MID_GENERATION  # noqa: E402
from envfile import env  # noqa: E402
from layer_split import SERVER_HOSTS, schedule_layers  # noqa: E402
import schedule_profiles as adaptive_schedule_profiles  # noqa: E402
from memory_accounting import (  # noqa: E402
    apply_host_memory_caps,
    cluster_capacity,
    correct_mobile_device_memory,
    estimate_mobile_available_mib,
)
from transport import normalize_transport  # noqa: E402
from worker_registry import WorkerRegistry  # noqa: E402
from mdns_discovery import discover_privatelm_services  # noqa: E402
from security import (  # noqa: E402
    SESSION_COOKIE_NAME,
    authorize_admin_request,
    authorize_api_request,
    authorize_route_request,
    authorize_session_issuance,
    is_admin_route,
    is_loopback_host,
    issue_session,
    resolve_session_ttl,
    session_cookie_header,
    validate_bind_configuration,
    validate_tls_configuration,
)
import benchmark_runner  # noqa: E402
import deployment_history  # noqa: E402
from inference_canary import run_inference_canary  # noqa: E402
import load_lifecycle  # noqa: E402
OLLAMA = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
_TAILSCALE_DEFAULT = (
    shutil.which("tailscale")
    if os.name != "nt"
    else str(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe")
)
TAILSCALE = Path(env("TAILSCALE_BIN") or _TAILSCALE_DEFAULT or "tailscale")
SSH_HOST = env("SSH_HOST")
RPC_ENDPOINTS = env("RPC_ENDPOINTS")
LAN_RPC_ENDPOINTS = env("LAN_RPC_ENDPOINTS")
TAILSCALE_RPC_ENDPOINTS = env("TAILSCALE_RPC_ENDPOINTS")
LLAMA_CLI = env("LLAMA_CLI")
LOCAL_LLAMA_CLI = env("LOCAL_LLAMA_CLI")
MODEL_PATH = env("MODEL_PATH")
PC_NAME = env("PC_NAME")
SERVER_NAME = env("SERVER_NAME")
PHONE_NAME = env("PHONE_NAME")
PHONE_HOST = env("PHONE_HOST")
PC_ENDPOINT = env("PC_ENDPOINT")
PHONE_ENDPOINT = env("PHONE_ENDPOINT")
SERVER_ENDPOINT = env("SERVER_ENDPOINT")
LAUNCH_PROFILE_NAME = (
    env("COMPUTE_KOMBINAT_LAUNCH_PROFILE", env("LAUNCH_PROFILE", CORE_PROFILE_NAME))
    or CORE_PROFILE_NAME
).strip().lower()
SERVER_PROBE_HOST = env("SERVER_PROBE_HOST")
SERVER_PROBE_PORT = int(env("SERVER_PROBE_PORT", "50053") or "50053")
PHONE_PROBE_HOST = env("PHONE_PROBE_HOST")
PHONE_PROBE_PORT = int(env("PHONE_PROBE_PORT", "50052") or "50052")
PC_PROBE_PORT = int(env("PC_PROBE_PORT", "50052") or "50052")
LAN_PEERS = env("LAN_PEERS")
TRANSPORT_MODE = env("TRANSPORT_MODE", "lan" if os.name != "nt" else "tailscale") or ("lan" if os.name != "nt" else "tailscale")
WORKER_REGISTRY_PATH = env("WORKER_REGISTRY_PATH")
WORKER_REGISTRY = WorkerRegistry(WORKER_REGISTRY_PATH or None)
DEPLOYMENT_HISTORY = deployment_history.DeploymentHistory(
    env("DEPLOYMENT_HISTORY_PATH") or None
)
LAYER_ENDPOINTS = {
    PC_NAME: PC_ENDPOINT,
    SERVER_NAME: SERVER_ENDPOINT,
    PHONE_NAME: PHONE_ENDPOINT,
}
LAYER_NAMES = {
    "gpu": "GTX 1050",
    "server-gpu": "GTX 960M",
    "pc-cpu": "CPU",
    "server-cpu": "CPU",
    "phone": "Phone GPU",
    "cpu": "CPU",
    "extra-gpu": "GPU",
    "extra-cpu": "CPU",
}

MOBILE_OS = {"android", "ios"}
LIVE_WORKER_TTL = 12.0
try:
    LLAMA_LOAD_TIMEOUT = max(
        30.0, float(env("COMPUTE_KOMBINAT_LOAD_TIMEOUT", "180") or "180")
    )
except (TypeError, ValueError):
    LLAMA_LOAD_TIMEOUT = 180.0
STATE_CACHE_TTL = 2.0

# Tailscale names we know how to describe. Anything else still appears.
ROLES = {
    PC_NAME: "This PC · Ollama and a CPU worker",
    SERVER_NAME: "Ubuntu server · llama.cpp",
}

# Not compute nodes — hide from the collective list.
HIDDEN_PEERS = {
    "cursor-agent",
    "cursor-cloud-agent",
}

_lock = threading.Lock()
_state_lock = threading.Lock()
_state_refresh_lock = threading.Lock()
_state_refreshing = False
SCHEDULE_MODES = ("fastest", "max_capacity", "balanced", "all_workers")


def configured_launch_profile(name: str | None = None):
    """Resolve the explicit inference membership profile from configuration."""
    selected = (name or LAUNCH_PROFILE_NAME or CORE_PROFILE_NAME).strip().lower()
    if selected == CORE_PROFILE_NAME:
        return get_core_profile()
    if selected == SERVER_ONLY_PROFILE_NAME:
        return get_server_only_profile()
    raise ValueError(
        "COMPUTE_KOMBINAT_LAUNCH_PROFILE must be 'core' or 'server-only'."
    )


def profile_refresh_scope(profile) -> str:
    return (
        SERVER_ONLY_PROFILE_NAME
        if getattr(profile, "name", "") == SERVER_ONLY_PROFILE_NAME
        else "core"
    )

STATE_REFRESH_TIMEOUT = 45.0
MDNS_CACHE_TTL = 15.0
MDNS_STALE_TTL = 300.0
MDNS_STALE_AFTER = 45.0
_mdns_lock = threading.Lock()
_mdns_cache: dict = {"at": 0.0, "services": [], "last_seen": {}}
_state_refresh_generation = 0
_model_metadata_lock = threading.Lock()
_model_metadata_cache: dict[tuple[str, int, int], dict] = {}

_cache = {
    "rpc_at": 0.0,
    "rpc_observed_at": 0.0,
    "rpc": [],
    "server": None,
    "state": None,
    "state_at": 0.0,
    "state_refresh_started_at": 0.0,
    "state_refresh_error": None,
    "endpoints": "",
    "extra": [],
    "scanned_ips": [],
    "live": [],
    "live_at": 0.0,
    "phone_hosts": set(),
    "schedule_mode": "fastest",
    "schedule_model": "",
    "schedule_ctx": 2048,
    "auto_distribute": True,
    "schedule_plan": None,
}
_job = {
    "running": False,
    "action": "",
    "ok": None,
    "message": "",
    "model": "",
    "stage": None,
    "started_at": None,
    "finished_at": None,
    "request_id": None,
    "cancel_requested": False,
    "cancelled": False,
    "hint": None,
    "failure": None,
}
CANCEL_LOAD = threading.Event()
# Local LAN workstations are trusted local operators by default so local
# models can be selected, deployed and chatted with without an access token.
# Set COMPUTE_KOMBINAT_ALLOW_TRUSTED_LAN_ADMIN=0 to restore token-gated admin.
ALLOW_TRUSTED_LAN_ADMIN = env("COMPUTE_KOMBINAT_ALLOW_TRUSTED_LAN_ADMIN", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _new_request_id() -> str:
    return f"dep-{int(time.time() * 1000):x}-{secrets.token_hex(4)}"


def _request_id_from_body(data: dict) -> str:
    raw = data.get("request_id") if isinstance(data, dict) else None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if (
            cleaned
            and len(cleaned) <= 80
            and all(ch.isalnum() or ch in "._:-" for ch in cleaned)
        ):
            return cleaned
    return _new_request_id()


def _auth_status(headers: Mapping[str, str] | None, client_ip: str | None) -> dict:
    header_map = headers or {}
    authorization = header_map.get("Authorization")
    cookie = header_map.get("Cookie")
    viewer = authorize_api_request(
        HOST,
        AUTH_TOKEN,
        authorization,
        cookie,
        client_ip,
        TRUSTED_NETWORKS,
    )
    admin = authorize_admin_request(
        HOST,
        AUTH_TOKEN,
        authorization,
        cookie,
        client_ip,
        TRUSTED_NETWORKS,
        allow_trusted_networks_for_admin=ALLOW_TRUSTED_LAN_ADMIN,
    )
    return {
        "viewer": bool(viewer),
        "admin": bool(admin),
        "authenticated": bool(admin),
        "token_configured": bool(str(AUTH_TOKEN or "").strip()),
        "login_url": "/login",
        "role": "administrator" if admin else ("viewer" if viewer else "signed_out"),
    }


def _auth_required_payload(message: str | None = None) -> dict:
    return {
        "ok": False,
        "error": message or "Administrator authorization required: sign in to deploy or modify the cluster.",
        "admin_required": True,
        "auth_required": True,
        "login_url": "/login",
    }


def _benchmark_status_snapshot() -> dict | None:
    try:
        status = dict(llama_status())
    except Exception:  # noqa: BLE001
        return None
    try:
        version, _error = _llama_runtime_version(status)
    except Exception:  # noqa: BLE001
        version = None
    if version:
        status["runtime_version"] = version
    return status


BENCHMARK_RUNNER = benchmark_runner.BenchmarkRunner(
    status_provider=_benchmark_status_snapshot
)


def _benchmark_verification_error_types():
    return (
        benchmark_runner.BenchmarkJobAlreadyRunningError,
        benchmark_runner.PlacementVerificationError,
    )


def benchmark_status_payload() -> dict:
    snapshot = BENCHMARK_RUNNER.status()
    state = str(snapshot.get("state") or "idle")
    running = state == "running"
    errors = snapshot.get("errors") or []
    error = None
    if state == "failed":
        error = str(errors[0]) if errors else str(snapshot.get("error") or "Benchmark failed.")
    message = {
        "idle": "Benchmark idle.",
        "running": "Benchmark running.",
        "completed": "Benchmark completed.",
        "failed": error or "Benchmark failed.",
        "cancelled": "Benchmark cancelled.",
    }.get(state, f"Benchmark state: {state}.")
    result = dict(snapshot)
    result.update(
        {
            "ok": state in {"idle", "completed"},
            "state": state,
            "status": state,
            "running": running,
            "error": error,
            "message": message,
            "model": snapshot.get("model_id") or snapshot.get("model"),
        }
    )
    return result


def benchmark_history_payload(limit: int = 100) -> dict:
    safe_limit = max(1, min(int(limit), 500))
    rows = BENCHMARK_RUNNER.history(limit=safe_limit)
    return {
        "ok": True,
        "schema_version": 1,
        "history": rows,
        "runs": rows,
        "status": benchmark_status_payload(),
    }


def benchmark_start_payload(data: dict) -> dict:
    status = _benchmark_status_snapshot()
    model = data.get("model")
    if not isinstance(model, str) or not model.strip():
        model = None
        if isinstance(status, Mapping):
            info = status.get("model_info") if isinstance(status.get("model_info"), Mapping) else {}
            model = info.get("id") or status.get("model") or None
    config = {
        key: value
        for key, value in data.items()
        if key not in {"model", "profile"}
    }
    config.setdefault("base_url", llama_base_url())
    runtime_version = status.get("runtime_version") if isinstance(status, Mapping) else None
    snapshot = BENCHMARK_RUNNER.start(
        model,
        config,
        placement_status=status,
        runtime_version=runtime_version,
    )
    state = str(snapshot.get("state") or "running")
    result = dict(snapshot)
    result.update(
        {
            "ok": True,
            "accepted": True,
            "state": state,
            "status": state,
            "running": True,
            "message": "Benchmark started.",
            "model": snapshot.get("model_id") or model,
        }
    )
    return result


def _invalidate_state_cache() -> None:
    """Force /api/state to observe a control-plane transition immediately."""
    with _lock:
        _cache["state_at"] = 0.0
        _cache["state_refresh_error"] = None


def _schedule_post_job_refresh() -> None:
    """Refresh once more after a model job publishes its final process state."""
    def refresh() -> None:
        time.sleep(2.0)
        _invalidate_state_cache()
        _schedule_state_refresh()

    threading.Thread(target=refresh, name="post-job-refresh", daemon=True).start()


def run(args: list[str], timeout: float = 12) -> subprocess.CompletedProcess:
    """Run a bounded diagnostic command.

    ``subprocess.run`` can wait indefinitely after a timeout when a child
    (for example ``ssh`` or ``llama-cli``) leaves a grandchild holding the
    stdout/stderr pipes. Start a process group on POSIX and terminate the
    whole group on timeout so background state refreshes cannot wedge.
    """
    kwargs: dict = {
        "capture_output": True,
        "text": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **{k: v for k, v in kwargs.items() if k in {"creationflags", "start_new_session"}})
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            try:
                os.killpg(proc.pid, 9)
            except OSError:
                pass
        try:
            proc.kill()
        except OSError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        raise subprocess.TimeoutExpired(args, timeout, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(args, proc.returncode, stdout, stderr)


def memory_status() -> tuple[int, int]:
    if os.name != "nt":
        # SC_AVPHYS_PAGES reports MemFree (not MemAvailable) on Linux, which
        # can be only a few hundred MiB while reclaimable page cache makes
        # MemAvailable ~14 GiB. Prefer /proc/meminfo MemAvailable so host-RAM
        # pool caps reflect what the OS can actually allocate to a worker.
        try:
            fields: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                key, sep, rest = line.partition(":")
                if not sep:
                    continue
                parts = rest.split()
                if parts and parts[0].isdigit():
                    fields[key.strip()] = int(parts[0]) * 1024
            total = fields.get("MemTotal")
            available = fields.get("MemAvailable")
            if available is None and "MemFree" in fields:
                available = (
                    fields.get("MemFree", 0)
                    + fields.get("Buffers", 0)
                    + fields.get("Cached", 0)
                )
            if total and available is not None:
                return int(total), int(max(0, min(available, total)))
        except (OSError, UnicodeError, ValueError):
            pass
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total_pages = int(os.sysconf("SC_PHYS_PAGES"))
        available_pages = int(
            os.sysconf("SC_AVPHYS_PAGES")
            if "SC_AVPHYS_PAGES" in os.sysconf_names
            else os.sysconf("SC_PHYS_PAGES")
        )
        return page_size * total_pages, page_size * available_pages

    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return int(stat.ullTotalPhys), int(stat.ullAvailPhys)


def port_open(host: str, port: int, timeout: float = 1.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


def backend_info_payload() -> dict:
    current_mtime_ns = -1
    errors = [_LOADED_SOURCE_ERROR] if _LOADED_SOURCE_ERROR else []
    try:
        current_mtime_ns = _SOURCE_PATH.stat().st_mtime_ns
    except OSError as exc:
        errors.append(f"stat failed: {type(exc).__name__}: {exc}")
    else:
        try:
            _SOURCE_PATH.read_bytes()
        except OSError as exc:
            errors.append(f"read failed: {type(exc).__name__}: {exc}")
    stale = (
        _LOADED_SOURCE_MTIME_NS < 0
        or current_mtime_ns < 0
        or current_mtime_ns != _LOADED_SOURCE_MTIME_NS
        or bool(errors)
    )
    try:
        transport_mode = normalize_transport(TRANSPORT_MODE)
        transport_config_error = None
    except ValueError as exc:
        transport_mode = "tailscale"
        transport_config_error = str(exc)
    llama_runtime_version = _cached_llama_runtime_version()
    return {
        "api_schema_version": 2,
        "source_stale": stale,
        "loaded_source_mtime_ns": _LOADED_SOURCE_MTIME_NS,
        "current_source_mtime_ns": current_mtime_ns,
        "started_at": _BACKEND_STARTED_AT,
        "source_error": "; ".join(errors) if errors else None,
        "transport_mode": transport_mode,
        "transport_config_error": transport_config_error,
        # Additive release metadata (API schema v2 keys above are preserved).
        "git_revision": _GIT_REVISION,
        "git_commit": _GIT_REVISION,
        "release_version": _RELEASE_VERSION,
        "source_build_timestamp": _SOURCE_BUILD_TIMESTAMP,
        "source_timestamp": _SOURCE_BUILD_TIMESTAMP,
        "build_timestamp": _SOURCE_BUILD_TIMESTAMP,
        "runtime_version": _BACKEND_RUNTIME_VERSION,
        "python_version": platform.python_version(),
        "llama_runtime_version": llama_runtime_version,
    }


def local_pc_worker_status(
    tailscale_online: bool,
    endpoint: str,
    endpoint_reachable: bool,
    discovered_worker: bool,
) -> dict:
    online = bool(tailscale_online)
    worker = "up" if endpoint_reachable or discovered_worker else "down"
    diagnostic = None
    if worker == "down":
        detail = f"Local RPC endpoint {endpoint} is not responding."
        if online:
            detail += " The Tailscale peer is online; this is a separate worker health check."
        diagnostic = {
            "status": "endpoint_unreachable",
            "endpoint": endpoint,
            "detail": detail,
        }
    return {
        "online": online,
        "tailscale_online": online,
        "worker": worker,
        "worker_diagnostic": diagnostic,
    }


def is_mobile_os(os_name: str | None) -> bool:
    return (os_name or "").lower() in MOBILE_OS


def peer_role(name: str, os_name: str) -> str:
    if name in ROLES:
        return ROLES[name]
    if name == PHONE_NAME or is_mobile_os(os_name):
        kind = (os_name or "").lower()
        if kind == "ios":
            label = "iPhone"
        elif kind == "android":
            label = "Android"
        else:
            label = os_name or "Phone"
        return f"{label} · PrivateLM worker"
    return os_name or "tailnet device"


def unit_title(name: str, os_name: str) -> str:
    if name == PC_NAME:
        return "Worker Brigade"
    if name == SERVER_NAME:
        return "Central Plant"
    if name == PHONE_NAME or is_mobile_os(os_name):
        return "Mobile Unit"
    return "Unit"


def phone_gpu_label(os_name: str | None) -> str:
    if (os_name or "").lower() == "ios":
        return "Apple GPU (Metal)"
    if (os_name or "").lower() == "android":
        return "GPU (Vulkan)"
    return "Phone GPU"


def tailscale_peers() -> list[dict]:
    proc = run([str(TAILSCALE), "status"], timeout=8)
    peers = []
    for line in proc.stdout.splitlines():
        match = re.match(r"^(\d+\.\d+\.\d+\.\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)$", line.strip())
        if not match:
            continue
        ip, name, _user, os_name, status = match.groups()
        if name in HIDDEN_PEERS:
            continue
        offline = status.lower().startswith("offline")
        peers.append(
            {
                "ip": ip,
                "name": name,
                "os": os_name,
                "status": status.strip(),
                "online": not offline,
                "role": peer_role(name, os_name),
                "unit_title": unit_title(name, os_name),
            }
        )
    return peers


def configured_lan_peers(*, probe: bool = True) -> list[dict]:
    """Return the stable LAN inventory without making it inference membership.

    Entries use ``name,ip,os`` separated by semicolons.  This is deliberately
    configuration-driven rather than a blind /24 scan: phones can change IPs,
    and probing every address on a home network is both noisy and ambiguous.
    The worker port is sampled so the dashboard can distinguish a known LAN
    device from a device that is currently serving RPC.  Probes run in
    parallel so one filtered/down host does not multiply refresh latency.
    """
    entries: list[tuple[str, str, str, int]] = []
    for raw in (LAN_PEERS or "").split(";"):
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            continue
        name, ip = parts[0], parts[1]
        os_name = parts[2] if len(parts) > 2 and parts[2] else "lan"
        if name == SERVER_NAME or os_name.lower() == "linux":
            port = SERVER_PROBE_PORT
        elif is_mobile_os(os_name):
            port = PHONE_PROBE_PORT
        else:
            port = PC_PROBE_PORT
        entries.append((name, ip, os_name, port))

    def probe_entry(entry: tuple[str, str, str, int]) -> bool:
        if not probe:
            return False
        _name, ip, _os_name, port = entry
        return bool(port_open(ip, port))

    if probe and len(entries) > 1:
        workers = min(8, len(entries))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(probe_entry, entries))
    else:
        results = [probe_entry(entry) for entry in entries]

    peers: list[dict] = []
    for (name, ip, os_name, _port), online in zip(entries, results):
        peers.append(
            {
                "ip": ip,
                "name": name,
                "os": os_name,
                "status": "LAN RPC online" if online else "LAN RPC port unavailable",
                "online": online,
                "lan_online": online,
                "tailscale_online": False,
                "role": peer_role(name, os_name),
                "unit_title": unit_title(name, os_name),
                "transport": "lan",
            }
        )
    return peers


def cluster_peers(*, probe_lan: bool = True) -> list[dict]:
    """Merge Tailscale and configured LAN identity without duplicating rows."""
    merged: dict[str, dict] = {}
    for peer in tailscale_peers():
        row = dict(peer)
        row["tailscale_online"] = bool(peer.get("online"))
        row["lan_online"] = False
        row["transport"] = "tailscale"
        merged[row["name"]] = row
    for lan in configured_lan_peers(probe=probe_lan):
        row = merged.get(lan["name"])
        if row is None:
            merged[lan["name"]] = dict(lan)
            continue
        row["lan_ip"] = lan["ip"]
        row["lan_online"] = bool(lan.get("lan_online"))
        # In LAN mode use the LAN address as the operational identity. Keep
        # the Tailscale address for diagnostics and rollback visibility.
        row["tailscale_ip"] = row.get("ip")
        if TRANSPORT_MODE in {"lan", "auto"}:
            row["ip"] = lan["ip"]
            row["online"] = bool(lan.get("lan_online"))
            row["status"] = lan["status"]
            row["transport"] = "lan"
    return list(merged.values())


def server_stats() -> dict:
    remote = (
        "nproc; "
        "awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print t, a}' /proc/meminfo; "
        "df -B1 / | awk 'NR==2{print $2,$4}'; "
        "ss -ltn | awk '/:50052|:50053|:11434/{print $4}'; "
        "echo __NVIDIA__; "
        "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits || true"
    )
    # The dashboard is server-centric on Linux.  When no explicit SSH host is
    # configured, collect the coordinator host's own facts locally instead of
    # invoking ``ssh`` with an empty destination (which produces the misleading
    # ``Could not resolve hostname`` footer error).  Windows keeps the explicit
    # SSH path because its dashboard may be observing a separate Linux host.
    commands: list[list[str]] = []
    # The Linux dashboard is the control plane and therefore already has a
    # trustworthy local view of its own memory, disk, listeners, and GPUs.
    # Probe it first so a stale Tailscale SSH_HOST cannot add an 8-second
    # connection timeout to every refresh after LAN migration. SSH remains a
    # compatibility fallback for unusual installations where the local probe
    # is unavailable.
    if os.name != "nt":
        commands.append(["sh", "-c", remote])
    if SSH_HOST:
        commands.append(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                SSH_HOST,
                remote,
            ]
        )
    if not commands:
        return {"ok": False, "error": "SSH host is not configured"}

    proc = None
    errors: list[str] = []
    for command in commands:
        try:
            candidate = run(command, timeout=25)
        except (subprocess.TimeoutExpired, OSError) as exc:
            errors.append(str(exc))
            continue
        if candidate.returncode == 0:
            proc = candidate
            break
        errors.append((candidate.stderr or candidate.stdout or "probe failed").strip())
    if proc is None:
        return {"ok": False, "error": "; ".join(error for error in errors if error) or "memory probe failed"}
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    nvidia_at = lines.index("__NVIDIA__") if "__NVIDIA__" in lines else len(lines)
    head = lines[:nvidia_at]
    cores = int(head[0]) if head else 0
    mem = head[1].split() if len(head) > 1 else ["0", "0"]
    disk = head[2].split() if len(head) > 2 else ["0", "0"]
    listeners = head[3:]
    gpus = []
    for line in lines[nvidia_at + 1 :]:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        gpus.append(
            {
                "name": parts[0],
                "total": int(parts[1]) * 1024 * 1024,
                "free": int(parts[2]) * 1024 * 1024,
            }
        )
    return {
        "ok": True,
        "cores": cores,
        "total": int(mem[0]) * 1024,
        "free": int(mem[1]) * 1024,
        "disk_total": int(disk[0]),
        "disk_free": int(disk[1]),
        "listeners": listeners,
        "gpus": gpus,
    }


def configured_rpc_endpoints() -> list[str]:
    mode = TRANSPORT_MODE
    selected = RPC_ENDPOINTS
    if mode == "lan" and LAN_RPC_ENDPOINTS:
        selected = LAN_RPC_ENDPOINTS
    elif mode == "tailscale" and TAILSCALE_RPC_ENDPOINTS:
        selected = TAILSCALE_RPC_ENDPOINTS
    elif mode == "auto" and LAN_RPC_ENDPOINTS:
        selected = LAN_RPC_ENDPOINTS
    return [part.strip() for part in selected.split(",") if part.strip()]


def endpoint_host_port(endpoint: str) -> tuple[str, int] | None:
    host, sep, port = endpoint.rpartition(":")
    if not sep or not port.isdigit():
        return None
    return host, int(port)


def known_worker_hosts() -> set[str]:
    hosts = set(SERVER_HOSTS)
    for value in (SERVER_PROBE_HOST, PHONE_PROBE_HOST):
        if value:
            hosts.add(value)
    for endpoint in configured_rpc_endpoints() + [PC_ENDPOINT, PHONE_ENDPOINT, SERVER_ENDPOINT]:
        parsed = endpoint_host_port(endpoint)
        if parsed:
            hosts.add(parsed[0])
    hosts.discard("")
    return hosts


def worker_ports() -> list[int]:
    ports = {50052, 50053, PC_PROBE_PORT, PHONE_PROBE_PORT, SERVER_PROBE_PORT}
    for endpoint in configured_rpc_endpoints():
        parsed = endpoint_host_port(endpoint)
        if parsed:
            ports.add(parsed[1])
    return sorted(port for port in ports if port > 0)


def _expected_worker_ports(peer: dict) -> list[int]:
    """Return the expected worker port(s) for one peer instead of a full scan.

    Core roles have deterministic ports (Windows/PC 50052, Linux/server 50053,
    mobile 50052); configured endpoints can override them. Unknown peers fall
    back to a single default port so discovery stays bounded O(peers).
    """
    ports: list[int] = []

    def add(raw: object) -> None:
        try:
            port = int(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return
        if 0 < port <= 65535 and port not in ports:
            ports.append(port)

    name = str(peer.get("name") or "")
    os_name = str(peer.get("os") or "").strip().lower()
    peer_hosts = {
        str(value or "").strip().strip("[]").lower()
        for value in (peer.get("ip"), peer.get("lan_ip"), peer.get("tailscale_ip"))
        if str(value or "").strip()
    }

    if peer.get("probe_port") is not None:
        add(peer.get("probe_port"))

    named_endpoint = LAYER_ENDPOINTS.get(name) if name else None
    if named_endpoint:
        parsed = endpoint_host_port(str(named_endpoint))
        if parsed:
            add(parsed[1])

    for configured in configured_rpc_endpoints():
        parsed = endpoint_host_port(configured)
        if not parsed:
            continue
        host, port = parsed
        host_norm = host.strip("[]").lower()
        if host_norm in peer_hosts:
            add(port)
        elif name and str(named_endpoint or "") == configured:
            add(port)
        elif (
            name
            and SERVER_NAME
            and name == SERVER_NAME
            and os.name != "nt"
            and host_norm in {"127.0.0.1", "localhost", "::1"}
        ):
            add(port)

    if os_name in MOBILE_OS or (PHONE_NAME and name == PHONE_NAME):
        add(PHONE_PROBE_PORT)
        if PHONE_ENDPOINT:
            parsed = endpoint_host_port(PHONE_ENDPOINT)
            if parsed:
                add(parsed[1])
    elif (SERVER_NAME and name == SERVER_NAME) or os_name == "linux":
        add(SERVER_PROBE_PORT)
        if SERVER_ENDPOINT:
            parsed = endpoint_host_port(SERVER_ENDPOINT)
            if parsed:
                add(parsed[1])
    elif (PC_NAME and name == PC_NAME) or os_name == "windows":
        add(PC_PROBE_PORT)
        if PC_ENDPOINT:
            parsed = endpoint_host_port(PC_ENDPOINT)
            if parsed:
                add(parsed[1])

    if not ports:
        add(PC_PROBE_PORT)
    return ports


def rpc_targets(*, scope: str = "all") -> str:
    """Endpoints for llama-cli --rpc: currently live workers only."""
    if scope == "core":
        return get_core_profile().rpc_csv()
    if scope == SERVER_ONLY_PROFILE_NAME:
        return get_server_only_profile().rpc_csv()
    with _lock:
        live = list(_cache.get("live") or [])
        saved = _cache.get("endpoints") or ""
    if live:
        # Mobile PrivateLM ports are discovery candidates, not llama.cpp RPC
        # workers. Sending them through --list-devices makes every refresh
        # wait for a long RPC timeout because TCP-open is not an RPC handshake.
        # They enter this list only after a qualified worker registration.
        return ",".join(
            row["endpoint"]
            for row in live
            if row.get("endpoint") and not row.get("mobile")
        )
    return saved


def local_llama_cli() -> Path | None:
    """Windows llama-cli used when the Ubuntu SSH host is offline."""
    candidates = []
    if LOCAL_LLAMA_CLI:
        candidates.append(Path(LOCAL_LLAMA_CLI))
    home = Path.home()
    candidates.extend(
        [
            home / "llama-b13501-win-cuda" / "llama-cli.exe",
            home / "llama-b11200-win" / "llama-cli.exe",
            home / "llama-b11200-win-vulkan" / "llama-cli.exe",
            home / "llama-b11200-win-cuda" / "llama-cli.exe",
            Path(r"D:\Thesis project\tools\llama-cpp-cuda124\llama-cli.exe"),
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def parse_rpc_devices(text: str) -> list[dict]:
    devices = []
    for line in text.splitlines():
        match = re.search(
            r"(RPC\d+):\s+(\S+)\s+\((\d+)\s+MiB,\s+(\d+)\s+MiB free\)",
            line,
        )
        if match:
            device_id = match.group(1)
            endpoint = match.group(2)
            devices.append(
                {
                    "id": device_id,
                    "probe_id": device_id,
                    "runtime_device_id": device_id,
                    "device_key": f"{endpoint}|{device_id}",
                    "endpoint": endpoint,
                    "total_mib": int(match.group(3)),
                    "free_mib": int(match.group(4)),
                }
            )
    return devices


def _probe_worker(item: tuple[dict, str, int]) -> dict | None:
    peer, host, port = item
    if not port_open(host, port, timeout=1.2):
        return None
    # Use the same transport address that was probed. The Linux dashboard's
    # own worker stays on loopback, while all LAN peers retain their LAN IP.
    # This keeps discovery, RPC telemetry and coordinator membership aligned.
    if peer["name"] == SERVER_NAME and host in {"127.0.0.1", "localhost"}:
        endpoint = SERVER_ENDPOINT or f"127.0.0.1:{port}"
    elif peer["name"] == PC_NAME and host in {"127.0.0.1", "localhost"} and os.name == "nt":
        endpoint = f"127.0.0.1:{port}"
    else:
        endpoint = f"{peer['ip']}:{port}"
    return {
        "name": peer["name"],
        "ip": peer["ip"],
        "os": peer.get("os") or "",
        "port": port,
        "endpoint": endpoint,
        "mobile": is_mobile_os(peer.get("os")) or peer["name"] == PHONE_NAME,
    }


def _core_probe_peers() -> list[dict]:
    """Build probe rows from the named core profile without scanning mobiles."""
    profile = get_core_profile()
    rows: list[dict] = []
    for index, endpoint in enumerate(profile.endpoints):
        parsed = endpoint_host_port(endpoint)
        if parsed is None:
            continue
        host, port = parsed
        member = profile.members[index] if index < len(profile.members) else "core"
        if member == "pc":
            name, os_name = PC_NAME or "pc", "windows"
        elif member == "andruserver":
            name, os_name = SERVER_NAME or "andruserver", "linux"
        else:
            name, os_name = member, "core"
        rows.append(
            {
                "name": name,
                "ip": host,
                "os": os_name,
                "online": True,
                "probe_host": host,
                "probe_port": port,
            }
        )
    return rows


def discover_live_workers(force: bool = False, *, scope: str = "all") -> list[dict]:
    """Probe every online Tailscale peer for PrivateLM / ggml-rpc ports."""
    now = time.time()
    with _lock:
        cached = list(_cache.get("live") or [])
        if scope != "core" and not force and cached and now - float(_cache.get("live_at") or 0) < LIVE_WORKER_TTL:
            return cached

    peers = _core_probe_peers() if scope == "core" else cluster_peers()
    probes: list[tuple[dict, str, int]] = []
    for peer in peers:
        if not peer.get("online"):
            continue
        if scope == "core":
            probes.append(
                (
                    peer,
                    peer.get("probe_host") or peer["ip"],
                    int(peer.get("probe_port") or 0),
                )
            )
        else:
            host = (
                "127.0.0.1"
                if SERVER_NAME and peer["name"] == SERVER_NAME and os.name != "nt"
                else peer["ip"]
            )
            for port in _expected_worker_ports(peer):
                probes.append((peer, host, port))

    added: list[dict] = []
    if probes:
        workers = min(12, len(probes))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(_probe_worker, probes):
                if row:
                    added.append(row)

    # One endpoint per ip:port; prefer the first hit.
    seen: set[str] = set()
    unique: list[dict] = []
    for row in added:
        if row["endpoint"] in seen:
            continue
        seen.add(row["endpoint"])
        unique.append(row)

    phone_hosts = {
        row["ip"]
        for row in unique
        if row.get("mobile") or is_mobile_os(row.get("os"))
    }
    if PHONE_PROBE_HOST:
        phone_hosts.add(PHONE_PROBE_HOST)
    if PHONE_HOST:
        phone_hosts.add(PHONE_HOST)

    if scope == "core":
        return unique

    with _lock:
        _cache["live"] = unique
        _cache["live_at"] = now
        _cache["extra"] = [
            row for row in unique if row["name"] not in {PC_NAME, SERVER_NAME}
        ]
        _cache["scanned_ips"] = [peer["ip"] for peer in peers if peer.get("online")]
        _cache["endpoints"] = merge_rpc_endpoints(unique)
        _cache["phone_hosts"] = phone_hosts
    return unique


def discover_extra_workers() -> dict:
    """Online Tailscale machines beyond the configured PC/server, with open ports."""
    peers = cluster_peers()
    known_names = {name for name in (PC_NAME, SERVER_NAME) if name}
    live = discover_live_workers(force=True)
    others = [
        peer
        for peer in peers
        if peer.get("online") and peer["name"] not in known_names
    ]
    added = [row for row in live if row["name"] not in known_names]
    return {"others": others, "added": added}


def merge_rpc_endpoints(added: list[dict]) -> str:
    """Active RPC target list from workers that answered a port probe.

    Dead hosts from .env must not be mixed in: llama-cli --list-devices
    aborts when any endpoint in --rpc is unreachable.
    """
    seen: set[str] = set()
    ordered = []
    for row in added:
        endpoint = row.get("endpoint") or ""
        if not endpoint or endpoint in seen:
            continue
        seen.add(endpoint)
        ordered.append(endpoint)
    return ",".join(ordered)


def scan_message(others: list[dict], added: list[dict], devices: list[dict]) -> str:
    if not others:
        return "No other machines are online on the tailnet."
    if not added:
        names = ", ".join(peer["name"] for peer in others)
        return (
            f"Besides the known machines, the tailnet has {names}. "
            "None are listening on a worker port."
        )
    answered = {device["endpoint"] for device in devices}
    ready = [row for row in added if row["endpoint"] in answered]
    found = ", ".join(f"{row['name']} port {row['port']}" for row in added)
    if ready:
        return f"Added {found}. Layer shares were recalculated from the devices that answered."
    return (
        f"Found a worker port on {found}, but the server did not return their memory, "
        "so the shares stay on the last successful reading."
    )


def _normalized_endpoint(endpoint: str) -> str:
    parsed = endpoint_host_port(str(endpoint or "").strip())
    if not parsed:
        return str(endpoint or "").strip().lower()
    host, port = parsed
    host = host.strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return f"{host}:{port}"


def _iso_timestamp(value: object) -> str | None:
    """Normalize an observed timestamp without inventing missing values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        stamp = float(value)
        if stamp <= 0 or stamp != stamp or stamp in (float("inf"), float("-inf")):
            return None
        try:
            return datetime.fromtimestamp(stamp, timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    return text or None


_PLACEMENT_OBSERVED_KEYS = (
    "observed_at",
    "verified_at",
    "placement_verified_at",
    "updated_at",
    "created_at",
    "captured_at",
    "timestamp",
)


def _first_timestamp(mapping: object, keys: tuple[str, ...]) -> str | None:
    if not isinstance(mapping, Mapping):
        return None
    for key in keys:
        value = _iso_timestamp(mapping.get(key))
        if value:
            return value
    return None


def _verified_placement_context(llama: dict | None) -> dict:
    """Extract the single authoritative verified-placement device view.

    Active verified inference state is authoritative over secondary discovery
    probes. Missing fields stay missing (None) so callers never fabricate
    measurements or freshness timestamps.
    """
    context: dict = {
        "active": False,
        "running": False,
        "ready": False,
        "healthy": False,
        "verification": "unavailable",
        "source": None,
        "observed_at": None,
        "endpoints": [],
        "raw_endpoints": [],
        "devices_by_endpoint": {},
        "device_rows": [],
        "membership": None,
    }
    if not isinstance(llama, dict):
        return context
    running = bool(llama.get("running"))
    ready = bool(llama.get("ready"))
    healthy_value = llama.get("healthy")
    healthy = healthy_value is not False
    verification = str(llama.get("placement_verification") or "").strip().lower() or "unavailable"
    placement = llama.get("placement") if isinstance(llama.get("placement"), dict) else {}
    actual = llama.get("actual_allocation")
    if not isinstance(actual, dict):
        actual = llama.get("actual") if isinstance(llama.get("actual"), dict) else {}
    membership = llama.get("membership") if isinstance(llama.get("membership"), dict) else None

    predicted = placement.get("predicted_devices") or placement.get("devices") or []
    if not predicted and isinstance(llama.get("predicted"), dict):
        predicted = llama["predicted"].get("devices") or []

    raw_endpoints: list[str] = []
    normalized_endpoints: list[str] = []
    device_rows: list[tuple[str, dict]] = []
    devices_by_endpoint: dict[str, list[dict]] = {}
    for raw in predicted:
        if not isinstance(raw, dict):
            continue
        endpoint = str(raw.get("endpoint") or "").strip()
        if not endpoint:
            continue
        normalized = _normalized_endpoint(endpoint)
        row = dict(raw)
        row["endpoint"] = endpoint
        device_rows.append((normalized, row))
        devices_by_endpoint.setdefault(normalized, []).append(row)
        if endpoint not in raw_endpoints:
            raw_endpoints.append(endpoint)
        if normalized not in normalized_endpoints:
            normalized_endpoints.append(normalized)

    verified_flag = (
        running
        and ready
        and healthy
        and verification == "runtime_verified"
    )
    if verified_flag and not raw_endpoints and membership:
        for raw in membership.get("endpoints") or []:
            endpoint = str(raw or "").strip()
            if not endpoint:
                continue
            normalized = _normalized_endpoint(endpoint)
            if endpoint not in raw_endpoints:
                raw_endpoints.append(endpoint)
            if normalized not in normalized_endpoints:
                normalized_endpoints.append(normalized)

    observed_at = (
        _first_timestamp(placement, _PLACEMENT_OBSERVED_KEYS)
        or _first_timestamp(actual, _PLACEMENT_OBSERVED_KEYS)
        or _first_timestamp(membership, _PLACEMENT_OBSERVED_KEYS)
        or _first_timestamp(llama, _PLACEMENT_OBSERVED_KEYS + ("placement_observed_at",))
    )
    source = (
        str(actual.get("source") or "").strip()
        or str(placement.get("source") or "").strip()
        or ("runtime_verified" if verification == "runtime_verified" else None)
        or None
    )
    context.update(
        {
            "active": bool(verified_flag and normalized_endpoints),
            "running": running,
            "ready": ready,
            "healthy": healthy,
            "verification": verification,
            "source": source,
            "observed_at": observed_at,
            "endpoints": normalized_endpoints,
            "raw_endpoints": raw_endpoints,
            "devices_by_endpoint": devices_by_endpoint,
            "device_rows": device_rows,
            "membership": membership,
        }
    )
    return context


def _placement_observation_rows(context: dict) -> list[dict]:
    """Clone verified placement device observations with explicit provenance."""
    rows: list[dict] = []
    for normalized, raw in context.get("device_rows") or []:
        row = dict(raw)
        row["endpoint"] = str(row.get("endpoint") or normalized)
        row["observation_source"] = "verified_placement"
        row["provenance"] = "verified_placement"
        row["memory_source"] = "verified_placement"
        row["active_placement"] = True
        row["observed_at"] = context.get("observed_at")
        rows.append(row)
    return rows


def _probe_rpc_devices_cli(targets: str, *, timeout: float = 25) -> list[dict]:
    devices: list[dict] = []
    local = local_llama_cli()
    if local is not None:
        try:
            # Recent llama.cpp builds only print RPC devices in verbose mode.
            # Without it a probe can report the local GPU alone and make the
            # scheduler reject a model that fits across the RPC workers.
            proc = run(
                [str(local), "--rpc", targets, "--list-devices", "--verbose"],
                timeout=timeout,
            )
            devices = parse_rpc_devices(proc.stdout or "")
            if not devices:
                devices = parse_rpc_devices((proc.stderr or "") + "\n" + (proc.stdout or ""))
        except (subprocess.TimeoutExpired, OSError):
            devices = []
    if devices:
        return devices
    if SSH_HOST and LLAMA_CLI:
        try:
            proc = run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=8",
                    SSH_HOST,
                    f"{LLAMA_CLI} --rpc {targets} --list-devices --verbose",
                ],
            timeout=timeout,
            )
            devices = parse_rpc_devices(proc.stdout or "")
        except (subprocess.TimeoutExpired, OSError):
            devices = []
    return devices


def _active_coordinator_devices_by_endpoint(status: dict | None = None) -> dict[str, list[dict]]:
    """Return device observations owned by the live coordinator, by endpoint.

    A serving llama-server keeps its single RPC connection occupied, so a
    second diagnostic ``--list-devices`` probe to an active placement endpoint
    can time out even though the endpoint is healthy. Verified runtime
    placement is authoritative for every endpoint it contains (local or
    remote). Without verified placement evidence, retain the narrower legacy
    loopback membership substitution so remote standby peers can still be
    probed directly.
    """
    if not isinstance(status, dict):
        try:
            status = llama_status()
        except Exception:  # noqa: BLE001
            return {}
    if not status.get("running") or status.get("orphan"):
        return {}

    verified = _verified_placement_context(status)
    if verified.get("active"):
        grouped: dict[str, list[dict]] = {}
        raw_placement = status.get("placement") if isinstance(status, dict) else None
        enumeration = (
            raw_placement.get("device_enumeration")
            if isinstance(raw_placement, dict)
            else None
        )
        source_rows: list[dict] = []
        if isinstance(enumeration, list) and enumeration:
            source_rows = [dict(row) for row in enumeration if isinstance(row, dict)]
        else:
            source_rows = _placement_observation_rows(verified)
        for row in source_rows:
            ep = _normalized_endpoint(str(row.get("endpoint") or ""))
            if not ep:
                continue
            item = dict(row)
            if not item.get("device_key"):
                original_id = str(
                    item.get("probe_id") or item.get("id") or ""
                ).strip()
                if original_id:
                    item["device_key"] = f"{ep}|{original_id}"
            grouped.setdefault(ep, []).append(item)
        if grouped:
            return grouped

    membership = status.get("membership")
    if not isinstance(membership, dict):
        return {}
    active_endpoints = {
        _normalized_endpoint(ep)
        for ep in membership.get("endpoints") or []
        if str(ep or "").strip()
    }
    if not active_endpoints:
        return {}
    grouped = {}
    for row in membership.get("devices") or []:
        if not isinstance(row, dict):
            continue
        ep = _normalized_endpoint(str(row.get("endpoint") or ""))
        if not ep or ep not in active_endpoints:
            continue
        parsed = endpoint_host_port(ep)
        # Without verified placement only substitute for the loopback/local
        # endpoint owned by this dashboard; remote peers can still be probed.
        if not parsed or parsed[0] not in _LOOPBACK_HOSTS:
            continue
        original_id = str(row.get("id") or "").strip()
        item = {
            "id": original_id or f"RPC{len(grouped.get(ep, []))}",
            "endpoint": ep,
            "total_mib": int(row.get("total_mib") or 0),
            "free_mib": int(row.get("free_mib") or 0),
            "observation_source": "coordinator_membership",
            "provenance": "coordinator_membership",
            "memory_source": "coordinator_membership",
            "observed_at": None,
        }
        device_key = str(row.get("device_key") or row.get("backend_id") or "").strip()
        if not device_key and item["id"]:
            device_key = f"{ep}|{item['id']}"
        if device_key:
            item["device_key"] = device_key
        if original_id:
            item["probe_id"] = str(row.get("probe_id") or original_id)
        grouped.setdefault(ep, []).append(item)
    return grouped


def _list_rpc_devices(targets: str, *, timeout: float = 25) -> list[dict]:
    """Ask llama-cli for device memory on a comma-separated --rpc list.

    Returned rows always use requested-order global ``RPCn`` ids plus their
    preserved persistent ``device_key``. Covered active rows and per-peer
    probes are merged per endpoint in the requested endpoint order.
    """
    if not targets:
        return []
    endpoints = [part.strip() for part in targets.split(",") if part.strip()]
    if not endpoints:
        return []
    active = _active_coordinator_devices_by_endpoint()
    covered: dict[str, list[dict]] = {}
    remaining: list[str] = []
    for endpoint in endpoints:
        rows = active.get(_normalized_endpoint(endpoint))
        if rows:
            covered[_normalized_endpoint(endpoint)] = rows
        else:
            remaining.append(endpoint)
    probed: list[dict] = []
    if remaining:
        probed = _probe_rpc_devices_cli(",".join(remaining), timeout=timeout)
    if not covered:
        return _merge_covered_device_rows(endpoints, {}, probed)
    return _merge_covered_device_rows(endpoints, covered, probed)


def observe_load_failure(endpoints: list[str]) -> LoadFailureObservation:
    """Collect endpoint-scoped diagnostics without changing launch membership."""
    reachability: list[tuple[str, bool | None]] = []
    for endpoint in endpoints:
        try:
            host_port = endpoint_host_port(endpoint)
            if host_port is None:
                reachable = None
            elif not port_open(*host_port):
                reachable = False
            else:
                devices = _list_rpc_devices(endpoint)
                reachable = True if devices else None
        except Exception:
            reachable = None
        reachability.append((endpoint, reachable))
    return LoadFailureObservation(
        source=LOAD_FAILURE_OBSERVATION_SOURCE,
        core_endpoints=tuple(endpoints),
        endpoint_reachability=tuple(reachability),
    )


def _merge_covered_device_rows(
    endpoints: list[str],
    covered: dict[str, list[dict]],
    probed: list[dict],
) -> list[dict]:
    """Merge authoritative covered endpoint rows with probed rows in order.

    Per-endpoint enumeration order is preserved and re-indexed continuously in
    the requested endpoint order to match a joint ``--list-devices`` probe.
    Existing persistent ``device_key`` values are never overwritten.
    """
    covered_norm: dict[str, list[dict]] = {}
    for endpoint, rows in (covered or {}).items():
        key = _normalized_endpoint(str(endpoint))
        if key and isinstance(rows, list):
            covered_norm[key] = [dict(row) for row in rows if isinstance(row, dict)]
    probed_by_endpoint: dict[str, list[dict]] = {}
    for row in probed or []:
        if not isinstance(row, dict):
            continue
        key = _normalized_endpoint(str(row.get("endpoint") or ""))
        if key:
            probed_by_endpoint.setdefault(key, []).append(dict(row))
    fallback_single = (
        len(endpoints) == 1
        and not covered_norm
        and bool(probed)
        and not probed_by_endpoint.get(_normalized_endpoint(endpoints[0]))
    )
    merged: list[dict] = []
    seen_keys: set[str] = set()
    for endpoint in endpoints:
        key = _normalized_endpoint(endpoint)
        rows = covered_norm.get(key)
        if rows is None:
            rows = probed_by_endpoint.get(key, [])
        if not rows and fallback_single:
            rows = []
            for raw_row in probed:
                if not isinstance(raw_row, dict):
                    continue
                item = dict(raw_row)
                old_endpoint = _normalized_endpoint(str(item.get("endpoint") or ""))
                if old_endpoint:
                    old_key = str(item.get("device_key") or "")
                    if old_key.startswith(f"{old_endpoint}|"):
                        item["device_key"] = f"{key}|{old_key.split('|', 1)[1]}"
                item["endpoint"] = key
                rows.append(item)
        for row in rows:
            item = dict(row)
            item["endpoint"] = key or str(row.get("endpoint") or "")
            original_id = str(
                item.get("probe_id") or item.get("id") or ""
            ).strip()
            device_key = str(
                item.get("device_key")
                or item.get("persistent_device_key")
                or item.get("backend_id")
                or ""
            ).strip()
            if not device_key:
                device_key = (
                    f"{item['endpoint']}|{original_id}"
                    if original_id
                    else item["endpoint"]
                )
            if device_key in seen_keys:
                continue
            seen_keys.add(device_key)
            item["device_key"] = device_key
            if original_id and not item.get("probe_id"):
                item["probe_id"] = original_id
            merged.append(item)
    for index, row in enumerate(merged):
        runtime_id = f"RPC{index}"
        row["id"] = runtime_id
        row["runtime_device_id"] = runtime_id
    return merged


def _list_rpc_devices_resilient(
    targets: str,
    *,
    timeout: float = 25,
    active_devices: dict[str, list[dict]] | None = None,
) -> list[dict]:
    """List devices even when one dead/malformed RPC peer would abort a joint query.

    llama-cli --list-devices fails the whole call if any endpoint in --rpc is
    unreachable or returns a bad handshake. Probe jointly first, then fall back
    to per-endpoint queries and merge the answers that work. Verified active
    placement endpoints are never probed through llama-cli compatibility
    discovery; their last verified device observations are used directly.
    """
    endpoints = [part.strip() for part in targets.split(",") if part.strip()]
    active_map = (
        active_devices
        if active_devices is not None
        else _active_coordinator_devices_by_endpoint()
    )
    covered: dict[str, list[dict]] = {}
    remaining: list[str] = []
    for endpoint in endpoints:
        rows = active_map.get(_normalized_endpoint(endpoint))
        if rows:
            covered[endpoint] = rows
        else:
            remaining.append(endpoint)
    if not remaining:
        return _merge_covered_device_rows(endpoints, covered, [])
    probe_targets = ",".join(remaining)
    # A dead peer can make llama-cli wait for its full process timeout. A
    # short TCP preflight keeps diagnostics bounded while retaining the joint
    # probe whenever every endpoint in the requested set is reachable.
    reachable: list[str] = []
    for endpoint in remaining:
        hostport = endpoint_host_port(endpoint)
        if hostport and port_open(hostport[0], hostport[1], timeout=min(0.8, timeout)):
            reachable.append(endpoint)
    if len(reachable) != len(remaining):
        merged: list[dict] = []
        for endpoint in reachable:
            merged.extend(_list_rpc_devices(endpoint, timeout=timeout))
        return _merge_covered_device_rows(endpoints, covered, merged)

    joint = _list_rpc_devices(probe_targets, timeout=timeout)
    if joint:
        return _merge_covered_device_rows(endpoints, covered, joint)
    if len(remaining) <= 1:
        return _merge_covered_device_rows(endpoints, covered, joint)
    merged = []
    for endpoint in remaining:
        hostport = endpoint_host_port(endpoint)
        if hostport and not port_open(hostport[0], hostport[1], timeout=0.8):
            continue
        merged.extend(_list_rpc_devices(endpoint, timeout=timeout))
    return _merge_covered_device_rows(endpoints, covered, merged)


def refresh_rpc(
    force: bool = False,
    *,
    scope: str = "all",
    llama: dict | None = None,
) -> list[dict]:
    now = time.time()
    with _lock:
        if not force and now - _cache["rpc_at"] < 20 and _cache["rpc"]:
            return list(_cache["rpc"])
    # Ensure the live worker list is current before building --rpc targets.
    if scope in {"core", SERVER_ONLY_PROFILE_NAME}:
        targets = rpc_targets(scope=scope)
    else:
        discover_live_workers(force=force)
        targets = rpc_targets()
    if not targets:
        with _lock:
            if force:
                _cache["rpc"] = []
                return []
            return list(_cache["rpc"] or [])

    status = llama if isinstance(llama, dict) else None
    active_map = _active_coordinator_devices_by_endpoint(status) if status else {}
    verified_ctx = _verified_placement_context(status)
    endpoints = [part.strip() for part in targets.split(",") if part.strip()]
    covered: dict[str, list[dict]] = {}
    remaining: list[str] = []
    for endpoint in endpoints:
        rows = active_map.get(_normalized_endpoint(endpoint))
        if rows:
            covered[endpoint] = rows
        else:
            remaining.append(endpoint)
    timeout = 8 if scope in {"core", SERVER_ONLY_PROFILE_NAME} else 25
    probed: list[dict] = []
    did_probe = False
    if remaining and verified_ctx.get("active"):
        # Never run blocking llama-cli compatibility discovery while verified
        # inference is active. Preserve cached rows for non-active endpoints
        # only; active endpoints always come from verified placement.
        with _lock:
            cached = [dict(row) for row in (_cache.get("rpc") or []) if isinstance(row, dict)]
        remaining_keys = {_normalized_endpoint(ep) for ep in remaining}
        probed = [
            row
            for row in cached
            if _normalized_endpoint(str(row.get("endpoint") or "")) in remaining_keys
        ]
        for row in probed:
            row.setdefault("observation_source", "rpc_cache")
            row.setdefault("provenance", "rpc_cache")
    elif remaining:
        did_probe = True
        if covered:
            probed = _list_rpc_devices_resilient(
                ",".join(remaining),
                timeout=timeout,
                active_devices=active_map,
            )
        else:
            probed = _list_rpc_devices_resilient(
                ",".join(remaining),
                timeout=timeout,
            )
    devices = _merge_covered_device_rows(endpoints, covered, probed)
    probe_observed_at = time.time() if did_probe and probed else 0.0
    rows_with_provenance: list[dict] = []
    for row in devices:
        item = dict(row)
        if not item.get("observation_source"):
            item["observation_source"] = "rpc_probe"
        if not item.get("provenance"):
            item["provenance"] = item["observation_source"]
        if not item.get("observed_at") and probe_observed_at and not covered.get(
            _normalized_endpoint(str(item.get("endpoint") or ""))
        ):
            item["observed_at"] = _iso_timestamp(probe_observed_at)
        rows_with_provenance.append(item)
    if rows_with_provenance:
        devices = rows_with_provenance
    with _lock:
        live_rows = list(_cache.get("live") or [])
        phone_hosts = set(_cache.get("phone_hosts") or set())
    endpoint_os: dict[str, str] = {}
    for row in live_rows:
        os_name = str(row.get("os") or "")
        if row.get("endpoint"):
            endpoint_os[str(row["endpoint"])] = os_name
        if row.get("ip"):
            endpoint_os[str(row["ip"])] = os_name
        if row.get("mobile") or is_mobile_os(os_name):
            if row.get("ip"):
                phone_hosts.add(str(row["ip"]))
    if devices:
        devices = correct_mobile_device_memory(
            devices,
            phone_hosts=phone_hosts,
            endpoint_os=endpoint_os,
        )

    with _lock:
        if devices:
            _cache["rpc"] = devices
            _cache["rpc_at"] = time.time()
            if did_probe and probed:
                _cache["rpc_observed_at"] = time.time()
            elif covered:
                # Placement fallback is not a fresh RPC probe measurement.
                _cache["rpc_observed_at"] = 0.0
            return list(devices)
        if force:
            _cache["rpc"] = []
            return []
        return list(_cache["rpc"] or [])


def ollama_api(path: str, payload: dict | None = None, timeout: float = 8) -> tuple[int, dict | str]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:11434{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, str(exc)


def ollama_state() -> dict:
    code, tags = ollama_api("/api/tags", timeout=4)
    running = code == 200 and isinstance(tags, dict)
    models = []
    if running:
        for item in tags.get("models", []):
            models.append(
                {
                    "name": item.get("name"),
                    "size": item.get("size") or 0,
                    "parameter_size": (item.get("details") or {}).get("parameter_size") or "",
                    "quant": (item.get("details") or {}).get("quantization_level") or "",
                    "remote": bool(item.get("remote_host")),
                }
            )
    _ps_code, ps = ollama_api("/api/ps", timeout=4)
    loaded = []
    if isinstance(ps, dict):
        for item in ps.get("models", []):
            loaded.append(
                {
                    "name": item.get("name") or item.get("model"),
                    "size": item.get("size") or 0,
                    "vram": item.get("size_vram") or 0,
                }
            )
    return {"running": running, "models": models, "loaded": loaded}


def nvidia_gpus() -> list[dict]:
    try:
        proc = run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            timeout=8,
        )
    except (subprocess.TimeoutExpired, OSError):
        return []
    gpus = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        total = int(parts[1]) * 1024 * 1024
        free = int(parts[2]) * 1024 * 1024
        gpus.append({"name": parts[0], "total": total, "free": free})
    return gpus


def listen_addresses(port: int) -> list[str]:
    try:
        proc = run(["netstat", "-ano", "-p", "tcp"], timeout=8)
    except (subprocess.TimeoutExpired, OSError):
        return []
    found = []
    token = f":{port}"
    for line in proc.stdout.splitlines():
        if "LISTENING" in line and token in line:
            parts = line.split()
            if len(parts) >= 2:
                found.append(parts[1])
    return found


def normalize_schedule_mode(mode: str | None) -> str:
    text = (mode or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "fast": "fastest",
        "speed": "fastest",
        "capacity": "max_capacity",
        "max": "max_capacity",
        "balance": "balanced",
        "all": "all_workers",
        "everyone": "all_workers",
    }
    text = aliases.get(text, text)
    return text if text in SCHEDULE_MODES else "fastest"


_RUNTIME_VERSION_CACHE: dict[
    tuple[str, int], tuple[float, str | None, str | None]
] = {}
_RUNTIME_VERSION_CACHE_LOCK = threading.Lock()


def _cached_llama_runtime_version() -> str | None:
    """Return the latest probed llama runtime version without doing I/O."""
    try:
        with _RUNTIME_VERSION_CACHE_LOCK:
            rows = list(_RUNTIME_VERSION_CACHE.values())
    except (NameError, RuntimeError):
        return None
    for _captured, version, _error in reversed(rows):
        if isinstance(version, str) and version.strip():
            return version.strip()
    return None


def _llama_runtime_version(status: dict) -> tuple[str | None, str | None]:
    if not status.get("running"):
        return None, None
    if (
        status.get("healthy") is not True
        or status.get("orphan") is True
    ):
        return None, "Runtime version is unavailable for an unhealthy or orphan coordinator."
    url = str(status.get("url") or "").rstrip("/")
    pid = status.get("pid")
    if not url or isinstance(pid, bool) or not isinstance(pid, int):
        return None, "Runtime version probe requires the dashboard coordinator PID and URL."
    key = (url, pid)
    now = time.monotonic()
    with _RUNTIME_VERSION_CACHE_LOCK:
        cached = _RUNTIME_VERSION_CACHE.get(key)
        if cached and now - cached[0] < 30:
            return cached[1], cached[2]

    version = None
    errors: list[str] = []
    # Newer builds expose /version; the current b13501 server returns 404 for
    # /version and reports its build in /props.build_info instead.
    for endpoint, extractor in (
        ("/version", lambda payload: payload.get("version")),
        (
            "/props",
            lambda payload: payload.get("build_info")
            or (payload.get("system_info") or {}).get("build_info")
            if isinstance(payload.get("system_info"), dict)
            else payload.get("build_info"),
        ),
    ):
        try:
            with urllib.request.urlopen(f"{url}{endpoint}", timeout=1.5) as response:
                payload = json.loads(response.read(65536).decode("utf-8", errors="replace"))
            candidate = extractor(payload) if isinstance(payload, dict) else None
            if isinstance(candidate, str) and candidate.strip():
                version = candidate.strip()
                break
            errors.append(f"{endpoint} returned no version string")
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            errors.append(f"{endpoint}: {exc}")
    error = None if version else ("Runtime version probe failed: " + "; ".join(errors))

    with _RUNTIME_VERSION_CACHE_LOCK:
        _RUNTIME_VERSION_CACHE[key] = (time.monotonic(), version, error)
    return version, error


def adaptive_scheduler_state(
    schedule_mode: str,
    llama: dict | None = None,
) -> dict:
    """Expose measured benchmark history and conservative profile evidence."""
    selected = {
        "fastest": "express",
        "balanced": "balanced",
        "max_capacity": "maximum_capacity",
    }.get(normalize_schedule_mode(schedule_mode))
    status = llama if isinstance(llama, dict) else {}
    runtime_version, runtime_version_error = _llama_runtime_version(status)
    fingerprint = adaptive_schedule_profiles.current_fingerprint_from_status(
        status,
        runtime_version=runtime_version,
    )
    runs = adaptive_schedule_profiles.read_benchmark_runs()
    history = adaptive_schedule_profiles.benchmark_history_records(runs)
    profiles = adaptive_schedule_profiles.build_api_profiles(
        runs,
        selected=selected,
        fingerprint=fingerprint,
    )
    return {
        "schedule_fingerprint": fingerprint,
        "schedule_fingerprint_error": runtime_version_error,
        "benchmark_history": history,
        "schedule_profiles": profiles,
    }


def machine_free_bytes(machine: dict) -> int:
    """Free bytes for one machine without double-counting unified mobile pools.

    Mobile / gpu_only units expose the same physical pool as both ram_* and
    gpus[]; count it once via ram_free. Discrete GPUs on non-mobile hosts are
    added on top of system RAM.
    """
    ram_free = int(machine.get("ram_free") or 0)
    if machine.get("mobile") or machine.get("gpu_only"):
        return ram_free
    free = ram_free
    for gpu in machine.get("gpus") or []:
        if gpu.get("note"):
            continue
        free += int(gpu.get("free") or 0)
    return free


def cluster_memory_summary(
    machines: list[dict],
    *,
    available_for_model_bytes: int | None = None,
) -> dict:
    """Cluster free-memory figures with online-worker and model budgets."""
    total_free = 0
    online_workers = 0
    for machine in machines:
        if not machine.get("online"):
            continue
        free = machine_free_bytes(machine)
        total_free += free
        if machine.get("worker") == "up":
            online_workers += free
    return {
        "memory_total_free_bytes": total_free,
        "memory_online_workers_bytes": online_workers,
        "memory_available_for_model_bytes": available_for_model_bytes,
    }


def layer_note(machines: list[dict], *, mode: str = "fastest") -> str:
    bits = []
    for machine in machines:
        if machine.get("worker") != "up":
            continue
        share = machine.get("layer_share")
        if not share:
            continue
        parts = ", ".join(
            f"{part['name']} {part['share'] * 100:.1f}%" for part in machine.get("layer_parts") or []
        )
        label = f"{machine['name']} {share * 100:.0f}%"
        bits.append(f"{label} ({parts})" if parts else label)
    lead = (
        f"Predicted shares ({mode}) follow usable free memory on online RPC workers. "
        "GPU memory is not boosted. "
    )
    if not bits:
        return lead + "No online RPC worker has a predicted allocation."
    return lead + " ".join(bits) + "."


def device_bytes(dev: dict) -> tuple[int, int]:
    scale = 1024 * 1024
    return dev["total_mib"] * scale, dev["free_mib"] * scale


def _online_worker_endpoints(machines: list[dict], rpc: list[dict]) -> set[str]:
    """Endpoints belonging to machines whose RPC worker is up."""
    up_ips: set[str] = set()
    up_names: set[str] = set()
    for machine in machines:
        if machine.get("worker") != "up":
            continue
        if machine.get("ip"):
            up_ips.add(machine["ip"])
        if machine.get("name"):
            up_names.add(machine["name"])
        # Local PC often reports via 127.0.0.1
        if PC_NAME and machine.get("name") == PC_NAME:
            up_ips.update({"127.0.0.1", "localhost"})
        if SERVER_NAME and machine.get("name") == SERVER_NAME:
            up_ips.update({"127.0.0.1", "localhost"})
            if SERVER_PROBE_HOST:
                up_ips.add(SERVER_PROBE_HOST)
    endpoints: set[str] = set()
    for device in rpc:
        endpoint = str(device.get("endpoint") or "")
        if not endpoint:
            continue
        host = endpoint.rsplit(":", 1)[0]
        named = LAYER_ENDPOINTS.get(
            next((n for n in up_names if LAYER_ENDPOINTS.get(n) == endpoint), ""),
            "",
        )
        if host in up_ips or endpoint == named or endpoint in {
            LAYER_ENDPOINTS.get(n) for n in up_names if LAYER_ENDPOINTS.get(n)
        }:
            endpoints.add(endpoint)
    return endpoints


def _enrich_gguf_model(row: dict) -> dict:
    """Attach cached GGUF metadata to a model catalog row without fabricating it."""
    item = dict(row)
    path_text = str(item.get("path") or "").strip()
    path = Path(path_text) if path_text else None
    metadata: dict | None = None
    if path is None or not path.is_file():
        item["metadata_ok"] = None
        item["metadata_error"] = None
        item["metadata_source"] = None
        item["available"] = False
        item["file_status"] = "missing"
        return item
    try:
        stat = path.stat()
        key = (str(path), int(stat.st_mtime_ns), int(stat.st_size))
    except OSError:
        key = None
    if key is not None:
        with _model_metadata_lock:
            metadata = _model_metadata_cache.get(key)
    if metadata is None:
        metadata = inspect_model_metadata(path, item)
        if key is not None:
            with _model_metadata_lock:
                if len(_model_metadata_cache) > 64:
                    _model_metadata_cache.clear()
                _model_metadata_cache[key] = dict(metadata)
    if not isinstance(metadata, dict):
        metadata = inspect_model_metadata(item.get("id") or "", item)
    item["metadata_ok"] = bool(metadata.get("ok"))
    item["metadata_error"] = metadata.get("error")
    item["metadata_source"] = metadata.get("metadata_source")
    item["available"] = bool(metadata.get("available"))
    item["file_status"] = "available" if item["available"] else "error"
    for key in (
        "architecture",
        "n_layers",
        "transformer_blocks",
        "prediction_blocks",
        "prediction_layers",
        "context_length",
        "moe",
        "expert_count",
        "block_count",
        "file_size_bytes",
        "file_size_mib",
        "tensor_weight_bytes",
        "tensor_weight_mib",
    ):
        if metadata.get(key) is not None:
            item[key] = metadata.get(key)
    if metadata.get("quant") and not item.get("quant"):
        item["quant"] = metadata.get("quant")
    return item


def _enriched_gguf_models() -> list[dict]:
    return [_enrich_gguf_model(dict(row)) for row in list_gguf_models()]


def _state_phone_hosts(state: Mapping | None, phones_override: set[str] | None = None) -> set[str]:
    phone_hosts = set(phones_override or ())
    if isinstance(state, Mapping):
        for value in state.get("phone_hosts") or []:
            text = str(value or "").strip()
            if text:
                phone_hosts.add(text)
        for machine in state.get("machines") or []:
            if not isinstance(machine, Mapping):
                continue
            if machine.get("mobile") or is_mobile_os(machine.get("os")):
                for key in ("ip", "lan_ip", "tailscale_ip"):
                    text = str(machine.get(key) or "").strip()
                    if text:
                        phone_hosts.add(text)
    if PHONE_HOST:
        phone_hosts.add(PHONE_HOST)
    if PHONE_PROBE_HOST:
        phone_hosts.add(PHONE_PROBE_HOST)
    return phone_hosts


def _preview_for_state(
    state: Mapping | None,
    model_id: str,
    *,
    mode: str | None = None,
    ctx: int | None = None,
    auto_distribute: bool | None = None,
) -> dict:
    state_map = state if isinstance(state, Mapping) else {}
    rpc_devices = [
        dict(row)
        for row in (state_map.get("rpc") or [])
        if isinstance(row, Mapping)
    ]
    online_value = state_map.get("online_worker_endpoints")
    if isinstance(online_value, (list, tuple, set)):
        online_endpoints = {str(ep) for ep in online_value if str(ep or "").strip()}
    else:
        online_endpoints = _online_worker_endpoints(
            list(state_map.get("machines") or []), rpc_devices
        )
        active_ctx = _verified_placement_context(state_map.get("llama"))
        if active_ctx.get("active"):
            online_endpoints |= set(active_ctx.get("endpoints") or [])
    resolved_mode = normalize_schedule_mode(
        mode if mode is not None else state_map.get("schedule_mode")
    )
    try:
        resolved_ctx = int(ctx if ctx is not None else (state_map.get("schedule_ctx") or 2048))
    except (TypeError, ValueError):
        resolved_ctx = 2048
    resolved_auto = (
        bool(auto_distribute)
        if auto_distribute is not None
        else bool(state_map.get("auto_distribute", True))
    )
    preview = build_placement_preview(
        model_id,
        rpc_devices=rpc_devices,
        online_endpoints=online_endpoints,
        phone_hosts=_state_phone_hosts(state_map),
        mode=resolved_mode,
        ctx=resolved_ctx,
        auto_distribute=resolved_auto,
    )
    if isinstance(preview, dict):
        excluded = list(preview.get("excluded") or [])
        seen_mobile = {
            _normalized_endpoint(str(row.get("endpoint") or ""))
            for row in excluded
            if isinstance(row, Mapping)
        }
        accounting = state_map.get("memory_accounting")
        if isinstance(accounting, Mapping):
            for row in accounting.get("mobile_candidates") or []:
                if not isinstance(row, Mapping):
                    continue
                endpoint = str(row.get("endpoint") or "")
                key = _normalized_endpoint(endpoint)
                if not endpoint or key in seen_mobile:
                    continue
                excluded.append(
                    {
                        "endpoint": endpoint,
                        "kind": row.get("kind") or "phone",
                        "id": row.get("id") or "",
                        "mobile": True,
                        "candidate": True,
                        "reason": "RPC qualification required",
                    }
                )
                seen_mobile.add(key)
        preview["excluded"] = excluded
        preview = _enrich_preview_capacity(preview, accounting) or preview
    return preview


def _query_params(raw_path: str) -> dict[str, str]:
    raw = str(raw_path or "")
    query = raw.split("?", 1)[1] if "?" in raw else ""
    params: dict[str, str] = {}
    for key, values in urllib.parse.parse_qs(query, keep_blank_values=True).items():
        if values:
            params[key] = values[-1]
    return params


def _parse_bool_flag(value: object, default: bool = False) -> bool:
    if value is None or value == "":
        return bool(default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _history_recent(limit: int = 50) -> list[dict]:
    try:
        return DEPLOYMENT_HISTORY.recent(limit=limit)
    except Exception:  # noqa: BLE001 - history must never break state rendering
        return []


def _history_start(
    request_id: str | None,
    *,
    model: str,
    mode: str | None = None,
    ctx: int | None = None,
    fingerprint: str | None = None,
) -> None:
    if not request_id:
        return
    try:
        DEPLOYMENT_HISTORY.start(
            request_id,
            model=model,
            mode=mode,
            ctx=ctx,
            fingerprint=fingerprint,
        )
    except Exception:  # noqa: BLE001 - deployment must not fail on history I/O
        pass


def _history_update(request_id: str | None, **fields) -> None:
    if not request_id:
        return
    try:
        DEPLOYMENT_HISTORY.update(request_id, **fields)
    except Exception:  # noqa: BLE001
        pass


def _history_finish(
    request_id: str | None,
    status: str,
    *,
    message: str | None = None,
    error: str | None = None,
    hint: str | None = None,
    placement_verification=None,
    **extra,
) -> None:
    if not request_id:
        return
    try:
        DEPLOYMENT_HISTORY.finish(
            request_id,
            status,
            message=message,
            error=error,
            hint=hint,
            placement_verification=placement_verification,
            **extra,
        )
    except Exception:  # noqa: BLE001
        pass


def _current_host_memory_samples() -> dict:
    """Return host memory cap samples matching the latest preview snapshot."""
    with _lock:
        state = _cache.get("state")
    if isinstance(state, Mapping):
        host_memory = state.get("host_memory")
        if isinstance(host_memory, Mapping):
            samples = host_memory.get("samples")
            if isinstance(samples, Mapping) and samples:
                return {
                    str(key): dict(value)
                    for key, value in samples.items()
                    if isinstance(value, Mapping)
                }
    try:
        peers = cluster_peers(probe_lan=False)
        registry_rows = _registry_rows()
        total, free = memory_status()
        srv = server_stats()
        return _host_memory_samples(
            peers,
            registry_rows,
            local_total=total,
            local_free=free,
            local_observed_at=_iso_timestamp(time.time()),
            srv=srv,
        )
    except Exception:  # noqa: BLE001 - launch still runs admission on reported memory
        return {}


def _reconcile_launch_devices(devices: list[dict], phone_hosts: set[str] | None = None) -> list[dict]:
    rows = [dict(row) for row in devices if isinstance(row, Mapping)]
    samples = _current_host_memory_samples()
    if samples:
        rows, _meta = apply_host_memory_caps(rows, samples, phone_hosts=phone_hosts)
    _correct_pool_kinds_in_rows(rows)
    return rows


def _enrich_preview_capacity(
    preview: Mapping | None,
    memory_accounting: Mapping | None,
) -> dict | None:
    if not isinstance(preview, Mapping):
        return preview if preview is None else dict(preview)
    result = dict(preview)
    capacity = dict(result.get("capacity") or {}) if isinstance(result.get("capacity"), Mapping) else {}
    accounting = memory_accounting if isinstance(memory_accounting, Mapping) else {}
    if accounting:
        for key in (
            "physical_total_mib",
            "reported_free_mib",
            "allocatable_mib",
            "deployable_count",
            "excluded_count",
            "mobile_candidate_count",
            "safety_reserve_mib",
            "kv_reserve_mib",
            "compute_buffers_mib",
            "rpc_overhead_mib",
            "memory_sources",
        ):
            value = accounting.get(key)
            if value is not None:
                capacity[f"cluster_{key}" if key in {"allocatable_mib", "reported_free_mib"} else key] = value
    result["capacity"] = capacity
    return result


def _preview_compat_payload(
    preview: Mapping | None,
    state: Mapping | None = None,
) -> dict:
    preview_map = dict(preview) if isinstance(preview, Mapping) else {}
    state_map = dict(state) if isinstance(state, Mapping) else {}
    plan = preview_map.get("plan")
    if not isinstance(plan, dict):
        plan = state_map.get("schedule_plan")
    model_info = preview_map.get("model") if isinstance(preview_map.get("model"), Mapping) else {}
    model_id = (
        model_info.get("model_id")
        or model_info.get("id")
        or preview_map.get("model_id")
        or state_map.get("schedule_model")
        or ""
    )
    capacity = preview_map.get("capacity") if isinstance(preview_map.get("capacity"), Mapping) else {}
    ok = bool(preview_map.get("ok")) and bool(isinstance(plan, dict) and plan.get("ok"))
    payload = dict(preview_map)
    payload.update(
        {
            "ok": ok,
            "mode": preview_map.get("mode") or state_map.get("schedule_mode") or "fastest",
            "model": str(model_id or ""),
            "plan": plan if isinstance(plan, dict) else None,
            "excluded_devices": list(
                preview_map.get("excluded")
                or (plan or {}).get("excluded")
                or state_map.get("excluded_devices")
                or []
            ),
            "memory_total_free_bytes": state_map.get("memory_total_free_bytes"),
            "memory_online_workers_bytes": state_map.get("memory_online_workers_bytes"),
            "memory_available_for_model_bytes": state_map.get("memory_available_for_model_bytes"),
            "layer_note": state_map.get("layer_note") or "",
            "error": preview_map.get("error")
            or (plan or {}).get("error")
            or (capacity.get("message") if not ok else None),
            "capacity": dict(capacity) if capacity else None,
        }
    )
    return payload


def _preview_request_params(
    raw: Mapping | None,
    *,
    fallback_model: str = "",
    fallback_mode: str = "fastest",
    fallback_ctx: int = 2048,
    fallback_auto: bool = True,
) -> tuple[str, str, int, bool]:
    body = raw if isinstance(raw, Mapping) else {}
    model = body.get("model")
    model_id = str(model).strip() if isinstance(model, str) else ""
    if not model_id:
        model_id = str(fallback_model or "").strip()
    mode = normalize_schedule_mode(
        str(body.get("mode") or body.get("schedule_mode") or fallback_mode or "fastest")
    )
    raw_ctx = body.get("ctx", body.get("context"))
    if raw_ctx is None or raw_ctx == "":
        ctx = int(fallback_ctx or 2048)
    else:
        try:
            ctx = int(raw_ctx)
        except (TypeError, ValueError) as exc:
            raise ValueError("Context must be a number.") from exc
    auto_value = body.get("auto_distribute")
    if auto_value is None:
        auto = bool(fallback_auto)
    else:
        auto = _parse_bool_flag(auto_value, fallback_auto)
    return model_id, mode, ctx, auto


def _model_size_mib(model_id: str) -> float | None:
    """Resolve catalog/disk size for a GGUF id; None if unknown / unset."""
    text = (model_id or "").strip()
    if not text:
        return None
    for row in list_gguf_models():
        if text in {row.get("id"), row.get("filename"), row.get("name"), row.get("path")}:
            size = row.get("size_bytes")
            if size:
                return float(size) / (1024 * 1024)
    path = Path(text)
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return None


def _actual_shares_by_endpoint(llama: dict) -> dict[str, dict]:
    """Map endpoint → actual loaded share from llama-server logs when available."""
    if not isinstance(llama, dict):
        return {}
    actual = llama.get("actual") or llama.get("actual_allocation")
    placement = llama.get("placement") if isinstance(llama.get("placement"), dict) else {}
    predicted = list(placement.get("predicted_devices") or placement.get("devices") or [])
    out: dict[str, dict] = {}
    if isinstance(actual, dict) and actual.get("devices"):
        total_layers = sum(int(d.get("layers") or 0) for d in actual["devices"]) or 0
        pred_by_id = {str(d.get("id") or ""): d for d in predicted if d.get("id")}
        for i, device in enumerate(actual["devices"]):
            pred = pred_by_id.get(str(device.get("id") or ""))
            if pred is None and i < len(predicted):
                pred = predicted[i]
            endpoint = (pred or {}).get("endpoint") or device.get("endpoint")
            if not endpoint:
                continue
            layers = device.get("layers")
            share = None
            if layers is not None and total_layers > 0:
                share = float(layers) / float(total_layers)
            elif device.get("share") is not None:
                share = float(device["share"])
            kind = (pred or {}).get("kind") or device.get("kind") or ""
            out[endpoint] = {
                "share": share,
                "split": device.get("split"),
                "layers": layers,
                "kind": kind,
                "name": LAYER_NAMES.get(kind, kind or "device"),
            }
        return out
    # No parsed actual yet — do not treat predicted placement as actual.
    return out


def attach_layer_allocation(
    item: dict,
    parts: list[dict],
    *,
    actual_by_endpoint: dict[str, dict] | None = None,
) -> None:
    """Attach predicted (and optional actual) layer shares only for online workers."""
    item["layer_share"] = None
    item["layer_parts"] = []
    item["layer_predicted"] = None
    item["layer_actual"] = None
    item["layer_actual_parts"] = []
    if item.get("worker") != "up":
        return
    if parts:
        predicted = sum(part.get("share") or 0 for part in parts)
        item["layer_share"] = predicted
        item["layer_predicted"] = predicted
        item["layer_parts"] = [
            {
                "name": LAYER_NAMES.get(part["kind"], part["kind"]),
                "share": part["share"],
                "layers": part.get("layers"),
                "predicted": True,
            }
            for part in parts
        ]
    actual_parts = []
    actual_total = 0.0
    for part in parts or []:
        actual = (actual_by_endpoint or {}).get(part.get("endpoint") or "")
        if not actual or actual.get("share") is None:
            continue
        share = float(actual["share"])
        actual_total += share
        actual_parts.append(
            {
                "name": actual.get("name") or LAYER_NAMES.get(part.get("kind") or "", part.get("kind") or ""),
                "share": share,
                "layers": actual.get("layers"),
                "predicted": False,
            }
        )
    # Also match by peer endpoints when predicted parts are empty but actual exists
    if not actual_parts and actual_by_endpoint:
        for endpoint, actual in actual_by_endpoint.items():
            host = endpoint.rsplit(":", 1)[0]
            peer_ip = item.get("ip")
            named = LAYER_ENDPOINTS.get(item.get("name") or "", "")
            local_ok = (
                (PC_NAME and item.get("name") == PC_NAME and host in {"127.0.0.1", "localhost"})
                or (SERVER_NAME and item.get("name") == SERVER_NAME and host in {"127.0.0.1", "localhost", SERVER_PROBE_HOST or ""})
            )
            if endpoint == named or host == peer_ip or local_ok:
                if actual.get("share") is None:
                    continue
                share = float(actual["share"])
                actual_total += share
                actual_parts.append(
                    {
                        "name": actual.get("name") or "device",
                        "share": share,
                        "layers": actual.get("layers"),
                        "predicted": False,
                    }
                )
    if actual_parts:
        item["layer_actual"] = actual_total
        item["layer_actual_parts"] = actual_parts


def parts_for_peer(peer: dict, split_by_endpoint: dict[str, list[dict]]) -> list[dict]:
    keys = set()
    named = LAYER_ENDPOINTS.get(peer["name"], "")
    if named:
        keys.add(named)
    for endpoint in split_by_endpoint:
        host = endpoint.rsplit(":", 1)[0]
        if host == peer["ip"]:
            keys.add(endpoint)
        if SERVER_NAME and peer["name"] == SERVER_NAME and host in {"127.0.0.1", "localhost"}:
            keys.add(endpoint)
    parts = []
    seen = set()
    for key in keys:
        for dev in split_by_endpoint.get(key, []):
            ident = (dev.get("id"), dev.get("endpoint"), dev.get("kind"), dev.get("total_mib"))
            if ident in seen:
                continue
            seen.add(ident)
            parts.append(dev)
    return parts


def apply_extra_memory(item: dict, devs: list[dict]) -> None:
    """RAM is the large buffer. A small buffer is an accelerator."""
    big = [dev for dev in devs if dev["total_mib"] >= 8000]
    small = [dev for dev in devs if dev["total_mib"] < 8000]
    if big:
        item["ram_total"] = sum(device_bytes(dev)[0] for dev in big)
        item["ram_free"] = sum(device_bytes(dev)[1] for dev in big)
    elif small:
        item["ram_total"] = sum(device_bytes(dev)[0] for dev in small)
        item["ram_free"] = sum(device_bytes(dev)[1] for dev in small)
        item["gpu_only"] = True
    if small:
        item["gpus"] = [
            {"name": "GPU", "total": device_bytes(dev)[0], "free": device_bytes(dev)[1]}
            for dev in small
        ]


def _mdns_key(row: dict) -> str:
    return str(
        row.get("worker_id")
        or row.get("service_name")
        or row.get("ip")
        or row.get("name")
        or ""
    )


def _mdns_rows_from_state(
    services: list[dict],
    last_seen: dict,
    fallback_at: float,
    current: float,
) -> list[dict]:
    rows: list[dict] = []
    for raw in services:
        row = dict(raw)
        key = _mdns_key(row)
        seen = float(last_seen.get(key) or row.get("last_seen") or fallback_at or current)
        age = max(0.0, current - seen)
        row["last_seen"] = seen
        row["age_s"] = round(age, 1)
        row["stale"] = age > MDNS_STALE_AFTER
        rows.append(row)
    return rows


def _mdns_rows_snapshot(now: float | None = None) -> list[dict]:
    current = time.time() if now is None else now
    with _mdns_lock:
        return _mdns_rows_from_state(
            [dict(row) for row in (_mdns_cache.get("services") or [])],
            dict(_mdns_cache.get("last_seen") or {}),
            float(_mdns_cache.get("at") or 0.0),
            current,
        )


def mdns_services(force: bool = False) -> list[dict]:
    """Cached mDNS discovery of PrivateLM worker advertisements.

    A single missed multicast round must not erase a phone's last measured
    RAM. Entries are merged by stable worker id/service name and retained with
    an explicit stale flag until ``MDNS_STALE_TTL``.
    """
    if env("COMPUTE_KOMBINAT_MDNS_DISCOVERY", "1").strip().lower() in {"0", "false", "off", "no"}:
        return []
    now = time.time()
    with _mdns_lock:
        age = now - float(_mdns_cache.get("at") or 0.0)
        if not force and age < MDNS_CACHE_TTL and _mdns_cache.get("at"):
            return _mdns_rows_from_state(
                [dict(row) for row in (_mdns_cache.get("services") or [])],
                dict(_mdns_cache.get("last_seen") or {}),
                float(_mdns_cache.get("at") or 0.0),
                now,
            )
    try:
        discovered = discover_privatelm_services(timeout=1.2)
    except Exception:  # noqa: BLE001 - discovery must never break state
        discovered = None
    with _mdns_lock:
        now = time.time()
        existing = {
            _mdns_key(row): dict(row)
            for row in (_mdns_cache.get("services") or [])
            if isinstance(row, dict) and _mdns_key(row)
        }
        last_seen = dict(_mdns_cache.get("last_seen") or {})
        if discovered is not None:
            for row in discovered:
                if not isinstance(row, dict):
                    continue
                key = _mdns_key(row)
                if not key:
                    continue
                last_seen[key] = now
                merged = dict(existing.get(key) or {})
                merged.update(row)
                merged["last_seen"] = now
                existing[key] = merged
        # Prune expired entries both after normal scans and after discovery
        # errors so stale cache entries cannot live forever.
        _mdns_cache["services"] = [
            row
            for key, row in existing.items()
            if now - float(last_seen.get(key, row.get("last_seen") or now)) <= MDNS_STALE_TTL
        ]
        _mdns_cache["last_seen"] = last_seen
        _mdns_cache["at"] = now
        return _mdns_rows_from_state(
            [dict(row) for row in (_mdns_cache.get("services") or [])],
            dict(_mdns_cache.get("last_seen") or {}),
            float(_mdns_cache.get("at") or 0.0),
            now,
        )


def _positive_metric(metrics: dict, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        raw = metrics.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value > 0 and value == value and value not in (float("inf"), float("-inf")):
            return value
    return None


def _registry_rows() -> list[dict]:
    try:
        WORKER_REGISTRY.expire_stale()
        return WORKER_REGISTRY.snapshot()
    except Exception:  # noqa: BLE001
        return []


def _fresh_registry_row_for_peer(peer: dict, rows: list[dict], mdns: dict | None = None) -> dict | None:
    ip = str(peer.get("ip") or "").strip()
    lan_ip = str(peer.get("lan_ip") or "").strip()
    names = {str(peer.get("name") or "").strip().lower(), ip, lan_ip}
    address_set = {value for value in (ip, lan_ip) if value}
    mdns_id = str((mdns or {}).get("worker_id") or "").strip().lower()
    if mdns_id:
        names.add(mdns_id)
    for row in rows:
        if not isinstance(row, dict):
            continue
        if (
            row.get("stale") is True
            or row.get("metrics_stale") is True
            or str(row.get("agent_state") or "").lower() in {"offline", "stale"}
        ):
            continue
        identifiers = {
            str(row.get("device_id") or "").strip().lower(),
            str(row.get("name") or "").strip().lower(),
        }
        if mdns_id:
            identifiers.add(mdns_id)
        if identifiers & {name for name in names if name}:
            return row
        endpoints = row.get("endpoints") if isinstance(row.get("endpoints"), Mapping) else {}
        endpoint_values = [endpoints.get("lan"), endpoints.get("tailscale"), endpoints.get("rpc")]
        for endpoint in endpoint_values:
            parsed = endpoint_host_port(str(endpoint or ""))
            host = (parsed[0] if parsed else str(endpoint or "")).strip().lower()
            if host and host in address_set | {name for name in names if name}:
                return row
    return None


def _apply_mobile_telemetry(
    item: dict,
    peer: dict,
    mdns: dict | None,
    registry_rows: list[dict],
) -> None:
    """Attach measured phone memory from mDNS or worker registration.

    Mobile RPC discovery is deliberately not used for phone memory; these
    values come from the worker's own OS-advertised telemetry. Missing values
    stay null rather than being estimated.
    """
    item_mdns: dict = {}
    if isinstance(mdns, dict):
        ram_mb = mdns.get("ram_mb")
        total_mb = mdns.get("total_ram_mb")
        stale = bool(mdns.get("stale"))
        if isinstance(ram_mb, (int, float)) and ram_mb > 0:
            item["ram_free"] = int(ram_mb) * 1024 * 1024
            item["ram_free_source"] = "mdns_stale" if stale else "mdns_txt"
            item["memory_source"] = "mdns_stale" if stale else "mdns_available"
        if isinstance(total_mb, (int, float)) and total_mb > 0:
            item["ram_total"] = int(total_mb) * 1024 * 1024
            item["ram_total_source"] = "mdns_stale" if stale else "mdns_txt"
        item_mdns = {
            "service_name": mdns.get("service_name"),
            "worker_id": mdns.get("worker_id"),
            "model": mdns.get("model"),
            "bandwidth_gbps": mdns.get("bandwidth_gbps"),
            "ram_available_mib": ram_mb,
            "ram_total_mib": total_mb,
            "stale": stale,
            "age_s": mdns.get("age_s"),
        }
        if mdns.get("worker_id"):
            item["worker_id"] = mdns.get("worker_id")
        if mdns.get("bandwidth_gbps") is not None:
            item["bandwidth_gbps"] = mdns.get("bandwidth_gbps")
    row = _fresh_registry_row_for_peer(peer, registry_rows, mdns)
    if row is not None:
        metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}
        total_mib = _positive_metric(
            metrics,
            ("memory_total_mib", "memory_total_mb", "ram_total_mib", "ram_total_mb", "total_memory_mib"),
        )
        available_mib = _positive_metric(
            metrics,
            ("memory_available_mib", "memory_available_mb", "ram_free_mib", "ram_free_mb", "available_ram_mb", "available_memory_mib"),
        )
        if total_mib is not None:
            item["ram_total"] = int(total_mib) * 1024 * 1024
        if available_mib is not None:
            item["ram_free"] = int(available_mib) * 1024 * 1024
            item["ram_free_source"] = "worker_registry"
            item["memory_source"] = "worker_registry"
        item["worker_id"] = row.get("device_id") or item.get("worker_id")
        item_mdns["registry"] = {
            "device_id": row.get("device_id"),
            "agent_state": row.get("agent_state"),
            "stale": bool(row.get("stale")),
            "metrics": dict(metrics),
        }
    if item_mdns:
        item["mdns"] = item_mdns


def _devices_for_ip(by_endpoint: dict[str, list[dict]], ip: str) -> list[dict]:
    return [
        dev
        for endpoint, group in by_endpoint.items()
        if endpoint.rsplit(":", 1)[0] == ip
        for dev in group
    ]


def _server_owned_endpoint(endpoint: object) -> bool:
    parsed = endpoint_host_port(str(endpoint or ""))
    if parsed is None:
        return False
    host, port = parsed
    host_norm = host.strip("[]").lower()
    if SERVER_ENDPOINT and _normalized_endpoint(str(endpoint)) == _normalized_endpoint(SERVER_ENDPOINT):
        return True
    if (
        SERVER_PROBE_HOST
        and host_norm == SERVER_PROBE_HOST.strip("[]").lower()
        and port == SERVER_PROBE_PORT
    ):
        return True
    # On the Linux dashboard the loopback worker on SERVER_PROBE_PORT is the
    # server CPU/GPU pool, not the Windows PC pool. layer_split.classify only
    # knows PC_HOST here, so correct the exposed label in server state.
    if (
        os.name != "nt"
        and host_norm in _LOOPBACK_HOSTS
        and port == SERVER_PROBE_PORT
    ):
        return True
    return False


def _pc_owned_endpoint(endpoint: object) -> bool:
    if not PC_ENDPOINT:
        return False
    return _normalized_endpoint(str(endpoint)) == _normalized_endpoint(PC_ENDPOINT)


def _correct_pool_kind(endpoint: object, kind: str | None) -> str | None:
    if not kind:
        return kind
    if _server_owned_endpoint(endpoint):
        if kind == "pc-cpu":
            return "server-cpu"
        if kind == "gpu":
            return "server-gpu"
    elif _pc_owned_endpoint(endpoint):
        if kind == "extra-cpu":
            return "pc-cpu"
        if kind == "extra-gpu":
            return "gpu"
    return kind


def _infer_pool_kind(endpoint: object, total_mib: object) -> str:
    try:
        total = int(total_mib or 0)
    except (TypeError, ValueError):
        total = 0
    is_gpu = 0 < total < 8000
    if _server_owned_endpoint(endpoint):
        return "server-gpu" if is_gpu else "server-cpu"
    if _pc_owned_endpoint(endpoint):
        return "gpu" if is_gpu else "pc-cpu"
    return "extra-gpu" if is_gpu else "extra-cpu"


def _correct_pool_kinds_in_rows(rows: object) -> None:
    if not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        endpoint = row.get("endpoint")
        if row.get("kind"):
            row["kind"] = _correct_pool_kind(endpoint, str(row["kind"]))
        elif endpoint and (_server_owned_endpoint(endpoint) or _pc_owned_endpoint(endpoint)):
            row["kind"] = _infer_pool_kind(endpoint, row.get("total_mib"))


def _active_endpoints_for_peer(peer: dict, active_ctx: dict) -> list[str]:
    if not active_ctx.get("active"):
        return []
    active_list = list(active_ctx.get("endpoints") or [])
    if not active_list:
        return []
    candidates: set[str] = set()

    def add_endpoint(value: object) -> None:
        text = str(value or "").strip()
        if not text:
            return
        candidates.add(_normalized_endpoint(text))

    name = str(peer.get("name") or "")
    if name:
        add_endpoint(LAYER_ENDPOINTS.get(name))
    if PC_NAME and name == PC_NAME:
        add_endpoint(PC_ENDPOINT)
    if SERVER_NAME and name == SERVER_NAME:
        add_endpoint(SERVER_ENDPOINT)
        if SERVER_PROBE_HOST:
            add_endpoint(f"{SERVER_PROBE_HOST}:{SERVER_PROBE_PORT}")
    if PHONE_NAME and name == PHONE_NAME:
        add_endpoint(PHONE_ENDPOINT)
    peer_hosts = {
        str(value or "").strip().strip("[]").lower()
        for value in (peer.get("ip"), peer.get("lan_ip"), peer.get("tailscale_ip"))
        if str(value or "").strip()
    }
    for endpoint in configured_rpc_endpoints():
        parsed = endpoint_host_port(endpoint)
        if parsed and parsed[0].strip("[]").lower() in peer_hosts:
            add_endpoint(endpoint)
    os_name = str(peer.get("os") or "").strip().lower()
    for endpoint in active_list:
        parsed = endpoint_host_port(endpoint)
        if not parsed:
            continue
        host, port = parsed
        host_norm = host.strip("[]").lower()
        if host_norm in peer_hosts:
            add_endpoint(endpoint)
        elif host_norm in _LOOPBACK_HOSTS:
            if name == SERVER_NAME and os.name != "nt" and port == SERVER_PROBE_PORT:
                add_endpoint(endpoint)
            elif name == PC_NAME and os.name == "nt":
                add_endpoint(endpoint)
            elif os_name == "linux" and port == SERVER_PROBE_PORT:
                add_endpoint(endpoint)
    return [endpoint for endpoint in active_list if endpoint in candidates]


def _devices_for_normalized_endpoints(
    by_endpoint_norm: dict[str, list[dict]],
    endpoints: list[str] | set[str],
) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple] = set()
    for endpoint in endpoints:
        key = _normalized_endpoint(str(endpoint or ""))
        if not key or key in seen:
            continue
        seen.add(key)
        out.extend(by_endpoint_norm.get(key, []))
    return out


def _peer_host_keys(peer: Mapping) -> set[str]:
    keys: set[str] = set()
    values: list[object] = [
        peer.get("ip"),
        peer.get("lan_ip"),
        peer.get("tailscale_ip"),
        peer.get("endpoint"),
        peer.get("rpc_endpoint"),
        peer.get("lan_endpoint"),
        peer.get("tailscale_endpoint"),
    ]
    endpoints = peer.get("endpoints")
    if isinstance(endpoints, Mapping):
        values.extend(endpoints.values())
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        keys.add(text.lower())
        parsed = endpoint_host_port(text)
        host = parsed[0] if parsed else text.rsplit(":", 1)[0]
        if host:
            keys.add(host.strip("[]").lower())
    return {key for key in keys if key}


def _registry_row_memory(row: Mapping | None) -> dict | None:
    if not isinstance(row, Mapping):
        return None
    if (
        row.get("stale") is True
        or row.get("metrics_stale") is True
        or str(row.get("agent_state") or "").lower() in {"offline", "stale"}
    ):
        return None
    metrics = row.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    available = _positive_metric(
        metrics,
        ("memory_available_mib", "memory_available_mb", "available_ram_mib", "ram_available_mib"),
    )
    total = _positive_metric(
        metrics,
        ("memory_total_mib", "memory_total_mb", "total_ram_mib", "ram_total_mib"),
    )
    if available is None:
        return None
    raw_reserve = metrics.get("memory_reserve_mib", metrics.get("reserve_ram_mib"))
    reserve: float | None = None
    if not isinstance(raw_reserve, bool) and isinstance(raw_reserve, (int, float)):
        candidate = float(raw_reserve)
        if candidate == candidate and candidate >= 0:
            reserve = candidate
    observed = (
        row.get("metrics_observed_at")
        or row.get("last_heartbeat_at")
        or row.get("updated_at")
    )
    return {
        "available_mib": float(available),
        "total_mib": float(total) if total is not None else None,
        "reserve_mib": reserve,
        "source": "worker_registry",
        "observed_at": _iso_timestamp(observed),
        "stale": False,
    }


def _host_memory_samples(
    peers: list[dict],
    registry_rows: list[dict],
    *,
    local_total: int,
    local_free: int,
    local_observed_at: str | None,
    srv: Mapping,
) -> dict[str, dict]:
    """Build pure OS/worker memory samples for host-RAM pool caps."""
    samples: dict[str, dict] = {}
    server_keys = {"127.0.0.1", "localhost", "::1"}
    for raw in (SERVER_ENDPOINT, SERVER_PROBE_HOST):
        parsed = endpoint_host_port(str(raw or ""))
        host = parsed[0] if parsed else str(raw or "").strip()
        if host:
            server_keys.add(host.strip("[]").lower())
    for peer in peers:
        if SERVER_NAME and str(peer.get("name") or "") == SERVER_NAME:
            server_keys.update(_peer_host_keys(peer))
    available_bytes = local_free
    if not available_bytes and isinstance(srv, Mapping) and srv.get("ok"):
        try:
            available_bytes = int(srv.get("free") or 0)
        except (TypeError, ValueError):
            available_bytes = 0
    if available_bytes > 0:
        try:
            reserve_mib = max(
                0.0,
                float(env("COMPUTE_KOMBINAT_LINUX_MEMORY_RESERVE_MIB", "0") or "0"),
            )
        except (TypeError, ValueError):
            reserve_mib = 0.0
        sample = {
            "available_mib": available_bytes / (1024 * 1024),
            "total_mib": (
                local_total / (1024 * 1024)
                if local_total > 0
                else None
            ),
            "reserve_mib": reserve_mib,
            "source": "os_memory_status",
            "observed_at": local_observed_at,
            "stale": False,
        }
        for key in server_keys:
            samples[key] = dict(sample)
    try:
        default_reserve = max(
            0.0,
            float(env("COMPUTE_KOMBINAT_WINDOWS_MEMORY_RESERVE_MIB", "0") or "0"),
        )
    except (TypeError, ValueError):
        default_reserve = 0.0
    seen_peer_names: set[str] = set()
    for peer in peers:
        name = str(peer.get("name") or "")
        if name in seen_peer_names:
            continue
        if is_mobile_os(peer.get("os")) or (PHONE_NAME and name == PHONE_NAME):
            continue
        if SERVER_NAME and name == SERVER_NAME:
            continue
        row = _fresh_registry_row_for_peer(peer, registry_rows)
        memory = _registry_row_memory(row)
        if memory is None:
            continue
        if memory.get("reserve_mib") is None:
            memory["reserve_mib"] = default_reserve
        keys = _peer_host_keys(peer)
        if isinstance(row, Mapping):
            keys.update(_peer_host_keys(row))
        for key in keys:
            samples[key] = dict(memory)
        seen_peer_names.add(name)
    return samples


def _apply_resource_telemetry(
    item: dict,
    devs: list[dict],
    *,
    active_ctx: dict,
) -> None:
    """Populate RAM/VRAM from fresh RPC telemetry or verified placement rows."""
    usable: list[dict] = []
    for dev in devs:
        if not isinstance(dev, dict):
            continue
        try:
            total = int(dev.get("total_mib"))
            free = int(dev.get("free_mib"))
        except (TypeError, ValueError):
            continue
        if total < 0 or free < 0:
            continue
        row = dict(dev)
        row["total_mib"] = total
        row["free_mib"] = free
        row["kind"] = _correct_pool_kind(
            row.get("endpoint"),
            str(row.get("kind") or _infer_pool_kind(row.get("endpoint"), total)),
        )
        usable.append(row)
    if not usable:
        return
    apply_extra_memory(item, usable)
    sources = {
        str(row.get("observation_source") or row.get("provenance") or "").strip()
        for row in usable
        if row.get("observation_source") or row.get("provenance")
    }
    observed_values = [
        _iso_timestamp(row.get("observed_at"))
        for row in usable
        if _iso_timestamp(row.get("observed_at"))
    ]
    if "verified_placement" in sources:
        item["memory_source"] = "verified_placement"
        item["resource_provenance"] = "verified_placement"
        item["resource_observed_at"] = (
            max(observed_values) if observed_values else active_ctx.get("observed_at")
        )
    else:
        item.setdefault("memory_source", "rpc_probe")
        if sources:
            item["resource_provenance"] = ",".join(sorted(source for source in sources if source))
        if observed_values:
            item["resource_observed_at"] = max(observed_values)
    item["devices"] = [
        {
            "endpoint": row.get("endpoint"),
            "total": row["total_mib"] * 1024 * 1024,
            "free": row["free_mib"] * 1024 * 1024,
            "kind": row.get("kind"),
            **(
                {"observation_source": row.get("observation_source")}
                if row.get("observation_source")
                else {}
            ),
            **({"observed_at": row.get("observed_at")} if row.get("observed_at") else {}),
        }
        for row in usable
    ]


def _placement_worker_resources(active_ctx: dict, endpoint_norm: str) -> dict:
    rows = active_ctx.get("devices_by_endpoint", {}).get(endpoint_norm) or []
    big: list[dict] = []
    small: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            total = int(row.get("total_mib"))
            free = int(row.get("free_mib"))
        except (TypeError, ValueError):
            continue
        if total <= 0:
            continue
        entry = {"total": total, "free": max(0, free)}
        (big if total >= 8000 else small).append(entry)
    resources: dict = {}
    if big:
        resources["memory_total_mib"] = sum(item["total"] for item in big)
        resources["memory_available_mib"] = sum(item["free"] for item in big)
    if small:
        resources["vram_total_mib"] = sum(item["total"] for item in small)
        resources["vram_available_mib"] = sum(item["free"] for item in small)
    if resources:
        resources["sampled_at"] = active_ctx.get("observed_at")
    return resources


def _ensure_active_worker_membership(
    active_ctx: dict,
    names_by_endpoint: dict[str, str],
) -> None:
    """Keep the membership ladder aligned with verified placement evidence."""
    if not active_ctx.get("active"):
        return
    placed_norm = set(active_ctx.get("endpoints") or [])
    for raw_ep in active_ctx.get("raw_endpoints") or []:
        ep_norm = _normalized_endpoint(raw_ep)
        existing = None
        for row in worker_states.snapshot():
            if _normalized_endpoint(str(row.get("endpoint") or "")) == ep_norm:
                existing = row
                break
        endpoint = str((existing or {}).get("endpoint") or raw_ep)
        name = names_by_endpoint.get(ep_norm) or (existing or {}).get("name") or endpoint
        try:
            if (existing or {}).get("state") != worker_states.ACTIVE_WORKER:
                if worker_states.is_quarantined(endpoint):
                    worker_states.requalify(
                        endpoint,
                        name=name,
                        detail="verified placement requalification",
                    )
                worker_states.note_individually_verified(
                    endpoint,
                    name=name,
                    detail="active in verified coordinator placement",
                )
                worker_states.note_jointly_verified(endpoint, name=name, detail="verified placement")
                worker_states.mark_inference_qualified(
                    endpoint,
                    name=name,
                    detail="verified placement",
                )
                worker_states.mark_active_worker(
                    endpoint,
                    name=name,
                    detail="active in verified coordinator placement",
                )
            placement_resources = _placement_worker_resources(active_ctx, ep_norm)
            current = worker_states.get_worker(endpoint) or {}
            current_resources = (
                current.get("resources") if isinstance(current.get("resources"), dict) else {}
            )
            if placement_resources and any(
                value is not None and current_resources.get(key) != value
                for key, value in placement_resources.items()
            ):
                worker_states.update_device_metadata(
                    endpoint,
                    resources=placement_resources,
                )
        except (ValueError, RuntimeError):
            continue
    for existing in worker_states.snapshot():
        ep = str(existing.get("endpoint") or "")
        if not ep or _normalized_endpoint(ep) in placed_norm:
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


def build_state(*, refresh_scope: str = "all") -> dict:
    telemetry_observed_epoch = time.time()
    peers = cluster_peers(probe_lan=refresh_scope != "core")
    live = discover_live_workers(scope=refresh_scope)
    mdns_rows = mdns_services()
    mdns_by_ip: dict[str, dict] = {
        str(row["ip"]): row
        for row in mdns_rows
        if isinstance(row, dict) and row.get("ip")
    }
    # Materialize phones that advertise PrivateLM over mDNS but are absent
    # from the static LAN/Tailscale inventory (for example after DHCP change
    # or when a new device is added without editing configuration). Stale
    # mDNS rows are never materialized as online workers.
    known_ips = {
        str(value)
        for peer in peers
        for value in (peer.get("ip"), peer.get("lan_ip"), peer.get("tailscale_ip"))
        if value
    }
    for row in mdns_rows:
        ip = str(row.get("ip") or "")
        if not ip or ip in known_ips or row.get("stale") is True:
            continue
        model = str(row.get("model") or row.get("name") or ip)
        lower = f"{model} {row.get('host') or ''} {row.get('service_name') or ''}".lower()
        os_name = "ios" if "iphone" in lower or "ipad" in lower or "ios" in lower else "android"
        peers.append(
            {
                "ip": ip,
                "name": model,
                "os": os_name,
                "status": "PrivateLM mDNS advertised",
                "online": True,
                "lan_online": True,
                "tailscale_online": False,
                "transport": "mdns",
                "worker_id": row.get("worker_id"),
                "role": peer_role(model, os_name),
                "unit_title": unit_title(model, os_name),
            }
        )
        known_ips.add(ip)
    registry_rows = _registry_rows()
    local_total, local_free = memory_status()
    local_memory_observed_at = _iso_timestamp(time.time())
    srv = server_stats()
    server_stats_observed_at = _iso_timestamp(time.time())
    if srv.get("ok"):
        _cache["server"] = srv
    elif _cache.get("server"):
        srv = dict(_cache["server"])
        srv["stale"] = True
        server_stats_observed_at = None
    if srv.get("stale") is True:
        server_stats_observed_at = None

    with _lock:
        phone_hosts = set(_cache.get("phone_hosts") or set())
        scan_message_text = _cache.get("scan_message") or ""
        schedule_mode = normalize_schedule_mode(_cache.get("schedule_mode"))
        schedule_model = str(_cache.get("schedule_model") or "")
        schedule_ctx = int(_cache.get("schedule_ctx") or 2048)
        auto_distribute = bool(_cache.get("auto_distribute", True))
        cached_plan = _cache.get("schedule_plan")
    if PHONE_HOST:
        phone_hosts.add(PHONE_HOST)
    if PHONE_PROBE_HOST:
        phone_hosts.add(PHONE_PROBE_HOST)
    for peer in peers:
        if is_mobile_os(peer.get("os")) or peer["name"] == PHONE_NAME:
            phone_hosts.add(peer["ip"])

    llama = llama_status()
    active_ctx = _verified_placement_context(llama)
    rpc = [
        dict(row)
        for row in (refresh_rpc(scope=refresh_scope, llama=llama) or [])
        if isinstance(row, dict)
    ]
    for row in rpc:
        endpoint = row.get("endpoint")
        raw_kind = row.get("kind")
        if raw_kind:
            row["kind"] = _correct_pool_kind(endpoint, str(raw_kind))
        else:
            row["kind"] = _infer_pool_kind(endpoint, row.get("total_mib"))
        row.setdefault("observation_source", "rpc_probe")
        row.setdefault("provenance", row["observation_source"])

    # Verified active placement is authoritative: add its last verified device
    # observations when secondary discovery returned no fresh rows. Never invent
    # total/free memory; only propagate the measured placement rows.
    if active_ctx.get("active"):
        present = {
            _normalized_endpoint(str(row.get("endpoint") or ""))
            for row in rpc
            if row.get("endpoint")
        }
        for row in _placement_observation_rows(active_ctx):
            endpoint = str(row.get("endpoint") or "")
            key = _normalized_endpoint(endpoint)
            if not key or key in present:
                continue
            row["kind"] = _correct_pool_kind(
                endpoint,
                str(row.get("kind") or _infer_pool_kind(endpoint, row.get("total_mib"))),
            )
            rpc.append(row)

    host_memory_samples = _host_memory_samples(
        peers,
        registry_rows,
        local_total=local_total,
        local_free=local_free,
        local_observed_at=local_memory_observed_at,
        srv=srv,
    )
    rpc, host_memory_caps = apply_host_memory_caps(
        rpc,
        host_memory_samples,
        phone_hosts=phone_hosts,
    )

    fresh_probe_rows = [
        row for row in rpc if row.get("observation_source") == "rpc_probe"
    ]
    with _lock:
        rpc_cache_at = _cache.get("rpc_at") or 0.0
        rpc_probe_observed_at = (
            (_cache.get("rpc_observed_at") or 0.0) if fresh_probe_rows else 0.0
        )
    if rpc_probe_observed_at:
        rpc_observed_iso = _iso_timestamp(rpc_probe_observed_at)
    else:
        observed_candidates = [
            _iso_timestamp(row.get("observed_at"))
            for row in fresh_probe_rows
            if _iso_timestamp(row.get("observed_at"))
        ]
        rpc_observed_iso = max(observed_candidates) if observed_candidates else None
    placement_observed_iso = active_ctx.get("observed_at")
    telemetry_observed_iso = _iso_timestamp(telemetry_observed_epoch)

    pc_probe = endpoint_host_port(PC_ENDPOINT)
    pc_rpc = (
        port_open(*pc_probe) if pc_probe is not None else port_open("127.0.0.1", PC_PROBE_PORT)
    )
    server_rpc = port_open(SERVER_PROBE_HOST, SERVER_PROBE_PORT) if SERVER_PROBE_HOST else False
    ollama = ollama_state()
    gpus = nvidia_gpus()
    by_endpoint: dict[str, list[dict]] = {}
    by_endpoint_norm: dict[str, list[dict]] = {}
    for dev in rpc:
        endpoint = str(dev.get("endpoint") or "")
        if not endpoint:
            continue
        by_endpoint.setdefault(endpoint, []).append(dev)
        by_endpoint_norm.setdefault(_normalized_endpoint(endpoint), []).append(dev)

    live_by_ip: dict[str, list[dict]] = {}
    live_by_name: dict[str, list[dict]] = {}
    for row in live:
        live_by_ip.setdefault(row["ip"], []).append(row)
        live_by_name.setdefault(row["name"], []).append(row)

    def normalized_devices_for(endpoint_values: list[str] | set[str]) -> list[dict]:
        return _devices_for_normalized_endpoints(by_endpoint_norm, endpoint_values)

    # First pass: worker status + memory (layer shares attached after scheduling).
    machines = []
    for peer in peers:
        item = dict(peer)
        item["online"] = bool(peer.get("online"))
        item["tailscale_online"] = bool(peer.get("tailscale_online", peer.get("online")))
        item["lan_online"] = bool(peer.get("lan_online", False))
        item["ram_total"] = None
        item["ram_free"] = None
        item["cores"] = None
        item["disk_total"] = None
        item["disk_free"] = None
        item["worker"] = None
        item["layer_share"] = None
        item["layer_parts"] = []
        item["layer_predicted"] = None
        item["layer_actual"] = None
        item["layer_actual_parts"] = []
        item["mobile"] = is_mobile_os(peer.get("os")) or peer["name"] == PHONE_NAME
        item["probe_blocked"] = False
        item["inference_member"] = False
        item["serving"] = False
        item["active_member"] = False
        hits = live_by_name.get(peer["name"]) or live_by_ip.get(peer["ip"]) or []
        peer_active_eps = _active_endpoints_for_peer(peer, active_ctx)
        is_active_placement = bool(peer_active_eps)

        known_eps: set[str] = set()

        def remember_endpoint(value: object) -> None:
            text = str(value or "").strip()
            if text:
                known_eps.add(_normalized_endpoint(text))

        for endpoint in peer_active_eps:
            remember_endpoint(endpoint)
        name = str(peer.get("name") or "")
        if name:
            remember_endpoint(LAYER_ENDPOINTS.get(name))
        if PC_NAME and name == PC_NAME:
            remember_endpoint(PC_ENDPOINT)
        if SERVER_NAME and name == SERVER_NAME:
            remember_endpoint(SERVER_ENDPOINT)
            if SERVER_PROBE_HOST:
                remember_endpoint(f"{SERVER_PROBE_HOST}:{SERVER_PROBE_PORT}")
        if PHONE_NAME and name == PHONE_NAME:
            remember_endpoint(PHONE_ENDPOINT)
        for row in hits:
            remember_endpoint(row.get("endpoint"))
        peer_hosts = {
            str(value or "").strip().strip("[]").lower()
            for value in (peer.get("ip"), peer.get("lan_ip"), peer.get("tailscale_ip"))
            if str(value or "").strip()
        }
        for endpoint_norm in by_endpoint_norm:
            parsed = endpoint_host_port(endpoint_norm)
            if parsed and parsed[0].strip("[]").lower() in peer_hosts:
                remember_endpoint(endpoint_norm)

        if PC_NAME and peer["name"] == PC_NAME:
            # The dashboard may run on Linux while observing a remote Windows
            # PC over LAN. Never attribute the coordinator's local RAM to that
            # remote row; use the PC RPC pools instead. Windows-hosted
            # dashboards retain the historical local metrics path.
            pc_devs = normalized_devices_for([PC_ENDPOINT, *peer_active_eps])
            if not pc_devs and os.name != "nt":
                pc_devs = _devices_for_ip(by_endpoint, "127.0.0.1")
            if not pc_devs:
                pc_devs = normalized_devices_for(known_eps)
            for dev in pc_devs:
                remember_endpoint(dev.get("endpoint"))
            if os.name == "nt" and local_total:
                item["ram_total"] = local_total
                item["ram_free"] = local_free
                item["cores"] = os.cpu_count()
                item["gpus"] = gpus
                item["memory_source"] = "local_memory"
                item["resource_observed_at"] = local_memory_observed_at
                if pc_devs:
                    item["devices"] = [
                        {
                            "endpoint": d["endpoint"],
                            "total": int(d["total_mib"]) * 1024 * 1024,
                            "free": int(d["free_mib"]) * 1024 * 1024,
                            "kind": _correct_pool_kind(
                                d.get("endpoint"),
                                str(d.get("kind") or _infer_pool_kind(d.get("endpoint"), d.get("total_mib"))),
                            ),
                        }
                        for d in pc_devs
                    ]
            else:
                _apply_resource_telemetry(item, pc_devs, active_ctx=active_ctx)
            registry_row = _fresh_registry_row_for_peer(peer, registry_rows)
            os_memory = _registry_row_memory(registry_row)
            if os_memory is not None:
                if os_memory.get("total_mib"):
                    item["ram_total"] = int(float(os_memory["total_mib"]) * 1024 * 1024)
                item["ram_free"] = int(float(os_memory["available_mib"]) * 1024 * 1024)
                item["memory_source"] = "worker_registry"
                item["resource_observed_at"] = os_memory.get("observed_at")
                item["memory_reserve_mib"] = os_memory.get("reserve_mib")
            local_hits = [row for row in hits if row["endpoint"].startswith("127.0.0.1:")]
            item.update(
                local_pc_worker_status(
                    peer.get("tailscale_online", peer["online"]),
                    PC_ENDPOINT,
                    pc_rpc,
                    bool(local_hits or (hits if is_active_placement else [])),
                )
            )
            # Keep the selected transport's online state separate from the
            # Tailscale peer presence reported above.
            item["online"] = bool(peer.get("online"))
            item["lan_online"] = bool(peer.get("lan_online"))
        elif SERVER_NAME and peer["name"] == SERVER_NAME:
            server_devs = normalized_devices_for(
                [SERVER_ENDPOINT, *peer_active_eps, *known_eps]
            )
            if not server_devs and SERVER_ENDPOINT:
                server_devs = by_endpoint.get(SERVER_ENDPOINT, [])
            for dev in server_devs:
                remember_endpoint(dev.get("endpoint"))
            srv_has_telemetry = bool(srv.get("ok") or srv.get("total"))
            if srv_has_telemetry:
                item["ram_total"] = srv["total"]
                item["ram_free"] = srv["free"]
                item["cores"] = srv["cores"]
                item["disk_total"] = srv["disk_total"]
                item["disk_free"] = srv["disk_free"]
                item["memory_source"] = "server_stats"
                item["resource_observed_at"] = server_stats_observed_at
                if server_devs:
                    item["devices"] = [
                        {
                            "endpoint": d["endpoint"],
                            "total": int(d["total_mib"]) * 1024 * 1024,
                            "free": int(d["free_mib"]) * 1024 * 1024,
                            "kind": _correct_pool_kind(
                                d.get("endpoint"),
                                str(d.get("kind") or _infer_pool_kind(d.get("endpoint"), d.get("total_mib"))),
                            ),
                        }
                        for d in server_devs
                    ]
                srv_gpus = srv.get("gpus") or []
                if srv_gpus and not all(g.get("note") for g in srv_gpus):
                    item["gpus"] = srv_gpus
                elif server_devs:
                    small = [
                        d for d in server_devs
                        if 0 < int(d.get("total_mib") or 0) < 8000
                    ]
                    if small:
                        item["gpus"] = [
                            {
                                "name": "GPU",
                                "total": int(d["total_mib"]) * 1024 * 1024,
                                "free": int(d["free_mib"]) * 1024 * 1024,
                            }
                            for d in small
                        ]
                    else:
                        item["gpus"] = srv_gpus or [{
                            "name": "GTX 960M",
                            "total": None,
                            "free": None,
                            "note": "Driver is installed, but nvidia-smi did not answer.",
                        }]
                else:
                    item["gpus"] = srv_gpus or [{
                        "name": "GTX 960M",
                        "total": None,
                        "free": None,
                        "note": "Driver is installed, but nvidia-smi did not answer.",
                    }]
            else:
                _apply_resource_telemetry(item, server_devs, active_ctx=active_ctx)
                if not item.get("gpus"):
                    item["gpus"] = [{
                        "name": "GTX 960M",
                        "total": None,
                        "free": None,
                        "note": "Driver is installed, but nvidia-smi did not answer.",
                    }]
            listening = any(
                f":{SERVER_PROBE_PORT}" in ln or ":50053" in ln
                for ln in srv.get("listeners", [])
            )
            non_placement_endpoint = any(
                row.get("observation_source") != "verified_placement"
                for row in by_endpoint.get(SERVER_ENDPOINT, [])
            )
            item["worker"] = (
                "up"
                if server_rpc or listening or hits or non_placement_endpoint
                else "down"
            )
        elif item["mobile"]:
            mdns_row = mdns_by_ip.get(str(peer.get("ip") or "")) or mdns_by_ip.get(
                str(peer.get("lan_ip") or "")
            )
            fresh_mdns = mdns_row if mdns_row and not mdns_row.get("stale") else None
            item["worker"] = "up" if (hits or (fresh_mdns and peer["online"])) else ("down" if peer["online"] else None)
            devs = _devices_for_ip(by_endpoint, peer["ip"])
            if not devs and peer["ip"] == PHONE_PROBE_HOST:
                devs = by_endpoint.get(PHONE_ENDPOINT, [])
            if not devs:
                devs = normalized_devices_for(known_eps)
            if devs:
                # Prefer corrected RPC free (PrivateLM-style available); fall
                # back to estimating from this peer's OS if raw heap leaked through.
                total_mib = int(devs[0]["total_mib"])
                free_mib = int(devs[0]["free_mib"])
                free_mib = estimate_mobile_available_mib(
                    total_mib, free_mib, peer.get("os")
                )
                item["ram_total"] = total_mib * 1024 * 1024
                item["ram_free"] = free_mib * 1024 * 1024
                if devs[0].get("free_mib_raw") is not None:
                    item["ram_free_raw"] = int(devs[0]["free_mib_raw"]) * 1024 * 1024
                item["memory_source"] = devs[0].get("memory_source") or "rpc_free"
                if devs[0].get("observed_at"):
                    item["resource_observed_at"] = devs[0].get("observed_at")
            _apply_mobile_telemetry(item, peer, mdns_row, registry_rows)
            registry_row = _fresh_registry_row_for_peer(peer, registry_rows, mdns_row)
            telemetry_candidates = [
                _iso_timestamp((fresh_mdns or {}).get("last_seen")),
                _iso_timestamp(
                    (registry_row or {}).get("last_heartbeat_at")
                    or (registry_row or {}).get("updated_at")
                ),
            ]
            telemetry_candidates = [value for value in telemetry_candidates if value]
            if telemetry_candidates:
                item["_telemetry_observed_at"] = max(telemetry_candidates)
            if item["worker"] == "up":
                item["gpus"] = [{
                    "name": phone_gpu_label(peer.get("os")),
                    "total": item["ram_total"],
                    "free": item["ram_free"],
                }]
            else:
                item["gpus"] = []
        else:
            if hits:
                item["worker"] = "up"
            elif peer["online"]:
                item["worker"] = "down"
            extra_devs = normalized_devices_for(known_eps)
            if not extra_devs:
                extra_devs = _devices_for_ip(by_endpoint, peer["ip"])
            if extra_devs:
                _apply_resource_telemetry(item, extra_devs, active_ctx=active_ctx)

        raw_online_before = bool(item.get("online"))
        raw_worker_before = item.get("worker")
        if is_active_placement:
            item["online"] = True
            item["worker"] = "up"
            item["probe_blocked"] = not (
                raw_online_before and raw_worker_before == "up"
            )
            item["worker_diagnostic"] = None if item["probe_blocked"] else item.get("worker_diagnostic")
        item["_reconcile_active_endpoints"] = list(peer_active_eps)
        item["_reconcile_endpoints"] = sorted(known_eps)
        machines.append(item)

    # Materialize an active placed endpoint that has no inventory peer row
    # (for example Tailscale/LAN inventory itself was temporarily unavailable).
    if active_ctx.get("active"):
        matched_active: set[str] = set()
        for item in machines:
            matched_active.update(item.get("_reconcile_active_endpoints") or [])
        raw_by_norm = {
            _normalized_endpoint(raw): raw
            for raw in active_ctx.get("raw_endpoints") or []
            if str(raw or "").strip()
        }
        for endpoint_norm in active_ctx.get("endpoints") or []:
            if endpoint_norm in matched_active:
                continue
            raw_endpoint = raw_by_norm.get(endpoint_norm) or endpoint_norm
            parsed = endpoint_host_port(raw_endpoint)
            host = parsed[0] if parsed else raw_endpoint
            if PC_ENDPOINT and _normalized_endpoint(PC_ENDPOINT) == endpoint_norm:
                machine_name = PC_NAME or "pc"
                os_name = "windows"
            elif SERVER_ENDPOINT and _normalized_endpoint(SERVER_ENDPOINT) == endpoint_norm:
                machine_name = SERVER_NAME or "server"
                os_name = "linux"
            elif os.name != "nt" and endpoint_norm.endswith(f":{SERVER_PROBE_PORT}"):
                machine_name = SERVER_NAME or host
                os_name = "linux"
            else:
                machine_name = host
                os_name = ""
            item = {
                "name": machine_name,
                "ip": host,
                "host": host,
                "os": os_name,
                "online": True,
                "lan_online": False,
                "tailscale_online": False,
                "transport": "placement",
                "status": "active verified placement",
                "role": peer_role(machine_name, os_name),
                "unit_title": unit_title(machine_name, os_name),
                "ram_total": None,
                "ram_free": None,
                "cores": None,
                "disk_total": None,
                "disk_free": None,
                "worker": "up",
                "layer_share": None,
                "layer_parts": [],
                "layer_predicted": None,
                "layer_actual": None,
                "layer_actual_parts": [],
                "mobile": is_mobile_os(os_name) or machine_name == PHONE_NAME,
                "probe_blocked": True,
                "inference_member": False,
                "serving": False,
                "active_member": False,
                "_telemetry_observed_at": None,
                "_reconcile_active_endpoints": [endpoint_norm],
                "_reconcile_endpoints": [endpoint_norm],
            }
            devs = by_endpoint_norm.get(endpoint_norm, [])
            _apply_resource_telemetry(item, devs, active_ctx=active_ctx)
            if not item.get("gpus"):
                item["gpus"] = []
            machines.append(item)
            matched_active.add(endpoint_norm)

    names_by_endpoint: dict[str, str] = {}
    for item in machines:
        for endpoint_norm in item.get("_reconcile_active_endpoints") or []:
            names_by_endpoint.setdefault(endpoint_norm, str(item.get("name") or endpoint_norm))
    _ensure_active_worker_membership(active_ctx, names_by_endpoint)
    if not active_ctx.get("active") and not llama.get("running"):
        # A stopped/unloaded coordinator has no active inference members.
        # Demote stale ladder entries so the UI does not show a serving worker
        # while no model is running.
        for existing in worker_states.snapshot():
            ep = str(existing.get("endpoint") or "")
            if not ep:
                continue
            if existing.get("inference_member") or existing.get("serving"):
                try:
                    worker_states.standby(
                        ep,
                        name=existing.get("name"),
                        detail="standby: no active verified placement",
                    )
                except (ValueError, RuntimeError):
                    continue

    online_endpoints = _online_worker_endpoints(machines, rpc)
    if active_ctx.get("active"):
        online_endpoints |= set(active_ctx.get("endpoints") or [])
    model_mib = _model_size_mib(schedule_model)
    available_for_model_bytes: int | None = None
    excluded_devices: list[dict] = []
    schedule_plan: dict | None = None
    placement_preview: dict | None = None

    split_by_endpoint: dict[str, list[dict]] = {}
    if schedule_model:
        placement_preview = build_placement_preview(
            schedule_model,
            rpc_devices=rpc,
            online_endpoints=online_endpoints,
            phone_hosts=phone_hosts,
            mode=schedule_mode,
            ctx=schedule_ctx,
            auto_distribute=auto_distribute,
        )
        candidate_plan = placement_preview.get("plan")
        schedule_plan = candidate_plan if isinstance(candidate_plan, dict) else None
        excluded_devices = list(
            placement_preview.get("excluded")
            or (schedule_plan or {}).get("excluded")
            or []
        )
        if isinstance(schedule_plan, dict) and schedule_plan.get("ok"):
            try:
                available_for_model_bytes = int(
                    float(schedule_plan.get("have_mib") or 0) * 1024 * 1024
                )
            except (TypeError, ValueError):
                available_for_model_bytes = None
            for dev in schedule_plan.get("devices") or []:
                if isinstance(dev, dict) and dev.get("endpoint"):
                    split_by_endpoint.setdefault(dev["endpoint"], []).append(dev)

    if isinstance(schedule_plan, dict):
        _correct_pool_kinds_in_rows(schedule_plan.get("devices"))
        _correct_pool_kinds_in_rows(schedule_plan.get("excluded"))
        excluded_devices = list(schedule_plan.get("excluded") or excluded_devices)

    active_endpoint_norms = (
        set(active_ctx.get("endpoints") or []) if active_ctx.get("active") else set()
    )

    def candidate_list_devices(endpoint: str) -> list[dict]:
        # A TCP-open mobile PrivateLM port is not a llama.cpp RPC endpoint.
        # Do not spend the full list-devices timeout on discovery-only phones.
        parsed = endpoint_host_port(endpoint)
        if parsed and parsed[0] in phone_hosts:
            return []
        endpoint_norm = _normalized_endpoint(endpoint)
        if active_ctx.get("active"):
            if endpoint_norm in active_endpoint_norms:
                return []
            # Never start blocking llama-cli compatibility discovery while
            # verified inference is active; reuse already-probed rows only.
            return [
                row
                for row in by_endpoint_norm.get(endpoint_norm, [])
                if row.get("observation_source") == "rpc_probe"
            ]
        return _list_rpc_devices(endpoint, timeout=8)

    workers_status = build_workers_status(
        collect_candidates(
            live=live,
            configured=configured_rpc_endpoints(),
            rpc_devices=rpc,
            named_endpoints=LAYER_ENDPOINTS,
        ),
        port_open=port_open,
        list_devices=candidate_list_devices,
        llama=llama,
        inference_active=inference_active_count(),
    )
    worker_rows_by_norm: dict[str, list[dict]] = {}
    for row in workers_status:
        endpoint = row.get("endpoint")
        if endpoint:
            worker_rows_by_norm.setdefault(_normalized_endpoint(str(endpoint)), []).append(row)
    ladder_by_norm: dict[str, dict] = {}
    for row in worker_states.snapshot():
        endpoint = row.get("endpoint")
        if endpoint:
            ladder_by_norm[_normalized_endpoint(str(endpoint))] = row

    for item in machines:
        active_eps = set(item.pop("_reconcile_active_endpoints", []) or [])
        machine_eps = set(item.pop("_reconcile_endpoints", []) or [])
        machine_eps |= active_eps
        matching_worker_rows = [
            row for endpoint_norm in machine_eps for row in worker_rows_by_norm.get(endpoint_norm, [])
        ]
        matching_ladder = [
            ladder_by_norm[endpoint_norm]
            for endpoint_norm in machine_eps
            if endpoint_norm in ladder_by_norm
        ]
        active_verified = bool(
            active_ctx.get("active")
            and (active_eps or machine_eps & set(active_ctx.get("endpoints") or []))
        )
        if active_verified:
            item["online"] = True
            item["worker"] = "up"
            # A verified active placement proves the data plane is reachable
            # even when a separate discovery/health probe is blocked or
            # timing out (common for a Windows worker during inference).
            if not item.get("lan_online"):
                item["lan_online_source"] = "verified_placement"
            item["lan_online"] = True
            if any(row.get("probe_blocked") for row in matching_worker_rows):
                item["probe_blocked"] = True
            item["inference_member"] = True
            item["serving"] = True
            item["active_member"] = True
        else:
            if active_ctx.get("active"):
                inference_member = False
                serving = False
            else:
                inference_member = any(row.get("inference_member") for row in matching_worker_rows) or any(
                    row.get("inference_member") for row in matching_ladder
                )
                serving = any(row.get("serving") for row in matching_worker_rows) or any(
                    row.get("serving") for row in matching_ladder
                )
            item["inference_member"] = bool(inference_member)
            item["serving"] = bool(serving)
            item["active_member"] = False
            if any(row.get("probe_blocked") for row in matching_worker_rows):
                item["probe_blocked"] = True

        # Per-component observed timestamps (no fabricated values).
        placement_observed = placement_observed_iso if active_verified else None
        rpc_candidates = [
            _iso_timestamp(row.get("observed_at"))
            for endpoint_norm in machine_eps
            for row in by_endpoint_norm.get(endpoint_norm, [])
            if row.get("observation_source") in {"rpc_probe", "rpc_cache"}
            and _iso_timestamp(row.get("observed_at"))
        ]
        rpc_observed = max(rpc_candidates) if rpc_candidates else None
        probe_candidates = [
            _iso_timestamp(row.get("last_ok"))
            for row in matching_worker_rows
            if _iso_timestamp(row.get("last_ok"))
        ]
        probe_candidates.extend(
            _iso_timestamp(row.get("last_ok_at"))
            for row in matching_ladder
            if _iso_timestamp(row.get("last_ok_at"))
        )
        probe_observed = max(probe_candidates) if probe_candidates else None
        if item.get("_telemetry_observed_at"):
            telemetry_observed = _iso_timestamp(item.get("_telemetry_observed_at"))
        elif item.get("resource_observed_at") and item.get("memory_source") != "verified_placement":
            telemetry_observed = _iso_timestamp(item.get("resource_observed_at"))
        elif SERVER_NAME and item.get("name") == SERVER_NAME:
            telemetry_observed = server_stats_observed_at
        elif PC_NAME and item.get("name") == PC_NAME and os.name == "nt":
            telemetry_observed = local_memory_observed_at
        else:
            telemetry_observed = None
        memory_observed = _iso_timestamp(item.get("resource_observed_at")) or telemetry_observed
        freshness = {
            "placement_observed_at": placement_observed,
            "rpc_observed_at": rpc_observed,
            "probe_observed_at": probe_observed,
            "telemetry_observed_at": telemetry_observed,
            "memory_observed_at": memory_observed,
            "active_member": active_verified,
            "inference_member": bool(item.get("inference_member")),
            "serving": bool(item.get("serving")),
            "probe_blocked": bool(item.get("probe_blocked")),
        }
        if active_verified:
            device_state_name = "serving"
        elif item.get("online") and item.get("mobile") and item.get("worker") != "up":
            device_state_name = "candidate"
        elif item.get("online") and item.get("mobile") and not item.get("serving"):
            device_state_name = "candidate"
        elif item.get("online") and item.get("worker") == "up":
            device_state_name = "serving" if item.get("serving") and llama.get("running") else "standby"
        else:
            device_state_name = "offline"
        item["standby"] = device_state_name == "standby"
        item["candidate"] = device_state_name == "candidate"
        item["offline"] = device_state_name == "offline"
        item["freshness"] = freshness
        item["device_state"] = {
            "state": device_state_name,
            "online": bool(item.get("online")),
            "worker": item.get("worker"),
            "active_member": active_verified,
            "inference_member": bool(item.get("inference_member")),
            "serving": bool(item.get("serving")),
            "probe_blocked": bool(item.get("probe_blocked")),
            "standby": device_state_name == "standby",
            "candidate": device_state_name == "candidate",
            "offline": device_state_name == "offline",
            "memory_source": item.get("memory_source"),
            "resource_provenance": item.get("resource_provenance"),
            **freshness,
            "freshness": dict(freshness),
        }
        item.pop("_telemetry_observed_at", None)

    actual_by_endpoint = _actual_shares_by_endpoint(llama)
    for item in machines:
        parts = parts_for_peer(item, split_by_endpoint)
        attach_layer_allocation(item, parts, actual_by_endpoint=actual_by_endpoint)

    # Online units first, then active workers, then name.
    machines.sort(
        key=lambda m: (
            0 if m.get("online") else 1,
            0 if m.get("worker") == "up" else 1 if m.get("worker") == "down" else 2,
            m.get("name") or "",
        )
    )

    known = [m for m in machines if m["online"] and m["ram_total"] and not m.get("gpu_only")]
    # Phone GPU pools are already stored as ram_*; never add them again here.
    discrete = [
        g
        for m in machines
        if not m.get("mobile") and not m.get("gpu_only")
        for g in m.get("gpus") or []
        if g.get("total") and not g.get("note")
    ]
    discrete_total = sum(g["total"] for g in discrete)
    discrete_free = sum(g["free"] or 0 for g in discrete)
    # Accelerator plate: discrete VRAM only (mobile unified RAM stays in collective memory).
    gpu_total = discrete_total
    gpu_free = discrete_free
    memory = cluster_memory_summary(
        machines,
        available_for_model_bytes=available_for_model_bytes,
    )
    try:
        kv_preview = float((schedule_plan or {}).get("kv_mib") or 64.0)
    except (TypeError, ValueError):
        kv_preview = 64.0
    if isinstance(schedule_plan, dict) and schedule_plan.get("weight_mib") is not None:
        model_weight_mib: float | None = float(schedule_plan["weight_mib"])
    else:
        model_weight_mib = model_mib
    handshake_failed_eps = {
        str(row["endpoint"])
        for row in workers_status
        if row.get("state") == WATCHDOG_HANDSHAKE_FAILED and row.get("endpoint")
    }
    if active_ctx.get("active"):
        active_norm = set(active_ctx.get("endpoints") or [])
        handshake_failed_eps = {
            endpoint
            for endpoint in handshake_failed_eps
            if _normalized_endpoint(endpoint) not in active_norm
        }
    memory_accounting = cluster_capacity(
        rpc,
        phone_hosts=phone_hosts,
        online_endpoints=online_endpoints,
        configured_endpoints=configured_rpc_endpoints(),
        handshake_failed_endpoints=handshake_failed_eps,
        kv_mib_total=kv_preview,
        model_weight_mib=model_weight_mib,
    ).as_dict()
    memory_accounting["host_memory"] = host_memory_caps
    if isinstance(placement_preview, Mapping):
        placement_preview = _enrich_preview_capacity(placement_preview, memory_accounting)
    _correct_pool_kinds_in_rows(memory_accounting.get("endpoints"))
    _correct_pool_kinds_in_rows(memory_accounting.get("excluded"))
    rpc_by_norm: dict[str, dict] = {}
    for row in rpc:
        key = _normalized_endpoint(str(row.get("endpoint") or ""))
        if key and key not in rpc_by_norm:
            rpc_by_norm[key] = row
    for endpoint_row in memory_accounting.get("endpoints") or []:
        if not isinstance(endpoint_row, dict):
            continue
        source_row = rpc_by_norm.get(_normalized_endpoint(str(endpoint_row.get("endpoint") or "")))
        if not source_row:
            continue
        for key in (
            "observation_source",
            "provenance",
            "observed_at",
            "memory_source",
            "memory_cap",
            "memory_observed_at",
            "memory_fresh",
        ):
            if source_row.get(key) is not None and key not in endpoint_row:
                endpoint_row[key] = source_row[key]

    with _lock:
        job = dict(_job)
        if schedule_plan is not None:
            _cache["schedule_plan"] = schedule_plan
    adaptive_state = adaptive_scheduler_state(schedule_mode, llama)

    if rpc_probe_observed_at:
        memory_observed_at = _iso_timestamp(rpc_probe_observed_at)
    elif rpc_observed_iso:
        memory_observed_at = rpc_observed_iso
    elif active_ctx.get("active") and placement_observed_iso:
        memory_observed_at = placement_observed_iso
    elif rpc_cache_at:
        memory_observed_at = _iso_timestamp(rpc_cache_at)
    else:
        memory_observed_at = None
    shared_freshness = {
        "placement_observed_at": placement_observed_iso if active_ctx.get("active") else None,
        "rpc_observed_at": rpc_observed_iso,
        "telemetry_observed_at": telemetry_observed_iso,
        "memory_observed_at": memory_observed_at,
    }
    device_state_projection = {
        "placement": {
            "active": bool(active_ctx.get("active")),
            "verification": active_ctx.get("verification"),
            "source": active_ctx.get("source"),
            "observed_at": placement_observed_iso if active_ctx.get("active") else None,
            "active_endpoints": list(active_ctx.get("endpoints") or []) if active_ctx.get("active") else [],
        },
        "rpc": {
            "observed_at": rpc_observed_iso,
            "provenance": (
                "rpc_probe"
                if fresh_probe_rows
                else "verified_placement"
                if active_ctx.get("active")
                else None
            ),
            "device_count": len(rpc),
        },
        "telemetry": {
            "observed_at": telemetry_observed_iso,
        },
        "placement_observed_at": placement_observed_iso if active_ctx.get("active") else None,
        "rpc_observed_at": rpc_observed_iso,
        "telemetry_observed_at": telemetry_observed_iso,
        "active_members": list(active_ctx.get("endpoints") or []) if active_ctx.get("active") else [],
        "freshness": dict(shared_freshness),
        "machines": [
            {"name": item.get("name"), **(item.get("device_state") or {})}
            for item in machines
        ],
    }
    return {
        "updated": time.strftime("%H:%M:%S"),
        "memory_observed_at": memory_observed_at,
        "device_state": device_state_projection,
        "machines": machines,
        "online": sum(1 for m in machines if m["online"]),
        "total_machines": len(machines),
        "ram_total": sum(m["ram_total"] for m in known) + discrete_total,
        "ram_free": sum(m["ram_free"] or 0 for m in known) + discrete_free,
        "gpu_total": gpu_total,
        "gpu_free": gpu_free,
        "workers_up": sum(1 for m in machines if m.get("worker") == "up"),
        **memory,
        "memory_accounting": memory_accounting,
        "host_memory": host_memory_caps,
        "online_worker_endpoints": sorted(online_endpoints),
        "phone_hosts": sorted(phone_hosts),
        "schedule_mode": schedule_mode,
        "schedule_model": schedule_model,
        "schedule_ctx": schedule_ctx,
        "launch_profile": LAUNCH_PROFILE_NAME,
        **adaptive_state,
        "auto_distribute": auto_distribute,
        "excluded_devices": excluded_devices,
        "schedule_plan": schedule_plan,
        "placement_preview": placement_preview,
        "rpc": rpc,
        "mdns_services": mdns_rows,
        "workers_status": workers_status,
        "worker_ladder": worker_states.snapshot(),
        "inference_members": worker_states.inference_membership(),
        "worker_ladder_states": list(worker_states.LADDER) + [worker_states.QUARANTINED],
        "ollama": ollama,
        "ollama_bind": listen_addresses(11434),
        "llama": llama,
        "gguf_models": _enriched_gguf_models(),
        "cluster_models": [
            {
                "name": "stories15M Q4_0",
                "where": f"{SERVER_NAME}:{MODEL_PATH}" if SERVER_NAME and MODEL_PATH else MODEL_PATH,
                "note": "Tiny cluster test model, not served by Ollama.",
            }
        ],
        "job": job,
        "layer_note": layer_note(machines, mode=schedule_mode),
        "scan_message": scan_message_text,
        "error": None if srv.get("ok") or srv.get("total") or server_rpc else srv.get("error"),
    }

def _past_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise TimeoutError("Extraction took too long.")


def docx_text(data: bytes, deadline: float | None = None) -> str:
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise ValueError("Attachment is too large.")
    limit = time.monotonic() + MAX_EXTRACT_SECONDS if deadline is None else deadline
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        if len(infos) > 64:
            raise ValueError("Attachment has too many entries.")
        declared = sum(info.file_size for info in infos)
        if declared > MAX_DECOMPRESSED_BYTES:
            raise ValueError("Attachment expands too far.")
        _past_deadline(limit)
        xml = archive.read("word/document.xml")
        if len(xml) > MAX_DECOMPRESSED_BYTES:
            raise ValueError("Attachment expands too far.")
    root = ElementTree.fromstring(xml)
    paragraphs = []
    for paragraph in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
        _past_deadline(limit)
        words = [
            node.text or ""
            for node in paragraph.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")
        ]
        line = "".join(words).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)[:100000]


def clean_extracted(text: str) -> str:
    text = text.replace("\x00", "").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pdf_text(data: bytes, deadline: float | None = None) -> str:
    """Read the PDF text layer. Scans without embedded text stay empty."""
    try:
        import PyPDF2
    except ImportError:
        PyPDF2 = None
    pages: list[str] = []
    limit = time.monotonic() + MAX_EXTRACT_SECONDS if deadline is None else deadline
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise ValueError("Attachment is too large.")
    if PyPDF2 is not None:
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(data))
        except Exception:  # noqa: BLE001
            reader = None
        if reader is not None:
            for index, page in enumerate(reader.pages, start=1):
                _past_deadline(limit)
                if index > 200:
                    break
                try:
                    page_text = clean_extracted(page.extract_text() or "")
                except Exception:  # noqa: BLE001
                    page_text = ""
                if page_text:
                    pages.append(f"--- page {index} ---\n{page_text}")
    text = "\n\n".join(pages)
    if readable_text(text):
        return text[:100000]
    return text[:100000]


def readable_text(text: str) -> bool:
    sample = text[:4000]
    if len(sample.strip()) < 8:
        return False
    good = sum(ch.isalnum() or ch.isspace() or ch in ".,;:!?-—\"'«»()/%" for ch in sample)
    return good / len(sample) > 0.85


def extract_attachment(name: str, data: bytes) -> str:
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise ValueError("Attachment is too large.")
    deadline = time.monotonic() + MAX_EXTRACT_SECONDS
    lower = name.lower()
    if lower.endswith(".docx"):
        text = docx_text(data, deadline)
    elif lower.endswith(".pdf"):
        text = pdf_text(data, deadline)
    else:
        _past_deadline(deadline)
        text = data.decode("utf-8", errors="replace")[:100000]
    if not readable_text(text):
        raise ValueError(
            "No readable text in that file. A scanned PDF needs its pages attached as images."
        )
    return text


def _state_snapshot(state: dict, captured_at: float | None = None) -> dict:
    """Return a state copy annotated with cache freshness metadata.

    The dashboard may serve the last complete snapshot while a background
    refresh is running.  Keep that compatibility behaviour, while making the
    age and refresh outcome explicit to API consumers and benchmark gates.
    """
    now = time.time()
    captured = float(captured_at or _cache.get("state_at") or now)
    age_ms = max(0.0, (now - captured) * 1000.0)
    refreshing = bool(_state_refreshing)
    error = _cache.get("state_refresh_error")
    stale = age_ms > STATE_CACHE_TTL * 1000.0 or bool(error)
    result = dict(state)
    result.update(
        {
            "snapshot_timestamp": datetime.fromtimestamp(
                captured, tz=timezone.utc
            ).isoformat().replace("+00:00", "Z"),
            "snapshot_age_ms": round(age_ms, 1),
            "refresh_in_progress": refreshing,
            "last_refresh_error": str(error) if error else None,
            "telemetry_stale": stale,
        }
    )
    result["telemetry"] = {
        "snapshot_timestamp": result["snapshot_timestamp"],
        "snapshot_age_ms": result["snapshot_age_ms"],
        "refresh_in_progress": refreshing,
        "last_refresh_error": result["last_refresh_error"],
        "stale": stale,
    }
    try:
        result["lifecycle"] = load_lifecycle.infer_progress(
            result.get("job") if isinstance(result.get("job"), dict) else None,
            result.get("llama") if isinstance(result.get("llama"), dict) else None,
            result,
        )
    except Exception:  # noqa: BLE001
        pass
    return result


def current_state() -> dict:
    """Return a cached snapshot and refresh it asynchronously when stale.

    State collection performs network and process probes. Keeping that work out
    of the request thread prevents overlapping browser polls from turning a
    slow worker probe into a slow dashboard. The first request still builds a
    snapshot synchronously so the API has useful data immediately after start.
    """
    def with_live_control_plane(snapshot: dict) -> dict:
        # Worker discovery may be slow, but coordinator/job state must remain
        # fresh for deploy controls and qualification harnesses.
        live = dict(snapshot)
        live["llama"] = llama_status()
        with _lock:
            live["job"] = dict(_job)
        return live

    # Never let a dashboard poll join the same synchronous RPC/load path as a
    # mutating job. The operator needs a responsive status endpoint precisely
    # while a model is loading or being unloaded; the next poll after the job
    # completes invalidates and rebuilds the live snapshot.
    if not _lock.acquire(timeout=0.05):
        # A coordinator post-load diagnostic must never make the status API
        # wait behind the model lock. Return the last complete snapshot and
        # let the next poll observe the finalized control-plane state.
        snapshot = dict(_cache.get("state") or {"machines": []})
        snapshot["job"] = dict(_job)
        return _state_snapshot(snapshot)
    try:
        job_running = bool(_job.get("running"))
        job_snapshot = dict(_job)
        cached_during_job = _cache.get("state")
    finally:
        _lock.release()
    if job_running:
        snapshot = dict(cached_during_job or {"machines": []})
        # A load can finish in llama-server before the worker thread has
        # completed its diagnostic bookkeeping. Probe health and /v1/models
        # directly here; llama_status() also reads coordinator state and can
        # contend with the load thread while it is finalizing diagnostics.
        reconciled = False
        reconciled_request_id = None
        reconciled_message = None
        with _lock:
            if (
                _job.get("running")
                and _job.get("action") == "llama_load"
                and _healthy_model_matches_job(str(_job.get("model") or ""))
            ):
                label = _job.get("model")
                now = time.time()
                reconciled_message = f"{label} is ready at {llama_base_url()}."
                _job.update(
                    running=False,
                    ok=True,
                    message=reconciled_message,
                    stage=load_lifecycle.STAGE_READY,
                    finished_at=now,
                    updated_at=now,
                )
                reconciled_request_id = _job.get("request_id")
                reconciled = True
            snapshot["job"] = dict(_job)
        if reconciled:
            live = dict(snapshot.get("llama") or {})
            live.update(
                running=True,
                ready=True,
                healthy=True,
                model=job_snapshot.get("model"),
                state_source="live_process",
            )
            snapshot["llama"] = live
            _history_update(
                reconciled_request_id,
                stage=load_lifecycle.STAGE_READY,
                status="completed",
                message=reconciled_message,
            )
            _history_finish(
                reconciled_request_id,
                "completed",
                message=reconciled_message,
            )
        return _state_snapshot(snapshot)

    cached = _cache.get("state")
    age = time.time() - float(_cache.get("state_at") or 0.0)
    if cached and age < STATE_CACHE_TTL:
        snapshot = dict(cached)
        with _lock:
            snapshot["job"] = dict(_job)
        # The coordinator can finish loading/unloading between slow worker
        # inventory refreshes. Always expose the live control plane even when
        # the cached machine snapshot itself is recent.
        return _state_snapshot(with_live_control_plane(snapshot))
    if cached:
        # A post-load invalidation starts a potentially slow full worker
        # refresh. Keep the API responsive with the last complete snapshot
        # until that background refresh has published its replacement.
        if _state_refreshing:
            started_at = float(_cache.get("state_refresh_started_at") or 0.0)
            if not started_at or time.time() - started_at >= STATE_REFRESH_TIMEOUT:
                # The previous refresh exceeded its budget (an abandoned
                # probe thread may still be blocked in the OS). Start a fresh
                # generation so the dashboard recovers instead of serving a
                # stale snapshot forever.
                _schedule_state_refresh()
            snapshot = dict(cached)
            with _lock:
                snapshot["job"] = dict(_job)
            return _state_snapshot(with_live_control_plane(snapshot))
        _schedule_state_refresh()
        snapshot = dict(cached)
        with _lock:
            snapshot["job"] = dict(_job)
        return _state_snapshot(with_live_control_plane(snapshot))
    with _state_lock:
        cached = _cache.get("state")
        if cached:
            _schedule_state_refresh()
            return _state_snapshot(with_live_control_plane(cached))
        # Keep the first health/UI request bounded after a service restart.
        # The core profile is enough to expose coordinator status while the
        # broader LAN inventory refreshes in the background.
        state = build_state(refresh_scope="core")
        _cache["state"] = state
        _cache["state_at"] = time.time()
        _cache["state_refresh_error"] = None
        _schedule_state_refresh()
        return _state_snapshot(state)


def _schedule_state_refresh() -> None:
    global _state_refreshing, _state_refresh_generation
    with _state_refresh_lock:
        now = time.time()
        if _state_refreshing:
            started_at = float(_cache.get("state_refresh_started_at") or 0.0)
            if started_at and now - started_at < STATE_REFRESH_TIMEOUT:
                return
            _cache["state_refresh_error"] = (
                "State refresh exceeded its time budget; retrying with a fresh worker probe."
            )
        _state_refresh_generation += 1
        generation = _state_refresh_generation
        _state_refreshing = True
        _cache["state_refresh_started_at"] = now
    thread = threading.Thread(
        target=_refresh_state_background,
        args=(generation,),
        name="state-refresh",
        daemon=True,
    )
    thread.start()


def _healthy_model_matches_job(requested: str) -> bool:
    """Return true only when the healthy coordinator serves ``requested``.

    This intentionally avoids the dashboard coordinator lock.  The load
    worker may still be finalizing its diagnostic snapshot while llama-server
    is already accepting requests.
    """
    if not requested or not llama_server_healthy():
        return False
    try:
        with urllib.request.urlopen(f"{llama_base_url()}/v1/models", timeout=2) as response:
            payload = json.loads(response.read().decode(errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
        return False
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return False
    requested_norm = requested.strip().lower()
    candidates: set[str] = set()
    for row in rows:
        if isinstance(row, dict):
            for key in ("id", "name", "model"):
                value = str(row.get(key) or "").strip().lower()
                if value:
                    candidates.add(value)
    candidates.discard("")
    if requested_norm in candidates:
        return True
    requested_name = Path(requested_norm).name
    names = {Path(value).name for value in candidates}
    stems = {Path(value).stem for value in names}
    return requested_name in names or requested_name in stems


def _refresh_state_background(generation: int | None = None) -> None:
    global _state_refreshing, _state_refresh_generation
    if generation is None:
        with _state_refresh_lock:
            generation = _state_refresh_generation
    try:
        # Build outside _state_lock so a timed-out generation cannot block a
        # replacement generation forever. Publication is still serialized and
        # guarded by the generation token.
        state = build_state()
        with _state_lock:
            if generation != _state_refresh_generation:
                return
            _cache["state"] = state
            _cache["state_at"] = time.time()
            _cache["state_refresh_error"] = None
    except Exception as exc:  # noqa: BLE001 - preserve the last complete snapshot
        with _state_refresh_lock:
            if generation == _state_refresh_generation:
                _cache["state_refresh_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with _state_refresh_lock:
            if generation == _state_refresh_generation:
                _state_refreshing = False


def ollama_bind(environ: dict | None = None) -> str:
    """Loopback unless a single interface is named and remote access is explicit.

    OLLAMA_BIND=192.168.1.20:11434 and OLLAMA_ALLOW_REMOTE=1 listens on that
    address. 0.0.0.0 and :: are refused. The default is 127.0.0.1:11434,
    which is also Ollama's own default.
    """
    source = os.environ if environ is None else environ
    raw = (source.get("OLLAMA_BIND") or "127.0.0.1:11434").strip() or "127.0.0.1:11434"
    host, sep, port = raw.rpartition(":")
    if not sep or not host or not port.isdigit():
        raise RuntimeError("OLLAMA_BIND must look like 127.0.0.1:11434.")
    if host in {"0.0.0.0", "::"}:
        raise RuntimeError(
            "Refusing to bind Ollama on every interface. Set OLLAMA_BIND to one address."
        )
    if host not in _LOOPBACK_HOSTS and source.get("OLLAMA_ALLOW_REMOTE") != "1":
        raise RuntimeError(
            "Ollama stays on loopback unless OLLAMA_BIND names one interface "
            "and OLLAMA_ALLOW_REMOTE=1."
        )
    return f"{host}:{port}"


def start_ollama() -> str:
    bind = ollama_bind()
    host, _, port_text = bind.rpartition(":")
    port = int(port_text)
    if port_open("127.0.0.1", port, timeout=0.6) or (
        host not in _LOOPBACK_HOSTS and port_open(host, port, timeout=0.6)
    ):
        return f"Ollama is already running on port {port}."
    if not OLLAMA.exists():
        raise FileNotFoundError(f"Ollama was not found at {OLLAMA}")
    env = os.environ.copy()
    env["OLLAMA_HOST"] = bind
    subprocess.Popen(
        [str(OLLAMA), "serve"],
        env=env,
        cwd=str(OLLAMA.parent),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    probe = "127.0.0.1" if host in _LOOPBACK_HOSTS else host
    for _ in range(20):
        if port_open(probe, port, timeout=0.4):
            return f"Ollama is up on {bind}."
        time.sleep(0.4)
    return f"Ollama was started, but {bind} is not open yet."


def load_model(name: str) -> str:
    if not name:
        raise ValueError("Choose a model first.")
    code, body = ollama_api(
        "/api/generate",
        {"model": name, "prompt": "hi", "stream": False, "keep_alive": "30m", "options": {"num_predict": 1}},
        timeout=600,
    )
    if code != 200:
        detail = body.get("error") if isinstance(body, dict) else body
        raise RuntimeError(detail or f"Ollama returned {code}")
    return f"{name} is loaded."


class JobCancelled(RuntimeError):
    pass


def _update_job_stage(stage: str | None, message: str | None = None) -> None:
    now = time.time()
    with _lock:
        if stage is not None:
            _job["stage"] = stage
        if message is not None:
            _job["message"] = message
        _job["updated_at"] = now
        request_id = _job.get("request_id")
    if request_id and stage:
        status = {
            load_lifecycle.STAGE_READY: "completed",
            load_lifecycle.STAGE_FAILED: "failed",
            load_lifecycle.STAGE_CANCELLED: "cancelled",
        }.get(stage, "running")
        fields: dict = {"stage": stage, "status": status}
        if message is not None:
            fields["message"] = message
        _history_update(str(request_id), **fields)


def _failure_category_for_error(message: str) -> str:
    lower = str(message or "").lower()
    if any(token in lower for token in ("memory", "admission", "allocat", "capacity", "deficit", "does not fit")):
        return "resources"
    if any(token in lower for token in ("placement", "tensor", "split", "plan")):
        return "allocation_plan"
    if any(token in lower for token in ("worker", "handshake", "rpc", "connect")):
        return "worker_connection"
    if any(token in lower for token in ("context", "gguf", "model")):
        return "model_validation"
    return "load_failed"


def _mark_job_cancelled() -> None:
    now = time.time()
    with _lock:
        _job.update(
            running=False,
            ok=False,
            cancelled=True,
            cancel_requested=True,
            message="Load cancelled by operator.",
            stage=load_lifecycle.STAGE_CANCELLED,
            finished_at=now,
            updated_at=now,
            hint=load_lifecycle.FAILURE_HINTS.get("cancelled"),
            failure=load_lifecycle.failure_metadata(
                "Load cancelled by operator.",
                category="cancelled",
                stage=load_lifecycle.STAGE_CANCELLED,
            ),
        )


def request_job_cancel() -> dict:
    """Request cooperative cancellation of the active load job."""
    with _lock:
        if not _job.get("running"):
            return {
                "ok": True,
                "cancelled": False,
                "message": "No active load job to cancel.",
            }
        _job["cancel_requested"] = True
        action = str(_job.get("action") or "")
    CANCEL_LOAD.set()
    return {
        "ok": True,
        "cancelled": True,
        "action": action,
        "message": "Cancellation requested; the active job will stop at the next safe checkpoint.",
    }


def run_job(
    action: str,
    model: str = "",
    ctx: int = 2048,
    schedule_mode: str | None = None,
    profile_name: str | None = None,
    request_id: str | None = None,
) -> None:
    _invalidate_state_cache()
    now = time.time()
    initial_stage = (
        load_lifecycle.STAGE_INITIALIZING_CONTEXT
        if action == "llama_unload"
        else load_lifecycle.STAGE_VALIDATING_MODEL
    )
    with _lock:
        _job.update(
            stage=initial_stage,
            started_at=_job.get("started_at") or now,
            finished_at=None,
            updated_at=now,
            request_id=request_id if request_id is not None else _job.get("request_id"),
            cancel_requested=False,
            cancelled=False,
            hint=None,
            failure=None,
        )
        active_request_id = _job.get("request_id")
    _update_job_stage(
        initial_stage,
        (
            "Unloading coordinator model…"
            if action == "llama_unload"
            else "Validating model path and GGUF metadata…"
        ),
    )
    resolved_placement_verification = None
    try:
        if CANCEL_LOAD.is_set():
            raise JobCancelled()
        if action == "start":
            message = start_ollama()
        elif action == "load":
            message = load_model(model)
        elif action == "llama_load":
            with _lock:
                phone_hosts = set(_cache.get("phone_hosts") or set())
                mode = normalize_schedule_mode(schedule_mode or _cache.get("schedule_mode"))
                _cache["schedule_mode"] = mode
                if model:
                    _cache["schedule_model"] = model
            profile = configured_launch_profile(profile_name)
            refresh_scope = profile_refresh_scope(profile)
            if PHONE_HOST:
                phone_hosts.add(PHONE_HOST)
            _update_job_stage(
                load_lifecycle.STAGE_CHECKING_RESOURCES,
                "Checking worker memory and placement capacity…",
            )
            if CANCEL_LOAD.is_set():
                raise JobCancelled()
            _update_job_stage(
                load_lifecycle.STAGE_PLANNING_ALLOCATION,
                "Planning layer allocation and validating admission…",
            )
            core_rpc_targets = lambda: rpc_targets(scope=refresh_scope)
            core_refresh_rpc = lambda force=False: refresh_rpc(
                force=force, scope=refresh_scope
            )

            def _joint_list_devices_capped(targets: str) -> list[dict]:
                return _reconcile_launch_devices(
                    _list_rpc_devices(targets),
                    phone_hosts,
                )

            _update_job_stage(
                load_job_first_stage(action),
                "Connecting workers and loading model…",
            )
            load_kwargs = {
                "rpc_targets": core_rpc_targets,
                "refresh_rpc": core_refresh_rpc,
                "phone_hosts": phone_hosts,
                "schedule_mode": mode,
                "joint_list_devices": _joint_list_devices_capped,
                "profile": profile,
                "load_failure_observer": observe_load_failure,
                "wait_timeout": LLAMA_LOAD_TIMEOUT,
                "stage_observer": _update_job_stage,
                "cancel_check": CANCEL_LOAD.is_set,
                "canary_runner": run_inference_canary,
            }
            try:
                message = load_llama_model(
                    model,
                    ctx,
                    **load_kwargs,
                )
            except TypeError as exc:
                # Preserve compatibility with test doubles patched onto
                # server.load_llama_model that only accept the historical kwargs.
                extra_kwargs = ("stage_observer", "cancel_check", "canary_runner")
                if not any(name in str(exc) for name in extra_kwargs):
                    raise
                minimal = {
                    key: value
                    for key, value in load_kwargs.items()
                    if key not in set(extra_kwargs)
                }
                message = load_llama_model(model, ctx, **minimal)
            if CANCEL_LOAD.is_set():
                try:
                    unload_llama()
                except Exception:  # noqa: BLE001
                    pass
                raise JobCancelled()
            try:
                status_after_load = llama_status()
            except Exception:  # noqa: BLE001
                status_after_load = {}
            resolved_placement_verification = (
                status_after_load.get("placement_verification")
                if isinstance(status_after_load, Mapping)
                else None
            )
        elif action == "llama_unload":
            message = unload_llama()
        else:
            raise ValueError(action)
        finished = time.time()
        with _lock:
            _job.update(
                running=False,
                ok=True,
                message=message,
                stage=load_lifecycle.STAGE_READY if action == "llama_load" else _job.get("stage"),
                finished_at=finished,
                updated_at=finished,
                cancel_requested=False,
                cancelled=False,
                hint=None,
                failure=None,
            )
            if action == "llama_load" and isinstance(_cache.get("state"), dict):
                # Publish the accepted model immediately. Full placement and
                # worker telemetry are refreshed asynchronously below.
                state = _cache["state"]
                live = dict(state.get("llama") or {})
                live.update(
                    running=True,
                    ready=True,
                    healthy=True,
                    model=model,
                    state_source="live_process",
                    placement_verification=resolved_placement_verification or "unavailable",
                )
                state["llama"] = live
        if action == "llama_load":
            actual_layers = None
            try:
                status_snapshot = llama_status()
            except Exception:  # noqa: BLE001
                status_snapshot = {}
            if isinstance(status_snapshot, Mapping):
                actual_alloc = status_snapshot.get("actual_allocation") or status_snapshot.get("actual") or {}
                devices = actual_alloc.get("devices") if isinstance(actual_alloc, Mapping) else None
                if isinstance(devices, list) and devices:
                    rows = {}
                    for device in devices:
                        if not isinstance(device, Mapping):
                            continue
                        key = str(device.get("id") or device.get("endpoint") or "").strip()
                        if key and device.get("layers") is not None:
                            rows[key] = device.get("layers")
                    if rows:
                        actual_layers = rows
            _history_update(
                active_request_id,
                stage=load_lifecycle.STAGE_READY,
                status="completed",
                message=message,
                placement_verification=resolved_placement_verification,
                profile=profile_name or LAUNCH_PROFILE_NAME,
                layers=actual_layers,
            )
            _history_finish(
                active_request_id,
                "completed",
                message=message,
                placement_verification=resolved_placement_verification,
            )
        elif action == "llama_unload":
            _history_update(
                active_request_id,
                stage=load_lifecycle.STAGE_READY,
                status="completed",
                message=message,
            )
            _history_finish(active_request_id, "completed", message=message)
        _invalidate_state_cache()
        _schedule_post_job_refresh()
    except (JobCancelled, LoadCancelled):
        _mark_job_cancelled()
        with _lock:
            cancelled_message = _job.get("message")
            cancelled_hint = _job.get("hint")
        _history_finish(
            active_request_id,
            "cancelled",
            message=str(cancelled_message or "Load cancelled by operator."),
            error=str(cancelled_message or "Load cancelled by operator."),
            hint=cancelled_hint,
            **({"extra": {"cancelled": True}}),
        )
        _invalidate_state_cache()
        _schedule_post_job_refresh()
    except Exception as exc:  # noqa: BLE001 - surface the failure in the dashboard
        message = str(exc)
        with _lock:
            current_stage = _job.get("stage") or load_lifecycle.STAGE_VALIDATING_MODEL
        category = _failure_category_for_error(message)
        failure = load_lifecycle.failure_metadata(
            message,
            category=category,
            stage=current_stage,
        )
        finished = time.time()
        with _lock:
            _job.update(
                running=False,
                ok=False,
                message=message,
                stage=load_lifecycle.STAGE_FAILED,
                finished_at=finished,
                updated_at=finished,
                hint=failure.get("hint"),
                failure=failure,
                cancelled=CANCEL_LOAD.is_set(),
            )
        _history_finish(
            active_request_id,
            "failed",
            message=message,
            error=message,
            hint=failure.get("hint"),
            extra={
                "failed_stage": current_stage,
                "category": category,
            },
        )
        _invalidate_state_cache()
        _schedule_post_job_refresh()


def load_job_first_stage(action: str) -> str:
    if action == "llama_unload":
        return load_lifecycle.STAGE_INITIALIZING_CONTEXT
    return load_lifecycle.STAGE_CONNECTING_WORKERS


def llama_load_body(data: dict) -> tuple[str, int, str | None]:
    model = data.get("model") or ""
    if not isinstance(model, str) or not model or len(model) > 260:
        raise ValueError("Choose a model first.")
    raw_ctx = data.get("ctx", 2048)
    try:
        ctx = int(raw_ctx)
    except (TypeError, ValueError) as exc:
        raise ValueError("Context must be a number.") from exc
    mode = None
    if data.get("schedule_mode") is not None or data.get("mode") is not None:
        mode = normalize_schedule_mode(
            data.get("schedule_mode") if data.get("schedule_mode") is not None else data.get("mode")
        )
    return model, ctx, mode


def llama_load_profile(data: dict) -> str | None:
    """Optional explicit profile override for an operator load request."""
    raw = data.get("profile")
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise ValueError("Profile must be 'core' or 'server-only'.")
    selected = raw.strip().lower()
    if selected not in {CORE_PROFILE_NAME, SERVER_ONLY_PROFILE_NAME}:
        raise ValueError("Profile must be 'core' or 'server-only'.")
    return selected


def reset_work_limits_for_tests() -> None:
    global _work_slots
    _work_slots = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)


def try_acquire_work() -> bool:
    return _work_slots.acquire(blocking=False)


def release_work() -> None:
    _work_slots.release()


def origin_allowed(origin: str | None, host: str | None) -> bool:
    """Browsers send Origin. Missing Origin is a non-browser client on loopback."""
    if not origin:
        return True
    expected_host = (host or f"{HOST}:{PORT}").strip()
    schemes = {"https"} if TLS_CERT and TLS_KEY else {"http"}
    allowed = {
        f"{scheme}://{candidate}"
        for scheme in schemes
        for candidate in (expected_host, f"127.0.0.1:{PORT}", f"localhost:{PORT}")
    }
    return origin.rstrip("/") in allowed


def parse_json_object(raw: bytes) -> dict:
    data = json.loads(raw.decode() or "{}")
    if not isinstance(data, dict):
        raise ValueError("JSON object required.")
    return data


def validate_chat_messages(messages: object) -> None:
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise ValueError("Choose a loaded model and send a message.")
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be an object.")
        role = msg.get("role")
        content = msg.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise ValueError("Each message needs a role and text content.")
        if len(content) > MAX_MESSAGE_CHARS:
            raise ValueError("A message is too long.")


class ChatContextError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        context_limit: int | None,
        required_tokens: int | None,
    ) -> None:
        super().__init__(message)
        self.context_limit = context_limit
        self.required_tokens = required_tokens


def _positive_token_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        return int(value) if value.is_integer() and value > 0 else None
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            parsed = int(text)
            return parsed if parsed > 0 else None
    return None


def _context_from_mapping(mapping: object, keys: tuple[str, ...]) -> int | None:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = _positive_token_int(mapping.get(key))
        if value is not None:
            return value
    return None


def _effective_context_from_props(props: object) -> int | None:
    if not isinstance(props, dict):
        return None
    for section_key in ("default_generation_settings", "generation_settings"):
        section = props.get(section_key)
        value = _context_from_mapping(
            section,
            ("n_ctx", "context_size", "ctx_size", "context_length"),
        )
        if value is not None:
            return value
    value = _context_from_mapping(
        props,
        ("n_ctx", "effective_context", "context_size", "ctx_size"),
    )
    if value is not None:
        return value
    model_info = props.get("model_info")
    if isinstance(model_info, dict):
        value = _context_from_mapping(
            model_info,
            ("n_ctx", "n_ctx_train", "context_length", "context_size"),
        )
        if value is not None:
            return value
        for key, item in model_info.items():
            if str(key).endswith(".context_length"):
                value = _positive_token_int(item)
                if value is not None:
                    return value
    return None


def _fetch_llama_props(timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(f"{llama_base_url()}/props", timeout=timeout) as response:
            raw = response.read()
    except Exception:  # noqa: BLE001 - /props is an optional capability probe
        return None
    try:
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _llama_effective_context(status: dict) -> int | None:
    """Return the smallest runtime/trained context bound reported for the loaded server."""
    info = status.get("model_info") if isinstance(status.get("model_info"), dict) else {}
    candidates: list[int] = []
    for source in (status, info):
        if not isinstance(source, dict):
            continue
        for key in ("effective_context", "n_ctx", "context_size", "ctx_size"):
            value = _positive_token_int(source.get(key))
            if value is not None:
                candidates.append(value)
        if source is info:
            for key in ("ctx", "ctx_train", "n_ctx_train"):
                value = _positive_token_int(source.get(key))
                if value is not None:
                    candidates.append(value)
    props = status.get("props") if isinstance(status.get("props"), dict) else None
    if props is None:
        props = _fetch_llama_props()
    value = _effective_context_from_props(props)
    if value is not None:
        candidates.append(value)
    return min(candidates) if candidates else None


def estimate_text_tokens(text: object) -> int:
    value = str(text or "")
    if not value:
        return 0
    return max(
        1,
        (len(value) + CHAT_TOKEN_ESTIMATE_CHARS - 1) // CHAT_TOKEN_ESTIMATE_CHARS,
    )


def estimate_chat_tokens(messages: list) -> int:
    total = CHAT_REQUEST_OVERHEAD_TOKENS
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        total += CHAT_MESSAGE_OVERHEAD_TOKENS + estimate_text_tokens(msg.get("content"))
    return total


def fit_chat_messages_to_context(
    messages: list,
    context_limit: int | None,
    *,
    model: str = "",
) -> tuple[list[dict], dict]:
    """Trim oldest history until the request fits, preserving system/latest user messages."""
    chat_messages = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in messages
        if isinstance(msg, dict)
        and msg.get("role") in {"system", "user", "assistant"}
        and isinstance(msg.get("content"), str)
    ]
    if not chat_messages or context_limit is None or context_limit <= 0:
        return chat_messages, {
            "context_limit": context_limit if context_limit and context_limit > 0 else None,
            "estimated_tokens": estimate_chat_tokens(chat_messages),
            "trimmed_messages": 0,
        }
    budget = max(1, context_limit - CHAT_CONTEXT_SAFETY_MARGIN)
    latest_user = None
    for index, msg in enumerate(chat_messages):
        if msg["role"] == "user":
            latest_user = index
    protected = {
        index
        for index, msg in enumerate(chat_messages)
        if msg["role"] == "system"
    }
    if latest_user is None:
        protected.add(len(chat_messages) - 1)
    else:
        protected.update(range(latest_user, len(chat_messages)))
    protected_messages = [chat_messages[index] for index in sorted(protected)]
    required = estimate_chat_tokens(protected_messages)
    if required > budget:
        raise ChatContextError(
            "The latest message and system prompt do not fit the model context window.",
            context_limit=context_limit,
            required_tokens=required,
        )
    selected = set(protected)
    index = len(chat_messages) - 1
    while index >= 0:
        if index in selected:
            index -= 1
            continue
        msg = chat_messages[index]
        pair = None
        if (
            msg["role"] == "assistant"
            and index - 1 >= 0
            and (index - 1) not in selected
            and chat_messages[index - 1]["role"] == "user"
        ):
            pair = {index - 1, index}
        trial_indices = pair or {index}
        trial = sorted(selected | trial_indices)
        if estimate_chat_tokens([chat_messages[i] for i in trial]) <= budget:
            selected.update(trial_indices)
            index -= len(trial_indices)
        else:
            break
    trimmed = [chat_messages[index] for index in sorted(selected)]
    return trimmed, {
        "context_limit": context_limit,
        "estimated_tokens": estimate_chat_tokens(trimmed),
        "trimmed_messages": len(chat_messages) - len(trimmed),
    }


def _parse_upstream_context_error(detail: object) -> tuple[int | None, int | None] | None:
    text = str(detail or "")
    if not text:
        return None
    exact = re.search(
        r"request\s*\(\s*(\d+)\s*tokens?\s*\)\s*exceeds\s+the\s+available\s+context\s+size"
        r"\s*\(\s*(\d+)\s*tokens?\s*\)",
        text,
        re.IGNORECASE,
    )
    if exact:
        return int(exact.group(1)), int(exact.group(2))
    if not re.search(
        r"(?:exceeds?|exceeded|too\s+(?:long|small|short)|out\s+of\s+context).{0,80}"
        r"(?:context\s+(?:size|window|length)|n_ctx)"
        r"|(?:context\s+(?:size|window|length)|n_ctx).{0,80}"
        r"(?:exceeds?|exceeded|too\s+(?:long|small|short))",
        text,
        re.IGNORECASE | re.DOTALL,
    ):
        return None
    required_match = re.search(r"(\d+)\s*tokens?", text, re.IGNORECASE)
    limit_match = re.search(
        r"(?:available\s+context\s+size|context\s+(?:size|window|length)|n_ctx)"
        r"[^\d]{0,24}(\d+)",
        text,
        re.IGNORECASE,
    )
    required = int(required_match.group(1)) if required_match else None
    limit = int(limit_match.group(1)) if limit_match else None
    if required is not None and limit is not None and required == limit:
        required = None
    return required, limit


def _chat_context_error_payload(
    *,
    model: str,
    context_limit: int | None,
    required_tokens: int | None,
    reason: str,
    deployment: object = None,
) -> dict:
    fix = (
        "Load a model with a larger context window or increase the server context size; "
        "you can also clear older chat history, remove or shorten attachments, "
        "or send a shorter message."
    )
    if context_limit:
        if reason == "upstream":
            required_text = (
                f" ({required_tokens} tokens required)" if required_tokens else ""
            )
            message = (
                f"The request exceeded the loaded model's {context_limit}-token "
                f"context window{required_text}. {fix}"
            )
        else:
            message = (
                "Even after trimming older chat history, the latest message and system "
                f"prompt need about {required_tokens} tokens, but the loaded model only "
                f"has {context_limit} tokens of context. {fix}"
            )
    else:
        message = f"The request exceeds the loaded model's context window. {fix}"
    payload = {
        "error": message,
        "code": "context_limit_exceeded",
        "model": model or None,
        "context_limit": context_limit,
        "estimated_tokens": required_tokens,
        "fix": fix,
    }
    if deployment is not None:
        payload["deployment"] = deployment
    return payload


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, payload: dict | str, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
        body = payload if isinstance(payload, bytes) else (
            payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        )
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self._send(404, {"error": "not found"}, "application/json")
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        status = 200
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            spec = range_header.split("=", 1)[1].split(",", 1)[0].strip()
            start_s, _, end_s = spec.partition("-")
            try:
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else size - 1
            except ValueError:
                start, end = 0, size - 1
            end = min(end, size - 1)
            if start > end or start < 0:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining:
                chunk = handle.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                remaining -= len(chunk)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        headers = getattr(self, "headers", {})
        client_ip = getattr(self, "client_address", ("127.0.0.1", 0))[0]
        authorized = authorize_route_request(
            HOST,
            AUTH_TOKEN,
            self.path,
            "GET",
            headers.get("Authorization"),
            headers.get("Cookie"),
            client_ip,
            TRUSTED_NETWORKS,
            allow_trusted_networks_for_admin=ALLOW_TRUSTED_LAN_ADMIN,
        )
        if path.startswith("/api/") and path != "/api/auth/session" and not authorized:
            if is_admin_route(self.path, "GET"):
                self._send(401, _auth_required_payload(), "application/json")
            else:
                self._send(401, {"error": "dashboard authorization required"}, "application/json")
            return
        if path == "/login":
            login_authorized = authorize_admin_request(
                HOST,
                AUTH_TOKEN,
                headers.get("Authorization"),
                headers.get("Cookie"),
                client_ip,
                TRUSTED_NETWORKS,
                allow_trusted_networks_for_admin=ALLOW_TRUSTED_LAN_ADMIN,
            )
            if login_authorized:
                self.send_response(302)
                self.send_header("Location", "/")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            self._send(200, """<!doctype html><meta charset='utf-8'><title>Compute Kombinat login</title>
<style>body{font:16px system-ui;max-width:28rem;margin:15vh auto;background:#10140f;color:#f3e7bd;padding:2rem}input,button{font:inherit;padding:.6rem;margin:.4rem 0;width:100%}button{cursor:pointer}.remember{display:flex;align-items:center;gap:.5rem}.remember input{width:auto;margin:0}</style>
<h1>Compute Kombinat</h1><p>Enter the dashboard access token.</p><form id='f'><input id='t' type='password' autocomplete='current-password' required><label class='remember'><input id='r' type='checkbox' checked> Remember this workstation</label><button>Sign in</button></form><p id='e'></p><script>const form=document.getElementById('f'),field=document.getElementById('t'),remember=document.getElementById('r'),error=document.getElementById('e');form.addEventListener('submit',async event=>{event.preventDefault();const response=await fetch('/api/auth/session',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:field.value.trim(),remember:remember.checked})});if(response.ok)location.href='/';else error.textContent='Access denied';});</script>""", "text/html; charset=utf-8")
            return
        if path == "/api/auth/session":
            self._send(
                200,
                {"ok": True, "auth": _auth_status(headers, client_ip)},
                "application/json",
            )
            return
        if path == "/api/v1/workers":
            self._send(200, {"schema_version": 1, "workers": WORKER_REGISTRY.snapshot()}, "application/json")
            return
        if path.startswith("/api/v1/workers/"):
            device_id = urllib.parse.unquote(path.rsplit("/", 1)[-1])
            row = next((item for item in WORKER_REGISTRY.snapshot() if item.get("device_id") == device_id), None)
            if row is None:
                self._send(404, {"error": "worker not found"}, "application/json")
            else:
                self._send(200, row, "application/json")
            return
        if path in ("/", "/index.html"):
            html = (ROOT / "index.html").read_text(encoding="utf-8")
            html = re.sub(r'<img class="emblem"[^>]*>', '<img class="emblem" src="/robot-emblem.png" alt="Compute Kombinat robot emblem">', html, count=1)
            html = html.replace('.emblem{width:62px;height:64px;', '.emblem{width:93px;height:96px;', 1)
            html = html.replace('.emblem{width:39px;height:44px}', '.emblem{width:59px;height:66px}', 1)
            self._send(200, html, "text/html; charset=utf-8")
            return
        if path == "/index.classic.html":
            html = (ROOT / "index.classic.html").read_text(encoding="utf-8")
            html = html.replace("%E2%98%AD", "")
            html = html.replace('<div class="emblem" aria-hidden="true">☭</div>', '<img class="emblem" src="/robot-emblem.png" alt="Compute Kombinat robot emblem">')
            self._send(200, html, "text/html; charset=utf-8")
            return
        if path == "/robot-emblem.svg":
            self._send_file(ROOT / "robot-emblem.svg", "image/svg+xml; charset=utf-8")
            return
        if path == "/robot-emblem.png":
            self._send_file(ROOT / "robot-emblem.png", "image/png")
            return
        if path == "/march.mp3":
            track = music_file()
            if track is None:
                self._send(404, {"error": "not found"}, "application/json")
                return
            self._send_file(track, _AUDIO_TYPES[track.suffix.lower()])
            return
        if path == "/api/state":
            try:
                state = dict(current_state())
                state["backend_info"] = backend_info_payload()
                state["auth"] = _auth_status(headers, client_ip)
                state["deployment_history"] = _history_recent(50)
                self._send(200, state, "application/json")
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"error": str(exc)}, "application/json")
            return
        if path == "/api/models":
            self._send(200, {
                "schema_version": 1,
                "models": _enriched_gguf_models(),
                "download": llama_status().get("download", {}),
                "models_dir": llama_status().get("models_dir"),
            }, "application/json")
            return
        if path == "/api/benchmark/status":
            self._send(200, benchmark_status_payload(), "application/json")
            return
        if path == "/api/benchmark/history":
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
            params = urllib.parse.parse_qs(query)
            try:
                limit = int((params.get("limit") or ["100"])[0])
            except (TypeError, ValueError):
                limit = 100
            self._send(200, benchmark_history_payload(limit), "application/json")
            return
        if path == "/api/deployments/history":
            params = _query_params(self.path)
            try:
                limit = int(params.get("limit", "50") or "50")
            except (TypeError, ValueError):
                limit = 50
            limit = max(1, min(500, limit))
            self._send(
                200,
                {
                    "ok": True,
                    "schema_version": 1,
                    "deployments": _history_recent(limit),
                },
                "application/json",
            )
            return
        if path == "/api/placement/preview":
            params = _query_params(self.path)
            fallback_cache = _cache
            try:
                model_id, mode, ctx, auto = _preview_request_params(
                    {
                        **params,
                        "model": params.get("model"),
                    },
                    fallback_model=str(fallback_cache.get("schedule_model") or ""),
                    fallback_mode=str(fallback_cache.get("schedule_mode") or "fastest"),
                    fallback_ctx=int(fallback_cache.get("schedule_ctx") or 2048),
                    fallback_auto=bool(fallback_cache.get("auto_distribute", True)),
                )
            except ValueError as exc:
                self._send(
                    400,
                    {"ok": False, "available": False, "error": str(exc)},
                    "application/json",
                )
                return
            if not model_id:
                self._send(
                    400,
                    {"ok": False, "available": False, "error": "Choose a model first."},
                    "application/json",
                )
                return
            try:
                preview = _preview_for_state(
                    current_state(),
                    model_id,
                    mode=mode,
                    ctx=ctx,
                    auto_distribute=auto,
                )
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"ok": False, "error": str(exc)}, "application/json")
                return
            self._send(200, preview, "application/json")
            return
        if path == "/api/layers/optimize":
            # GET returns the latest preview; optional query refreshes it.
            params = _query_params(self.path)
            if any(
                key in params
                for key in ("model", "mode", "ctx", "context", "auto_distribute")
            ):
                body: dict = {}
                for key in ("model", "mode", "ctx", "context", "auto_distribute"):
                    if key in params:
                        body[key] = params[key]
                self._with_slot(lambda: self._optimize_layers(body))
            else:
                self._optimize_layers_status()
            return
        self._send(404, {"error": "not found"}, "application/json")

    def _with_slot(self, action) -> None:
        if not try_acquire_work():
            self._send(
                429,
                {"error": "Too many requests in progress."},
                "application/json",
            )
            return
        try:
            action()
        finally:
            release_work()

    def do_POST(self) -> None:  # noqa: N802
        headers = getattr(self, "headers", {})
        if not origin_allowed(headers.get("Origin"), headers.get("Host")):
            self._send(403, {"error": "Cross-origin request refused."}, "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send(400, {"error": "bad content length"}, "application/json")
            return
        if length < 0 or length > MAX_BODY_BYTES:
            self._send(413, {"error": "Request is too large."}, "application/json")
            return
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = parse_json_object(raw)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            self._send(400, {"error": "JSON object required."}, "application/json")
            return
        client_ip = getattr(self, "client_address", ("127.0.0.1", 0))[0]
        authorized = authorize_route_request(
            HOST,
            AUTH_TOKEN,
            self.path,
            "POST",
            headers.get("Authorization"),
            headers.get("Cookie"),
            client_ip,
            TRUSTED_NETWORKS,
            allow_trusted_networks_for_admin=ALLOW_TRUSTED_LAN_ADMIN,
        )
        if self.path == "/api/auth/session":
            supplied = str(data.get("token") or "").strip()
            if authorize_session_issuance(
                HOST,
                AUTH_TOKEN,
                supplied_token=supplied,
                authorization=headers.get("Authorization"),
                cookie_header=headers.get("Cookie"),
            ):
                remember = data.get("remember")
                remember_session = remember is True or (
                    isinstance(remember, str)
                    and remember.strip().lower() in {"1", "true", "yes", "on"}
                )
                ttl_seconds = resolve_session_ttl(remember_session)
                session_id = issue_session(ttl_seconds=ttl_seconds)
                secure_cookie = bool(TLS_CERT and TLS_KEY)
                cookie_header = session_cookie_header(
                    session_id,
                    secure=secure_cookie,
                    max_age=int(ttl_seconds) if remember_session else None,
                )
                self._send(
                    200,
                    {
                        "ok": True,
                        "auth": {
                            "viewer": True,
                            "admin": True,
                            "authenticated": True,
                            "token_configured": bool(str(AUTH_TOKEN or "").strip()),
                            "login_url": "/login",
                            "role": "administrator",
                        },
                    },
                    "application/json",
                    {"Set-Cookie": cookie_header},
                )
            else:
                self._send(401, {"error": "invalid dashboard token"}, "application/json")
            return
        if self.path.startswith("/api/") and not authorized:
            if is_admin_route(self.path, "POST"):
                self._send(401, _auth_required_payload(), "application/json")
            else:
                self._send(401, {"error": "dashboard authorization required"}, "application/json")
            return
        if self.path.startswith("/api/v1/workers/"):
            self._worker_route(data)
            return
        if self.path == "/api/llama/cancel":
            self._send(200, request_job_cancel(), "application/json")
            return
        if self.path == "/api/benchmark/start":
            try:
                payload = benchmark_start_payload(data)
            except benchmark_runner.BenchmarkJobAlreadyRunningError as exc:
                self._send(
                    409,
                    {"ok": False, "error": str(exc), "job_id": exc.job_id},
                    "application/json",
                )
                return
            except benchmark_runner.PlacementVerificationError as exc:
                self._send(
                    422,
                    {"ok": False, "error": str(exc), "reasons": list(exc.reasons)},
                    "application/json",
                )
                return
            except (TypeError, ValueError) as exc:
                self._send(400, {"ok": False, "error": str(exc)}, "application/json")
                return
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"ok": False, "error": str(exc)}, "application/json")
                return
            self._send(202, payload, "application/json")
            return
        if self.path == "/api/benchmark/cancel":
            snapshot = BENCHMARK_RUNNER.cancel()
            state = str(snapshot.get("state") or "idle")
            self._send(
                200,
                {
                    "ok": True,
                    "cancelled": state == "running" or bool(snapshot.get("cancel_requested")),
                    "state": state,
                    "status": state,
                    "message": (
                        "Benchmark cancellation requested."
                        if state == "running" or snapshot.get("cancel_requested")
                        else "No benchmark job is running."
                    ),
                },
                "application/json",
            )
            return
        if self.path == "/api/layers/rebalance":
            self._with_slot(self._rebalance)
            return

        if self.path == "/api/layers/optimize":
            self._with_slot(lambda: self._optimize_layers(data))
            return
        if self.path == "/api/tailnet/scan":
            self._with_slot(self._scan_tailnet)
            return
        if self.path == "/api/extract":
            self._with_slot(lambda: self._extract(data))
            return
        if self.path == "/api/chat":
            self._with_slot(lambda: self._proxy_chat(data))
            return
        if self.path in ("/api/llama/load", "/api/llama/unload", "/api/llama/download", "/api/models/download"):
            self._llama_route(data)
            return
        if self.path not in ("/api/ollama/start", "/api/ollama/load"):
            self._send(404, {"error": "not found"}, "application/json")
            return
        if not try_acquire_work():
            self._send(429, {"error": "Too many requests in progress."}, "application/json")
            return
        with _lock:
            if _job["running"]:
                release_work()
                self._send(409, {"error": "Something is already running.", "job": dict(_job)}, "application/json")
                return
            action = "start" if self.path.endswith("start") else "load"
            model = data.get("model") or ""
            if not isinstance(model, str) or len(model) > 200:
                release_work()
                self._send(400, {"error": "Choose a model first."}, "application/json")
                return
            CANCEL_LOAD.clear()
            _job.update(
                running=True,
                action=action,
                ok=None,
                message="Working…",
                model=model,
                stage=load_lifecycle.STAGE_QUEUED,
                started_at=time.time(),
                finished_at=None,
                cancel_requested=False,
                cancelled=False,
                hint=None,
                failure=None,
            )

        def _run() -> None:
            try:
                run_job(action, model)
            finally:
                release_work()

        threading.Thread(target=_run, daemon=True).start()
        self._send(202, {"ok": True, "message": "Started."}, "application/json")

    def _worker_route(self, data: dict) -> None:
        """Handle worker lifecycle and telemetry without changing inference membership."""
        path = self.path.split("?", 1)[0]
        parts = path.split("/")
        device_id = urllib.parse.unquote(parts[4]) if len(parts) > 4 else ""
        try:
            if path == "/api/v1/workers/register":
                row = WORKER_REGISTRY.register(data)
                self._send(201, row, "application/json")
                return
            token = str(data.get("registration_token") or "")
            if not device_id:
                self._send(400, {"error": "worker id is required"}, "application/json")
                return
            if path.endswith("/heartbeat"):
                row = WORKER_REGISTRY.heartbeat(device_id, token=token, observed_at=data.get("observed_at"), state=str(data.get("state") or "ready"))
            elif path.endswith("/metrics"):
                row = WORKER_REGISTRY.metrics(device_id, data.get("metrics") or {}, token=token, observed_at=data.get("observed_at"))
            elif path.endswith("/unregister"):
                row = WORKER_REGISTRY.unregister(device_id, token=token)
            else:
                self._send(404, {"error": "worker route not found"}, "application/json")
                return
            self._send(200, row, "application/json")
        except PermissionError as exc:
            self._send(401, {"error": str(exc)}, "application/json")
        except KeyError:
            self._send(404, {"error": "worker not found"}, "application/json")
        except (TypeError, ValueError) as exc:
            self._send(400, {"error": str(exc)}, "application/json")

    def _llama_route(self, data: dict) -> None:
        if not try_acquire_work():
            self._send(429, {"error": "Too many requests in progress."}, "application/json")
            return
        path = self.path
        if path in ("/api/llama/download", "/api/models/download"):
            model_id = data.get("model") or ""
            if not isinstance(model_id, str) or not model_id:
                release_work()
                self._send(400, {"error": "Choose a model first."}, "application/json")
                return
            try:
                start_llama_download(model_id)
            except (RuntimeError, ValueError) as exc:
                release_work()
                self._send(409, {"error": str(exc)}, "application/json")
                return
            except Exception:  # noqa: BLE001
                release_work()
                self._send(500, {"error": "Unable to start model download."}, "application/json")
                return
            release_work()
            self._send(202, {"ok": True, "message": "Download started."}, "application/json")
            return
        with _lock:
            if _job["running"]:
                release_work()
                self._send(
                    409,
                    {
                        "error": "Something is already running.",
                        "job": dict(_job),
                        "request_id": _job.get("request_id"),
                    },
                    "application/json",
                )
                return
        request_id = _request_id_from_body(data)
        preview: dict | None = None
        effective_mode: str | None = None
        auto_distribute: bool | None = None
        try:
            if path == "/api/llama/load":
                model, ctx, schedule_mode = llama_load_body(data)
                if ctx < 64 or ctx > 131072:
                    raise ValueError("Context must be between 64 and 131072.")
                profile_name = llama_load_profile(data)
                action = "llama_load"
                with _lock:
                    effective_mode = normalize_schedule_mode(
                        schedule_mode
                        if schedule_mode is not None
                        else _cache.get("schedule_mode")
                    )
                    raw_auto = data.get("auto_distribute")
                    auto_distribute = (
                        _parse_bool_flag(
                            raw_auto,
                            bool(_cache.get("auto_distribute", True)),
                        )
                        if raw_auto is not None
                        else bool(_cache.get("auto_distribute", True))
                    )
                preview = _preview_for_state(
                    current_state(),
                    model,
                    mode=effective_mode,
                    ctx=ctx,
                    auto_distribute=auto_distribute,
                )
                if not preview.get("ok"):
                    capacity = (
                        preview.get("capacity")
                        if isinstance(preview.get("capacity"), Mapping)
                        else {}
                    )
                    error = (
                        preview.get("error")
                        or capacity.get("message")
                        or "Deployment rejected by placement or memory admission."
                    )
                    capacity_message = str(capacity.get("message") or "").strip()
                    if capacity_message and capacity_message not in error:
                        error = f"{error} · {capacity_message}"
                    release_work()
                    self._send(
                        422,
                        {
                            "ok": False,
                            "error": error,
                            "request_id": request_id,
                            "capacity": capacity,
                            "placement_preview": preview,
                        },
                        "application/json",
                    )
                    return
                expected = data.get("expected_preview_fingerprint")
                if expected is not None and not isinstance(expected, str):
                    raise ValueError("expected_preview_fingerprint must be a string.")
                expected = str(expected or "").strip()
                if expected and expected != str(preview.get("fingerprint") or ""):
                    release_work()
                    self._send(
                        409,
                        {
                            "ok": False,
                            "error": "Placement preview is stale; review the refreshed plan and deploy again.",
                            "preview_stale": True,
                            "request_id": request_id,
                            "expected_fingerprint": expected,
                            "current_fingerprint": preview.get("fingerprint"),
                            "capacity": preview.get("capacity"),
                            "placement_preview": preview,
                        },
                        "application/json",
                    )
                    return
            else:
                model, ctx, schedule_mode = "", 2048, None
                profile_name = None
                action = "llama_unload"
        except ValueError as exc:
            release_work()
            self._send(400, {"error": str(exc)}, "application/json")
            return
        except Exception as exc:  # noqa: BLE001
            release_work()
            self._send(500, {"ok": False, "error": str(exc)}, "application/json")
            return
        with _lock:
            CANCEL_LOAD.clear()
            _job.update(
                running=True,
                action=action,
                ok=None,
                message="Working…",
                model=model,
                stage=load_lifecycle.STAGE_QUEUED,
                started_at=time.time(),
                finished_at=None,
                request_id=request_id,
                cancel_requested=False,
                cancelled=False,
                hint=None,
                failure=None,
            )
            if action == "llama_load":
                _cache["schedule_model"] = model
                _cache["schedule_mode"] = effective_mode
                _cache["schedule_ctx"] = ctx
                _cache["auto_distribute"] = auto_distribute
                if isinstance(preview, Mapping) and isinstance(preview.get("plan"), dict):
                    _cache["schedule_plan"] = preview["plan"]
                else:
                    _cache["schedule_plan"] = None
        _history_start(
            request_id,
            model=model or "unload",
            mode=effective_mode,
            ctx=ctx if action == "llama_load" else None,
            fingerprint=(
                preview.get("fingerprint")
                if isinstance(preview, Mapping) and preview.get("fingerprint")
                else None
            ),
        )

        def _run() -> None:
            try:
                run_job(
                    action,
                    model,
                    ctx,
                    schedule_mode=schedule_mode,
                    profile_name=profile_name,
                    request_id=request_id,
                )
            finally:
                release_work()

        threading.Thread(target=_run, daemon=True).start()
        self._send(
            202,
            {
                "ok": True,
                "message": "Started.",
                "request_id": request_id,
                "job": dict(_job),
            },
            "application/json",
        )

    def _scan_tailnet(self) -> None:
        try:
            self._scan_tailnet_body()
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")

    def _scan_tailnet_body(self) -> None:
        found = discover_extra_workers()
        with _lock:
            _cache["extra"] = found["added"]
            _cache["scanned_ips"] = [peer["ip"] for peer in found["others"]]
            _cache["endpoints"] = merge_rpc_endpoints(found["added"])
        devices = refresh_rpc(force=True) if found["added"] else []
        message = scan_message(found["others"], found["added"], devices)
        with _lock:
            _cache["scan_message"] = message
        try:
            with _state_lock:
                state = build_state()
                _cache["state"] = state
                _cache["state_at"] = time.time()
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")
            return
        self._send(
            200,
            {
                "ok": True,
                "added": [
                    {"name": row["name"], "port": row["port"]}
                    for row in found["added"]
                ],
                "devices": len(devices),
                "message": message,
                "note": state.get("layer_note") or "",
            },
            "application/json",
        )

    def _rebalance(self) -> None:
        devices = refresh_rpc(force=True, scope="core")
        if not devices:
            self._send(502, {"error": "No RPC device answered."}, "application/json")
            return
        try:
            with _state_lock:
                state = build_state(refresh_scope="core")
                _cache["state"] = state
                _cache["state_at"] = time.time()
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")
            return
        self._send(
            200,
            {
                "ok": True,
                "devices": len(devices),
                "note": state.get("layer_note") or "",
            },
            "application/json",
        )

    def _optimize_layers_status(self) -> None:
        """Return the cached schedule preview from the latest state."""
        try:
            state = current_state()
            preview = state.get("placement_preview")
            if not isinstance(preview, Mapping) and state.get("schedule_model"):
                preview = _preview_for_state(
                    state,
                    str(state.get("schedule_model") or ""),
                    mode=str(state.get("schedule_mode") or "fastest"),
                    ctx=int(state.get("schedule_ctx") or 2048),
                    auto_distribute=bool(state.get("auto_distribute", True)),
                )
            self._send(
                200,
                _preview_compat_payload(preview, state),
                "application/json",
            )
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")

    def _optimize_layers(self, data: dict) -> None:
        """Preview Adaptive Layer Scheduler placement without loading a model."""
        try:
            body = data if isinstance(data, dict) else {}
            raw_model = body.get("model")
            if raw_model is not None and not isinstance(raw_model, str):
                self._send(400, {"error": "model must be a string."}, "application/json")
                return
            with _lock:
                fallback_model = str(_cache.get("schedule_model") or "")
                fallback_mode = str(_cache.get("schedule_mode") or "fastest")
                fallback_ctx = int(_cache.get("schedule_ctx") or 2048)
                fallback_auto = bool(_cache.get("auto_distribute", True))
            model_id, mode, ctx, auto = _preview_request_params(
                body,
                fallback_model=fallback_model,
                fallback_mode=fallback_mode,
                fallback_ctx=fallback_ctx,
                fallback_auto=fallback_auto,
            )
            if not model_id:
                self._send(400, {"error": "Choose a model first."}, "application/json")
                return
            if ctx < 64 or ctx > 131072:
                self._send(
                    400,
                    {"error": "Context must be between 64 and 131072."},
                    "application/json",
                )
                return
            with _lock:
                _cache["schedule_mode"] = mode
                _cache["schedule_model"] = model_id
                _cache["schedule_ctx"] = ctx
                _cache["auto_distribute"] = auto
                _cache["schedule_plan"] = None
            refresh_rpc(force=True, scope="core")
            with _state_lock:
                state = build_state(refresh_scope="core")
                _cache["state"] = state
                _cache["state_at"] = time.time()
                _cache["state_refresh_error"] = None
            preview = state.get("placement_preview")
            if not isinstance(preview, Mapping):
                preview = _preview_for_state(
                    state,
                    model_id,
                    mode=mode,
                    ctx=ctx,
                    auto_distribute=auto,
                )
            plan = preview.get("plan") if isinstance(preview, Mapping) else None
            with _lock:
                if isinstance(plan, dict):
                    _cache["schedule_plan"] = plan
            self._send(
                200,
                _preview_compat_payload(preview, state),
                "application/json",
            )
        except ValueError as exc:
            self._send(400, {"error": str(exc)}, "application/json")
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")

    def _extract(self, data: dict) -> None:
        name = data.get("name") or "file"
        raw = data.get("data") or ""
        if not isinstance(name, str) or not name or len(name) > 255:
            self._send(400, {"error": "Attach a file first."}, "application/json")
            return
        if not isinstance(raw, str) or not raw:
            self._send(400, {"error": "Attach a file first."}, "application/json")
            return
        try:
            decoded = base64.b64decode(raw, validate=True)
            text = extract_attachment(name, decoded)
        except Exception as exc:  # noqa: BLE001
            self._send(400, {"error": str(exc)}, "application/json")
            return
        self._send(200, {"text": text}, "application/json")

    def _dated_messages(self, messages: list) -> list:
        today = datetime.now().strftime("%A, %d %B %Y")
        note = (
            f"Today's date is {today}. "
            "A date before today is in the past. A date after today is in the future."
        )
        last_user = -1
        for index, msg in enumerate(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                last_user = index
        dated = []
        for index, msg in enumerate(messages):
            if index != last_user or not isinstance(msg, dict):
                dated.append(msg)
                continue
            item = dict(msg)
            item["content"] = note + "\n\n" + str(item.get("content") or "")
            dated.append(item)
        return dated

    def _proxy_chat(self, data: dict) -> None:
        model = data.get("model") or ""
        messages = data.get("messages")
        if not isinstance(model, str) or not model or len(model) > 200:
            self._send(400, {"error": "Choose a loaded model and send a message."}, "application/json")
            return
        try:
            validate_chat_messages(messages)
        except ValueError as exc:
            self._send(400, {"error": str(exc)}, "application/json")
            return
        backend = (data.get("backend") or "").strip().lower()
        use_ollama = backend == "ollama" or data.get("use_ollama") is True
        if use_ollama:
            self._proxy_chat_ollama(model, messages)
            return
        self._proxy_chat_llama(model, messages)

    def _proxy_chat_ollama(self, model: str, messages: list) -> None:
        dated = self._dated_messages(messages)
        payload = json.dumps(
            {
                "model": model,
                "messages": dated,
                "stream": True,
                "keep_alive": "30m",
                "think": False,
            }
        ).encode()
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            upstream = urllib.request.urlopen(req, timeout=600)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode(errors="replace")
            try:
                detail = json.loads(raw).get("error", raw)
            except json.JSONDecodeError:
                detail = raw
            if isinstance(detail, dict):
                detail = detail.get("message") or json.dumps(detail)
            context_error = _parse_upstream_context_error(detail)
            if context_error is not None:
                required_tokens, upstream_limit = context_error
                self._send(
                    400,
                    _chat_context_error_payload(
                        model=model,
                        context_limit=upstream_limit,
                        required_tokens=required_tokens,
                        reason="upstream",
                    ),
                    "application/json",
                )
                return
            self._send(exc.code, {"error": detail or f"Ollama returned {exc.code}"}, "application/json")
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._send(502, {"error": str(exc)}, "application/json")
            return
        self._stream_upstream(upstream, transform=None)

    def _proxy_chat_llama(self, model: str, messages: list) -> None:
        status = llama_status()
        if not status.get("ready") or not status.get("healthy"):
            dep = status.get("deployment") if isinstance(status.get("deployment"), dict) else {}
            dep_state = str(dep.get("state") or "").upper()
            detail = dep.get("last_error") or "Distributed llama-server is not ready."
            recovery_result = None
            if dep_state in {"DEGRADED", "FAILED"}:
                endpoint = quarantined_worker_endpoint()
                if endpoint:
                    try:
                        recovery_result = recover_worker_loss(
                            failed_endpoint=endpoint,
                            loss_phase=LOSS_MID_GENERATION,
                            conversation_messages=messages,
                        )
                    except Exception as exc:  # noqa: BLE001 - preserve the HTTP error path
                        recovery_result = {"ok": False, "reason": str(exc)}
                        note_inference_failure(detail)
                else:
                    note_inference_failure(detail)
            self._send(
                503,
                {
                    "error": (
                        f"{detail} POST /api/llama/load to redeploy. "
                        "Ollama fallback is disabled for cluster inference."
                    ),
                    "deployment": dep,
                    "recovery": recovery_result,
                },
                "application/json",
            )
            return
        dep = status.get("deployment") if isinstance(status.get("deployment"), dict) else {}
        if str(dep.get("state") or "").upper() == "FAILED" or dep.get("circuit_open"):
            recovery_result = None
            endpoint = quarantined_worker_endpoint()
            if endpoint:
                try:
                    recovery_result = recover_worker_loss(
                        failed_endpoint=endpoint,
                        loss_phase=LOSS_MID_GENERATION,
                        conversation_messages=messages,
                    )
                except Exception as exc:  # noqa: BLE001 - preserve the HTTP error path
                    recovery_result = {"ok": False, "reason": str(exc)}
            self._send(
                503,
                {
                    "error": dep.get("last_error") or "llama deployment circuit open.",
                    "deployment": dep,
                    "restart": status.get("restart"),
                    "recovery": recovery_result,
                },
                "application/json",
            )
            return
        dated = self._dated_messages(messages)
        chat_messages = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in dated
            if isinstance(msg, dict) and msg.get("role") in {"system", "user", "assistant"}
        ]
        info = status.get("model_info") if isinstance(status.get("model_info"), dict) else {}
        served = (
            status.get("model")
            if isinstance(status.get("model"), str) and status.get("model")
            else None
        ) or info.get("name") or info.get("path") or model
        context_limit = _llama_effective_context(status)
        try:
            upstream_messages, _budget = fit_chat_messages_to_context(
                chat_messages,
                context_limit,
                model=str(served or model),
            )
        except ChatContextError as exc:
            self._send(
                400,
                _chat_context_error_payload(
                    model=str(served or model),
                    context_limit=exc.context_limit,
                    required_tokens=exc.required_tokens,
                    reason="preflight",
                    deployment=status.get("deployment"),
                ),
                "application/json",
            )
            return

        def recover_request_failure(
            detail: str,
            partial_text: str = "",
        ) -> dict | None:
            endpoint = quarantined_worker_endpoint()
            if not endpoint:
                note_inference_failure(detail)
                return None
            try:
                return recover_worker_loss(
                    failed_endpoint=endpoint,
                    loss_phase=LOSS_MID_GENERATION,
                    generation_active=True,
                    conversation_messages=chat_messages,
                    partial_assistant_text=partial_text or None,
                )
            except Exception as exc:  # noqa: BLE001 - return a useful failed recovery status
                note_inference_failure(detail)
                return {"ok": False, "reason": str(exc), "failed_endpoint": endpoint}

        payload = json.dumps(
            {
                "model": served,
                "messages": upstream_messages,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        ).encode()
        req = urllib.request.Request(
            f"{llama_base_url()}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            upstream = urllib.request.urlopen(req, timeout=600)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode(errors="replace")
            try:
                detail = json.loads(raw).get("error", raw)
                if isinstance(detail, dict):
                    detail = detail.get("message") or json.dumps(detail)
            except json.JSONDecodeError:
                detail = raw
            context_error = _parse_upstream_context_error(detail)
            if context_error is not None:
                required_tokens, upstream_limit = context_error
                self._send(
                    400,
                    _chat_context_error_payload(
                        model=str(served or model),
                        context_limit=upstream_limit or context_limit,
                        required_tokens=required_tokens
                        or estimate_chat_tokens(upstream_messages),
                        reason="upstream",
                        deployment=llama_status().get("deployment"),
                    ),
                    "application/json",
                )
                return
            recovery_result = recover_request_failure(str(detail or exc.code))
            self._send(
                exc.code,
                {
                    "error": detail or f"llama-server returned {exc.code}",
                    "deployment": llama_status().get("deployment"),
                    "recovery": recovery_result,
                },
                "application/json",
            )
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            recovery_result = recover_request_failure(str(exc))
            self._send(
                502,
                {
                    "error": f"llama-server unreachable at {llama_base_url()}: {exc}",
                    "deployment": llama_status().get("deployment"),
                    "recovery": recovery_result,
                },
                "application/json",
            )
            return

        def on_stream_error(detail: str, partial_text: str = "") -> dict | None:
            return recover_request_failure(detail, partial_text)

        self._stream_upstream(
            upstream,
            transform=openai_sse_to_ndjson_lines,
            on_stream_error=on_stream_error,
        )

    def _stream_upstream(self, upstream, transform, on_stream_error=None) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        stream_ctx = (
            inference_session()
            if transform is not None and on_stream_error
            else contextlib.nullcontext()
        )
        partial_text: list[str] = []
        try:
            with stream_ctx:
                if transform is None:
                    while True:
                        chunk = upstream.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    return

                def chunk_iter():
                    while True:
                        block = upstream.read(4096)
                        if not block:
                            break
                        yield block

                for line in transform(chunk_iter()):
                    try:
                        chunk = json.loads(line.decode("utf-8"))
                        text = (chunk.get("message") or {}).get("content")
                        if isinstance(text, str):
                            partial_text.append(text)
                    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                        pass
                    self.wfile.write(line)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        except OSError as exc:
            if on_stream_error:
                try:
                    recovery = on_stream_error(str(exc), "".join(partial_text))
                except TypeError:
                    recovery = on_stream_error(str(exc))
                if isinstance(recovery, dict):
                    try:
                        payload = json.dumps(
                            {
                                "error": "generation interrupted",
                                "recovery": recovery,
                                "conversation_handoff": recovery.get("conversation_handoff"),
                            }
                        ).encode("utf-8") + b"\n"
                        self.wfile.write(payload)
                        self.wfile.flush()
                    except OSError:
                        pass
        finally:
            try:
                upstream.close()
            except OSError:
                pass


def main() -> None:
    validate_bind_configuration(HOST, AUTH_TOKEN)
    validate_tls_configuration(HOST, TLS_CERT, TLS_KEY)
    try:
        DEPLOYMENT_HISTORY.mark_interrupted()
    except Exception:  # noqa: BLE001 - history cleanup must not block startup
        pass
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    scheme = "http"
    if TLS_CERT and TLS_KEY:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=TLS_CERT, keyfile=TLS_KEY)
        httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
        scheme = "https"
    print(f"Cluster dashboard at {scheme}://{HOST}:{PORT}", flush=True)
    if AUTOLOAD_MODEL:
        def autoload() -> None:
            time.sleep(max(0.0, AUTOLOAD_DELAY))
            print(f"Autoloading model {AUTOLOAD_MODEL}", flush=True)
            CANCEL_LOAD.clear()
            run_job("llama_load", AUTOLOAD_MODEL, AUTOLOAD_CONTEXT, schedule_mode=AUTOLOAD_MODE)
        threading.Thread(target=autoload, daemon=True, name="compute-kombinat-autoload").start()
    httpd.serve_forever()


if __name__ == "__main__":
    main()
