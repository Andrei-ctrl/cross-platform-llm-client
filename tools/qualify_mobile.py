#!/usr/bin/env python3
"""Stage D: one-phone mobile qualification and controlled-join harness.

Dry-run by default. Live joining requires a complete operator JSON config,
an explicitly selected module:factory adapter, and separate live/configuration
opt-ins. No device is auto-selected or automatically rejoined.

Report template: D:\\models\\diagnostics\\qualify_<device>_<stamp>.md
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, TextIO

# Coordinator llama.cpp b13501 ggml RPC wire protocol. Mobile worker binaries
# currently package RPC 7.0.0, so HELLO handshakes fail until the Android/iOS
# runtime is rebuilt and requalified; phones remain candidate-only until then.
EXPECTED_RPC_PROTOCOL = "12.0.0"

# Defaults from D:\models\diagnostics\mobile_rpc_report.md (S23 READY session).
DEFAULT_PHONE_HOST = "100.87.95.74"
DEFAULT_PHONE_PORT = 50052
DEFAULT_CORE_RPC = "127.0.0.1:50052,100.119.147.60:50053"
DEFAULT_LLAMA_CLI = (
    r"C:\Users\andru\llama-b13501-win-cuda\llama-cli.exe"
    if os.name == "nt"
    else "/opt/compute-kombinat/bin/llama-cli"
)
DEFAULT_REPORT_DIR = Path(
    os.environ.get(
        "COMPUTE_KOMBINAT_DIAGNOSTICS_DIR",
        str(Path(os.environ.get("MODELS_DIR", r"D:\models")) / "diagnostics")
        if os.name == "nt"
        else "audit_current",
    )
)
DEFAULT_START_LAYERS = 1
DEFAULT_LAYERS_STEP = 1
DEFAULT_MAX_LAYERS = 4
MAX_LIVE_JOIN_LAYERS = 4

GATE_ORDER = (
    "individual_discovery",
    "joint_discovery_with_core",
    "rpc_protocol_compatibility",
    "controlled_join",
    "layer_assignment_confirmed",
    "short",
    "long",
    "sustained_30m",
    "screen_off_note",
    "disconnect_recovery_hook",
    "thermal_note",
)

GATE_LABELS = {
    "individual_discovery": "Individual discovery",
    "joint_discovery_with_core": "Joint discovery with core",
    "rpc_protocol_compatibility": "RPC protocol compatibility",
    "controlled_join": "Controlled live join",
    "layer_assignment_confirmed": "Layer assignment confirmed",
    "short": "Short",
    "long": "Long",
    "sustained_30m": "Sustained 30m flag",
    "screen_off_note": "Screen-off note",
    "disconnect_recovery_hook": "Disconnect recovery hook",
    "thermal_note": "Thermal note",
}


@dataclass
class GateResult:
    id: str
    label: str
    status: str  # pass | fail | skip | note | planned
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def checkbox(self) -> str:
        mark = {
            "pass": "x",
            "fail": " ",
            "skip": " ",
            "note": "~",
            "planned": " ",
        }.get(self.status, " ")
        return f"- [{mark}] **{self.label}** — `{self.status}` — {self.detail}"


@dataclass
class QualifyConfig:
    phone_host: str = DEFAULT_PHONE_HOST
    phone_port: int = DEFAULT_PHONE_PORT
    core_rpc: str = DEFAULT_CORE_RPC
    llama_cli: str = DEFAULT_LLAMA_CLI
    dry_run: bool = True
    probe: bool = False  # live TCP / list-devices only; never join load
    start_layers: int = DEFAULT_START_LAYERS
    layers_step: int = DEFAULT_LAYERS_STEP
    max_layers: int = DEFAULT_MAX_LAYERS
    report_dir: Path = DEFAULT_REPORT_DIR
    list_timeout_s: float = 45.0
    tcp_timeout_s: float = 3.0
    device_label: str = "Galaxy S23"
    device_id: str | None = None
    join_load: bool = False
    allow_live_join: bool = False
    allow_configuration_changes: bool = False
    expected_model_id: str | None = None
    expected_configuration_id: str | None = None
    temperature_limit_c: float | None = None
    expected_rpc_protocol: str = EXPECTED_RPC_PROTOCOL
    worker_protocol: str | None = None
    worker_registration_path: Path | None = None
    handshake_log_path: Path | None = None

    @property
    def phone_endpoint(self) -> str:
        host = f"[{self.phone_host}]" if ":" in self.phone_host else self.phone_host
        return f"{host}:{self.phone_port}"

    @property
    def joint_rpc(self) -> str:
        core = self.core_rpc.strip().rstrip(",")
        return f"{core},{self.phone_endpoint}" if core else self.phone_endpoint


@dataclass
class CapacitySpeedAssessment:
    """Whether the phone adds capacity vs interactive speed."""

    phone_free_mib: float | None = None
    core_free_mib: float | None = None
    capacity_delta_mib: float | None = None
    core_decode_tok_s: float | None = None
    with_phone_decode_tok_s: float | None = None
    speed_delta_tok_s: float | None = None
    adds_capacity: bool | None = None
    adds_speed: bool | None = None
    verdict: str = "unknown"  # capacity | speed | both | neither | unknown
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ProbeFn = Callable[[str, float], dict[str, Any]]
TcpFn = Callable[[str, int, float], bool]


@dataclass
class JoinAdapter:
    """Operator-supplied launch/restore operations for exactly one selected phone."""

    configuration_id: str
    health_fn: Callable[[], dict[str, Any]]
    launch_fn: Callable[[int], Any]
    placement_fn: Callable[[], dict[str, int] | None]
    recovery_fn: Callable[[str], Any]
    rollback_fn: Callable[[], Any]
    model_id: str | None = None
    device_id: str | None = None
    phone_endpoint: str | None = None
    core_endpoints: tuple[str, ...] = ()
    temperature_fn: Callable[[], dict[str, Any]] | None = None
    screen_off_fn: Callable[[], dict[str, Any]] | None = None


@dataclass(frozen=True)
class MobileOperatorConfig:
    """Explicit hardware, model, layer and evidence values for a live run."""

    model_id: str
    device_label: str
    device_id: str
    phone_endpoint: str
    core_endpoints: tuple[str, ...]
    configuration_id: str
    start_layers: int
    layers_step: int
    max_layers: int
    temperature_limit_c: float

    @property
    def core_rpc(self) -> str:
        return ",".join(self.core_endpoints)


def load_mobile_operator_config(path: Path) -> MobileOperatorConfig:
    """Load a complete operator-supplied live configuration; never fill hardware values."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read mobile operator config {path}: {exc}") from exc
    required = {
        "schema_version",
        "model_id",
        "device_label",
        "device_id",
        "phone_endpoint",
        "core_endpoints",
        "configuration_id",
        "start_layers",
        "layers_step",
        "max_layers",
        "temperature_limit_c",
    }
    if not isinstance(payload, dict):
        raise ValueError("mobile operator config must be a JSON object")
    missing = sorted(required.difference(payload))
    extra = sorted(set(payload).difference(required))
    if missing or extra:
        reasons = []
        if missing:
            reasons.append("missing fields: " + ", ".join(missing))
        if extra:
            reasons.append("unsupported fields: " + ", ".join(extra))
        raise ValueError("invalid mobile operator config: " + "; ".join(reasons))
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("mobile operator config schema_version must be 1")
    for field_name in ("model_id", "device_label", "device_id", "phone_endpoint", "configuration_id"):
        if not isinstance(payload[field_name], str) or not payload[field_name].strip():
            raise ValueError(f"mobile operator config requires a non-empty {field_name}")
    phone_endpoint = payload["phone_endpoint"].strip()
    _split_endpoint(phone_endpoint, "phone_endpoint")
    core = payload["core_endpoints"]
    if not isinstance(core, list) or not core or any(
        not isinstance(endpoint, str) or not endpoint.strip() for endpoint in core
    ):
        raise ValueError("core_endpoints must be a non-empty list of explicit endpoints")
    core_endpoints = tuple(endpoint.strip() for endpoint in core)
    if len(set(core_endpoints)) != len(core_endpoints):
        raise ValueError("core_endpoints contains duplicate endpoints")
    for endpoint in core_endpoints:
        _split_endpoint(endpoint, "core_endpoints entry")
    if phone_endpoint in core_endpoints:
        raise ValueError("the selected phone endpoint must not also be a core endpoint")
    layers = []
    for field_name in ("start_layers", "layers_step", "max_layers"):
        value = payload[field_name]
        if type(value) is not int:
            raise ValueError(f"{field_name} must be an integer")
        layers.append(value)
    start_layers, layers_step, max_layers = layers
    if start_layers < 1 or layers_step < 1 or not start_layers <= max_layers <= MAX_LIVE_JOIN_LAYERS:
        raise ValueError(f"layer ramp must be explicit and stay within 1-{MAX_LIVE_JOIN_LAYERS} layers")
    temperature_limit = _finite_nonnegative_number(payload["temperature_limit_c"])
    if temperature_limit is None or temperature_limit <= 0:
        raise ValueError("temperature_limit_c must be an explicit positive finite value")
    return MobileOperatorConfig(
        model_id=payload["model_id"].strip(),
        device_label=payload["device_label"].strip(),
        device_id=payload["device_id"].strip(),
        phone_endpoint=phone_endpoint,
        core_endpoints=core_endpoints,
        configuration_id=payload["configuration_id"].strip(),
        start_layers=start_layers,
        layers_step=layers_step,
        max_layers=max_layers,
        temperature_limit_c=temperature_limit,
    )


def _split_endpoint(endpoint: str, field_name: str = "endpoint") -> tuple[str, int]:
    """Parse an explicit host:port endpoint, including bracketed IPv6 literals."""
    host: str
    port_text: str
    if endpoint.startswith("["):
        closing = endpoint.find("]")
        if closing < 0 or endpoint[closing + 1 : closing + 2] != ":":
            raise ValueError(f"{field_name} must be an explicit host:port endpoint")
        host = endpoint[1:closing]
        port_text = endpoint[closing + 2 :]
    else:
        host, separator, port_text = endpoint.rpartition(":")
        if not separator:
            raise ValueError(f"{field_name} must be an explicit host:port endpoint")
    try:
        port = int(port_text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} port must be an integer") from exc
    if not host or not 1 <= port <= 65535:
        raise ValueError(f"{field_name} must contain a host and port in 1-65535")
    return host, port


def load_join_adapter(spec: str, operator_config: MobileOperatorConfig) -> JoinAdapter:
    """Load an explicitly selected `module:factory` deployment adapter."""
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("mobile adapter must be specified as module:factory")
    factory = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(factory):
        raise ValueError(f"mobile adapter factory {spec!r} is not callable")
    adapter = factory(operator_config)
    if not isinstance(adapter, JoinAdapter):
        raise ValueError("mobile adapter factory must return a JoinAdapter")
    expected = {
        "configuration_id": operator_config.configuration_id,
        "model_id": operator_config.model_id,
        "device_id": operator_config.device_id,
        "phone_endpoint": operator_config.phone_endpoint,
        "core_endpoints": operator_config.core_endpoints,
    }
    mismatches = [
        name for name, value in expected.items()
        if getattr(adapter, name) != value
    ]
    if mismatches:
        raise ValueError(
            "mobile adapter identity does not match operator config: "
            + ", ".join(mismatches)
        )
    callbacks = (
        adapter.health_fn,
        adapter.launch_fn,
        adapter.placement_fn,
        adapter.recovery_fn,
        adapter.rollback_fn,
        adapter.temperature_fn,
        adapter.screen_off_fn,
    )
    if any(not callable(callback) for callback in callbacks):
        raise ValueError(
            "mobile adapter must provide health, launch, placement, recovery, rollback, "
            "temperature, and screen-off callbacks"
        )
    return adapter


def _finite_nonnegative_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number < 0 or number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _valid_core_baseline(
    devices: list[dict[str, Any]], required_endpoints: set[str]
) -> float | None:
    """Return a measured baseline only when every required core reports free RAM."""
    by_endpoint = {
        str(device.get("endpoint")): _finite_nonnegative_number(device.get("free_mib"))
        for device in devices
        if device.get("endpoint")
    }
    if not required_endpoints or not required_endpoints.issubset(by_endpoint):
        return None
    values = [by_endpoint[endpoint] for endpoint in required_endpoints]
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def _configured_core_endpoints(core_rpc: str) -> set[str]:
    return {
        endpoint.strip()
        for endpoint in core_rpc.split(",")
        if endpoint.strip()
    }


def _health_identity(
    health: Any, expected_model_id: str, expected_configuration_id: str
) -> tuple[bool, tuple[str, str, str] | None, str]:
    if not isinstance(health, dict):
        return False, None, "adapter returned no coordinator health object"
    coordinator_id = health.get("coordinator_id")
    model_id = health.get("model_id")
    configuration_id = health.get("configuration_id")
    if health.get("healthy") is not True:
        return False, None, "coordinator is not reported healthy"
    if not isinstance(coordinator_id, str) or not coordinator_id.strip():
        return False, None, "coordinator identity is missing"
    if not isinstance(model_id, str) or not model_id.strip():
        return False, None, "model identity is missing"
    if model_id != expected_model_id:
        return False, None, f"model identity mismatch: expected {expected_model_id!r}, got {model_id!r}"
    if configuration_id != expected_configuration_id:
        return False, None, (
            "launch configuration identity mismatch: "
            f"expected {expected_configuration_id!r}, got {configuration_id!r}"
        )
    return True, (coordinator_id, model_id, configuration_id), "healthy identity verified"


def _console_print(
    *values: object,
    sep: str = " ",
    end: str = "\n",
    file: TextIO | None = None,
) -> None:
    """Write CLI text safely when the console code page cannot encode it."""
    stream = sys.stdout if file is None else file
    encoding = getattr(stream, "encoding", None) or "utf-8"
    text = sep.join(str(value) for value in values) + end
    stream.write(text.encode(encoding, errors="backslashreplace").decode(encoding))


def layer_allocation_plan(
    start: int,
    step: int,
    maximum: int,
) -> list[int]:
    """Ascending layer counts for gradual qualification (small → larger)."""
    if start < 1:
        raise ValueError("start_layers must be >= 1")
    if step < 1:
        raise ValueError("layers_step must be >= 1")
    if maximum < start:
        raise ValueError("max_layers must be >= start_layers")
    values: list[int] = []
    n = start
    while n <= maximum:
        values.append(n)
        n += step
    return values


def assess_capacity_vs_speed(
    phone_free_mib: float | None,
    core_free_mib: float | None = None,
    core_decode_tok_s: float | None = None,
    with_phone_decode_tok_s: float | None = None,
    capacity_threshold_mib: float = 256.0,
    speed_epsilon_tok_s: float = 0.05,
) -> CapacitySpeedAssessment:
    """Classify phone contribution: capacity, speed, both, neither, or unknown."""
    out = CapacitySpeedAssessment(
        phone_free_mib=phone_free_mib,
        core_free_mib=core_free_mib,
        core_decode_tok_s=core_decode_tok_s,
        with_phone_decode_tok_s=with_phone_decode_tok_s,
    )
    if phone_free_mib is not None:
        if core_free_mib is not None:
            out.capacity_delta_mib = float(phone_free_mib)
            out.adds_capacity = phone_free_mib >= capacity_threshold_mib
        elif phone_free_mib < capacity_threshold_mib:
            out.adds_capacity = False

    if (
        core_decode_tok_s is not None
        and with_phone_decode_tok_s is not None
    ):
        out.speed_delta_tok_s = with_phone_decode_tok_s - core_decode_tok_s
        out.adds_speed = out.speed_delta_tok_s > speed_epsilon_tok_s

    if out.adds_capacity is True and out.adds_speed is True:
        out.verdict = "both"
        out.notes = "Phone free RAM and decode both improve vs core-only."
    elif out.adds_capacity is True and out.adds_speed is False:
        out.verdict = "capacity"
        out.notes = "Phone adds free-RAM capacity; decode did not improve."
    elif out.adds_capacity is True and out.adds_speed is None:
        out.verdict = "capacity"
        out.notes = (
            "Phone free RAM suggests capacity headroom; "
            "speed not measured (dry-run / no paired decode)."
        )
    elif out.adds_speed is True and out.adds_capacity is not True:
        out.verdict = "speed"
        out.notes = "Decode improved; no capacity improvement was established."
    elif out.adds_capacity is False and out.adds_speed is False:
        out.verdict = "neither"
        out.notes = "No capacity or speed benefit measured."
    else:
        out.verdict = "unknown"
        if phone_free_mib is not None and core_free_mib is None:
            out.notes = "Core baseline unavailable; capacity contribution cannot be compared."
        else:
            out.notes = "Insufficient measurements for capacity/speed verdict."
    return out


def normalize_rpc_protocol(value: Any) -> str | None:
    """Normalize llama.cpp RPC protocol labels ("rpc7", "7", "7.0.0") to x.y.z."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text.startswith("rpc"):
        text = text[3:].strip()
    if text.startswith("v"):
        text = text[1:].strip()
    if not text:
        return None
    parts = text.split(".")
    if len(parts) > 3 or any(not part.isdigit() for part in parts):
        return None
    numbers = [int(part) for part in parts]
    while len(numbers) < 3:
        numbers.append(0)
    return ".".join(str(number) for number in numbers)


def rpc_protocol_compatible(
    worker_protocol: Any,
    expected_protocol: Any = EXPECTED_RPC_PROTOCOL,
) -> bool:
    """Mirror ggml-rpc HELLO check: same major and worker minor <= expected."""
    worker = normalize_rpc_protocol(worker_protocol)
    expected = normalize_rpc_protocol(expected_protocol)
    if worker is None or expected is None:
        return False
    worker_parts = [int(part) for part in worker.split(".")]
    expected_parts = [int(part) for part in expected.split(".")]
    return (
        worker_parts[0] == expected_parts[0]
        and worker_parts[1] <= expected_parts[1]
    )


def protocol_mismatch_action(
    worker_protocol: Any,
    expected_protocol: Any = EXPECTED_RPC_PROTOCOL,
) -> str:
    """Clear operator-facing remediation for a mobile RPC protocol mismatch."""
    worker = normalize_rpc_protocol(worker_protocol)
    expected = normalize_rpc_protocol(expected_protocol) or str(expected_protocol or "")
    if worker is None:
        return (
            "RPC protocol compatibility could not be verified "
            f"(worker version unknown; coordinator expects {expected}). "
            "Rebuild/package the Android/iOS worker runtime with llama.cpp "
            f"b13501 (RPC {expected}) and requalify on hardware; keep this "
            "phone candidate-only (target=false) until then."
        )
    return (
        f"RPC protocol mismatch: mobile worker speaks llama.cpp RPC {worker} "
        f"but coordinator expects {expected}. Rebuild/package the Android/iOS "
        f"worker runtime with llama.cpp b13501 (RPC {expected}) and requalify "
        "on hardware; keep this phone candidate-only (target=false) until then."
    )


def assess_rpc_protocol(
    worker_protocol: Any,
    expected_protocol: Any = EXPECTED_RPC_PROTOCOL,
) -> dict[str, Any]:
    """Evaluate one worker protocol declaration against the coordinator."""
    worker = normalize_rpc_protocol(worker_protocol)
    expected = normalize_rpc_protocol(expected_protocol)
    expected_text = expected or str(expected_protocol or "")
    if worker is None or expected is None:
        return {
            "worker_protocol": worker,
            "expected_protocol": expected_text,
            "compatible": None,
            "mismatch": False,
            "detail": "RPC protocol metadata is missing or unparseable",
        }
    compatible = rpc_protocol_compatible(worker, expected)
    result: dict[str, Any] = {
        "worker_protocol": worker,
        "expected_protocol": expected_text,
        "compatible": compatible,
        "mismatch": not compatible,
        "detail": (
            f"worker RPC {worker} matches coordinator {expected}"
            if compatible
            else f"worker RPC {worker} does not match coordinator {expected}"
        ),
    }
    if not compatible:
        result["message"] = protocol_mismatch_action(worker, expected)
    return result


def extract_worker_protocol(payload: Any) -> str | None:
    """Extract RPC protocol metadata from registration or mDNS JSON shapes."""
    if not isinstance(payload, Mapping):
        return None
    containers: list[Mapping[str, Any]] = [payload]
    for nested_key in ("capabilities", "qualification"):
        nested = payload.get(nested_key)
        if isinstance(nested, Mapping):
            containers.append(nested)
    txt = payload.get("txt")
    if isinstance(txt, Mapping):
        containers.append(txt)
    explicit_keys = ("rpc_protocol", "proto", "worker_protocol_version")
    for container in containers:
        for key in explicit_keys:
            value = normalize_rpc_protocol(container.get(key))
            if value is not None:
                return value
    legacy_keys = ("v", "version", "worker_protocol")
    for container in containers:
        for key in legacy_keys:
            value = normalize_rpc_protocol(container.get(key))
            if value is not None:
                return value
    return None


def assess_worker_protocol_metadata(
    payload: Any,
    expected_protocol: Any = EXPECTED_RPC_PROTOCOL,
) -> dict[str, Any] | None:
    """Assess a worker registration/mDNS payload when it carries a protocol."""
    worker = extract_worker_protocol(payload)
    if worker is None:
        return None
    assessment = assess_rpc_protocol(worker, expected_protocol)
    assessment["source"] = "worker_registration_or_mdns"
    return assessment


def detect_handshake_protocol_mismatch(
    text: str,
    expected_protocol: Any = EXPECTED_RPC_PROTOCOL,
) -> dict[str, Any] | None:
    """Detect llama.cpp ggml-rpc HELLO/protocol mismatch errors in CLI logs."""
    if not isinstance(text, str) or not text.strip():
        return None
    expected = normalize_rpc_protocol(expected_protocol) or str(expected_protocol or "")
    reported: str | None = None
    reason = ""
    version_match = re.search(
        r"RPC server version mismatch:\s*(\d+)\.(\d+)(?:\.(\d+))?",
        text,
        re.IGNORECASE,
    )
    if version_match:
        reported = normalize_rpc_protocol(
            ".".join(part or "0" for part in version_match.groups())
        )
        reason = f"llama-cli reported `{version_match.group(0).strip()}`"
    if reported is None and re.search(
        r"HELLO request size mismatch", text, re.IGNORECASE
    ):
        protocol_match = re.search(
            r"protocol\s+v?(\d+)(?:\.(\d+))?(?:\.(\d+))?",
            text,
            re.IGNORECASE,
        )
        if protocol_match:
            reported = normalize_rpc_protocol(
                ".".join(part or "0" for part in protocol_match.groups())
            )
        reason = "llama-cli reported a HELLO request size/protocol mismatch"
    if reported is None and not reason:
        if re.search(r"Expected HELLO command", text, re.IGNORECASE):
            reason = "llama-cli reported `Expected HELLO command, update client`"
    if reported is None and not reason:
        generic = re.search(
            r"(?:rpc[^\n]*protocol|protocol)[^\n]*(?:mismatch|incompatible)"
            r"|(?:mismatch|incompatible)[^\n]*(?:rpc[^\n]*protocol|protocol)",
            text,
            re.IGNORECASE,
        )
        if generic:
            version_match = re.search(r"(\d+)\.(\d+)\.(\d+)", generic.group(0))
            if version_match:
                reported = normalize_rpc_protocol(
                    ".".join(version_match.groups())
                )
            reason = f"handshake log reports an RPC protocol mismatch: `{generic.group(0).strip()}`"
    if reported is None and not reason:
        return None
    # A handshake mismatch in the log is failure evidence even when a parsed
    # version happens to look numerically compatible.
    return {
        "worker_protocol": reported,
        "expected_protocol": expected,
        "compatible": False,
        "mismatch": True,
        "source": "handshake_log",
        "detail": reason,
        "message": (
            protocol_mismatch_action(reported, expected)
            if reported is not None
            else (
                f"RPC protocol handshake failed: {reason}. Rebuild/package the "
                "Android/iOS worker runtime with llama.cpp b13501 "
                f"(RPC {expected}) and requalify on hardware; keep this phone "
                "candidate-only (target=false) until then."
            )
        ),
    }


def tcp_reachable(host: str, port: int, timeout_s: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def parse_list_devices_output(text: str) -> list[dict[str, Any]]:
    """Parse llama-cli --list-devices style lines for RPC endpoints."""
    devices: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if "RPC" not in line or ":" not in line:
            continue
        # e.g. RPC0: 100.87.95.74:50052 (7072 MiB, 7072 MiB free)
        try:
            left, rest = line.split(":", 1)
            device_id = left.strip()
            # Device rows are `RPC0: host:port ...`; log lines such as
            # `RPC server version mismatch: 7.0.0` must not parse as devices.
            if not re.fullmatch(r"RPC\d+", device_id):
                continue
            rest = rest.strip()
            endpoint = rest.split()[0].rstrip(",")
            if ":" not in endpoint:
                continue
            free_mib = None
            total_mib = None
            if "(" in rest and "MiB" in rest:
                paren = rest[rest.index("(") + 1 : rest.rindex(")")]
                parts = [p.strip() for p in paren.split(",")]
                if parts:
                    total_mib = float(parts[0].split()[0])
                if len(parts) > 1 and "free" in parts[1]:
                    free_mib = float(parts[1].split()[0])
            devices.append(
                {
                    "id": device_id,
                    "endpoint": endpoint,
                    "total_mib": total_mib,
                    "free_mib": free_mib,
                    "raw": line,
                }
            )
        except (ValueError, IndexError):
            continue
    return devices


def list_devices_cli(
    llama_cli: str,
    rpc: str,
    timeout_s: float,
) -> dict[str, Any]:
    """Run llama-cli --rpc <rpc> --list-devices (probe only)."""
    if not Path(llama_cli).is_file():
        return {
            "ok": False,
            "rpc": rpc,
            "error": f"llama-cli not found: {llama_cli}",
            "devices": [],
            "stdout": "",
            "protocol_mismatch": None,
        }
    try:
        proc = subprocess.run(
            [llama_cli, "--rpc", rpc, "--list-devices"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "rpc": rpc,
            "error": f"TIMEOUT after {timeout_s}s",
            "devices": [],
            "stdout": "",
            "protocol_mismatch": None,
        }
    except OSError as exc:
        return {
            "ok": False,
            "rpc": rpc,
            "error": str(exc),
            "devices": [],
            "stdout": "",
            "protocol_mismatch": None,
        }
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    devices = parse_list_devices_output(text)
    mismatch = detect_handshake_protocol_mismatch(text)
    error: str | None = None
    if mismatch is not None:
        error = str(mismatch.get("message") or mismatch.get("detail") or "RPC protocol mismatch")
    elif not devices:
        error = "no RPC devices parsed"
    return {
        "ok": proc.returncode == 0 and bool(devices) and mismatch is None,
        "rpc": rpc,
        "returncode": proc.returncode,
        "devices": devices,
        "stdout": text.strip(),
        "protocol_mismatch": mismatch,
        "error": error,
    }


def dry_run_list_devices(rpc: str) -> dict[str, Any]:
    """Synthetic endpoint-only result for dry-run; never invents capabilities."""
    endpoints = [e.strip() for e in rpc.split(",") if e.strip()]
    devices = []
    for i, ep in enumerate(endpoints):
        devices.append(
            {
                "id": f"RPC{i}",
                "endpoint": ep,
                "total_mib": None,
                "free_mib": None,
                "raw": f"RPC{i}: {ep} (synthetic dry-run endpoint)",
                "synthetic": True,
            }
        )
    return {
        "ok": True,
        "rpc": rpc,
        "devices": devices,
        "stdout": "\n".join(d["raw"] for d in devices),
        "dry_run": True,
    }


def confirm_layer_assignment(
    planned_layers: int,
    phone_endpoint: str,
    actual_by_endpoint: dict[str, int] | None,
) -> GateResult:
    """Confirm phone holds the planned layer count (or plan-only in dry-run)."""
    label = GATE_LABELS["layer_assignment_confirmed"]
    if actual_by_endpoint is None:
        return GateResult(
            id="layer_assignment_confirmed",
            label=label,
            status="planned",
            detail=(
                f"Dry-run / plan-only: assign {planned_layers} layer(s) "
                f"to {phone_endpoint} (not loaded)."
            ),
            data={
                "planned_layers": planned_layers,
                "endpoint": phone_endpoint,
                "joined_live_load": False,
            },
        )
    got = actual_by_endpoint.get(phone_endpoint)
    if got == planned_layers:
        return GateResult(
            id="layer_assignment_confirmed",
            label=label,
            status="pass",
            detail=f"{phone_endpoint} holds {got} layer(s) as planned.",
            data={"planned_layers": planned_layers, "actual_layers": got},
        )
    return GateResult(
        id="layer_assignment_confirmed",
        label=label,
        status="fail",
        detail=f"expected {planned_layers} on {phone_endpoint}, got {got!r}",
        data={"planned_layers": planned_layers, "actual_layers": got},
    )


def _live_join_preflight_blockers(
    cfg: QualifyConfig,
    adapter: JoinAdapter | None,
    plan: list[int],
) -> list[str]:
    blockers: list[str] = []
    if not cfg.join_load:
        blockers.append("live join was not requested")
    if not cfg.allow_live_join:
        blockers.append("explicit live-join opt-in is missing")
    if not cfg.allow_configuration_changes:
        blockers.append("explicit configuration-change opt-in is missing")
    if cfg.dry_run or cfg.probe:
        blockers.append("dry-run/probe mode cannot launch a live join")
    if not isinstance(cfg.expected_model_id, str) or not cfg.expected_model_id.strip():
        blockers.append("expected model identity is not configured")
    if not isinstance(cfg.device_id, str) or not cfg.device_id.strip():
        blockers.append("explicit selected-device identity is not configured")
    temperature_limit = _finite_nonnegative_number(cfg.temperature_limit_c)
    if temperature_limit is None or temperature_limit <= 0:
        blockers.append("operator temperature limit is not configured as a positive finite value")
    if not plan or plan[0] < 1 or plan[-1] > MAX_LIVE_JOIN_LAYERS:
        blockers.append(f"live layer ramp must stay at or below {MAX_LIVE_JOIN_LAYERS}")
    if adapter is None:
        blockers.extend(
            (
                "repository does not provide a launch adapter",
                "launch adapter/configuration identity is missing",
            )
        )
        return blockers
    if not isinstance(adapter.configuration_id, str) or not adapter.configuration_id.strip():
        blockers.append("launch adapter/configuration identity is missing")
    if (
        not isinstance(cfg.expected_configuration_id, str)
        or not cfg.expected_configuration_id.strip()
    ):
        blockers.append("operator launch configuration identity is not configured")
    elif adapter.configuration_id != cfg.expected_configuration_id:
        blockers.append("adapter configuration identity does not match the operator-selected configuration")
    if adapter.model_id != cfg.expected_model_id:
        blockers.append("adapter model identity does not match the operator-selected model")
    if adapter.device_id != cfg.device_id:
        blockers.append("adapter device identity does not match the individually selected phone")
    if adapter.phone_endpoint != cfg.phone_endpoint:
        blockers.append("adapter phone endpoint does not match the individually selected endpoint")
    configured_core = tuple(
        endpoint.strip()
        for endpoint in cfg.core_rpc.split(",")
        if endpoint.strip()
    )
    if len(set(configured_core)) != len(configured_core):
        blockers.append("operator-configured core endpoints contain duplicates")
    if not configured_core or adapter.core_endpoints != configured_core:
        blockers.append("adapter core endpoints do not exactly match the operator-configured endpoints")
    callbacks = (
        adapter.health_fn,
        adapter.launch_fn,
        adapter.placement_fn,
        adapter.recovery_fn,
        adapter.rollback_fn,
        adapter.temperature_fn,
        adapter.screen_off_fn,
    )
    if any(not callable(callback) for callback in callbacks):
        blockers.append(
            "launch/restore adapter is incomplete; health, launch, placement, recovery, "
            "rollback, temperature-evidence, and screen-off-observation callbacks are required"
        )
    return blockers


def _run_controlled_join(
    cfg: QualifyConfig,
    adapter: JoinAdapter | None,
    plan: list[int],
    discovery_ok: bool,
) -> tuple[GateResult, dict[str, int] | None, bool]:
    blockers = _live_join_preflight_blockers(cfg, adapter, plan)
    if not discovery_ok:
        blockers.append("individual and joint discovery gates must both pass")

    label = GATE_LABELS["controlled_join"]
    if blockers:
        return (
            GateResult(
                id="controlled_join",
                label=label,
                status="fail" if cfg.join_load else "planned",
                detail="; ".join(blockers),
                data={
                    "joined_live_load": False,
                    "blockers": blockers,
                    "requalification_required": bool(cfg.join_load),
                },
            ),
            None,
            False,
        )

    assert adapter is not None
    expected_model = str(cfg.expected_model_id)
    try:
        healthy, baseline_identity, detail = _health_identity(
            adapter.health_fn(), expected_model, adapter.configuration_id
        )
    except Exception as exc:
        healthy, baseline_identity, detail = False, None, f"coordinator health check failed: {exc}"
    if not healthy or baseline_identity is None:
        return GateResult("controlled_join", label, "fail", detail), None, False

    attempted_launch = False
    last_placement: dict[str, int] | None = None
    failure: str | None = None
    disconnect_detected = False
    temperature_samples: list[dict[str, Any]] = []
    screen_off_evidence: dict[str, Any] | None = None
    for layers in plan:
        if layers < 1 or layers > MAX_LIVE_JOIN_LAYERS:
            failure = f"layer ramp exceeded hard limit of {MAX_LIVE_JOIN_LAYERS}"
            break
        try:
            attempted_launch = True
            adapter.launch_fn(layers)
            verified, identity, health_detail = _health_identity(
                adapter.health_fn(), expected_model, adapter.configuration_id
            )
            if not verified or identity != baseline_identity:
                failure = f"coordinator/model identity changed during ramp: {health_detail}"
                disconnect_detected = True
                break
            observed = adapter.placement_fn()
            if not isinstance(observed, dict):
                failure = "adapter did not return verifiable actual layer placement"
                disconnect_detected = True
                break
            last_placement = observed
            actual_count = observed.get(cfg.phone_endpoint)
            if type(actual_count) is not int or actual_count < 0:
                failure = "adapter returned no valid actual layer count for the target phone"
                disconnect_detected = True
                break
            placement = confirm_layer_assignment(
                layers, cfg.phone_endpoint, observed
            )
            if placement.status != "pass":
                failure = placement.detail
                break
            temperature = adapter.temperature_fn()
            if not isinstance(temperature, dict):
                failure = "adapter returned no temperature evidence"
                break
            temperature_c = _finite_nonnegative_number(temperature.get("temperature_c"))
            source = temperature.get("source")
            observed_at = temperature.get("observed_at")
            if (
                temperature_c is None
                or not isinstance(source, str)
                or not source.strip()
                or not isinstance(observed_at, str)
                or not observed_at.strip()
                or temperature.get("device_id") != cfg.device_id
                or temperature.get("phone_endpoint") != cfg.phone_endpoint
            ):
                failure = (
                    "temperature evidence must identify the selected device and endpoint "
                    "and include temperature_c, source, and observed_at"
                )
                break
            sample = dict(temperature)
            temperature_samples.append(sample)
            if temperature_c > float(cfg.temperature_limit_c or 0):
                failure = (
                    f"temperature {temperature_c:g} C exceeds the operator limit "
                    f"{cfg.temperature_limit_c:g} C"
                )
                break
        except Exception as exc:
            failure = f"live join adapter operation failed: {exc}"
            disconnect_detected = True
            break

    if failure is None:
        try:
            evidence = adapter.screen_off_fn()
            if not isinstance(evidence, dict):
                failure = "adapter returned no screen-off observation"
            else:
                minutes = _finite_nonnegative_number(evidence.get("screen_off_minutes"))
                reachable = evidence.get("rpc_reachable")
                observed_at = evidence.get("observed_at")
                if (
                    minutes is None
                    or minutes < 5
                    or reachable is not True
                    or not isinstance(observed_at, str)
                    or not observed_at.strip()
                    or evidence.get("device_id") != cfg.device_id
                    or evidence.get("phone_endpoint") != cfg.phone_endpoint
                ):
                    failure = (
                        "screen-off evidence requires at least 5 minutes, "
                        "RPC reachable, selected device/endpoint identity, and observed_at"
                    )
                else:
                    screen_off_evidence = dict(evidence)
        except Exception as exc:
            failure = f"screen-off observation failed: {exc}"

    if failure:
        cleanup_errors: list[str] = []
        restore_verified = False
        if attempted_launch:
            for name, callback in (
                ("recovery", adapter.recovery_fn),
                ("rollback", adapter.rollback_fn),
            ):
                try:
                    callback(failure) if name == "recovery" else callback()
                except Exception as exc:
                    cleanup_errors.append(f"{name} callback failed: {exc}")
            try:
                healthy, restored_identity, restore_detail = _health_identity(
                    adapter.health_fn(), expected_model, adapter.configuration_id
                )
                restored_placement = adapter.placement_fn()
                phone_layers = (
                    restored_placement.get(cfg.phone_endpoint)
                    if isinstance(restored_placement, dict)
                    else None
                )
                restore_verified = (
                    healthy
                    and restored_identity == baseline_identity
                    and phone_layers in (None, 0)
                )
                if not restore_verified:
                    cleanup_errors.append(
                        "restore verification failed: "
                        + (
                            restore_detail
                            if not healthy
                            else f"selected phone still has {phone_layers!r} layer(s)"
                        )
                    )
            except Exception as exc:
                cleanup_errors.append(f"restore verification failed: {exc}")
        if cleanup_errors:
            failure += "; " + "; ".join(cleanup_errors)
        failure += "; no automatic rejoin attempted; fresh discovery and explicit opt-ins are required to requalify"
        return (
            GateResult(
                "controlled_join",
                label,
                "fail",
                failure,
                {
                    "joined_live_load": False,
                    "recovery_attempted": attempted_launch,
                    "rollback_attempted": attempted_launch,
                    "restore_verified": restore_verified,
                    "disconnect_detected": disconnect_detected,
                    "requalification_required": True,
                    "temperature_samples": temperature_samples,
                    "screen_off_evidence": screen_off_evidence,
                },
            ),
            last_placement,
            False,
        )

    return (
        GateResult(
            "controlled_join",
            label,
            "pass",
            f"verified {cfg.device_label} placement through {plan[-1]} layer(s); no inference/soak was run",
            {
                "joined_live_load": True,
                "coordinator_id": baseline_identity[0],
                "model_id": baseline_identity[1],
                "configuration_id": baseline_identity[2],
                "verified_layers": plan,
                "temperature_samples": temperature_samples,
                "screen_off_evidence": screen_off_evidence,
                "requalification_required": False,
            },
        ),
        last_placement,
        True,
    )


def run_qualification(
    cfg: QualifyConfig,
    *,
    tcp_fn: TcpFn | None = None,
    list_fn: ProbeFn | None = None,
    actual_layers: dict[str, int] | None = None,
    join_adapter: JoinAdapter | None = None,
    core_decode_tok_s: float | None = None,
    with_phone_decode_tok_s: float | None = None,
    stamp: str | None = None,
) -> dict[str, Any]:
    """Run discovery and, only with explicit opt-ins, an injected join adapter."""
    tcp_fn = tcp_fn or tcp_reachable
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    gates: list[GateResult] = []
    plan = layer_allocation_plan(cfg.start_layers, cfg.layers_step, cfg.max_layers)
    active_layers = plan[0]
    phone_free: float | None = None
    core_free: float | None = None
    solo_result: dict[str, Any] | None = None
    joint_result: dict[str, Any] | None = None
    preflight_blockers = (
        _live_join_preflight_blockers(cfg, join_adapter, plan)
        if cfg.join_load
        else []
    )

    # --- Individual discovery ---
    if preflight_blockers:
        gates.append(
            GateResult(
                id="individual_discovery",
                label=GATE_LABELS["individual_discovery"],
                status="fail",
                detail="Not attempted because live-join preflight is blocked: "
                + "; ".join(preflight_blockers),
            )
        )
    elif cfg.dry_run and not cfg.probe:
        solo = dry_run_list_devices(
            cfg.phone_endpoint
        )
        solo_result = solo
        gates.append(
            GateResult(
                id="individual_discovery",
                label=GATE_LABELS["individual_discovery"],
                status="pass",
                detail=f"dry-run solo list OK for {cfg.phone_endpoint}",
                data=solo,
            )
        )
    else:
        tcp_ok = tcp_fn(cfg.phone_host, cfg.phone_port, cfg.tcp_timeout_s)
        if not tcp_ok:
            gates.append(
                GateResult(
                    id="individual_discovery",
                    label=GATE_LABELS["individual_discovery"],
                    status="fail",
                    detail=f"TCP closed {cfg.phone_endpoint}",
                )
            )
        else:
            lf = list_fn or (
                lambda rpc, t: list_devices_cli(cfg.llama_cli, rpc, t)
            )
            solo = lf(cfg.phone_endpoint, cfg.list_timeout_s)
            solo_result = solo if isinstance(solo, dict) else {"ok": False, "devices": []}
            solo = solo_result
            solo_devices = solo.get("devices") or []
            solo_endpoints = [
                str(d.get("endpoint"))
                for d in solo_devices
                if d.get("endpoint")
            ]
            listed_phone = solo_endpoints.count(cfg.phone_endpoint) == 1
            unexpected_solo = set(solo_endpoints).difference({cfg.phone_endpoint})
            if listed_phone:
                phone_free = _finite_nonnegative_number(
                    next(
                        d.get("free_mib")
                        for d in solo_devices
                        if d.get("endpoint") == cfg.phone_endpoint
                    )
                )
            solo_ok = (
                bool(solo.get("ok"))
                and listed_phone
                and len(solo_endpoints) == 1
                and not unexpected_solo
            )
            gates.append(
                GateResult(
                    id="individual_discovery",
                    label=GATE_LABELS["individual_discovery"],
                    status="pass" if solo_ok else "fail",
                    detail=(
                        solo.get("error")
                        or (
                            f"listed {len(solo_devices)} device(s)"
                            if solo_ok
                            else (
                                "solo discovery returned unselected endpoint(s): "
                                + ", ".join(sorted(unexpected_solo))
                                if unexpected_solo
                                else f"target phone {cfg.phone_endpoint} absent or duplicated in solo discovery"
                            )
                        )
                    ),
                    data=solo,
                )
            )

    # --- Joint discovery with core ---
    if preflight_blockers:
        gates.append(
            GateResult(
                id="joint_discovery_with_core",
                label=GATE_LABELS["joint_discovery_with_core"],
                status="fail",
                detail="Not attempted because live-join preflight is blocked: "
                + "; ".join(preflight_blockers),
            )
        )
    elif cfg.dry_run and not cfg.probe:
        joint = dry_run_list_devices(
            cfg.joint_rpc
        )
        joint_result = joint
        eps = {d["endpoint"] for d in joint["devices"]}
        # (dry-run synthetic endpoints carry no protocol evidence)
        required_core = _configured_core_endpoints(cfg.core_rpc)
        ok = cfg.phone_endpoint in eps and all(
            endpoint in eps for endpoint in required_core
        ) and bool(required_core)
        gates.append(
            GateResult(
                id="joint_discovery_with_core",
                label=GATE_LABELS["joint_discovery_with_core"],
                status="pass" if ok else "fail",
                detail=(
                    f"dry-run joint RPC `{cfg.joint_rpc}`"
                    if required_core
                    else "no configured core RPC endpoints"
                ),
                data=joint,
            )
        )
        phone_free = None
        core_free = None
    else:
        lf = list_fn or (lambda rpc, t: list_devices_cli(cfg.llama_cli, rpc, t))
        joint = lf(cfg.joint_rpc, cfg.list_timeout_s)
        joint_result = joint if isinstance(joint, dict) else {"ok": False, "devices": []}
        joint = joint_result
        eps = {
            str(d.get("endpoint"))
            for d in joint.get("devices") or []
            if d.get("endpoint")
        }
        joint_devices = joint.get("devices") or []
        discovered_endpoints = [
            str(d.get("endpoint"))
            for d in joint_devices
            if d.get("endpoint")
        ]
        required_core = _configured_core_endpoints(cfg.core_rpc)
        missing_core = required_core.difference(eps)
        expected_endpoints = required_core | {cfg.phone_endpoint}
        unexpected_endpoints = eps.difference(expected_endpoints)
        # One RPC endpoint may legitimately expose multiple backends, such as
        # CUDA0 plus CPU. Uniqueness belongs to endpoint + device identity.
        discovered_identities = [
            (
                str(device.get("endpoint") or ""),
                str(device.get("id") or "").strip(),
            )
            for device in joint_devices
            if device.get("endpoint")
        ]
        duplicate_endpoints = len(discovered_identities) != len(set(discovered_identities))
        ok = (
            bool(joint.get("ok"))
            and cfg.phone_endpoint in eps
            and bool(required_core)
            and not missing_core
            and not unexpected_endpoints
            and not duplicate_endpoints
        )
        detail = joint.get("error")
        if not detail and not required_core:
            detail = "no configured core RPC endpoints"
        elif not detail and missing_core:
            detail = "missing configured core endpoint(s): " + ", ".join(sorted(missing_core))
        elif not detail and unexpected_endpoints:
            detail = "unselected endpoint(s) appeared in joint discovery: " + ", ".join(sorted(unexpected_endpoints))
        elif not detail and duplicate_endpoints:
            detail = "joint discovery returned duplicate endpoint identities"
        gates.append(
            GateResult(
                id="joint_discovery_with_core",
                label=GATE_LABELS["joint_discovery_with_core"],
                status="pass" if ok else "fail",
                detail=detail or f"joint listed {len(eps)} endpoint(s)",
                data=joint,
            )
        )
        if ok:
            phone_device = next(
                (
                    d for d in joint_devices
                    if d.get("endpoint") == cfg.phone_endpoint
                ),
                None,
            )
            if phone_device is not None:
                phone_free = _finite_nonnegative_number(
                    phone_device.get("free_mib")
                )
            core_free = _valid_core_baseline(joint_devices, required_core)

    # --- RPC protocol compatibility evidence (fail closed on known mismatch) ---
    protocol_evidence: list[dict[str, Any]] = []
    expected_rpc_protocol = normalize_rpc_protocol(cfg.expected_rpc_protocol) or str(
        cfg.expected_rpc_protocol or EXPECTED_RPC_PROTOCOL
    )

    if cfg.worker_protocol is not None and str(cfg.worker_protocol).strip():
        item = assess_rpc_protocol(cfg.worker_protocol, expected_rpc_protocol)
        item["source"] = "operator_worker_protocol"
        protocol_evidence.append(item)

    if cfg.worker_registration_path is not None:
        registration_path = Path(cfg.worker_registration_path)
        try:
            payload = json.loads(registration_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            protocol_evidence.append(
                {
                    "worker_protocol": None,
                    "expected_protocol": expected_rpc_protocol,
                    "compatible": None,
                    "mismatch": False,
                    "source": "worker_registration",
                    "detail": f"cannot read worker registration {registration_path}: {exc}",
                }
            )
        else:
            item = assess_worker_protocol_metadata(payload, expected_rpc_protocol)
            if item is None:
                item = {
                    "worker_protocol": None,
                    "expected_protocol": expected_rpc_protocol,
                    "compatible": None,
                    "mismatch": False,
                    "source": "worker_registration",
                    "detail": f"worker registration {registration_path} has no RPC protocol metadata",
                }
            else:
                item["source"] = "worker_registration"
            protocol_evidence.append(item)

    if cfg.handshake_log_path is not None:
        handshake_path = Path(cfg.handshake_log_path)
        try:
            log_text = handshake_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            protocol_evidence.append(
                {
                    "worker_protocol": None,
                    "expected_protocol": expected_rpc_protocol,
                    "compatible": None,
                    "mismatch": False,
                    "source": "handshake_log",
                    "detail": f"cannot read handshake log {handshake_path}: {exc}",
                }
            )
        else:
            item = detect_handshake_protocol_mismatch(log_text, expected_rpc_protocol)
            if item is not None:
                protocol_evidence.append(item)
            else:
                protocol_evidence.append(
                    {
                        "worker_protocol": None,
                        "expected_protocol": expected_rpc_protocol,
                        "compatible": None,
                        "mismatch": False,
                        "source": "handshake_log",
                        "detail": f"handshake log {handshake_path} has no RPC protocol mismatch markers",
                    }
                )

    for source_label, probe_result in (
        ("individual_discovery", solo_result),
        ("joint_discovery_with_core", joint_result),
    ):
        if not isinstance(probe_result, dict):
            continue
        mismatch = probe_result.get("protocol_mismatch")
        if isinstance(mismatch, dict) and mismatch.get("mismatch"):
            item = dict(mismatch)
            item.setdefault("source", f"{source_label}:handshake_log")
            protocol_evidence.append(item)
        else:
            log_text = "\n".join(
                str(probe_result.get(key) or "") for key in ("stdout", "stderr")
            )
            item = detect_handshake_protocol_mismatch(log_text, expected_rpc_protocol)
            if item is not None:
                item["source"] = f"{source_label}:handshake_log"
                protocol_evidence.append(item)
        for device in probe_result.get("devices") or []:
            if not isinstance(device, dict):
                continue
            item = assess_worker_protocol_metadata(device, expected_rpc_protocol)
            if item is not None:
                item["source"] = f"{source_label}:device_metadata"
                protocol_evidence.append(item)

    mismatches = [item for item in protocol_evidence if item.get("mismatch")]
    compatible_items = [
        item for item in protocol_evidence if item.get("compatible") is True
    ]
    if mismatches:
        first = mismatches[0]
        protocol_status = "fail"
        protocol_detail = str(
            first.get("message")
            or first.get("detail")
            or protocol_mismatch_action(first.get("worker_protocol"), expected_rpc_protocol)
        )
        protocol_summary: dict[str, Any] = {
            "worker_protocol": first.get("worker_protocol"),
            "expected_protocol": expected_rpc_protocol,
            "compatible": False,
            "mismatch": True,
            "source": first.get("source"),
            "detail": protocol_detail,
            "message": protocol_detail,
            "evidence": protocol_evidence,
        }
        for gate in gates:
            if (
                gate.id in ("individual_discovery", "joint_discovery_with_core")
                and gate.status == "pass"
            ):
                gate.status = "fail"
                gate.detail = protocol_detail
                if isinstance(gate.data, dict):
                    gate.data["protocol_mismatch"] = protocol_summary
    elif compatible_items:
        first = compatible_items[0]
        protocol_status = "pass"
        protocol_detail = (
            f"Worker RPC protocol {first.get('worker_protocol')} matches coordinator "
            f"{expected_rpc_protocol}; hardware qualification is still required."
        )
        protocol_summary = {
            "worker_protocol": first.get("worker_protocol"),
            "expected_protocol": expected_rpc_protocol,
            "compatible": True,
            "mismatch": False,
            "source": first.get("source"),
            "detail": protocol_detail,
            "message": "",
            "evidence": protocol_evidence,
        }
    else:
        protocol_status = "note"
        protocol_detail = (
            "No RPC protocol evidence parsed; endpoint reachability / mocked discovery "
            f"cannot prove compatibility with coordinator RPC {expected_rpc_protocol}. "
            "Pass --worker-protocol, --worker-registration, --handshake-log, or use "
            "live --probe/--live discovery with llama-cli handshake logs."
        )
        protocol_summary = {
            "worker_protocol": None,
            "expected_protocol": expected_rpc_protocol,
            "compatible": None,
            "mismatch": False,
            "source": None,
            "detail": protocol_detail,
            "message": "",
            "evidence": protocol_evidence,
        }
    gates.append(
        GateResult(
            id="rpc_protocol_compatibility",
            label=GATE_LABELS["rpc_protocol_compatibility"],
            status=protocol_status,
            detail=protocol_detail,
            data=protocol_summary,
        )
    )

    # --- Controlled join: injectable adapter only; normal dry-run/probe is inert. ---
    discovery = {gate.id: gate for gate in gates}
    discovery_ok = all(
        discovery.get(gate_id) is not None
        and discovery[gate_id].status == "pass"
        for gate_id in ("individual_discovery", "joint_discovery_with_core")
    )
    join_gate, joined_placement, joined = _run_controlled_join(
        cfg, join_adapter, plan, discovery_ok
    )
    gates.append(join_gate)
    if joined:
        active_layers = plan[-1]

    # Layer evidence from a live adapter takes precedence; direct injection is
    # retained only for compatibility with existing dry-run/probe callers.
    placement_evidence = (
        joined_placement
        if cfg.join_load
        else (joined_placement if joined_placement is not None else actual_layers)
    )
    assignment = confirm_layer_assignment(
        active_layers, cfg.phone_endpoint, placement_evidence
    )
    if cfg.join_load and not joined and assignment.status == "planned":
        assignment.status = "fail"
        assignment.detail = "actual placement not verified because controlled join was blocked"
    gates.append(assignment)

    # --- Short / Long / Sustained: blocked from live join in this harness ---
    join_blocked = (
        "No inference or soak is run by this harness; these gates require a "
        "separately approved, isolated workload."
    )
    for gid in ("short", "long", "sustained_30m"):
        extra = ""
        if gid == "sustained_30m":
            extra = " Flag only — 30m soak not started by this script."
        gates.append(
            GateResult(
                id=gid,
                label=GATE_LABELS[gid],
                status="planned",
                detail=join_blocked + extra,
                data={"joined_live_load": False, "dry_run": cfg.dry_run},
            )
        )

    # --- Notes / hooks (always emit; operator-facing) ---
    join_data = join_gate.data
    screen_off_evidence = join_data.get("screen_off_evidence")
    if isinstance(screen_off_evidence, dict):
        screen_status = "pass"
        screen_detail = (
            f"Observed screen-off for {screen_off_evidence['screen_off_minutes']} minute(s); "
            "selected phone RPC remained reachable."
        )
    elif cfg.join_load:
        screen_status = "fail"
        screen_detail = (
            "Missing qualifying screen-off observation: require ≥5 minutes, "
            "RPC reachable, and an observation timestamp."
        )
    else:
        screen_status = "note"
        screen_detail = (
            "Not observed in this run. Keep the worker foreground and re-check "
            "the selected phone after screen-off ≥5m; no value is inferred."
        )
    gates.append(
        GateResult(
            id="screen_off_note",
            label=GATE_LABELS["screen_off_note"],
            status=screen_status,
            detail=screen_detail,
            data={"evidence": screen_off_evidence},
        )
    )
    disconnect_detected = join_data.get("disconnect_detected") is True
    restore_verified = join_data.get("restore_verified") is True
    if disconnect_detected and restore_verified:
        disconnect_status = "pass"
        disconnect_detail = (
            "Loss detected; recovery and rollback completed and the selected phone "
            "was verified absent from the restored core placement. Requalification "
            "requires a new invocation."
        )
    elif disconnect_detected:
        disconnect_status = "fail"
        disconnect_detail = (
            "Loss detected but restoration was not verified. Stop; do not rejoin "
            "automatically or accept this phone until operator requalification."
        )
    else:
        disconnect_status = "note"
        disconnect_detail = (
            "No disconnect was induced. On loss, recovery and rollback run once; "
            "this process never retries or automatically rejoins the phone."
        )
    gates.append(
        GateResult(
            id="disconnect_recovery_hook",
            label=GATE_LABELS["disconnect_recovery_hook"],
            status=disconnect_status,
            detail=disconnect_detail,
            data={
                "disconnect_detected": disconnect_detected,
                "restore_verified": restore_verified,
                "requalification_required": True,
            },
        )
    )
    temperature_samples = join_data.get("temperature_samples") or []
    if cfg.join_load:
        thermal_status = (
            "pass"
            if temperature_samples and join_data.get("joined_live_load")
            else "fail"
        )
        thermal_detail = (
            f"Captured {len(temperature_samples)} operator-sourced temperature sample(s); "
            f"configured limit is {cfg.temperature_limit_c!r} °C."
            if thermal_status == "pass"
            else (
                "Temperature gate failed or evidence is missing; a live run requires "
                "timestamped operator-sourced readings under an explicit limit."
            )
        )
    else:
        thermal_status = "note"
        thermal_detail = (
            "No temperature is inferred. A live run requires timestamped operator-sourced "
            "temperature readings and an explicit device limit."
        )
    gates.append(
        GateResult(
            id="thermal_note",
            label=GATE_LABELS["thermal_note"],
            status=thermal_status,
            detail=thermal_detail,
            data={
                "temperature_limit_c": cfg.temperature_limit_c,
                "samples": temperature_samples,
            },
        )
    )

    assessment = assess_capacity_vs_speed(
        phone_free_mib=phone_free,
        core_free_mib=core_free,
        core_decode_tok_s=core_decode_tok_s,
        with_phone_decode_tok_s=with_phone_decode_tok_s,
    )

    by_id = {g.id: g for g in gates}
    ordered = [by_id[g] for g in GATE_ORDER if g in by_id]

    result: dict[str, Any] = {
        "stamp": stamp,
        "device_label": cfg.device_label,
        "model_id": cfg.expected_model_id,
        "phone_endpoint": cfg.phone_endpoint,
        "core_rpc": cfg.core_rpc,
        "joint_rpc": cfg.joint_rpc,
        "dry_run": cfg.dry_run,
        "probe": cfg.probe,
        "joined_live_load": joined,
        "join_requested": cfg.join_load,
        "layer_plan": plan,
        "active_layers": active_layers,
        "protocol_compatibility": protocol_summary,
        "gates": [asdict(g) for g in ordered],
        "capacity_vs_speed": assessment.to_dict(),
        "report_path": str(cfg.report_dir / f"qualify_{_device_slug(cfg.device_label)}_{stamp}.md"),
    }
    return result


def render_markdown(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# Stage D qualification — {result['device_label']}\n")
    lines.append(f"**Stamp (UTC):** `{result['stamp']}`  ")
    lines.append(f"**Model identity:** `{result.get('model_id')}`  ")
    lines.append(f"**Phone:** `{result['phone_endpoint']}`  ")
    lines.append(f"**Core RPC:** `{result['core_rpc']}`  ")
    lines.append(f"**Joint RPC (planned):** `{result['joint_rpc']}`  ")
    lines.append(f"**Dry-run:** `{result['dry_run']}`  ")
    lines.append(f"**Probe live discovery:** `{result['probe']}`  ")
    lines.append(f"**Joined live model load:** `{result['joined_live_load']}`\n")

    protocol = result.get("protocol_compatibility") or {}
    lines.append("## RPC protocol compatibility\n")
    lines.append(f"- **Expected coordinator RPC protocol:** `{protocol.get('expected_protocol')}`")
    lines.append(f"- **Observed worker RPC protocol:** `{protocol.get('worker_protocol')}`")
    lines.append(f"- **Compatible:** `{protocol.get('compatible')}`")
    lines.append(f"- **Mismatch:** `{protocol.get('mismatch')}`")
    lines.append(f"- **Source:** `{protocol.get('source')}`")
    lines.append(f"- **Detail:** {protocol.get('detail')}\n")

    lines.append("## Layer allocation plan (gradual)\n")
    lines.append(
        f"Start small → increase via CLI: "
        f"`{result['layer_plan']}` (active for this run: **{result['active_layers']}**)\n"
    )

    lines.append("## Checklist gates\n")
    for g in result["gates"]:
        gr = GateResult(**{k: g[k] for k in ("id", "label", "status", "detail", "data")})
        lines.append(gr.checkbox())
    lines.append("")

    cvs = result["capacity_vs_speed"]
    lines.append("## Capacity vs speed\n")
    lines.append("| Field | Value |")
    lines.append("| --- | ---: |")
    for key in (
        "phone_free_mib",
        "core_free_mib",
        "capacity_delta_mib",
        "core_decode_tok_s",
        "with_phone_decode_tok_s",
        "speed_delta_tok_s",
        "adds_capacity",
        "adds_speed",
        "verdict",
    ):
        lines.append(f"| `{key}` | {cvs.get(key)!r} |")
    lines.append(f"\nNotes: {cvs.get('notes')}\n")

    lines.append("## Safety\n")
    lines.append(
        "- This harness does **not** edit cluster-dashboard inference paths or run inference.\n"
        "- Live launch requires `--operator-config`, `--launch-adapter module:factory`, `--live`, and both explicit opt-ins.\n"
        "- The operator config must identify the model, one device, exact phone/core endpoints, a 1–4 layer ramp, and a temperature limit.\n"
        "- The adapter must supply health, launch, placement, recovery, rollback, temperature, and screen-off evidence callbacks.\n"
        "- A failed run restores and verifies the core placement; automatic rejoin is disabled and fresh discovery is required.\n"
        "- Short / long / sustained remain `planned`; no inference or soak is started here.\n"
    )

    lines.append("## Machine-readable\n")
    lines.append("```json")
    lines.append(json.dumps(result, indent=2, default=str))
    lines.append("```\n")
    return "\n".join(lines)


def _device_slug(device_label: str) -> str:
    return {
        "Galaxy S23": "s23",
        "Galaxy S10": "s10",
        "iPhone": "iphone",
    }.get(device_label, "phone")


def write_report(result: dict[str, Any], report_dir: Path | None = None) -> Path:
    path = Path(result["report_path"])
    if report_dir is not None:
        path = Path(report_dir) / path.name
        result["report_path"] = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(result), encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Stage D one-phone qualification (dry-run default; live join requires "
            "an explicit operator config and launch/restore adapter)."
        )
    )
    p.add_argument("--host", help="Target phone host; required for live discovery without an operator config")
    p.add_argument("--port", type=int, help="Target phone RPC port; required for live discovery without an operator config")
    p.add_argument(
        "--device-label",
        choices=("Galaxy S23", "Galaxy S10", "iPhone"),
        default=None,
        help="One target phone for this invocation; run other phones separately",
    )
    p.add_argument(
        "--core-rpc",
        default=None,
        help="Explicit core endpoints for joint discovery (comma-separated)",
    )
    p.add_argument("--llama-cli", default=None, help="Explicit llama-cli path for live discovery")
    p.add_argument(
        "--layers",
        type=int,
        default=None,
        help="Starting layer allocation (small; increase gradually)",
    )
    p.add_argument(
        "--layers-step",
        type=int,
        default=None,
        help="Step when printing gradual plan",
    )
    p.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="Upper bound for gradual layer plan",
    )
    p.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Markdown report directory (qualify_s23_*.md)",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="Simulate discovery + plan only (default)",
    )
    mode.add_argument(
        "--probe",
        action="store_true",
        help="Live TCP + --list-devices only; never launches a join",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Allow live discovery for a separately opted-in adapter join",
    )
    p.add_argument(
        "--join-load",
        action="store_true",
        help="Request a controlled single-phone join (requires adapter and two opt-ins)",
    )
    p.add_argument(
        "--allow-live-join",
        action="store_true",
        help="Explicitly opt into live join operations",
    )
    p.add_argument(
        "--allow-configuration-changes",
        action="store_true",
        help="Explicitly opt into adapter-managed configuration changes",
    )
    p.add_argument("--model-id", help="Expected coordinator model identity")
    p.add_argument(
        "--operator-config",
        type=Path,
        help="JSON file with explicit model/device/endpoints/layers/temperature limit",
    )
    p.add_argument(
        "--launch-adapter",
        help="Explicit deployment adapter factory in module:factory form",
    )
    p.add_argument(
        "--expected-rpc-protocol",
        default=None,
        help=(
            "Coordinator llama.cpp RPC protocol version (default "
            f"{EXPECTED_RPC_PROTOCOL}, matching llama.cpp b13501)"
        ),
    )
    p.add_argument(
        "--worker-protocol",
        default=None,
        help=(
            "Declared mobile worker RPC protocol version (for example rpc7 or "
            "7.0.0) to preflight against the coordinator"
        ),
    )
    p.add_argument(
        "--worker-registration",
        type=Path,
        default=None,
        help=(
            "JSON file containing a worker registration row/response or mDNS "
            "row with RPC protocol metadata"
        ),
    )
    p.add_argument(
        "--handshake-log",
        type=Path,
        default=None,
        help="llama-cli handshake/list-devices log to scan for RPC protocol mismatch",
    )
    p.add_argument("--json", action="store_true", help="Print JSON result to stdout")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if (
        args.expected_rpc_protocol is not None
        and normalize_rpc_protocol(args.expected_rpc_protocol) is None
    ):
        _console_print(
            "ERROR: --expected-rpc-protocol must be a version such as 12.0.0 or rpc12.",
            file=sys.stderr,
        )
        return 2
    device_label = args.device_label or "Galaxy S23"
    if device_label != "Galaxy S23" and not args.host and not args.operator_config:
        _console_print(
            f"ERROR: --host or --operator-config is required when targeting {device_label}; "
            "phone endpoints are not inferred.",
            file=sys.stderr,
        )
        return 2
    operator_config: MobileOperatorConfig | None = None
    join_adapter: JoinAdapter | None = None
    if args.join_load:
        missing: list[str] = []
        if not args.allow_live_join:
            missing.append("--allow-live-join")
        if not args.allow_configuration_changes:
            missing.append("--allow-configuration-changes")
        if not args.live:
            missing.append("--live (probe/dry-run cannot launch)")
        if not args.operator_config:
            missing.append("--operator-config with explicit model, device, endpoints, layer ramp, and temperature limit")
        if not args.launch_adapter:
            missing.append("--launch-adapter module:factory")
        if missing:
            _console_print(
                "ERROR: controlled mobile join is blocked; missing "
                + ", ".join(missing)
                + ". No discovery, launch, inference, or device operation was attempted.",
                file=sys.stderr,
            )
            return 2
        try:
            operator_config = load_mobile_operator_config(args.operator_config)
            if args.model_id and args.model_id != operator_config.model_id:
                raise ValueError("--model-id conflicts with operator config model_id")
            if args.device_label and args.device_label != operator_config.device_label:
                raise ValueError("--device-label conflicts with operator config device_label")
            if args.host is not None or args.port is not None:
                if args.host is None or args.port is None:
                    raise ValueError("--host and --port must be supplied together")
                explicit_endpoint = f"{args.host}:{args.port}"
                if explicit_endpoint != operator_config.phone_endpoint:
                    raise ValueError("--host/--port conflicts with operator config phone_endpoint")
            if args.core_rpc is not None:
                configured_core = tuple(
                    endpoint.strip()
                    for endpoint in args.core_rpc.split(",")
                    if endpoint.strip()
                )
                if configured_core != operator_config.core_endpoints:
                    raise ValueError("--core-rpc conflicts with operator config core_endpoints")
            if args.layers is not None and args.layers != operator_config.start_layers:
                raise ValueError("--layers conflicts with operator config start_layers")
            if args.layers_step is not None and args.layers_step != operator_config.layers_step:
                raise ValueError("--layers-step conflicts with operator config layers_step")
            if args.max_layers is not None and args.max_layers != operator_config.max_layers:
                raise ValueError("--max-layers conflicts with operator config max_layers")
            if args.llama_cli is None:
                raise ValueError("--llama-cli must be explicit for live qualification")
            join_adapter = load_join_adapter(args.launch_adapter, operator_config)
        except Exception as exc:
            _console_print(
                f"ERROR: mobile launch configuration blocked: {exc}. "
                "No discovery, launch, inference, or device operation was attempted.",
                file=sys.stderr,
            )
            return 2
    elif args.probe or args.live:
        missing = [
            name for name, value in (
                ("--host", args.host),
                ("--port", args.port),
                ("--device-label", args.device_label),
                ("--core-rpc", args.core_rpc),
                ("--llama-cli", args.llama_cli),
            )
            if value is None
        ]
        if missing:
            _console_print(
                "ERROR: live discovery is blocked; missing explicit "
                + ", ".join(missing)
                + ". No device operation was attempted.",
                file=sys.stderr,
            )
            return 2
    dry_run = not args.probe and not args.live
    if operator_config is not None:
        phone_host, phone_port = _split_endpoint(operator_config.phone_endpoint, "phone_endpoint")
        core_rpc = operator_config.core_rpc
        active_device_label = operator_config.device_label
        active_start_layers = operator_config.start_layers
        active_layers_step = operator_config.layers_step
        active_max_layers = operator_config.max_layers
        active_model_id = operator_config.model_id
        device_id = operator_config.device_id
        temperature_limit_c = operator_config.temperature_limit_c
    else:
        phone_host = args.host or DEFAULT_PHONE_HOST
        phone_port = args.port if args.port is not None else DEFAULT_PHONE_PORT
        core_rpc = args.core_rpc if args.core_rpc is not None else DEFAULT_CORE_RPC
        active_device_label = device_label
        active_start_layers = args.layers if args.layers is not None else DEFAULT_START_LAYERS
        active_layers_step = args.layers_step if args.layers_step is not None else DEFAULT_LAYERS_STEP
        active_max_layers = args.max_layers if args.max_layers is not None else DEFAULT_MAX_LAYERS
        active_model_id = args.model_id
        device_id = None
        temperature_limit_c = None
    cfg = QualifyConfig(
        phone_host=phone_host,
        phone_port=phone_port,
        core_rpc=core_rpc,
        llama_cli=args.llama_cli or DEFAULT_LLAMA_CLI,
        dry_run=dry_run,
        probe=bool(args.probe),
        start_layers=active_start_layers,
        layers_step=active_layers_step,
        max_layers=active_max_layers,
        report_dir=args.report_dir,
        device_label=active_device_label,
        device_id=device_id,
        join_load=bool(args.join_load),
        allow_live_join=bool(args.allow_live_join),
        allow_configuration_changes=bool(args.allow_configuration_changes),
        expected_model_id=active_model_id,
        expected_configuration_id=(
            operator_config.configuration_id if operator_config is not None else None
        ),
        temperature_limit_c=temperature_limit_c,
        expected_rpc_protocol=(
            normalize_rpc_protocol(args.expected_rpc_protocol) or EXPECTED_RPC_PROTOCOL
        ),
        worker_protocol=args.worker_protocol,
        worker_registration_path=args.worker_registration,
        handshake_log_path=args.handshake_log,
    )
    result = run_qualification(cfg, join_adapter=join_adapter)
    path = write_report(result, report_dir=args.report_dir)

    _console_print(f"Report: {path}")
    _console_print(
        f"Dry-run: {result['dry_run']}  Probe: {result['probe']}  "
        f"Joined load: {result['joined_live_load']}"
    )
    _console_print(f"Layer plan: {result['layer_plan']} (active={result['active_layers']})")
    _console_print("Gates:")
    for g in result["gates"]:
        _console_print(f"  [{g['status']:7}] {g['label']}: {g['detail']}")
    cvs = result["capacity_vs_speed"]
    _console_print(
        f"Capacity vs speed: verdict={cvs['verdict']} "
        f"adds_capacity={cvs['adds_capacity']} adds_speed={cvs['adds_speed']}"
    )
    protocol = result.get("protocol_compatibility") or {}
    _console_print(
        f"RPC protocol: expected={protocol.get('expected_protocol')} "
        f"worker={protocol.get('worker_protocol')} "
        f"compatible={protocol.get('compatible')} mismatch={protocol.get('mismatch')}"
    )
    if protocol.get("mismatch") is True:
        _console_print(
            f"QUALIFICATION FAILED (RPC protocol): {protocol.get('message') or protocol.get('detail')}",
            file=sys.stderr,
        )
    if args.json:
        _console_print(json.dumps(result, indent=2, default=str))
    if args.join_load and not result["joined_live_load"]:
        return 2
    if protocol.get("mismatch") is True:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
