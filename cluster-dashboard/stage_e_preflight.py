#!/usr/bin/env python3
"""Offline Stage E capacity preflight for an explicitly selected local GGUF."""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import ipaddress
import json
import math
import os
from pathlib import Path, PureWindowsPath
from typing import Any, Sequence
from urllib.parse import urlsplit

from capacity import MemoryPool, evaluate_capacity
from model_profile import profile_gguf

DEFAULT_CONTEXT_TOKENS = 2048
DEFAULT_KV_MIB_AT_2048 = 64.0
DEFAULT_POOL_SNAPSHOT_MAX_AGE_SECONDS = 120.0
POOL_FIELDS = (
    "name",
    "kind",
    "total_mib",
    "free_mib",
    "host",
    "device_id",
    "shared_group",
)


def _local_path(raw_path: str, label: str) -> Path:
    if not raw_path.strip():
        raise ValueError(f"{label} path must not be empty")
    stripped = raw_path.strip()
    windows_path = PureWindowsPath(stripped)
    if stripped.startswith(("\\\\", "//")) or windows_path.drive.startswith("\\\\"):
        raise ValueError(f"{label} must be a local path, not a network share")
    path = Path(stripped)
    if not path.is_absolute():
        raise ValueError(f"{label} path must be absolute")

    if os.name == "nt":
        drive = PureWindowsPath(str(path)).drive
        if drive:
            drive_root = f"{drive}\\"
            get_drive_type = ctypes.windll.kernel32.GetDriveTypeW
            get_drive_type.argtypes = [ctypes.c_wchar_p]
            get_drive_type.restype = ctypes.c_uint
            drive_type = get_drive_type(drive_root)
            if drive_type == 4:
                raise ValueError(f"{label} must not be on a mapped network drive")
    return path.resolve()


def _finite_number(value: Any, field: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"pool {field} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < minimum:
        raise ValueError(f"pool {field} must be finite and >= {minimum:g}")
    return number


def _snapshot_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"pool snapshot is missing {field}")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"pool snapshot {field} must be a valid ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"pool snapshot {field} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _validate_snapshot_metadata(
    raw: Any,
    *,
    now: datetime | None = None,
    max_age_seconds: float = DEFAULT_POOL_SNAPSHOT_MAX_AGE_SECONDS,
) -> dict[str, Any]:
    """Validate exporter metadata; unwrapped operator arrays remain unverified."""
    if not math.isfinite(max_age_seconds) or max_age_seconds <= 0:
        raise ValueError("maximum pool snapshot age must be finite and greater than zero")
    if isinstance(raw, list):
        return {
            "status": "unverified",
            "reason": "operator-supplied pool list has no provenance or observation time",
        }
    if not isinstance(raw, dict):
        return {"status": "unverified"}

    marker_fields = {"schema", "source", "observed_at", "collected_at", "freshness"}
    if not marker_fields.intersection(raw):
        return {
            "status": "unverified",
            "reason": "operator-supplied pool object has no provenance or observation time",
        }
    if raw.get("schema") != "stage_e_pools_v1":
        raise ValueError("pool snapshot has an unsupported or missing schema")

    source = raw.get("source")
    if not isinstance(source, dict) or source.get("type") != "local_dashboard_api":
        raise ValueError("pool snapshot provenance must be local_dashboard_api")
    source_url = source.get("url")
    if not isinstance(source_url, str):
        raise ValueError("pool snapshot provenance is missing its source URL")
    try:
        parsed_url = urlsplit(source_url)
        hostname = (parsed_url.hostname or "").rstrip(".").lower()
        loopback = hostname == "localhost" or ipaddress.ip_address(hostname).is_loopback
        port = parsed_url.port
    except (ValueError, TypeError) as exc:
        raise ValueError("pool snapshot source URL is invalid") from exc
    if (
        parsed_url.scheme != "http"
        or not loopback
        or parsed_url.username is not None
        or parsed_url.password is not None
        or parsed_url.path != "/api/state"
        or parsed_url.query
        or parsed_url.fragment
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError("pool snapshot source must be a loopback /api/state URL")

    observed = _snapshot_timestamp(raw.get("observed_at"), "observed_at")
    collected = _snapshot_timestamp(raw.get("collected_at"), "collected_at")
    clock = now or datetime.now(timezone.utc)
    if clock.tzinfo is None or clock.utcoffset() is None:
        raise ValueError("pool snapshot validation clock must include a timezone")
    clock = clock.astimezone(timezone.utc)
    if collected < observed:
        raise ValueError("pool snapshot collection time precedes its observation time")
    if collected > clock:
        raise ValueError("pool snapshot collection timestamp is in the future")

    age = (clock - observed).total_seconds()
    if age < 0:
        raise ValueError("pool snapshot observation timestamp is in the future")
    if age > max_age_seconds:
        raise ValueError(
            f"pool snapshot is stale ({age:.1f}s old; limit {max_age_seconds:g}s)"
        )

    freshness = raw.get("freshness")
    if not isinstance(freshness, dict) or freshness.get("status") != "fresh":
        raise ValueError("pool snapshot freshness metadata is missing or not fresh")
    collected_age = (collected - observed).total_seconds()
    declared_age = _finite_number(freshness.get("age_seconds"), "freshness.age_seconds")
    if abs(declared_age - collected_age) > 1.0:
        raise ValueError("pool snapshot freshness age does not match its timestamps")
    declared_limit = _finite_number(
        freshness.get("max_age_seconds"), "freshness.max_age_seconds", minimum=0.000001
    )
    if declared_age > declared_limit + 1.0:
        raise ValueError("pool snapshot age exceeds its declared freshness limit")

    rows = raw.get("pools")
    if not isinstance(rows, list) or not rows:
        raise ValueError("pool snapshot must contain a non-empty pools array")
    pool_provenance: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"pool snapshot pool {index} must be an object")
        endpoint = row.get("endpoint")
        source_name = row.get("source")
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError(f"pool snapshot pool {index} is missing its endpoint provenance")
        if source_name not in {
            "dashboard.rpc.rpc_free",
            "dashboard.rpc.estimated_available",
        }:
            raise ValueError(f"pool snapshot pool {index} has invalid source provenance")
        pool_observed = _snapshot_timestamp(row.get("observed_at"), f"pools[{index}].observed_at")
        if pool_observed != observed:
            raise ValueError(f"pool snapshot pool {index} observation does not match the snapshot")
        pool_freshness = row.get("freshness")
        if not isinstance(pool_freshness, dict) or pool_freshness.get("status") != "fresh":
            raise ValueError(f"pool snapshot pool {index} is not marked fresh")
        pool_age = _finite_number(
            pool_freshness.get("age_seconds"), f"pools[{index}].freshness.age_seconds"
        )
        pool_limit = _finite_number(
            pool_freshness.get("max_age_seconds"),
            f"pools[{index}].freshness.max_age_seconds",
            minimum=0.000001,
        )
        if (
            abs(pool_age - collected_age) > 1.0
            or abs(pool_limit - declared_limit) > 1e-6
        ):
            raise ValueError(f"pool snapshot pool {index} freshness metadata is inconsistent")
        pool_provenance.append({
            "endpoint": endpoint,
            "source": source_name,
            "observed_at": pool_observed.isoformat(),
        })

    return {
        "status": "fresh",
        "source": source_url,
        "observed_at": observed.isoformat(),
        "collected_at": collected.isoformat(),
        "age_seconds": round(age, 3),
        "max_age_seconds": max_age_seconds,
        "pools": pool_provenance,
    }


def _parse_pools(raw: Any) -> list[MemoryPool]:
    """Parse and validate a local JSON array (or an object containing pools)."""
    if isinstance(raw, dict):
        raw = raw.get("pools")
    if not isinstance(raw, list) or not raw:
        raise ValueError("pools JSON must be a non-empty array of pool objects")

    pools: list[MemoryPool] = []
    for index, row in enumerate(raw):
        prefix = f"pool {index}"
        if not isinstance(row, dict):
            raise ValueError(f"{prefix} must be an object")
        missing = [field for field in POOL_FIELDS if field not in row]
        if missing:
            raise ValueError(f"{prefix} missing required fields: {', '.join(missing)}")
        for field in ("name", "kind", "host", "device_id", "shared_group"):
            if not isinstance(row[field], str):
                raise ValueError(f"{prefix} {field} must be a string")
        if not row["name"].strip():
            raise ValueError(f"{prefix} name must not be empty")

        total = _finite_number(row["total_mib"], "total_mib")
        free = _finite_number(row["free_mib"], "free_mib")
        if free > total:
            raise ValueError(f"{prefix} free_mib must not exceed total_mib")
        try:
            pools.append(
                MemoryPool(
                    name=row["name"],
                    kind=row["kind"],
                    total_mib=total,
                    free_mib=free,
                    host=row["host"],
                    device_id=row["device_id"],
                    shared_group=row["shared_group"],
                )
            )
        except ValueError as exc:
            raise ValueError(f"{prefix}: {exc}") from exc
    return pools


def load_pool_snapshot(
    path: Path,
    *,
    now: datetime | None = None,
    max_age_seconds: float = DEFAULT_POOL_SNAPSHOT_MAX_AGE_SECONDS,
) -> tuple[list[MemoryPool], dict[str, Any]]:
    """Load pools and validate freshness/provenance when exporter metadata exists."""
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read pools JSON: {exc}") from exc

    metadata = _validate_snapshot_metadata(
        raw, now=now, max_age_seconds=max_age_seconds
    )
    pools = _parse_pools(raw)
    if metadata["status"] == "fresh" and len(metadata["pools"]) != len(pools):
        raise ValueError("pool snapshot provenance rows do not match its pool rows")
    return pools, metadata


def load_pools(path: Path) -> list[MemoryPool]:
    """Load pools while validating any supplied snapshot provenance."""
    return load_pool_snapshot(path)[0]


def build_preflight(
    gguf_path: Path,
    pools: Sequence[MemoryPool],
    *,
    kv_mib: float | None = None,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    measured_decode_tok_s: float | None = None,
    min_interactive_tok_s: float | None = None,
    pool_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    profile = profile_gguf(gguf_path)
    if not profile["ok"] or profile["error"] is not None:
        raise ValueError(f"GGUF profiling failed: {profile['error'] or 'invalid file'}")
    weight_mib = profile["weight_mib"]
    if weight_mib is None or not math.isfinite(float(weight_mib)) or weight_mib <= 0:
        raise ValueError("GGUF profile did not provide a valid measured weight")

    if context_tokens <= 0:
        raise ValueError("context-tokens must be a positive integer")
    if kv_mib is None:
        # Match the scheduler's conservative context-based KV planning default.
        effective_kv_mib = max(
            DEFAULT_KV_MIB_AT_2048 / 2,
            (context_tokens / DEFAULT_CONTEXT_TOKENS) * DEFAULT_KV_MIB_AT_2048,
        )
        kv_source = "context_estimate"
    else:
        if not math.isfinite(kv_mib) or kv_mib < 0:
            raise ValueError("kv-mib must be finite and >= 0")
        effective_kv_mib = kv_mib
        kv_source = "explicit"

    verdict = evaluate_capacity(
        pools,
        float(weight_mib),
        kv_mib=effective_kv_mib,
        measured_decode_tok_s=measured_decode_tok_s,
        min_interactive_tok_s=min_interactive_tok_s,
    ).as_dict()
    pool_provenance = (pool_snapshot or {}).get("pools", [])
    observed_pools = []
    observed_totals: dict[str, float] = {}
    observed_free: dict[str, float] = {}
    unique_total_mib = 0.0
    unique_free_mib = 0.0
    for index, row in enumerate(verdict["pools"]):
        source = pool_provenance[index] if index < len(pool_provenance) else {}
        observed_pools.append({
            "name": row["name"],
            "kind": row["kind"],
            "total_mib": row["total_mib"],
            "free_mib": row["free_mib"],
            "counted": row["counted"],
            "endpoint": source.get("endpoint"),
            "source": source.get("source"),
            "observed_at": source.get("observed_at"),
        })
        if row["counted"]:
            kind = row["kind"]
            observed_totals[kind] = observed_totals.get(kind, 0.0) + row["total_mib"]
            observed_free[kind] = observed_free.get(kind, 0.0) + row["free_mib"]
            unique_total_mib += row["total_mib"]
            unique_free_mib += row["free_mib"]
    return {
        "ok": True,
        "weight_mib": float(weight_mib),
        "can_load": verdict["can_load"],
        "usable_speed": verdict["usable_speed"],
        "speed_status": verdict["speed_status"],
        "measured_decode_tok_s": verdict["measured_decode_tok_s"],
        "context_tokens": context_tokens,
        "kv_mib": effective_kv_mib,
        "kv_source": kv_source,
        "pool_snapshot": pool_snapshot or {
            "status": "unverified",
            "reason": "operator-supplied pool list has no provenance or observation time",
        },
        "memory_observed": {
            "status": (pool_snapshot or {}).get("status", "unverified"),
            "observed_at": (pool_snapshot or {}).get("observed_at"),
            "total_mib": unique_total_mib,
            "free_mib": unique_free_mib,
            "total_mib_by_kind": observed_totals,
            "free_mib_by_kind": observed_free,
            "pools": observed_pools,
        },
        "memory_predicted": {
            "weight_mib": float(weight_mib),
            "weight_source": "local_gguf_profile",
            "kv_mib": effective_kv_mib,
            "kv_source": kv_source,
            "required": verdict["required"],
        },
        "profile": {
            key: profile[key]
            for key in (
                "path",
                "architecture",
                "quant",
                "n_layers",
                "layer_sizes_mib",
                "embed_mib",
                "output_mib",
                "ctx_train",
                "moe",
            )
        },
        "capacity": verdict,
    }


def _nonnegative_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return value


def _positive_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return value


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Profile a local GGUF and compare its measured weight against an "
            "operator-supplied local memory-pool JSON snapshot. The snapshot "
            "is not probed or verified live. Does not load models or contact "
            "devices/network."
        )
    )
    parser.add_argument("--gguf", required=True, help="explicit local GGUF file path")
    parser.add_argument(
        "--pools-json",
        required=True,
        help="operator-supplied local pool snapshot JSON (not live-probed)",
    )
    parser.add_argument(
        "--max-pool-age-seconds",
        type=_positive_float,
        default=DEFAULT_POOL_SNAPSHOT_MAX_AGE_SECONDS,
        help=(
            "maximum accepted age for a provenance-stamped snapshot "
            f"(default: {DEFAULT_POOL_SNAPSHOT_MAX_AGE_SECONDS:g}s)"
        ),
    )
    parser.add_argument(
        "--kv-mib",
        type=_nonnegative_float,
        help="explicit KV-cache MiB; otherwise estimated from context length",
    )
    parser.add_argument(
        "--context-tokens",
        type=_positive_int,
        default=DEFAULT_CONTEXT_TOKENS,
        help=f"context override (default: {DEFAULT_CONTEXT_TOKENS})",
    )
    parser.add_argument(
        "--measured-decode-tok-s",
        type=_nonnegative_float,
        help="optional real measured decode rate in tokens/second",
    )
    parser.add_argument(
        "--min-interactive-tok-s",
        type=_nonnegative_float,
        help="optional threshold for classifying a supplied speed measurement",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        gguf_path = _local_path(args.gguf, "GGUF")
        pools_path = _local_path(args.pools_json, "pools JSON")
        pools, pool_snapshot = load_pool_snapshot(
            pools_path,
            max_age_seconds=float(args.max_pool_age_seconds),
        )
        result = build_preflight(
            gguf_path,
            pools,
            kv_mib=args.kv_mib,
            context_tokens=args.context_tokens,
            measured_decode_tok_s=args.measured_decode_tok_s,
            min_interactive_tok_s=args.min_interactive_tok_s,
            pool_snapshot=pool_snapshot,
        )
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
