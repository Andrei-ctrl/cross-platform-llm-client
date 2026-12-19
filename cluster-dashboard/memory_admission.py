#!/usr/bin/env python3
"""Fail-closed GGUF-aware memory admission controller.

The controller validates the *final* llama-server command/placement before a
process is spawned:

* exact per-device weight bytes are derived from actual GGUF tensor sizes and
  the concrete layer ranges assigned to each ordered device slot;
* per-device usable budgets are recomputed from reported free/total memory
  after OS/application safety reserves, KV cache share, compute buffers and
  RPC overhead; unified/shared mobile pools are counted once;
* ``--rpc``, ``--device`` and ``--tensor-split`` in the final argv must agree
  with the ordered device snapshot and placement;
* malformed/invalid model metadata fails closed.

No sizes are fabricated.  Tests may supply an explicit ``ModelSizeTable`` (or
``layer_bytes``/``layer_sizes_mib``/``tensor_sizes``) instead of a GGUF file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import shlex
from typing import Any

import launch_plan as _launch_plan
from gguf_inspect import (
    GGUFInfo,
    ModelSizeTable,
    size_table_from_explicit,
    size_table_from_tensor_sizes,
    inspect_gguf,
)
from layer_split import (
    COMPUTE_BUFFER_MIB,
    RPC_OVERHEAD_MIB,
    classify,
    safety_margin_mib,
)

MIB = 1024.0 * 1024.0
SCHEMA_VERSION = 1

# Same conservative estimator used by distributed.estimate_kv_mib when the
# caller does not supply a measured/placement KV value.
def estimate_kv_mib(ctx: int | None, approx_params: int | None = None) -> float:
    if ctx is None:
        return 0.0
    params = approx_params or 1_000_000_000
    try:
        scale = max(0.02, float(params) / 1_000_000_000)
        return max(0.0, (float(ctx) / 2048.0) * 64.0 * scale)
    except (TypeError, ValueError):
        return max(0.0, (float(ctx) / 2048.0) * 64.0)


class AdmissionError(ValueError):
    """Structured fail-closed admission rejection."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "admission_rejected",
        deficits: Sequence[Mapping[str, Any]] | None = None,
        evidence: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.deficits = [dict(row) for row in (deficits or [])]
        self.evidence = dict(evidence or {})

    @property
    def deficit_mib(self) -> float:
        return sum(float(row.get("deficit_mib") or 0) for row in self.deficits)

    @property
    def suggested_reduction(self) -> list[dict[str, Any]]:
        return [
            dict(row.get("suggested_reduction") or {})
            for row in self.deficits
            if row.get("suggested_reduction")
        ]

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "ok": False,
            "schema": SCHEMA_VERSION,
            "code": self.code,
            "error": str(self),
            "deficit_mib": round(self.deficit_mib, 3),
            "deficits": [dict(row) for row in self.deficits],
        }
        if self.evidence:
            data["evidence"] = dict(self.evidence)
        return data

    to_dict = as_dict
    as_dict_evidence = as_dict


# Alternate names for callers.
CapacityDeficitError = AdmissionError
MemoryAdmissionError = AdmissionError


def _normalize_endpoint(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    host, sep, port = text.rpartition(":")
    if not sep or not port.isdigit():
        return text.lower()
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return f"{host}:{int(port)}"


def _fmt_mib(value: float) -> str:
    rounded = round(float(value), 1)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.1f}"


def _as_positive_float(value: Any, label: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdmissionError(f"{label} must be numeric", code="invalid_command")
    number = float(value)
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        condition = ">= 0" if allow_zero else "> 0"
        raise AdmissionError(f"{label} must be finite and {condition}", code="invalid_command")
    return number


def _parse_split_values(raw: Any, *, label: str) -> list[float]:
    if isinstance(raw, (list, tuple)):
        parts = [str(part).strip() for part in raw]
    else:
        text = str(raw or "").strip()
        if not text:
            raise AdmissionError(f"{label} is empty", code="invalid_command")
        parts = [part.strip() for part in text.split(",")]
    if not parts or any(not part for part in parts):
        raise AdmissionError(f"invalid {label}: {raw!r}", code="invalid_command")
    values: list[float] = []
    for part in parts:
        try:
            number = float(part)
        except ValueError as exc:
            raise AdmissionError(
                f"invalid {label} value {part!r}", code="invalid_command"
            ) from exc
        if not math.isfinite(number) or number <= 0:
            raise AdmissionError(
                f"{label} values must be finite and > 0 (got {part!r})",
                code="invalid_command",
            )
        values.append(number)
    return values


def _parse_csv_text(raw: Any, *, label: str) -> list[str]:
    text = str(raw or "").strip()
    if not text:
        raise AdmissionError(f"{label} is empty", code="invalid_command")
    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise AdmissionError(f"invalid {label}: {raw!r}", code="invalid_command")
    return parts


def _argv_flags(argv: Sequence[Any]) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    tokens = [str(token) for token in argv]
    for flag in ("--rpc", "--device", "--tensor-split"):
        found: list[str] = []
        for index, token in enumerate(tokens):
            if token == flag:
                if index + 1 >= len(tokens):
                    raise AdmissionError(
                        f"argv flag {flag} is missing its value",
                        code="invalid_command",
                    )
                found.append(tokens[index + 1])
        values[flag] = found
    return values


def _splits_equivalent(left: Sequence[float], right: Sequence[float]) -> bool:
    if len(left) != len(right) or not left:
        return False
    left_sum = sum(left)
    right_sum = sum(right)
    if left_sum <= 0 or right_sum <= 0:
        return False
    return all(
        abs((a / left_sum) - (b / right_sum)) < 1e-3
        for a, b in zip(left, right)
    )


def _row_split_value(row: Mapping[str, Any]) -> float | None:
    for key in ("split", "layers"):
        value = row.get(key)
        if value is None or value == "" or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number > 0:
            return number
    return None


def _row_layer_range(row: Mapping[str, Any]) -> tuple[int, int] | None:
    raw = row.get("layer_range")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            start = int(raw[0])
            end = int(raw[1])
        except (TypeError, ValueError):
            return None
        return start, end
    return None


def _resolve_model_sizes(
    *,
    model_path: str | Path | None,
    gguf_info: GGUFInfo | Mapping[str, Any] | None,
    model_sizes: ModelSizeTable | Mapping[str, Any] | None,
    layer_bytes: Sequence[int | float] | None,
    layer_sizes_mib: Sequence[int | float] | None,
    tensor_sizes: Mapping[str, int | float] | None,
    tensor_size_units: str,
    embedding_bytes: int | None,
    output_bytes: int | None,
    norm_bytes: int | None,
    other_bytes: int | None,
    allow_missing_model: bool,
    strict_data: bool,
) -> tuple[ModelSizeTable | None, dict[str, Any]]:
    evidence: dict[str, Any] = {"source": None}

    def apply_overrides(table: ModelSizeTable) -> ModelSizeTable:
        return table.with_non_layer(
            embedding_bytes=embedding_bytes,
            output_bytes=output_bytes,
            norm_bytes=norm_bytes,
            other_bytes=other_bytes,
        )

    explicit_layers = layer_bytes is not None or layer_sizes_mib is not None or tensor_sizes is not None
    if explicit_layers:
        if layer_bytes is not None and layer_sizes_mib is not None:
            raise AdmissionError(
                "provide either layer_bytes or layer_sizes_mib, not both",
                code="invalid_model_sizes",
            )
        try:
            if tensor_sizes is not None:
                table = size_table_from_tensor_sizes(
                    tensor_sizes, units=tensor_size_units
                )
                if layer_bytes is not None or layer_sizes_mib is not None:
                    raise ValueError(
                        "tensor_sizes cannot be combined with layer_bytes/layer_sizes_mib"
                    )
            else:
                table = size_table_from_explicit(
                    layer_bytes=layer_bytes,
                    layer_sizes_mib=layer_sizes_mib,
                    embedding_bytes=embedding_bytes or 0,
                    output_bytes=output_bytes or 0,
                    norm_bytes=norm_bytes or 0,
                    other_bytes=other_bytes or 0,
                )
            table = apply_overrides(table)
        except (TypeError, ValueError) as exc:
            raise AdmissionError(
                f"invalid explicit model size table: {exc}",
                code="invalid_model_sizes",
            ) from exc
        evidence = {"source": table.source, "sizes": table.as_dict()}
    elif model_sizes is not None:
        try:
            if isinstance(model_sizes, ModelSizeTable):
                table = model_sizes
            elif isinstance(model_sizes, Mapping):
                table = size_table_from_explicit(
                    layer_bytes=model_sizes.get("layer_bytes"),
                    layer_sizes_mib=model_sizes.get("layer_sizes_mib"),
                    n_layers=model_sizes.get("n_layers") if not model_sizes.get("layer_bytes") and not model_sizes.get("layer_sizes_mib") else None,
                    embedding_bytes=int(model_sizes.get("embedding_bytes") or 0),
                    output_bytes=int(model_sizes.get("output_bytes") or 0),
                    norm_bytes=int(model_sizes.get("norm_bytes") or 0),
                    other_bytes=int(model_sizes.get("other_bytes") or 0),
                    moe=model_sizes.get("moe"),
                    architecture=model_sizes.get("architecture"),
                    expert_bytes=int(model_sizes.get("expert_bytes") or 0),
                )
            else:
                raise TypeError("model_sizes must be ModelSizeTable or mapping")
            table = apply_overrides(table)
        except (TypeError, ValueError) as exc:
            raise AdmissionError(
                f"invalid model size table: {exc}",
                code="invalid_model_sizes",
            ) from exc
        evidence = {"source": table.source, "sizes": table.as_dict()}
    elif gguf_info is not None:
        if isinstance(gguf_info, GGUFInfo):
            info = gguf_info
        elif isinstance(gguf_info, Mapping):
            if not gguf_info.get("ok", True):
                raise AdmissionError(
                    f"invalid or malformed GGUF model: {gguf_info.get('error') or 'inspection failed'}",
                    code="invalid_gguf",
                    evidence={"gguf": dict(gguf_info)},
                )
            try:
                table = size_table_from_explicit(
                    layer_bytes=gguf_info.get("layer_bytes"),
                    layer_sizes_mib=gguf_info.get("layer_sizes_mib")
                    if not gguf_info.get("layer_bytes")
                    else None,
                    n_layers=gguf_info.get("n_layers"),
                    embedding_bytes=int(gguf_info.get("embedding_bytes") or 0),
                    output_bytes=int(gguf_info.get("output_bytes") or 0),
                    norm_bytes=int(gguf_info.get("norm_bytes") or 0),
                    other_bytes=int(gguf_info.get("other_bytes") or 0),
                    moe=gguf_info.get("moe"),
                    architecture=gguf_info.get("architecture"),
                    expert_bytes=int(sum(gguf_info.get("layer_expert_bytes") or [])),
                    source="gguf",
                )
            except (TypeError, ValueError) as exc:
                raise AdmissionError(
                    f"invalid GGUF size table: {exc}",
                    code="invalid_gguf",
                    evidence={"gguf": dict(gguf_info)},
                ) from exc
            table = apply_overrides(table)
            evidence = {"source": "gguf", "sizes": table.as_dict()}
            info = None
        else:
            raise AdmissionError(
                "gguf_info must be GGUFInfo or mapping", code="invalid_model_sizes"
            )
        if info is not None:
            if not info.ok:
                raise AdmissionError(
                    f"invalid or malformed GGUF model {info.path!r}: {info.error}",
                    code="invalid_gguf",
                    evidence={"gguf": info.as_dict()},
                )
            if strict_data and info.data_truncated:
                raise AdmissionError(
                    f"invalid or malformed GGUF model {info.path!r}: tensor payload truncated",
                    code="invalid_gguf",
                    evidence={"gguf": info.as_dict()},
                )
            table = info.size_table
            if table is None:
                raise AdmissionError(
                    f"invalid GGUF model {info.path!r}: no tensor size table",
                    code="invalid_gguf",
                    evidence={"gguf": info.as_dict()},
                )
            table = apply_overrides(table)
            evidence = {"source": "gguf", "sizes": table.as_dict(), "gguf": info.as_dict()}
    elif model_path is not None:
        path = Path(model_path)
        if not path.is_file():
            if allow_missing_model:
                return None, {
                    "source": "unavailable",
                    "path": str(path),
                    "reason": "model file not found (legacy compatibility mode)",
                }
            raise AdmissionError(
                f"Memory admission rejected launch: model file is unavailable: {path}",
                code="model_unavailable",
                evidence={"model_path": str(path)},
            )
        info = inspect_gguf(path)
        if not info.ok:
            raise AdmissionError(
                f"Memory admission rejected launch: invalid or malformed GGUF model "
                f"{str(path)!r}: {info.error}",
                code="invalid_gguf",
                evidence={"gguf": info.as_dict()},
            )
        if strict_data and info.data_truncated:
            raise AdmissionError(
                f"Memory admission rejected launch: GGUF tensor payload is truncated "
                f"for {str(path)!r}",
                code="invalid_gguf",
                evidence={"gguf": info.as_dict()},
            )
        table = info.size_table
        if table is None:
            raise AdmissionError(
                f"Memory admission rejected launch: GGUF model {str(path)!r} has no "
                "tensor size metadata",
                code="invalid_gguf",
                evidence={"gguf": info.as_dict()},
            )
        table = apply_overrides(table)
        evidence = {"source": "gguf", "sizes": table.as_dict(), "gguf": info.as_dict()}
    else:
        if allow_missing_model:
            return None, {"source": "unavailable", "reason": "no model path supplied"}
        raise AdmissionError(
            "Memory admission rejected launch: model metadata is required "
            "(provide model_path, gguf_info, or explicit size table).",
            code="model_metadata_missing",
        )

    if table is None or table.total_bytes <= 0:
        raise AdmissionError(
            "Memory admission rejected launch: model metadata declares zero tensor bytes.",
            code="invalid_model_sizes",
            evidence=evidence,
        )
    return table, evidence


def _resolve_device_rows(
    devices: Sequence[Mapping[str, Any]] | None,
    placement: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if devices is not None:
        rows = [dict(row) for row in devices if isinstance(row, Mapping)]
        source = "devices"
    elif isinstance(placement, Mapping):
        raw = placement.get("predicted_devices") or placement.get("devices") or []
        rows = [dict(row) for row in raw if isinstance(row, Mapping)]
        source = "placement"
    else:
        rows = []
        source = "none"
    if isinstance(placement, Mapping) and source == "devices" and rows:
        # Fill missing memory/placement fields from matching placement rows,
        # matching persistent keys first and never collapsing same literal id
        # from different endpoints.
        placement_rows = placement.get("predicted_devices") or placement.get("devices") or []
        by_key: dict[str, dict[str, Any]] = {}
        by_id_endpoint: dict[tuple[str, str], list[dict[str, Any]]] = {}
        by_endpoint: dict[str, list[dict[str, Any]]] = {}
        for raw in placement_rows:
            if not isinstance(raw, Mapping):
                continue
            item = dict(raw)
            endpoint = _normalize_endpoint(item.get("endpoint"))
            key = str(
                item.get("device_key")
                or item.get("persistent_device_key")
                or item.get("backend_id")
                or ""
            ).strip()
            if key:
                by_key[key] = item
            rid = str(item.get("id") or "").strip().casefold()
            if endpoint and rid:
                by_id_endpoint.setdefault((endpoint, rid), []).append(item)
            if endpoint:
                by_endpoint.setdefault(endpoint, []).append(item)
        merged: list[dict[str, Any]] = []
        for row in rows:
            endpoint = _normalize_endpoint(row.get("endpoint"))
            key = str(
                row.get("device_key")
                or row.get("persistent_device_key")
                or row.get("backend_id")
                or ""
            ).strip()
            candidate = by_key.get(key) if key else None
            if candidate is None:
                rid = str(row.get("id") or "").strip().casefold()
                matches = by_id_endpoint.get((endpoint, rid)) or [] if rid else []
                if len(matches) == 1:
                    candidate = matches[0]
            if candidate is None:
                matches = by_endpoint.get(endpoint) or []
                if len(matches) == 1 and not key:
                    candidate = matches[0]
            if candidate is not None:
                combined = dict(candidate)
                combined.update(row)
                merged.append(combined)
            else:
                merged.append(row)
        rows = merged
    return rows


def _resolve_command(
    *,
    argv: Sequence[Any] | None,
    placement: Mapping[str, Any] | None,
    rows: list[dict[str, Any]],
    tensor_split: Any,
    rpc: str | None,
    device_ids: Sequence[str] | None,
) -> dict[str, Any]:
    command: dict[str, Any] = {
        "argv": [str(token) for token in argv] if argv is not None else None,
        "source": "argv" if argv is not None else "placement",
    }
    if argv is not None:
        flags = _argv_flags(argv)
        for flag in ("--rpc", "--device", "--tensor-split"):
            values = flags[flag]
            if len(values) != 1:
                raise AdmissionError(
                    f"final command must contain exactly one {flag} flag "
                    f"(found {len(values)})",
                    code="invalid_command",
                )
        rpc_text = flags["--rpc"][0]
        device_text = flags["--device"][0]
        split_text = flags["--tensor-split"][0]
        command["rpc_text"] = rpc_text
        command["device_text"] = device_text
        command["tensor_split_text"] = split_text
    else:
        if tensor_split is None and isinstance(placement, Mapping):
            tensor_split = placement.get("tensor_split")
        if tensor_split is not None:
            split_text = str(tensor_split).strip()
        else:
            row_split_parts = []
            for row in rows:
                value = row.get("split")
                if value is None or value == "":
                    value = row.get("layers")
                if value is None or value == "":
                    value = 1
                row_split_parts.append(str(value))
            split_text = ",".join(row_split_parts) if rows else ""
        if rpc is not None:
            rpc_text = str(rpc).strip()
        elif isinstance(placement, Mapping) and placement.get("rpc"):
            rpc_text = str(placement.get("rpc")).strip()
        else:
            endpoints: list[str] = []
            for row in rows:
                endpoint = _normalize_endpoint(row.get("endpoint"))
                if endpoint and endpoint not in endpoints:
                    endpoints.append(endpoint)
            rpc_text = ",".join(endpoints)
        if device_ids is not None:
            command["device_text"] = ",".join(str(item) for item in device_ids)
        else:
            command["device_text"] = ",".join(
                str(row.get("id") or f"RPC{index}") for index, row in enumerate(rows)
            )
        command["rpc_text"] = rpc_text
        command["tensor_split_text"] = split_text

    rpc_parts = _parse_csv_text(command["rpc_text"], label="--rpc")
    rpc_norm = [_normalize_endpoint(part) for part in rpc_parts]
    if any(not part for part in rpc_norm):
        raise AdmissionError("--rpc contains an empty endpoint", code="invalid_command")
    if len(set(rpc_norm)) != len(rpc_norm):
        raise AdmissionError(
            f"--rpc contains duplicate endpoint(s): {rpc_norm}",
            code="invalid_command",
        )
    device_parts = _parse_csv_text(command["device_text"], label="--device")
    if len(set(part.upper() for part in device_parts)) != len(device_parts):
        raise AdmissionError(
            f"--device contains duplicate device id(s): {device_parts}",
            code="invalid_command",
        )
    split_text = command["tensor_split_text"]
    split_values = _parse_split_values(split_text, label="--tensor-split")
    command["rpc"] = rpc_norm
    command["device_ids"] = device_parts
    command["tensor_split_values"] = split_values
    command["tensor_split_text"] = ",".join(
        str(int(part)) if float(part).is_integer() else str(part)
        for part in split_values
    )

    row_count = len(rows)
    if row_count == 0:
        raise AdmissionError(
            "cannot validate launch admission without ordered device rows",
            code="invalid_placement",
        )
    if len(device_parts) != row_count:
        raise AdmissionError(
            f"Memory admission rejected launch: --device cardinality "
            f"{len(device_parts)} does not match ordered device count {row_count}.",
            code="command_device_mismatch",
            evidence={"command": command, "device_count": row_count},
        )
    if len(split_values) != row_count:
        raise AdmissionError(
            f"Memory admission rejected launch: --tensor-split cardinality "
            f"{len(split_values)} does not match ordered device count {row_count}.",
            code="tensor_split_cardinality",
            evidence={"command": command, "device_count": row_count},
        )

    expected_endpoints: list[str] = []
    for index, row in enumerate(rows):
        endpoint = _normalize_endpoint(row.get("endpoint"))
        if not endpoint:
            raise AdmissionError(
                f"ordered device slot {index} is missing an endpoint",
                code="invalid_placement",
                evidence={"command": command, "slot": index},
            )
        if endpoint not in expected_endpoints:
            expected_endpoints.append(endpoint)
    if rpc_norm != expected_endpoints:
        raise AdmissionError(
            "Memory admission rejected launch: --rpc endpoint order does not match "
            f"ordered device slots (command={rpc_norm}, placement={expected_endpoints}).",
            code="command_device_mismatch",
            evidence={
                "command": command,
                "expected_rpc": expected_endpoints,
            },
        )

    row_ids = [
        str(row.get("runtime_device_id") or row.get("id") or "").strip()
        for row in rows
    ]
    row_keys = [
        str(
            row.get("device_key")
            or row.get("persistent_device_key")
            or row.get("backend_id")
            or ""
        ).strip()
        for row in rows
    ]
    if any(not rid for rid in row_ids):
        raise AdmissionError(
            "Memory admission rejected launch: ordered device slot is missing its "
            "resolved runtime device id.",
            code="invalid_placement",
            evidence={"command": command, "placement_device_ids": row_ids},
        )
    for rid in row_ids:
        if not _launch_plan._valid_runtime_device_id(rid):
            raise AdmissionError(
                "Memory admission rejected launch: device slot id "
                f"{rid!r} is not a global RPCk runtime id.",
                code="invalid_placement",
                evidence={"command": command, "placement_device_ids": row_ids},
            )
    if len({rid.upper() for rid in row_ids}) != len(row_ids):
        raise AdmissionError(
            "Memory admission rejected launch: duplicate resolved runtime device "
            f"id(s): {row_ids}.",
            code="invalid_placement",
            evidence={"command": command, "placement_device_ids": row_ids},
        )
    if isinstance(placement, Mapping):
        placement_rids = placement.get("runtime_device_ids")
        if isinstance(placement_rids, (list, tuple)) and placement_rids:
            if [str(item) for item in placement_rids] != row_ids:
                raise AdmissionError(
                    "Memory admission rejected launch: ordered device rows disagree "
                    "with placement runtime_device_ids.",
                    code="command_device_mismatch",
                    evidence={
                        "command": command,
                        "placement_device_ids": row_ids,
                        "placement_runtime_device_ids": [str(item) for item in placement_rids],
                    },
                )
        placement_keys = placement.get("device_keys")
        if isinstance(placement_keys, (list, tuple)) and placement_keys:
            if [str(item) for item in placement_keys] != row_keys:
                raise AdmissionError(
                    "Memory admission rejected launch: ordered device rows disagree "
                    "with placement persistent device_keys.",
                    code="command_device_mismatch",
                    evidence={
                        "command": command,
                        "placement_device_keys": row_keys,
                        "placement_expected_device_keys": [str(item) for item in placement_keys],
                    },
                )
        enumeration = placement.get("device_enumeration")
        placement_rpc = placement.get("rpc_endpoints")
        if (
            isinstance(enumeration, (list, tuple))
            and enumeration
            and isinstance(placement_rpc, (list, tuple))
            and placement_rpc
        ):
            try:
                resolution = _launch_plan.resolve_rpc_device_ids(
                    [dict(row) for row in rows],
                    [dict(item) for item in enumeration if isinstance(item, Mapping)],
                    [str(item) for item in placement_rpc],
                )
            except _launch_plan.PlanValidationError as exc:
                raise AdmissionError(
                    "Memory admission rejected launch: placement device mapping "
                    f"could not be resolved against complete enumeration: {exc}",
                    code="command_device_mismatch",
                    evidence={"command": command, "placement_device_ids": row_ids},
                ) from exc
            if tuple(row_ids) != resolution.runtime_device_ids or tuple(row_keys) != resolution.device_keys:
                raise AdmissionError(
                    "Memory admission rejected launch: device rows do not match "
                    "resolved complete-enumeration runtime mapping.",
                    code="command_device_mismatch",
                    evidence={
                        "command": command,
                        "placement_device_ids": row_ids,
                        "resolved_runtime_device_ids": list(resolution.runtime_device_ids),
                    },
                )
    device_upper = [part.upper() for part in device_parts]
    row_ids_upper = [rid.upper() for rid in row_ids]
    if device_upper != row_ids_upper:
        raise AdmissionError(
            "Memory admission rejected launch: --device order/ids do not match "
            "resolved runtime device ids "
            f"(command={device_parts}, resolved={row_ids}).",
            code="command_device_mismatch",
            evidence={
                "command": command,
                "placement_device_ids": row_ids,
            },
        )
    command["renumbered"] = False
    command["device_keys"] = row_keys

    row_split_values: list[float] = []
    for index, row in enumerate(rows):
        value = _row_split_value(row)
        if value is None:
            row_split_values = []
            break
        row_split_values.append(value)
    if row_split_values:
        if not _splits_equivalent(split_values, row_split_values):
            raise AdmissionError(
                "Memory admission rejected launch: --tensor-split "
                f"{command['tensor_split_text']} does not match placement split "
                f"{row_split_values}.",
                code="tensor_split_mismatch",
                evidence={
                    "command": command,
                    "placement_split": row_split_values,
                },
            )
    placement_split = None
    if isinstance(placement, Mapping) and placement.get("tensor_split"):
        placement_split = _parse_split_values(
            placement.get("tensor_split"), label="placement tensor_split"
        )
    if placement_split is not None:
        if len(placement_split) != len(split_values) or not _splits_equivalent(
            split_values, placement_split
        ):
            raise AdmissionError(
                "Memory admission rejected launch: --tensor-split "
                f"{command['tensor_split_text']} does not match placement tensor_split "
                f"{placement.get('tensor_split')}.",
                code="tensor_split_mismatch",
                evidence={
                    "command": command,
                    "placement_split": placement_split,
                },
            )
    return command


def _resolve_layer_ranges(
    rows: list[dict[str, Any]],
    split_values: Sequence[float],
    *,
    n_layers: int | None,
    placement: Mapping[str, Any] | None,
) -> tuple[list[tuple[int, int]], int, str]:
    explicit_ranges = [_row_layer_range(row) for row in rows]
    has_any_range = any(item is not None for item in explicit_ranges)
    if has_any_range and not all(item is not None for item in explicit_ranges):
        raise AdmissionError(
            "Memory admission rejected launch: only some device rows have layer_range.",
            code="invalid_layer_placement",
        )

    if has_any_range:
        ranges = [item for item in explicit_ranges if item is not None]
        source = "layer_range"
    else:
        row_layers: list[int] = []
        layers_present = True
        for row in rows:
            raw = row.get("layers")
            if raw is None or raw == "" or isinstance(raw, bool):
                layers_present = False
                break
            try:
                value = int(raw)
                if float(raw) != float(value):
                    layers_present = False
                    break
            except (TypeError, ValueError):
                layers_present = False
                break
            row_layers.append(value)
        if layers_present:
            if any(value <= 0 for value in row_layers):
                raise AdmissionError(
                    "Memory admission rejected launch: device row has zero/negative layers.",
                    code="invalid_layer_placement",
                )
            ranges = []
            cursor = 0
            for count in row_layers:
                ranges.append((cursor, cursor + count))
                cursor += count
            source = "layers"
        else:
            if n_layers is None or n_layers <= 0:
                # Without GGUF metadata we can still do command/cardinality
                # validation only if no ranges were supplied.
                if placement and placement.get("n_layers"):
                    n_layers = int(placement.get("n_layers"))
                else:
                    return [], 0, "unavailable"
            n = int(n_layers)
            if len(rows) > n:
                raise AdmissionError(
                    f"Memory admission rejected launch: placement assigns {len(rows)} "
                    f"devices for only {n} model layer(s).",
                    code="impossible_placement",
                )
            all_integers = all(float(part).is_integer() for part in split_values)
            if all_integers and int(sum(split_values)) == n and all(
                int(part) > 0 for part in split_values
            ):
                counts = [int(part) for part in split_values]
            else:
                total = float(sum(split_values))
                counts = []
                previous = 0
                cumulative = 0.0
                for index, part in enumerate(split_values):
                    cumulative += float(part)
                    if index == len(split_values) - 1:
                        boundary = n
                    else:
                        boundary = int(round((cumulative / total) * n))
                    boundary = max(previous + (1 if index < len(split_values) else 0), boundary)
                    remaining_devices = len(split_values) - 1 - index
                    if n - boundary < remaining_devices:
                        boundary = n - remaining_devices
                    boundary = min(n, max(previous, boundary))
                    counts.append(boundary - previous)
                    previous = boundary
                if any(count <= 0 for count in counts):
                    counts = []
            if not counts:
                raise AdmissionError(
                    "Memory admission rejected launch: tensor split cannot be mapped "
                    "to model layers.",
                    code="invalid_layer_placement",
                )
            ranges = []
            cursor = 0
            for count in counts:
                ranges.append((cursor, cursor + count))
                cursor += count
            source = "tensor_split"

    if len(ranges) != len(rows):
        raise AdmissionError(
            "Memory admission rejected launch: layer range count does not match devices.",
            code="invalid_layer_placement",
        )
    if any(end <= start for start, end in ranges):
        raise AdmissionError(
            f"Memory admission rejected launch: invalid/empty layer ranges {ranges}.",
            code="invalid_layer_placement",
        )

    cursor = 0
    for index, (start, end) in enumerate(ranges):
        if start != cursor:
            raise AdmissionError(
                "Memory admission rejected launch: layer ranges must be contiguous "
                f"from layer 0 (slot {index} starts at {start}, expected {cursor}).",
                code="invalid_layer_placement",
                evidence={"ranges": [list(item) for item in ranges]},
            )
        cursor = end
    range_total = cursor
    if n_layers is not None and n_layers > 0:
        if range_total != int(n_layers):
            raise AdmissionError(
                f"Memory admission rejected launch: layer ranges cover {range_total} "
                f"layers but model has {int(n_layers)}.",
                code="invalid_layer_placement",
                evidence={"ranges": [list(item) for item in ranges], "n_layers": int(n_layers)},
            )
    for index, row in enumerate(rows):
        start, end = ranges[index]
        raw_layers = row.get("layers")
        if raw_layers is not None and raw_layers != "" and not isinstance(raw_layers, bool):
            try:
                declared_layers = int(raw_layers)
            except (TypeError, ValueError):
                declared_layers = None
            if declared_layers is not None and declared_layers != (end - start):
                raise AdmissionError(
                    "Memory admission rejected launch: row layer count "
                    f"{declared_layers} does not match layer_range {[start, end]}.",
                    code="invalid_layer_placement",
                )
    if source == "layer_range":
        # If split values are integer assignments, they should match layer
        # counts too rather than silently allocating different tensors.
        integer_splits = [int(part) for part in split_values] if all(
            float(part).is_integer() for part in split_values
        ) else None
        if integer_splits is not None:
            counts = [end - start for start, end in ranges]
            if not _splits_equivalent([float(v) for v in integer_splits], [float(v) for v in counts]):
                raise AdmissionError(
                    "Memory admission rejected launch: integer tensor split "
                    f"{integer_splits} disagrees with layer ranges {counts}.",
                    code="invalid_layer_placement",
                )
    return ranges, range_total, source


def _resolve_reserve_settings(
    *,
    safety_reserve_mib: float | Mapping[str, float] | None,
    compute_buffer_mib: float | None,
    rpc_overhead_mib: float | None,
) -> dict[str, Any]:
    safety_map = safety_reserve_mib if isinstance(safety_reserve_mib, Mapping) else None
    safety_default = (
        _as_positive_float(safety_reserve_mib, "safety_reserve_mib", allow_zero=True)
        if safety_reserve_mib is not None and safety_map is None
        else None
    )
    compute = (
        _as_positive_float(compute_buffer_mib, "compute_buffer_mib", allow_zero=True)
        if compute_buffer_mib is not None
        else float(COMPUTE_BUFFER_MIB)
    )
    rpc = (
        _as_positive_float(rpc_overhead_mib, "rpc_overhead_mib", allow_zero=True)
        if rpc_overhead_mib is not None
        else float(RPC_OVERHEAD_MIB)
    )
    return {
        "safety_default": safety_default,
        "safety_map": dict(safety_map) if safety_map else {},
        "compute_buffer_mib": compute,
        "rpc_overhead_mib": rpc,
    }


def _device_safety(kind: str, settings: Mapping[str, Any]) -> float:
    safety_map = settings.get("safety_map") or {}
    if kind in safety_map:
        return _as_positive_float(
            safety_map[kind], f"safety_reserve_mib[{kind}]", allow_zero=True
        )
    if settings.get("safety_default") is not None:
        return float(settings["safety_default"])
    return float(safety_margin_mib(kind))


def _num_mib(value: Any, label: str, *, allow_none: bool = True) -> float | None:
    if value is None or value == "":
        if allow_none:
            return None
        raise AdmissionError(f"{label} is missing", code="memory_evidence_missing")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdmissionError(f"{label} must be numeric", code="memory_evidence_missing")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise AdmissionError(
            f"{label} must be finite and >= 0", code="memory_evidence_missing"
        )
    return number


def _estimate_suggestion(
    *,
    deficit_mib: float,
    layer_bytes: Sequence[int],
    start: int | None,
    end: int | None,
    non_layer_bytes: int,
    usable_mib: float,
) -> dict[str, Any]:
    deficit_to_free = int(math.ceil(max(0.0, deficit_mib)))
    suggestion: dict[str, Any] = {
        "deficit_mib": deficit_to_free,
        "min_free_mib": deficit_to_free,
        "layers_to_remove": 0,
        "remaining_layers": None,
    }
    notes: list[str] = []
    if start is not None and end is not None:
        budget_bytes = max(0, int(math.floor(usable_mib * MIB)))
        remaining_budget = budget_bytes - max(0, int(non_layer_bytes))
        kept = [int(value) for value in layer_bytes[start:end]]
        original = len(kept)
        removed = 0
        if remaining_budget < 0:
            removed = original
        else:
            total = sum(kept)
            while kept and total > remaining_budget:
                total -= kept.pop()
                removed += 1
        suggestion["layers_to_remove"] = removed
        suggestion["remaining_layers"] = original - removed
        if removed > 0 and original - removed > 0:
            notes.append(
                f"remove at least {removed} layer(s) from this device "
                f"(keep at most {original - removed})"
            )
        elif removed > 0:
            notes.append(
                f"remove all {removed} assigned layer(s) from this device"
            )
    notes.append(f"free at least {deficit_to_free} MiB on this device")
    notes.append("or shift layers to another device with headroom / reduce context KV")
    suggestion["message"] = "; ".join(notes)
    return suggestion


def _build_deficit_row(
    *,
    row: Mapping[str, Any],
    index: int,
    kind: str,
    shared_group: str,
    layer_range: tuple[int, int] | None,
    requested_bytes: int,
    layer_bytes_requested: int,
    non_layer_bytes: int,
    usable_mib: float,
    free_mib: float | None,
    total_mib: float | None,
    reserves: Mapping[str, float],
    budget_source: str,
    model_layer_bytes: Sequence[int],
    deficit_mib: float,
) -> dict[str, Any]:
    start = layer_range[0] if layer_range else None
    end = layer_range[1] if layer_range else None
    suggestion = _estimate_suggestion(
        deficit_mib=deficit_mib,
        layer_bytes=model_layer_bytes,
        start=start,
        end=end,
        non_layer_bytes=non_layer_bytes,
        usable_mib=usable_mib,
    )
    runtime_id = str(row.get("runtime_device_id") or row.get("id") or f"RPC{index}")
    return {
        "device_id": runtime_id,
        "runtime_device_id": runtime_id,
        "device_key": str(
            row.get("device_key")
            or row.get("persistent_device_key")
            or row.get("backend_id")
            or ""
        ),
        "placement_index": row.get("placement_index", index),
        "endpoint": str(row.get("endpoint") or ""),
        "kind": kind,
        "shared_group": shared_group,
        "layer_range": list(layer_range) if layer_range else None,
        "layers": (layer_range[1] - layer_range[0]) if layer_range else 0,
        "available_mib": round(free_mib, 2) if free_mib is not None else None,
        "free_mib": round(free_mib, 2) if free_mib is not None else None,
        "total_mib": round(total_mib, 2) if total_mib is not None else None,
        "usable_mib": round(usable_mib, 2),
        "requested_mib": round(requested_bytes / MIB, 2),
        "layer_requested_mib": round(layer_bytes_requested / MIB, 2),
        "non_layer_requested_mib": round(non_layer_bytes / MIB, 2),
        "deficit_mib": round(deficit_mib, 2),
        "requested_bytes": int(requested_bytes),
        "budget_source": budget_source,
        "reserves_mib": {key: round(float(value), 2) for key, value in reserves.items()},
        "suggested_reduction": suggestion,
    }


def _format_deficit_line(deficit: Mapping[str, Any]) -> str:
    device_id = deficit.get("device_id") or "unknown"
    endpoint = deficit.get("endpoint") or "unknown"
    kind = deficit.get("kind") or "unknown"
    available = deficit.get("available_mib")
    available_text = _fmt_mib(available) if available is not None else "unknown"
    reserves = deficit.get("reserves_mib") or {}
    reserve_text = (
        f"safety={_fmt_mib(reserves.get('safety_reserve_mib', 0))}, "
        f"kv={_fmt_mib(reserves.get('kv_reserve_mib', 0))}, "
        f"compute={_fmt_mib(reserves.get('compute_buffers_mib', 0))}, "
        f"rpc={_fmt_mib(reserves.get('rpc_overhead_mib', 0))}"
    )
    line = (
        f"- {device_id} {endpoint} ({kind}): available {available_text} MiB, "
        f"usable {_fmt_mib(deficit.get('usable_mib', 0))} MiB ({reserve_text}), "
        f"requested {_fmt_mib(deficit.get('requested_mib', 0))} MiB, "
        f"deficit {_fmt_mib(deficit.get('deficit_mib', 0))} MiB"
    )
    if deficit.get("layer_range"):
        line += f", layers {list(deficit['layer_range'])}"
    suggestion = (deficit.get("suggested_reduction") or {}).get("message")
    if suggestion:
        line += f"; suggested reduction: {suggestion}"
    return line


def _kind_for_row(
    row: Mapping[str, Any],
    *,
    seen_pc: int,
    phone_hosts: set[str] | None,
) -> tuple[str, int]:
    explicit = str(row.get("kind") or "").strip()
    if explicit:
        return explicit, seen_pc
    endpoint = str(row.get("endpoint") or "")
    total = int(float(row.get("total_mib") or 0))
    kind, updated = classify(endpoint, total, seen_pc, phone_hosts)
    return kind, updated


def _shared_group_for_row(
    row: Mapping[str, Any], *, kind: str, endpoint: str, device_id: str
) -> str:
    explicit = str(row.get("shared_group") or "").strip()
    if explicit:
        return explicit
    host = endpoint.rsplit(":", 1)[0] if endpoint else ""
    if kind in {"phone", "unified"}:
        return f"unified:{host}"
    return f"device:{endpoint}:{device_id}"


def validate_launch_admission(
    argv: Sequence[Any] | str | None = None,
    devices: Sequence[Mapping[str, Any]] | None = None,
    placement: Mapping[str, Any] | None = None,
    model_path: str | Path | None = None,
    *,
    command: Sequence[Any] | str | None = None,
    gguf_info: GGUFInfo | Mapping[str, Any] | None = None,
    model_sizes: ModelSizeTable | Mapping[str, Any] | None = None,
    layer_bytes: Sequence[int | float] | None = None,
    layer_sizes_mib: Sequence[int | float] | None = None,
    tensor_sizes: Mapping[str, int | float] | None = None,
    tensor_size_units: str = "bytes",
    embedding_bytes: int | None = None,
    output_bytes: int | None = None,
    norm_bytes: int | None = None,
    other_bytes: int | None = None,
    tensor_split: Any = None,
    rpc: str | None = None,
    device_ids: Sequence[str] | None = None,
    ctx: int | None = None,
    kv_mib: float | None = None,
    approx_params: int | None = None,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    safety_reserve_mib: float | Mapping[str, float] | None = None,
    compute_buffer_mib: float | None = None,
    rpc_overhead_mib: float | None = None,
    allow_missing_model: bool = False,
    strict_data: bool = True,
) -> dict[str, Any]:
    """Validate final launch command/placement before spawning llama-server.

    Returns a JSON-serializable admission evidence dict on success.  Raises
    :class:`AdmissionError` (a ``ValueError``) with structured ``deficits`` on
    any failure, including capacity deficits, malformed GGUF metadata and
    command/device/split mismatches.
    """
    del online_endpoints  # reserved for future online filtering; rows are final
    argv_obj = argv if argv is not None else command
    if isinstance(argv_obj, str):
        argv_obj = shlex.split(argv_obj)
    rows = _resolve_device_rows(devices, placement)
    # Explicit test size tables may also travel inside a placement dict.
    if isinstance(placement, Mapping):
        if model_sizes is None and placement.get("model_sizes") is not None:
            model_sizes = placement.get("model_sizes")
        if gguf_info is None and placement.get("gguf_info") is not None:
            gguf_info = placement.get("gguf_info")
        if layer_bytes is None and placement.get("layer_bytes") is not None:
            layer_bytes = placement.get("layer_bytes")
        if layer_sizes_mib is None and placement.get("layer_sizes_mib") is not None:
            layer_sizes_mib = placement.get("layer_sizes_mib")
        if tensor_sizes is None and placement.get("tensor_sizes") is not None:
            tensor_sizes = placement.get("tensor_sizes")

    model_table, model_evidence = _resolve_model_sizes(
        model_path=model_path,
        gguf_info=gguf_info,
        model_sizes=model_sizes,
        layer_bytes=layer_bytes,
        layer_sizes_mib=layer_sizes_mib,
        tensor_sizes=tensor_sizes,
        tensor_size_units=tensor_size_units,
        embedding_bytes=embedding_bytes,
        output_bytes=output_bytes,
        norm_bytes=norm_bytes,
        other_bytes=other_bytes,
        allow_missing_model=allow_missing_model,
        strict_data=strict_data,
    )

    command_info = _resolve_command(
        argv=argv_obj,
        placement=placement,
        rows=rows,
        tensor_split=tensor_split,
        rpc=rpc,
        device_ids=device_ids,
    )
    split_values = command_info["tensor_split_values"]

    expected_n_layers: int | None = (
        model_table.n_layers if model_table is not None and model_table.n_layers > 0 else None
    )
    if expected_n_layers is None and isinstance(placement, Mapping):
        raw_n = placement.get("n_layers")
        if isinstance(raw_n, int) and not isinstance(raw_n, bool) and raw_n > 0:
            expected_n_layers = raw_n
    ranges, range_total, range_source = _resolve_layer_ranges(
        rows,
        split_values,
        n_layers=expected_n_layers,
        placement=placement,
    )
    command_info["layer_ranges"] = [list(item) for item in ranges]
    command_info["layer_range_source"] = range_source

    # Structural admission still applies when model metadata is unavailable
    # (legacy placeholder paths in unit tests).
    if model_table is None:
        return {
            "ok": True,
            "schema": SCHEMA_VERSION,
            "code": "admitted_structural_only",
            "capacity_checked": False,
            "model": model_evidence,
            "command": command_info,
            "devices": [
                {
                    "device_id": str(row.get("runtime_device_id") or row.get("id") or ""),
                    "runtime_device_id": str(row.get("runtime_device_id") or row.get("id") or ""),
                    "device_key": str(
                        row.get("device_key")
                        or row.get("persistent_device_key")
                        or row.get("backend_id")
                        or ""
                    ),
                    "placement_index": row.get("placement_index", index),
                    "endpoint": str(row.get("endpoint") or ""),
                    "layer_range": list(ranges[index]) if index < len(ranges) else None,
                }
                for index, row in enumerate(rows)
            ],
        }

    n_layers = model_table.n_layers
    if n_layers <= 0:
        if len(rows) != 1:
            raise AdmissionError(
                "Memory admission rejected launch: model has no transformer layers "
                f"but placement uses {len(rows)} devices.",
                code="impossible_placement",
            )
        if range_source == "unavailable":
            ranges = [(0, 0)]
    elif len(ranges) != len(rows) or range_total != n_layers:
        raise AdmissionError(
            f"Memory admission rejected launch: placement covers {range_total} layers "
            f"but model declares {n_layers}.",
            code="invalid_layer_placement",
            evidence={"ranges": [list(item) for item in ranges], "n_layers": n_layers},
        )

    # Assign non-layer tensors deterministically: embedding to first slot,
    # output/global norm/other to last slot (single slot gets all).
    non_layer_by_slot: list[int] = [0 for _ in rows]
    if rows:
        non_layer_by_slot[0] += model_table.embedding_bytes
        non_layer_by_slot[-1] += (
            model_table.output_bytes
            + model_table.norm_bytes
            + model_table.other_bytes
        )

    requested_bytes_by_slot: list[int] = []
    layer_requested_by_slot: list[int] = []
    total_requested = 0
    for index, (start, end) in enumerate(ranges):
        layer_part = int(sum(model_table.layer_bytes[start:end]))
        requested = layer_part + int(non_layer_by_slot[index])
        layer_requested_by_slot.append(layer_part)
        requested_bytes_by_slot.append(requested)
        total_requested += requested
    if total_requested != model_table.total_bytes:
        raise AdmissionError(
            "Memory admission internal consistency failure: assigned weights "
            f"{total_requested} bytes do not equal model total {model_table.total_bytes}.",
            code="admission_internal_error",
        )

    resolved_kv = kv_mib
    if resolved_kv is None and isinstance(placement, Mapping) and placement.get("kv_mib") is not None:
        try:
            resolved_kv = float(placement.get("kv_mib"))
        except (TypeError, ValueError):
            resolved_kv = None
    if resolved_kv is None:
        resolved_kv = estimate_kv_mib(ctx, approx_params)
    if not math.isfinite(float(resolved_kv)) or float(resolved_kv) < 0:
        raise AdmissionError(
            f"invalid kv_mib value: {resolved_kv!r}", code="invalid_admission_input"
        )
    kv_total = float(resolved_kv)

    settings = _resolve_reserve_settings(
        safety_reserve_mib=safety_reserve_mib,
        compute_buffer_mib=compute_buffer_mib,
        rpc_overhead_mib=rpc_overhead_mib,
    )
    compute_reserve = float(settings["compute_buffer_mib"])
    rpc_reserve = float(settings["rpc_overhead_mib"])
    n_rows = len(rows)
    kv_per_row = kv_total / n_rows if n_rows else 0.0

    seen_pc = 0
    device_records: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        kind, seen_pc = _kind_for_row(
            row, seen_pc=seen_pc, phone_hosts=set(phone_hosts or set())
        )
        device_id = str(row.get("runtime_device_id") or row.get("id") or f"RPC{index}")
        device_key = str(
            row.get("device_key")
            or row.get("persistent_device_key")
            or row.get("backend_id")
            or ""
        )
        endpoint = str(row.get("endpoint") or "")
        shared_group = _shared_group_for_row(
            row, kind=kind, endpoint=endpoint, device_id=device_id
        )
        free_mib = _num_mib(
            row.get("free_mib", row.get("reported_free_mib", row.get("available_mib"))),
            f"free_mib for {device_id}",
        )
        total_mib = _num_mib(row.get("total_mib"), f"total_mib for {device_id}")
        placement_usable_raw = row.get("weight_budget_mib", row.get("usable_mib"))
        placement_usable = _num_mib(
            placement_usable_raw, f"usable_mib for {device_id}"
        )
        safety = _device_safety(kind, settings)
        if free_mib is not None:
            usable_mib = max(
                0.0,
                free_mib - safety - kv_per_row - compute_reserve - rpc_reserve,
            )
            budget_source = "recomputed_from_free"
            reserves = {
                "safety_reserve_mib": safety,
                "kv_reserve_mib": kv_per_row,
                "compute_buffers_mib": compute_reserve,
                "rpc_overhead_mib": rpc_reserve,
                "reserves_total_mib": safety + kv_per_row + compute_reserve + rpc_reserve,
            }
        elif placement_usable is not None:
            usable_mib = max(0.0, placement_usable)
            budget_source = "placement_usable"
            reserves = {
                "safety_reserve_mib": 0.0,
                "kv_reserve_mib": 0.0,
                "compute_buffers_mib": 0.0,
                "rpc_overhead_mib": 0.0,
                "reserves_total_mib": 0.0,
            }
        else:
            raise AdmissionError(
                f"Memory admission rejected launch: memory evidence is missing for "
                f"{device_id} {endpoint} (need free_mib/total_mib or usable_mib).",
                code="memory_evidence_missing",
                evidence={
                    "model": model_evidence,
                    "command": command_info,
                    "missing_device": device_id,
                    "endpoint": endpoint,
                },
            )
        device_records.append(
            {
                "index": index,
                "row": row,
                "device_id": device_id,
                "runtime_device_id": device_id,
                "device_key": device_key,
                "placement_index": row.get("placement_index", index),
                "endpoint": endpoint,
                "kind": kind,
                "shared_group": shared_group,
                "free_mib": free_mib,
                "total_mib": total_mib,
                "usable_mib": usable_mib,
                "placement_usable": placement_usable,
                "budget_source": budget_source,
                "reserves": reserves,
                "layer_range": ranges[index] if index < len(ranges) else None,
                "requested_bytes": requested_bytes_by_slot[index],
                "layer_requested_bytes": layer_requested_by_slot[index],
                "non_layer_bytes": non_layer_by_slot[index],
            }
        )

    # Shared/unified pools must be counted once and checked as one pool.
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in device_records:
        grouped.setdefault(str(record["shared_group"]), []).append(record)

    deficits: list[dict[str, Any]] = []
    device_evidence: list[dict[str, Any]] = []
    group_evidence: list[dict[str, Any]] = []
    deficits_by_index: dict[int, dict[str, Any]] = {}

    for group_key, members in grouped.items():
        if len(members) > 1 and members[0]["free_mib"] is not None:
            # Unified/shared pool: max free is a single physical pool; do not
            # sum duplicate host free across backends.
            pool_free = max(float(member["free_mib"]) for member in members)
            pool_kind = str(members[0]["kind"])
            pool_safety = _device_safety(pool_kind, settings)
            member_count = len(members)
            pool_compute = compute_reserve * member_count
            pool_rpc = rpc_reserve * member_count
            pool_usable = max(
                0.0,
                pool_free
                - pool_safety
                - kv_total
                - pool_compute
                - pool_rpc,
            )
            pool_requested = sum(int(member["requested_bytes"]) for member in members)
            pool_requested_mib = pool_requested / MIB
            group_row = {
                "shared_group": group_key,
                "shared": True,
                "device_ids": [member["device_id"] for member in members],
                "endpoints": [member["endpoint"] for member in members],
                "member_count": member_count,
                "pool_free_mib": round(pool_free, 2),
                "usable_mib": round(pool_usable, 2),
                "requested_mib": round(pool_requested_mib, 2),
                "deficit_mib": round(max(0.0, pool_requested_mib - pool_usable), 2),
                "reserves_mib": {
                    "safety_reserve_mib": round(pool_safety, 2),
                    "kv_reserve_mib": round(kv_total, 2),
                    "compute_buffers_mib": round(pool_compute, 2),
                    "rpc_overhead_mib": round(pool_rpc, 2),
                    "reserves_total_mib": round(
                        pool_safety + kv_total + pool_compute + pool_rpc, 2
                    ),
                },
            }
            group_evidence.append(group_row)
            if pool_requested_mib > pool_usable + 1e-6:
                group_deficit = pool_requested_mib - pool_usable
                first = members[0]
                suggestion = _estimate_suggestion(
                    deficit_mib=group_deficit,
                    layer_bytes=model_table.layer_bytes,
                    start=None,
                    end=None,
                    non_layer_bytes=0,
                    usable_mib=pool_usable,
                )
                suggestion["message"] = (
                    f"shared memory pool {group_key} is over budget: free at least "
                    f"{int(math.ceil(group_deficit))} MiB or remove/shift layers "
                    "off this shared pool"
                )
                deficits.append(
                    {
                        "device_id": ",".join(member["device_id"] for member in members),
                        "endpoint": ",".join(
                            sorted({member["endpoint"] for member in members})
                        ),
                        "kind": pool_kind,
                        "shared_group": group_key,
                        "shared_pool": True,
                        "members": [
                            {
                                "device_id": member["device_id"],
                                "endpoint": member["endpoint"],
                                "layer_range": list(member["layer_range"])
                                if member["layer_range"]
                                else None,
                                "requested_mib": round(
                                    member["requested_bytes"] / MIB, 2
                                ),
                            }
                            for member in members
                        ],
                        "available_mib": round(pool_free, 2),
                        "free_mib": round(pool_free, 2),
                        "total_mib": round(
                            max(
                                float(member["total_mib"] or 0)
                                for member in members
                            ),
                            2,
                        ),
                        "usable_mib": round(pool_usable, 2),
                        "requested_mib": round(pool_requested_mib, 2),
                        "deficit_mib": round(group_deficit, 2),
                        "reserves_mib": group_row["reserves_mib"],
                        "suggested_reduction": suggestion,
                    }
                )
        else:
            if len(members) > 1:
                group_evidence.append(
                    {
                        "shared_group": group_key,
                        "shared": True,
                        "device_ids": [member["device_id"] for member in members],
                        "endpoints": [member["endpoint"] for member in members],
                        "usable_mib": None,
                        "deficit_mib": None,
                    }
                )

    for record in device_records:
        index = int(record["index"])
        requested_mib = int(record["requested_bytes"]) / MIB
        usable_mib = float(record["usable_mib"])
        deficit_mib = requested_mib - usable_mib
        fits = deficit_mib <= 1e-6
        reserves = record["reserves"]
        if not fits:
            deficit_row = _build_deficit_row(
                row=record["row"],
                index=index,
                kind=str(record["kind"]),
                shared_group=str(record["shared_group"]),
                layer_range=record["layer_range"],
                requested_bytes=int(record["requested_bytes"]),
                layer_bytes_requested=int(record["layer_requested_bytes"]),
                non_layer_bytes=int(record["non_layer_bytes"]),
                usable_mib=usable_mib,
                free_mib=record["free_mib"],
                total_mib=record["total_mib"],
                reserves=reserves,
                budget_source=str(record["budget_source"]),
                model_layer_bytes=model_table.layer_bytes,
                deficit_mib=max(0.0, deficit_mib),
            )
            deficits.append(deficit_row)
            deficits_by_index[index] = deficit_row

        device_evidence.append(
            {
                "device_id": record["device_id"],
                "runtime_device_id": record["runtime_device_id"],
                "device_key": record["device_key"],
                "placement_index": record["placement_index"],
                "endpoint": record["endpoint"],
                "kind": record["kind"],
                "shared_group": record["shared_group"],
                "layer_range": list(record["layer_range"])
                if record["layer_range"]
                else None,
                "layers": (
                    record["layer_range"][1] - record["layer_range"][0]
                    if record["layer_range"]
                    else 0
                ),
                "available_mib": round(float(record["free_mib"]), 2)
                if record["free_mib"] is not None
                else None,
                "free_mib": round(float(record["free_mib"]), 2)
                if record["free_mib"] is not None
                else None,
                "total_mib": round(float(record["total_mib"]), 2)
                if record["total_mib"] is not None
                else None,
                "usable_mib": round(usable_mib, 2),
                "requested_mib": round(requested_mib, 2),
                "layer_requested_mib": round(
                    int(record["layer_requested_bytes"]) / MIB, 2
                ),
                "non_layer_requested_mib": round(
                    int(record["non_layer_bytes"]) / MIB, 2
                ),
                "deficit_mib": round(max(0.0, deficit_mib), 2),
                "fits": fits,
                "requested_bytes": int(record["requested_bytes"]),
                "budget_source": record["budget_source"],
                "reserves_mib": {
                    key: round(float(value), 2) for key, value in reserves.items()
                },
            }
        )

    evidence: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "model": model_evidence,
        "command": command_info,
        "devices": device_evidence,
        "shared_groups": group_evidence,
        "kv_mib": round(kv_total, 3),
        "totals": {
            "model_bytes": model_table.total_bytes,
            "model_mib": round(model_table.total_mib, 3),
            "requested_mib": round(total_requested / MIB, 3),
            "usable_mib": round(sum(float(r["usable_mib"]) for r in device_evidence), 3),
            "deficit_mib": round(
                sum(float(row.get("deficit_mib") or 0) for row in deficits), 3
            ),
        },
    }

    if deficits:
        capacity_deficits = [
            row
            for row in deficits
            if not row.get("shared_pool")
            or (row.get("deficit_mib") or 0) > 0
        ]
        lines = [
            f"Memory admission rejected launch for {model_evidence.get('source', 'model')} "
            f"({_fmt_mib(model_table.total_mib)} MiB weights, {_fmt_mib(kv_total)} MiB KV): "
            f"capacity deficit on {len(capacity_deficits)} device(s)/pool(s)."
        ]
        for row in capacity_deficits:
            lines.append(_format_deficit_line(row))
        raise AdmissionError(
            "\n".join(lines),
            code="capacity_deficit",
            deficits=capacity_deficits,
            evidence=evidence,
        )

    return {
        "ok": True,
        "schema": SCHEMA_VERSION,
        "code": "admitted",
        "capacity_checked": True,
        "model": model_evidence,
        "command": command_info,
        "devices": device_evidence,
        "shared_groups": group_evidence,
        "kv_mib": round(kv_total, 3),
        "totals": evidence["totals"],
    }


# Convenient alias.
validate_admission = validate_launch_admission
