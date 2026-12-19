"""Runtime placement evidence parsing and comparison.

This module is deliberately independent from coordinator lifecycle code.  The
legacy names remain imported by ``distributed`` so existing callers continue to
work while evidence rules have one owner.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

import launch_plan as _launch_plan

TENSOR_SPLIT_LOG_RE = re.compile(
    r"(?:tensor[_\s-]?split|tsplit)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?(?:\s*,\s*[0-9]+(?:\.[0-9]+)?)+)",
    re.IGNORECASE,
)
_ENDPOINT_QUALIFIER = r"(?:\s*[\[\(]\s*([^\]\)\s]+)\s*[\]\)])?"
_DEVICE_TOKEN = r"(RPC\d+|CUDA\d+|GPU\d+|CPU)"
DEVICE_LAYERS_RE = re.compile(
    _DEVICE_TOKEN
    + _ENDPOINT_QUALIFIER
    + r"\s*[:=].*?(?:layers?\s*[:=]?\s*|offload(?:ing|ed)?\s+)(\d+)",
    re.IGNORECASE,
)
LAYER_RANGE_RE = re.compile(
    r"(?:layers?|assign(?:ing|ed)?)\s+(\d+)\s*[-–]\s*(\d+)\s+(?:to|on|→|->)\s+"
    + _DEVICE_TOKEN
    + _ENDPOINT_QUALIFIER,
    re.IGNORECASE,
)
USING_DEVICE_RE = re.compile(
    r"(?:using\s+device|device_info[:\s])\s*" + _DEVICE_TOKEN + _ENDPOINT_QUALIFIER,
    re.IGNORECASE,
)
BUFFER_LOG_RE = re.compile(
    r"(RPC\d+)\[([^\]]+)\]\s+(model|KV|compute) buffer size\s*=\s*([0-9.]+)\s*MiB",
    re.IGNORECASE,
)
LOCAL_RPC_INDEX_RE = re.compile(r"^RPC(\d+)$", re.IGNORECASE)


def _normalize_endpoint(endpoint: str) -> str:
    return _launch_plan.normalize_endpoint(str(endpoint or ""))


def _context_from_prediction(
    predicted: Any,
    placement: Any,
    plan: Any,
    device_enumeration: Any,
    rpc_endpoints: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], tuple[str, ...]]:
    """Return (predicted_rows, enumeration_rows, rpc_endpoints)."""
    source = predicted if predicted is not None else placement
    if source is None:
        source = plan
    predicted_rows: list[dict[str, Any]] = []
    enumeration_rows: list[dict[str, Any]] = []
    endpoints: list[str] = []
    if isinstance(source, Mapping):
        raw_pred = source.get("predicted_devices") or source.get("devices") or []
        predicted_rows = [dict(row) for row in raw_pred if isinstance(row, Mapping)]
        raw_enum = (
            source.get("device_enumeration")
            or source.get("rpc_enumeration")
            or source.get("enumerated_devices")
        )
        if isinstance(raw_enum, Iterable) and not isinstance(raw_enum, (str, bytes)):
            enumeration_rows = [
                dict(row) for row in raw_enum if isinstance(row, Mapping)
            ]
        raw_endpoints = (
            source.get("rpc_endpoints")
            or source.get("included_endpoints")
            or source.get("rpc")
        )
        if isinstance(raw_endpoints, str):
            endpoints = [
                part.strip() for part in raw_endpoints.split(",") if part.strip()
            ]
        elif isinstance(raw_endpoints, Iterable):
            endpoints = [str(item).strip() for item in raw_endpoints if str(item).strip()]
    elif hasattr(source, "slots") and hasattr(source, "request"):
        # PlacementPlan object.
        try:
            plan_rows = _launch_plan.expected_placement_fingerprint(source)
            predicted_rows = [
                {
                    "id": row.get("runtime_device_id"),
                    "runtime_device_id": row.get("runtime_device_id"),
                    "device_key": row.get("device_key"),
                    "backend_id": row.get("backend_id"),
                    "endpoint": row.get("endpoint"),
                    "placement_index": row.get("placement_index"),
                    "layers": row.get("layers"),
                    "layer_range": row.get("layer_range"),
                    "split": row.get("split"),
                }
                for row in plan_rows.get("devices") or []
            ]
            enumeration_rows = [
                dict(row) for row in plan_rows.get("enumeration") or []
            ]
            endpoints = [str(item) for item in plan_rows.get("rpc_endpoints") or []]
        except Exception:
            predicted_rows = []
            enumeration_rows = []
            endpoints = []
    if device_enumeration is not None:
        enumeration_rows = [
            dict(row) for row in device_enumeration if isinstance(row, Mapping)
        ]
    if rpc_endpoints is not None:
        if isinstance(rpc_endpoints, str):
            endpoints = [
                part.strip() for part in rpc_endpoints.split(",") if part.strip()
            ]
        else:
            endpoints = [str(item).strip() for item in rpc_endpoints if str(item).strip()]
    if not endpoints:
        candidate_endpoints: list[str] = []
        for row in predicted_rows:
            endpoint = _normalize_endpoint(str(row.get("endpoint") or ""))
            if endpoint and endpoint not in candidate_endpoints:
                candidate_endpoints.append(endpoint)
        endpoints = candidate_endpoints
    return predicted_rows, enumeration_rows, tuple(endpoints)


def _predicted_index_by_key(
    predicted_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for position, row in enumerate(predicted_rows):
        endpoint = _normalize_endpoint(str(row.get("endpoint") or ""))
        key = str(
            row.get("device_key")
            or row.get("persistent_device_key")
            or row.get("backend_id")
            or ""
        ).strip()
        if not key:
            rid = str(row.get("runtime_device_id") or row.get("id") or "").strip()
            if endpoint and rid:
                key = f"{endpoint}|{rid}"
        if key:
            entry = dict(row)
            entry.setdefault("placement_index", position)
            index[key] = entry
    return index


def _parse_observations(
    lines: Iterable[str],
) -> tuple[str | None, list[dict[str, Any]]]:
    tensor_split: str | None = None
    observations: dict[tuple[str, str, str], dict[str, Any]] = {}
    order: list[tuple[str, str, str]] = []

    def _record(
        device_id: str,
        endpoint_raw: str | None,
        *,
        layers: int | None = None,
        layer_range: list[int] | None = None,
        using_only: bool = False,
        scope: str | None = None,
        buffer_kind: str | None = None,
        buffer_mib: float | None = None,
    ) -> None:
        endpoint = _normalize_endpoint(endpoint_raw) if endpoint_raw else ""
        kind = "endpoint" if endpoint else "global"
        # `using device RPCn (endpoint)` prints the GLOBAL runtime id, while
        # per-endpoint buffer/layer lines print endpoint-local indices. Keep
        # explicit scope so the mapper does not treat a global id as a local
        # index (e.g. RPC2 on a 2-device endpoint).
        if scope == "global":
            kind = "global"
        key = (kind, endpoint, device_id)
        if key not in observations:
            observations[key] = {
                "local_device_id": device_id,
                "id": device_id,
                "endpoint": endpoint or None,
                "scope": scope or ("local" if endpoint else "global"),
                "layers": None,
            }
            if using_only:
                observations[key]["using_only"] = True
            order.append(key)
        entry = observations[key]
        if layers is not None:
            entry["layers"] = int(layers)
            if layers > 0:
                entry.pop("using_only", None)
        if layer_range is not None:
            entry["layer_range"] = layer_range
            entry.pop("using_only", None)
        if buffer_kind is not None and buffer_mib is not None:
            normalized_kind = str(buffer_kind).strip().lower()
            field = {
                "model": "observed_model_mib",
                "kv": "observed_kv_mib",
                "compute": "observed_compute_mib",
            }.get(normalized_kind)
            if field:
                entry[field] = float(buffer_mib)
            entry.pop("using_only", None)

    for raw in lines:
        line = str(raw).strip()
        if not line:
            continue
        split_match = TENSOR_SPLIT_LOG_RE.search(line)
        if split_match:
            parts = [p.strip() for p in split_match.group(1).split(",") if p.strip()]
            if parts:
                tensor_split = ",".join(parts)
        for match in DEVICE_LAYERS_RE.finditer(line):
            device_id = match.group(1)
            endpoint_raw = match.group(2)
            _record(device_id, endpoint_raw, layers=int(match.group(3)))
        range_match = LAYER_RANGE_RE.search(line)
        if range_match:
            start = int(range_match.group(1))
            end = int(range_match.group(2))
            device_id = range_match.group(3)
            endpoint_raw = range_match.group(4)
            _record(
                device_id,
                endpoint_raw,
                layer_range=[start, end + 1],
                layers=max(0, end - start + 1),
            )
        using_match = USING_DEVICE_RE.search(line)
        if using_match:
            _record(
                using_match.group(1),
                using_match.group(2),
                using_only=True,
                scope="global",
            )
        for buffer_match in BUFFER_LOG_RE.finditer(line):
            _record(
                buffer_match.group(1),
                buffer_match.group(2),
                buffer_kind=buffer_match.group(3),
                buffer_mib=float(buffer_match.group(4)),
            )
    return tensor_split, [observations[key] for key in order]


def _map_observations(
    observations: list[dict[str, Any]],
    predicted_rows: list[dict[str, Any]],
    enumeration_rows: list[dict[str, Any]],
    endpoints: tuple[str, ...],
) -> tuple[list[dict[str, Any]], str | None]:
    """Map raw log observations to persistent devices using complete enumeration."""
    if not enumeration_rows or not endpoints:
        # Legacy unqualified observations can still be compared by id, but an
        # endpoint-qualified local id cannot be mapped without enumeration.
        mapped: list[dict[str, Any]] = []
        for obs in observations:
            item = dict(obs)
            endpoint = item.get("endpoint")
            local_id = str(item.get("local_device_id") or item.get("id") or "")
            if endpoint:
                item["id"] = local_id
                item["runtime_device_id"] = None
                item["device_key"] = None
                item["backend_id"] = None
                item["mapping_error"] = (
                    "endpoint-qualified local runtime id requires complete enumeration"
                )
            else:
                item["runtime_device_id"] = local_id
            mapped.append(item)
        return mapped, None

    try:
        resolution = _launch_plan.resolve_rpc_device_ids(
            [], enumeration_rows, endpoints
        )
    except _launch_plan.PlanValidationError as exc:
        return [], f"invalid_rpc_enumeration: {exc}"

    flat = [dict(row) for row in resolution.enumeration]
    rows_by_endpoint: dict[str, list[dict[str, Any]]] = {}
    by_runtime: dict[str, dict[str, Any]] = {}
    by_key: dict[str, dict[str, Any]] = {}
    for row in flat:
        endpoint = _normalize_endpoint(str(row.get("endpoint") or ""))
        rows_by_endpoint.setdefault(endpoint, []).append(row)
        by_runtime[str(row.get("runtime_device_id") or "")] = row
        by_key[str(row.get("device_key") or "")] = row
    predicted_by_key = _predicted_index_by_key(predicted_rows)
    selected_keys = set(predicted_by_key)

    mapped_rows: list[dict[str, Any]] = []
    rows_by_mapped_key: dict[str, dict[str, Any]] = {}
    seen_keys: set[str] = set()
    seen_runtimes: set[str] = set()
    for obs in observations:
        local_id = str(obs.get("local_device_id") or obs.get("id") or "")
        endpoint = obs.get("endpoint")
        scope = str(obs.get("scope") or ("local" if endpoint else "global"))
        target: dict[str, Any] | None = None
        if endpoint and scope == "global":
            if local_id in by_runtime:
                target = by_runtime[local_id]
            else:
                return [], f"unresolved global device observation {local_id!r}"
            if _normalize_endpoint(str(target.get("endpoint") or "")) != str(endpoint):
                return [], (
                    f"global device observation {local_id!r} endpoint mismatch: "
                    f"log {endpoint!r} vs enumeration "
                    f"{target.get('endpoint')!r}"
                )
        elif endpoint:
            match = LOCAL_RPC_INDEX_RE.match(local_id)
            endpoint_rows = rows_by_endpoint.get(str(endpoint), [])
            if not match:
                return [], (
                    f"unresolved endpoint-qualified device observation "
                    f"{local_id!r}[{endpoint}]"
                )
            local_index = int(match.group(1))
            if local_index < 0 or local_index >= len(endpoint_rows):
                return [], (
                    f"unresolved endpoint-local device index {local_id!r} at "
                    f"{endpoint!r} (complete enumeration has {len(endpoint_rows)} device(s))"
                )
            target = endpoint_rows[local_index]
        else:
            if local_id in by_runtime:
                target = by_runtime[local_id]
            elif local_id in by_key:
                target = by_key[local_id]
            else:
                return [], f"unresolved runtime device observation {local_id!r}"
        device_key = str(target.get("device_key") or "")
        runtime_id = str(target.get("runtime_device_id") or "")
        if not device_key or not runtime_id:
            return [], "enumeration row is missing persistent key or runtime id"
        new_layers = obs.get("layers")
        if device_key in seen_keys or runtime_id in seen_runtimes:
            existing = rows_by_mapped_key.get(device_key)
            if existing is None:
                return [], (
                    f"ambiguous or duplicate runtime observation for persistent device "
                    f"{device_key!r} / runtime id {runtime_id!r}"
                )
            existing_layers = existing.get("observed_layers")
            if new_layers not in (None, 0):
                if existing_layers not in (None, 0) and int(existing_layers) != int(new_layers):
                    return [], (
                        f"conflicting layer observations for persistent device {device_key!r}"
                    )
                existing["observed_layers"] = int(new_layers)
                existing["layers_observed"] = True
                existing["layers"] = int(new_layers)
            if obs.get("layer_range") is not None:
                range_value = list(obs["layer_range"])
                if existing.get("layer_range") not in (None, range_value):
                    return [], (
                        f"conflicting layer ranges for persistent device {device_key!r}"
                    )
                existing["layer_range"] = range_value
            for field in (
                "observed_model_mib",
                "observed_kv_mib",
                "observed_compute_mib",
            ):
                value = obs.get(field)
                if value is None:
                    continue
                existing_value = existing.get(field)
                if existing_value is not None and float(existing_value) != float(value):
                    return [], (
                        f"conflicting {field} observations for persistent device {device_key!r}"
                    )
                existing[field] = float(value)
            if existing.get("observed_model_mib") is not None:
                existing["model_mib"] = existing["observed_model_mib"]
            continue
        seen_keys.add(device_key)
        seen_runtimes.add(runtime_id)
        predicted_entry = predicted_by_key.get(device_key)
        placement_index = (
            predicted_entry.get("placement_index")
            if isinstance(predicted_entry, dict)
            and predicted_entry.get("placement_index") is not None
            else target.get("placement_index")
        )
        if placement_index is None and device_key in selected_keys:
            placement_index = predicted_by_key[device_key].get("placement_index")
        observed_layers = (
            int(obs["layers"]) if obs.get("layers") is not None else None
        )
        row: dict[str, Any] = {
            "id": runtime_id,
            "runtime_device_id": runtime_id,
            "local_device_id": local_id,
            "device_key": device_key,
            "backend_id": device_key,
            "endpoint": _normalize_endpoint(str(target.get("endpoint") or "")),
            "placement_index": placement_index,
            "selected": device_key in selected_keys if selected_keys else None,
            "observed_layers": observed_layers,
            "layers_observed": observed_layers is not None,
            # Compatibility alias; never inferred from tensor-split weights.
            "layers": observed_layers,
        }
        for field in (
            "observed_model_mib",
            "observed_kv_mib",
            "observed_compute_mib",
        ):
            if obs.get(field) is not None:
                row[field] = float(obs[field])
        if row.get("observed_model_mib") is not None:
            row["model_mib"] = row["observed_model_mib"]
        if obs.get("layer_range") is not None:
            row["layer_range"] = list(obs["layer_range"])
        if pred := predicted_by_key.get(device_key):
            for field in ("kind",):
                if field in pred and field not in row:
                    row[field] = pred[field]
            if pred.get("split") is not None and "planned_split" not in row:
                row["planned_split"] = pred.get("split")
        mapped_rows.append(row)
        rows_by_mapped_key[device_key] = row
    if selected_keys:
        missing = sorted(selected_keys - seen_keys)
        extra = sorted(seen_keys - selected_keys)
        if missing or extra:
            parts = []
            if missing:
                parts.append("missing selected device observation(s): " + ", ".join(missing))
            if extra:
                parts.append("unexpected extra device observation(s): " + ", ".join(extra))
            return [], "; ".join(parts)
    return mapped_rows, None


def parse_actual_allocation(
    lines: Iterable[str],
    predicted: Any = None,
    *,
    placement: Any = None,
    plan: Any = None,
    device_enumeration: Any = None,
    rpc_endpoints: Any = None,
) -> dict | None:
    """Parse runtime layer and tensor-split allocation from server logs.

    Endpoint-qualified buffer/device lines use per-endpoint local RPC indices.
    When prediction/enumeration context is supplied those observations are
    mapped through the complete enumeration to the real global
    ``runtime_device_id`` and persistent ``device_key``. Tensor-split-only logs
    never fabricate device rows.
    """
    tensor_split, observations = _parse_observations(lines)
    if not tensor_split and not observations:
        return None
    predicted_rows, enumeration_rows, endpoints = _context_from_prediction(
        predicted, placement, plan, device_enumeration, rpc_endpoints
    )
    mapping_error: str | None = None
    if observations and (enumeration_rows or predicted_rows or endpoints):
        devices, mapping_error = _map_observations(
            observations, predicted_rows, enumeration_rows, endpoints
        )
        if mapping_error:
            return None
    else:
        devices = []
        for obs in observations:
            item = dict(obs)
            local_id = str(item.get("local_device_id") or item.get("id") or "")
            endpoint = item.get("endpoint")
            observed_layers = (
                int(item["layers"]) if item.get("layers") is not None else None
            )
            item["id"] = local_id
            is_global = not endpoint or item.get("scope") == "global"
            item["runtime_device_id"] = local_id if is_global else None
            if endpoint:
                item["device_key"] = None
                item["backend_id"] = None
            item["observed_layers"] = observed_layers
            item["layers_observed"] = observed_layers is not None
            item["layers"] = observed_layers
            if item.get("observed_model_mib") is not None:
                item["model_mib"] = item["observed_model_mib"]
            devices.append(item)

    if tensor_split and devices:
        parts = [p.strip() for p in tensor_split.split(",") if p.strip()]
        mapped = [d for d in devices if d.get("placement_index") is not None]
        if mapped and len(mapped) == len(devices):
            for device in devices:
                index = int(device.get("placement_index"))
                if 0 <= index < len(parts) and "planned_split" not in device:
                    device["planned_split"] = _coerce_split_part(parts[index])
        else:
            for i, device in enumerate(devices):
                if i < len(parts) and "planned_split" not in device:
                    device["planned_split"] = _coerce_split_part(parts[i])

    device_observed = bool(observations)
    if mapped := [d for d in devices if d.get("mapping_error")]:
        mapping_error = str(mapped[0].get("mapping_error"))
    layers_observed = bool(devices) and all(
        bool(device.get("layers_observed"))
        and device.get("observed_layers") is not None
        for device in devices
    )
    memory_observed = any(
        device.get(field) is not None
        for device in devices
        for field in (
            "observed_model_mib",
            "observed_kv_mib",
            "observed_compute_mib",
        )
    )
    return {
        "tensor_split": tensor_split,
        "devices": devices,
        "source": "log",
        "device_observed": device_observed,
        "layers_observed": layers_observed,
        "memory_observed": memory_observed,
        "mapping_error": mapping_error,
    }


def _coerce_split_part(value: str) -> float | int:
    try:
        number = float(value)
    except ValueError:
        return value  # type: ignore[return-value]
    return int(number) if number.is_integer() else number


def _row_identity(row: Mapping[str, Any]) -> str:
    for key in ("device_key", "persistent_device_key", "backend_id"):
        value = str(row.get(key) or "").strip()
        if value:
            return f"key:{value}"
    for key in ("runtime_device_id", "id"):
        value = str(row.get(key) or "").strip()
        if value:
            return f"runtime:{value}"
    return ""


def _ordered_actual_rows(actual_devices: list[Mapping[str, Any]]) -> list[Mapping[str, Any]] | None:
    indices = [device.get("placement_index") for device in actual_devices]
    if any(index is not None for index in indices):
        if any(index is None for index in indices):
            return None
        try:
            ints = [int(index) for index in indices]
        except (TypeError, ValueError):
            return None
        if len(set(ints)) != len(ints):
            return None
        return [actual_devices[index] for index in sorted(range(len(ints)), key=lambda i: ints[i])]
    return list(actual_devices)


def _row_observed_layers_available(device: Mapping[str, Any]) -> bool:
    if "observed_layers" in device or "layers_observed" in device:
        if device.get("layers_observed") is False:
            return False
        return device.get("observed_layers") is not None
    if device.get("layers") is not None:
        return True
    # Predicted rows may carry planned layer_range; actual parsed rows only
    # carry layer_range from explicit runtime assignment lines.
    return False


def placement_match(predicted: dict | None, actual: dict | None) -> bool | None:
    """Compare predicted and observed persistent device identity/order/allocation."""
    if not predicted or not actual:
        return None
    if actual.get("mapping_error"):
        return False
    pred_devices = [
        d for d in (predicted.get("predicted_devices") or predicted.get("devices") or [])
        if isinstance(d, Mapping)
    ]
    actual_devices = [
        d for d in (actual.get("devices") or []) if isinstance(d, Mapping)
    ]
    if actual_devices:
        indices = [device.get("placement_index") for device in actual_devices]
        ordered_actual = _ordered_actual_rows(actual_devices)
        if ordered_actual is None:
            return False
        if any(index is not None for index in indices):
            try:
                actual_indices = sorted(int(index) for index in indices)
            except (TypeError, ValueError):
                return False
            predicted_indices = []
            for position, row in enumerate(pred_devices):
                raw_index = row.get("placement_index")
                try:
                    predicted_indices.append(
                        int(raw_index) if raw_index is not None else position
                    )
                except (TypeError, ValueError):
                    return False
            if actual_indices != sorted(predicted_indices):
                return False
        actual_devices = ordered_actual
    if pred_devices and actual_devices:
        pred_identities = [_row_identity(d) for d in pred_devices]
        actual_identities = [_row_identity(d) for d in actual_devices]
        if any(not item for item in pred_identities + actual_identities):
            return False
        pred_has_key = all(
            any(str(d.get(k) or "").strip() for k in ("device_key", "persistent_device_key", "backend_id"))
            for d in pred_devices
        )
        actual_has_key = all(
            any(str(d.get(k) or "").strip() for k in ("device_key", "persistent_device_key", "backend_id"))
            for d in actual_devices
        )
        if pred_has_key != actual_has_key:
            return False
        if pred_identities != actual_identities:
            return False
        if len(pred_devices) != len(actual_devices):
            return False
        if pred_has_key and actual_has_key:
            for pred_row, actual_row in zip(pred_devices, actual_devices):
                pred_endpoint = _normalize_endpoint(str(pred_row.get("endpoint") or ""))
                actual_endpoint = _normalize_endpoint(str(actual_row.get("endpoint") or ""))
                if pred_endpoint and actual_endpoint and pred_endpoint != actual_endpoint:
                    return False
    elif pred_devices and not actual_devices:
        return False

    pred_split = (predicted.get("tensor_split") or "").replace(" ", "")
    actual_split = (actual.get("tensor_split") or "").replace(" ", "")
    split_ok: bool | None = None
    if pred_split and actual_split:
        split_ok = _splits_equivalent(pred_split, actual_split)
        if not split_ok:
            return False

    if not pred_devices or not actual_devices:
        if split_ok is not None:
            return split_ok
        return None
    if not all(_row_observed_layers_available(d) for d in actual_devices):
        # Device identity/split may match, but exact layer placement is
        # unverified without explicit runtime layer observations.
        return None
    pred_layers = [_device_layer_count(dict(d)) for d in pred_devices]
    actual_layers = [_device_layer_count(dict(d)) for d in actual_devices]
    if None in actual_layers or None in pred_layers:
        return None
    if pred_layers != actual_layers or len(pred_layers) != len(actual_layers):
        return False
    if split_ok is not None:
        return split_ok
    return True


def _device_layer_count(device: dict) -> int | None:
    if "observed_layers" in device or "layers_observed" in device:
        value = device.get("observed_layers")
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    if device.get("layers") is not None:
        try:
            return int(device["layers"])
        except (TypeError, ValueError):
            return None
    if device.get("layer_range") is not None:
        layer_range = device.get("layer_range")
        if isinstance(layer_range, (list, tuple)) and len(layer_range) == 2:
            try:
                return int(layer_range[1]) - int(layer_range[0])
            except (TypeError, ValueError):
                return None
    if device.get("split") is not None:
        try:
            return int(float(device["split"]))
        except (TypeError, ValueError):
            return None
    return None


def _splits_equivalent(left: str, right: str) -> bool:
    try:
        a = [float(x) for x in left.split(",") if x]
        b = [float(x) for x in right.split(",") if x]
    except ValueError:
        return left == right
    if len(a) != len(b) or not a:
        return False
    sa, sb = sum(a), sum(b)
    if sa <= 0 or sb <= 0:
        return a == b
    return all(abs(x / sa - y / sb) < 1e-3 for x, y in zip(a, b))


def _actual_layers_observed(actual: Mapping[str, Any]) -> bool:
    devices = [d for d in (actual.get("devices") or []) if isinstance(d, Mapping)]
    if not devices:
        return False
    if actual.get("layers_observed") is False:
        return False
    if not all(
        device.get("layers_observed") is True
        and device.get("observed_layers") is not None
        for device in devices
    ):
        # Legacy observations without explicit marker keys fall back to the
        # explicit layer field only (never tensor-split weights).
        if actual.get("layers_observed") is True:
            return False
        return all(
            "observed_layers" not in device
            and "layers_observed" not in device
            and device.get("layers") is not None
            for device in devices
        )
    return True


def _actual_memory_observed(actual: Mapping[str, Any]) -> bool:
    if actual.get("memory_observed") is True:
        return True
    for device in actual.get("devices") or []:
        if not isinstance(device, Mapping):
            continue
        if any(
            device.get(field) is not None
            for field in (
                "observed_model_mib",
                "observed_kv_mib",
                "observed_compute_mib",
                "model_mib",
                "kv_mib",
                "compute_mib",
            )
        ):
            return True
    return False


def placement_verification(actual: dict | None, match: bool | None) -> str:
    """Classify the strength of placement evidence.

    Distinguishes device identity observation, memory allocation observation
    and exact layer placement verification. Only complete explicit runtime
    layer-assignment evidence can promote to ``runtime_verified``.
    """
    if not actual:
        return "unavailable"
    source = str(actual.get("source") or "").lower()
    if actual.get("mapping_error"):
        return "runtime_mismatch"
    if source == "runtime_probe":
        return "launch_verified"
    if source in {"runtime_log", "log"} and actual.get("device_observed") is True:
        if match is False:
            return "runtime_mismatch"
        if _actual_layers_observed(actual):
            return "runtime_verified" if match is True else "runtime_mismatch"
        if _actual_memory_observed(actual):
            return "runtime_memory_observed"
        return "runtime_device_observed"
    if source == "log":
        return "runtime_split_only"
    # A health poll proves readiness only.  It does not prove which runtime
    # devices received layers, so this source must remain below the runtime
    # qualification gate until device-level evidence is observed.
    if source == "health_verified":
        return "health_verified" if match is True else "runtime_mismatch"
    if source == "launch_verified":
        return "launch_verified"
    return "unknown"
