#!/usr/bin/env python3
"""Adaptive Layer Scheduler for Compute Kombinat.

Distributes transformer layers across *online* RPC devices using memory
budgets and measured (or unknown) per-layer costs. GPU memory is never
arbitrarily boosted. Offline workers receive no layers.

Public entry points:
  - schedule_layers(...)  — full placement plan
  - with_shares(...)      — compat wrapper used by server/distributed
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envfile import env

SSH_HOST = env("SSH_HOST")
LLAMA_CLI = env("LLAMA_CLI")
RPC_ENDPOINTS = env("RPC_ENDPOINTS")
MODEL = env("MODEL_PATH")

PHONE_HOST = env("PHONE_HOST")
PC_HOST = env("PC_HOST")
PC_ENDPOINT = env("PC_ENDPOINT")
SERVER_ENDPOINT = env("SERVER_ENDPOINT")
SERVER_PROBE_HOST = env("SERVER_PROBE_HOST")
SERVER_PROBE_PORT = int(env("SERVER_PROBE_PORT", "50053") or "50053")
SERVER_HOSTS = {host.strip() for host in env("SERVER_HOSTS").split(",") if host.strip()}


def _normalized_endpoint_value(endpoint: str) -> str:
    text = str(endpoint or "").strip()
    host, sep, port = text.rpartition(":")
    if not sep or not port.isdigit():
        return text.lower()
    host = host.strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return f"{host}:{int(port)}"


def _endpoint_host_port(endpoint: str) -> tuple[str, int | None]:
    host, sep, port = str(endpoint or "").strip().rpartition(":")
    host = (host if sep else str(endpoint or "")).strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return host, int(port) if sep and port.isdigit() else None

GPU_KINDS = {"gpu", "server-gpu", "phone", "extra-gpu", "unified"}
UNIFIED_KINDS = {"phone", "unified"}

# Default safety margins (MiB). Hardware-specific overrides go in SAFETY_BY_KIND.
MEMORY_OVERHEAD_MIB = int(env("MEMORY_OVERHEAD_MIB", "512") or "512")
SAFETY_BY_KIND: dict[str, int] = {
    "phone": int(env("PHONE_SAFETY_MIB", "768") or "768"),
    "unified": int(env("PHONE_SAFETY_MIB", "768") or "768"),
    "gpu": int(env("GPU_SAFETY_MIB", "384") or "384"),
    "server-gpu": int(env("GPU_SAFETY_MIB", "384") or "384"),
    "extra-gpu": int(env("GPU_SAFETY_MIB", "384") or "384"),
}

# RPC / compute buffer overhead subtracted from usable weight budget.
RPC_OVERHEAD_MIB = float(env("RPC_OVERHEAD_MIB", "128") or "128")
COMPUTE_BUFFER_MIB = float(env("COMPUTE_BUFFER_MIB", "192") or "192")

# When no measured per-layer time exists, use a neutral unit cost.
# Callers must not invent GPU-name multipliers; unknown stays equal.
DEFAULT_LAYER_MS = 1.0
DEFAULT_RPC_HOP_MS = float(env("DEFAULT_RPC_HOP_MS", "8") or "8")

ScheduleMode = Literal["fastest", "max_capacity", "balanced", "all_workers"]


class InsufficientCapacity(Exception):
    """The model does not fit in the free memory devices actually have."""

    def __init__(self, need_mib: float, have_mib: float, detail: str = ""):
        self.need_mib = need_mib
        self.have_mib = have_mib
        self.detail = detail
        msg = f"Need {need_mib:.0f} MiB but only {have_mib:.0f} MiB is free after overhead."
        if detail:
            msg = f"{msg} {detail}"
        super().__init__(msg)


@dataclass
class BackendBudget:
    endpoint: str
    kind: str
    id: str = ""
    total_mib: int = 0
    free_mib: int = 0
    usable_mib: float = 0.0  # weight budget after reserves
    # Weight budget before KV reserve; used to recompute the KV share for a
    # selected device subset so scheduler and admission agree.
    base_usable_mib: float | None = None
    shared_group: str = ""  # hosts sharing one physical RAM pool
    layer_ms: float | None = None  # measured; None = unknown (neutral)
    rpc_rtt_ms: float | None = None
    online: bool = True
    excluded_reason: str = ""
    device_key_value: str = ""

    @property
    def device_key(self) -> str:
        """Stable host/backend identity used for measured performance data."""
        if self.device_key_value:
            return self.device_key_value
        return device_uid(self)


@dataclass
class PlacementPlan:
    ok: bool
    mode: ScheduleMode
    tensor_split: str = ""
    devices: list[dict[str, Any]] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)
    n_layers: int = 0
    estimated_time_ms: float | None = None
    rpc_overhead_ms: float | None = None
    weight_mib: float = 0.0
    kv_mib: float = 0.0
    need_mib: float = 0.0
    have_mib: float = 0.0
    error: str = ""
    min_devices: int = 2

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "tensor_split": self.tensor_split,
            "devices": self.devices,
            "excluded": self.excluded,
            "n_layers": self.n_layers,
            "estimated_time_ms": self.estimated_time_ms,
            "rpc_overhead_ms": self.rpc_overhead_ms,
            "weight_mib": self.weight_mib,
            "kv_mib": self.kv_mib,
            "need_mib": self.need_mib,
            "have_mib": self.have_mib,
            "error": self.error,
            "min_devices": self.min_devices,
            "predicted": True,
        }


def safety_margin_mib(kind: str) -> int:
    return SAFETY_BY_KIND.get(kind, MEMORY_OVERHEAD_MIB)


def usable_mib(
    free_mib: int,
    total_mib: int,
    *,
    kind: str = "cpu",
    kv_mib: float = 0.0,
    compute_buffers_mib: float = COMPUTE_BUFFER_MIB,
    rpc_overhead_mib: float = RPC_OVERHEAD_MIB,
) -> float:
    """Usable memory for model weights on one backend.

    M = F - R - K - B  (free − safety − KV share − buffers/RPC)
    Zero free stays zero; total is never a fallback. Page cache / swap are
    not treated as guaranteed capacity.
    """
    del total_mib
    if free_mib <= 0:
        return 0.0
    reserve = safety_margin_mib(kind) + kv_mib + compute_buffers_mib + rpc_overhead_mib
    return max(0.0, float(free_mib) - reserve)


def ssh(remote: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            SSH_HOST,
            remote,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _is_gpu_pool_mib(total_mib: int) -> bool:
    """Dedicated VRAM pools are much smaller than host RAM RPC backends."""
    return 0 < total_mib < 8000


def classify(
    endpoint: str,
    total_mib: int,
    seen_pc: int,
    phone_hosts: set[str] | None = None,
) -> tuple[str, int]:
    """Return (kind, updated seen_pc count for this PC)."""
    host = endpoint.rsplit(":", 1)[0]
    phones = {h for h in (phone_hosts or set()) if h}
    if PHONE_HOST:
        phones.add(PHONE_HOST)
    if host in phones:
        return "phone", seen_pc
    is_gpu = _is_gpu_pool_mib(total_mib)
    endpoint_text = str(endpoint or "").strip()
    host_norm, port = _endpoint_host_port(endpoint_text)
    if SERVER_ENDPOINT and _normalized_endpoint_value(endpoint_text) == _normalized_endpoint_value(SERVER_ENDPOINT):
        return ("server-gpu" if is_gpu else "server-cpu"), seen_pc
    if (
        SERVER_PROBE_HOST
        and host_norm == SERVER_PROBE_HOST.strip("[]").lower()
        and port == SERVER_PROBE_PORT
    ):
        return ("server-gpu" if is_gpu else "server-cpu"), seen_pc
    if (
        os.name != "nt"
        and host_norm in {"127.0.0.1", "localhost", "::1"}
        and port == SERVER_PROBE_PORT
    ):
        return ("server-gpu" if is_gpu else "server-cpu"), seen_pc
    if PC_ENDPOINT and _normalized_endpoint_value(endpoint_text) == _normalized_endpoint_value(PC_ENDPOINT):
        return ("gpu" if is_gpu else "pc-cpu"), seen_pc
    if host in SERVER_HOSTS:
        return ("server-gpu" if is_gpu else "server-cpu"), seen_pc
    if host == PC_HOST or host in {"127.0.0.1", "localhost"}:
        return ("gpu" if is_gpu else "pc-cpu"), seen_pc
    return ("extra-gpu" if is_gpu else "extra-cpu"), seen_pc


def resource_weight(kind: str, free_mib: int, total_mib: int) -> int:
    """Compat weight = usable MiB (no GPU boost). Exhausted devices weigh 0."""
    usable = usable_mib(free_mib, total_mib, kind=kind)
    return int(usable) if usable > 0 else 0


def _host_of(endpoint: str) -> str:
    return endpoint.rsplit(":", 1)[0]


def device_uid(dev: dict[str, Any] | BackendBudget) -> str:
    """Stable key for a logical RPC backend (hetero hosts expose multiple)."""
    if isinstance(dev, BackendBudget):
        if dev.device_key_value:
            return dev.device_key_value
        endpoint, rid = dev.endpoint, dev.id
    else:
        explicit = str(
            dev.get("device_key")
            or dev.get("persistent_device_key")
            or dev.get("backend_id")
            or ""
        ).strip()
        if explicit:
            return explicit
        endpoint = str(dev.get("endpoint") or "")
        rid = str(dev.get("id") or "")
    return f"{endpoint}|{rid}" if rid else endpoint


def _shared_group(endpoint: str, kind: str, device_id: str = "") -> str:
    """CPU+GPU on phones / unified memory share one physical pool."""
    host = _host_of(endpoint)
    if kind in UNIFIED_KINDS:
        return f"unified:{host}"
    if device_id:
        return f"device:{endpoint}:{device_id}"
    return f"device:{endpoint}"


def _scaled_base_usable(budget: BackendBudget, scale: float) -> None:
    if budget.base_usable_mib is not None:
        budget.base_usable_mib *= scale


def _apply_shared_memory_caps(budgets: list[BackendBudget]) -> None:
    """Do not double-count shared mobile RAM across backends on one phone."""
    by_group: dict[str, list[BackendBudget]] = {}
    for b in budgets:
        if b.shared_group.startswith("unified:"):
            by_group.setdefault(b.shared_group, []).append(b)
    for group, members in by_group.items():
        if len(members) <= 1:
            continue
        # Cap the sum of usable budgets to the max free among members
        # (single physical pool), then scale proportionally.
        pool = max(m.free_mib for m in members)
        # One safety pass for the pool
        pool_usable = max(
            0.0,
            float(pool)
            - safety_margin_mib(members[0].kind)
            - COMPUTE_BUFFER_MIB
            - RPC_OVERHEAD_MIB,
        )
        current = sum(m.usable_mib for m in members)
        if current <= pool_usable + 1e-6 or current <= 0:
            continue
        scale = pool_usable / current
        for m in members:
            m.usable_mib *= scale
            _scaled_base_usable(m, scale)


def build_budgets(
    raw: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    kv_mib_total: float = 0.0,
    online_endpoints: set[str] | None = None,
    layer_ms_by_endpoint: dict[str, float] | None = None,
    rtt_by_endpoint: dict[str, float] | None = None,
    layer_ms_by_device: dict[str, float] | None = None,
    rtt_by_device: dict[str, float] | None = None,
) -> tuple[list[BackendBudget], list[BackendBudget]]:
    """Return (eligible online budgets, excluded budgets)."""
    devices: list[BackendBudget] = []
    excluded: list[BackendBudget] = []
    seen_pc = 0
    n_online = 0
    # Split KV reserve across online devices later; first pass counts online.
    tentative: list[BackendBudget] = []
    for dev in raw:
        endpoint = str(dev["endpoint"])
        total = int(dev["total_mib"])
        free = int(dev["free_mib"])
        kind, seen_pc = classify(endpoint, total, seen_pc, phone_hosts)
        online = True
        if online_endpoints is not None:
            online = endpoint in online_endpoints or _host_of(endpoint) in {
                _host_of(e) for e in online_endpoints
            }
        # Explicit offline flag from caller
        if dev.get("online") is False or dev.get("worker") == "down":
            online = False
        dev_id = str(dev.get("id") or "")
        key = device_uid(dev)
        budget = BackendBudget(
            endpoint=endpoint,
            kind=kind,
            id=dev_id,
            total_mib=total,
            free_mib=free,
            shared_group=_shared_group(endpoint, kind, dev_id),
            device_key_value=key,
            layer_ms=(layer_ms_by_device or {}).get(
                key,
                (layer_ms_by_endpoint or {}).get(endpoint),
            ),
            rpc_rtt_ms=(rtt_by_device or {}).get(
                key,
                (rtt_by_endpoint or {}).get(endpoint),
            ),
            online=online,
        )
        tentative.append(budget)
        if online:
            n_online += 1

    kv_each = (kv_mib_total / n_online) if n_online else 0.0
    for budget in tentative:
        if not budget.online:
            budget.excluded_reason = "RPC worker offline"
            budget.usable_mib = 0.0
            excluded.append(budget)
            continue
        budget.base_usable_mib = usable_mib(
            budget.free_mib,
            budget.total_mib,
            kind=budget.kind,
            kv_mib=0.0,
        )
        budget.usable_mib = usable_mib(
            budget.free_mib,
            budget.total_mib,
            kind=budget.kind,
            kv_mib=kv_each,
        )
        if budget.usable_mib <= 0:
            budget.excluded_reason = "No usable memory after reserves"
            excluded.append(budget)
            continue
        devices.append(budget)

    _apply_shared_memory_caps(devices)
    # Drop anything zeroed by shared-cap
    kept: list[BackendBudget] = []
    for b in devices:
        if b.usable_mib <= 1e-6:
            b.excluded_reason = b.excluded_reason or "Shared-memory pool exhausted"
            excluded.append(b)
        else:
            kept.append(b)
    return kept, excluded


def _layer_sizes(n_layers: int, weight_mib: float, layer_sizes_mib: list[float] | None) -> list[float]:
    if layer_sizes_mib and len(layer_sizes_mib) == n_layers:
        return [float(x) for x in layer_sizes_mib]
    if n_layers <= 0:
        return []
    each = weight_mib / n_layers
    return [each] * n_layers


def _prefix_sums(sizes: list[float]) -> list[float]:
    out = [0.0]
    for s in sizes:
        out.append(out[-1] + s)
    return out


def _range_mib(prefix: list[float], start: int, end: int) -> float:
    """Weight MiB for layers [start, end)."""
    return prefix[end] - prefix[start]


def _device_cost_ms(budget: BackendBudget, n_layers_on_device: int) -> float:
    ms = budget.layer_ms if budget.layer_ms is not None else DEFAULT_LAYER_MS
    return ms * n_layers_on_device


def _rpc_cost_ms(left: BackendBudget, right: BackendBudget) -> float:
    """Communication cost of a partition boundary between two devices."""
    if left.endpoint == right.endpoint:
        return 0.0
    samples = [x for x in (left.rpc_rtt_ms, right.rpc_rtt_ms) if x is not None]
    if samples:
        return float(sum(samples) / len(samples))
    return DEFAULT_RPC_HOP_MS


def _score_plan(
    mode: ScheduleMode,
    budgets: list[BackendBudget],
    cuts: list[int],
    sizes: list[float],
    prefix: list[float],
) -> tuple[float, float, float]:
    """Return (objective, compute_ms, rpc_ms). Lower objective is better for speed modes."""
    n = len(sizes)
    # cuts: boundaries, length = len(budgets)+1, cuts[0]=0, cuts[-1]=n
    compute = 0.0
    rpc = 0.0
    mem_slack = 0.0
    for i, b in enumerate(budgets):
        a, c = cuts[i], cuts[i + 1]
        layers = c - a
        if layers <= 0:
            continue
        need = _range_mib(prefix, a, c)
        if need > b.usable_mib + 1e-6:
            return (math.inf, compute, rpc)
        mem_slack += b.usable_mib - need
        compute += _device_cost_ms(b, layers)
        if i + 1 < len(budgets) and cuts[i + 1] < n and cuts[i + 1] > cuts[i]:
            # boundary to next device that also has layers
            for j in range(i + 1, len(budgets)):
                if cuts[j + 1] > cuts[j]:
                    rpc += _rpc_cost_ms(b, budgets[j])
                    break
    total = compute + rpc
    if mode == "fastest":
        return (total, compute, rpc)
    if mode == "max_capacity":
        # Prefer more slack (negative for min objective)
        return (-mem_slack + total * 1e-6, compute, rpc)
    if mode == "balanced":
        # Trade speed vs headroom vs fewer hops
        hops = sum(1 for i in range(len(budgets) - 1) if cuts[i + 1] > cuts[i] and cuts[i + 2] > cuts[i + 1])
        return (total - 0.15 * mem_slack + 2.0 * hops, compute, rpc)
    # all_workers: already forced to use every device; minimize time
    return (total, compute, rpc)


def _enumerate_contiguous(
    budgets: list[BackendBudget],
    sizes: list[float],
    mode: ScheduleMode,
    *,
    require_all: bool,
    min_devices: int,
    kv_mib_total: float = 0.0,
) -> tuple[list[BackendBudget], list[int], float, float, float] | None:
    """Bounded enumeration of contiguous layer partitions.

    Returns (selected_budgets, cuts, objective, compute_ms, rpc_ms) or None.
    cuts has length len(selected)+1 with cuts[0]=0, cuts[-1]=n_layers.
    """
    n = len(sizes)
    if n <= 0 or not budgets:
        return None
    prefix = _prefix_sums(sizes)
    m = len(budgets)
    best: tuple[list[BackendBudget], list[int], float, float, float] | None = None

    def consider(raw_selected: list[BackendBudget]) -> None:
        nonlocal best
        k = len(raw_selected)
        if min_devices >= 2 and k < 2:
            return
        if k < min_devices:
            return
        if require_all and k != m:
            return
        # Admission reserves the KV cache only on the selected placement
        # devices (kv_total / k), not across every online worker. Recompute
        # each candidate subset's usable budgets the same way so previews
        # cannot schedule a subset that admission later rejects.
        selected: list[BackendBudget] = []
        for budget in raw_selected:
            base = (
                budget.base_usable_mib
                if budget.base_usable_mib is not None
                else budget.usable_mib
            )
            adjusted = max(0.0, float(base) - (float(kv_mib_total) / k if k else 0.0))
            if adjusted <= 1e-6:
                return
            if abs(adjusted - float(budget.usable_mib)) > 1e-9:
                selected.append(replace(budget, usable_mib=adjusted))
            else:
                selected.append(budget)
        if k == 1:
            need = prefix[n]
            if need > selected[0].usable_mib + 1e-6:
                return
            cuts = [0, n]
            obj, comp, rpc = _score_plan(mode, selected, cuts, sizes, prefix)
            if math.isfinite(obj) and (best is None or obj < best[2]):
                best = (selected, cuts, obj, comp, rpc)
            return

        def rec(idx: int, start: int, cuts_so_far: list[int]) -> None:
            nonlocal best
            remaining_devices = k - idx
            if remaining_devices == 1:
                cuts = cuts_so_far + [n]
                ok = True
                for di in range(k):
                    a, c = cuts[di], cuts[di + 1]
                    if c <= a:
                        ok = False
                        break
                    if _range_mib(prefix, a, c) > selected[di].usable_mib + 1e-6:
                        ok = False
                        break
                if not ok:
                    return
                obj, comp, rpc = _score_plan(mode, selected, cuts, sizes, prefix)
                if math.isfinite(obj) and (best is None or obj < best[2]):
                    best = (selected, cuts, obj, comp, rpc)
                return
            max_end = n - (remaining_devices - 1)
            for end in range(start + 1, max_end + 1):
                if _range_mib(prefix, start, end) > selected[idx].usable_mib + 1e-6:
                    continue
                rec(idx + 1, end, cuts_so_far + [end])

        rec(0, 0, [0])

    if require_all or mode == "all_workers":
        consider(budgets)
    else:
        if m > 12:
            consider(budgets)
        else:
            for mask in range(1, 1 << m):
                selected = [budgets[i] for i in range(m) if mask & (1 << i)]
                if len(selected) < min_devices:
                    continue
                consider(selected)

    return best


def schedule_layers(
    raw_devices: list[dict],
    *,
    model_mib: float,
    n_layers: int,
    layer_sizes_mib: list[float] | None = None,
    mode: ScheduleMode = "fastest",
    ctx: int = 2048,
    kv_mib: float | None = None,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    layer_ms_by_endpoint: dict[str, float] | None = None,
    rtt_by_endpoint: dict[str, float] | None = None,
    layer_ms_by_device: dict[str, float] | None = None,
    rtt_by_device: dict[str, float] | None = None,
    min_devices: int = 2,
) -> PlacementPlan:
    """Compute a contiguous layer placement for online RPC backends only."""
    if kv_mib is None:
        # Conservative placeholder when model profile is unavailable.
        kv_mib = max(32.0, (ctx / 2048.0) * 64.0)
    weight = float(model_mib)
    normalized_layers = max(0, int(n_layers))
    if layer_sizes_mib is not None and len(layer_sizes_mib) == normalized_layers and normalized_layers:
        profiled_weight = sum(float(size) for size in layer_sizes_mib)
        if not math.isclose(profiled_weight, weight, rel_tol=1e-6, abs_tol=1e-3):
            return PlacementPlan(
                ok=False,
                mode=mode,
                n_layers=normalized_layers,
                weight_mib=weight,
                kv_mib=float(kv_mib),
                need_mib=weight + float(kv_mib),
                error=(
                    "Layer sizes do not reconcile with total model weight: "
                    f"{profiled_weight:.3f} MiB vs {weight:.3f} MiB."
                ),
                min_devices=min_devices,
            )
    sizes = _layer_sizes(normalized_layers, weight, layer_sizes_mib)
    if not sizes:
        # Fallback: treat whole model as one synthetic block per split math
        sizes = [weight] if weight > 0 else []
        n_layers = len(sizes)

    eligible, excluded = build_budgets(
        raw_devices,
        phone_hosts=phone_hosts,
        kv_mib_total=float(kv_mib),
        online_endpoints=online_endpoints,
        layer_ms_by_endpoint=layer_ms_by_endpoint,
        rtt_by_endpoint=rtt_by_endpoint,
        layer_ms_by_device=layer_ms_by_device,
        rtt_by_device=rtt_by_device,
    )
    have = sum(b.usable_mib for b in eligible)
    need = weight + float(kv_mib)  # informational
    plan = PlacementPlan(
        ok=False,
        mode=mode,
        n_layers=n_layers,
        weight_mib=weight,
        kv_mib=float(kv_mib),
        need_mib=need,
        have_mib=have,
        min_devices=min_devices,
        excluded=[
            {"endpoint": e.endpoint, "kind": e.kind, "reason": e.excluded_reason}
            for e in excluded
        ],
    )

    if have + 1e-6 < weight:
        detail = ""
        if mode == "all_workers":
            detail = (
                "ALL WORKERS mode cannot place the model: combined usable memory "
                "of every online worker is insufficient."
            )
        plan.error = str(InsufficientCapacity(weight, have, detail))
        return plan

    require_all = mode == "all_workers"
    effective_min = 1 if len(eligible) < 2 and min_devices >= 2 else min_devices
    # Distributed is mandatory when >=2 eligible exist
    if len(eligible) >= 2:
        effective_min = max(2, min_devices) if mode != "max_capacity" else min_devices
        if mode == "all_workers":
            effective_min = len(eligible)

    # A contiguous split cannot use more devices than there are layers.  This
    # occurs for tiny catalog models where the heuristic layer count rounds to
    # one while the normal distributed policy asks for at least two workers.
    # Keep the distributed minimum for real models, but make the one-layer
    # preview schedulable on a single eligible worker instead of reporting a
    # misleading capacity failure.
    if mode != "all_workers":
        effective_min = min(effective_min, max(1, n_layers))

    result = _enumerate_contiguous(
        eligible,
        sizes,
        mode,
        require_all=require_all,
        min_devices=effective_min if mode != "all_workers" else len(eligible),
        kv_mib_total=float(kv_mib),
    )

    if result is None and mode == "all_workers":
        plan.error = (
            "ALL WORKERS mode is infeasible: cannot place all layers across every "
            "online worker under current memory budgets."
        )
        return plan

    if result is None:
        # Relax to any valid distributed (or single if only one eligible)
        result = _enumerate_contiguous(
            eligible,
            sizes,
            mode,
            require_all=False,
            min_devices=min(2, max(1, n_layers)) if len(eligible) >= 2 else 1,
            kv_mib_total=float(kv_mib),
        )

    if result is None:
        plan.error = str(InsufficientCapacity(weight, have, "No valid contiguous partition."))
        return plan

    selected, cuts, obj, comp, rpc = result
    plan.have_mib = sum(b.usable_mib for b in selected)
    prefix = _prefix_sums(sizes)
    assigned: list[dict[str, Any]] = []
    split_parts: list[int] = []
    for i, b in enumerate(selected):
        a, c = cuts[i], cuts[i + 1]
        layers = c - a
        need_i = _range_mib(prefix, a, c)
        share = (layers / n_layers) if n_layers else 0.0
        part = max(0, layers)  # tensor-split uses relative weights; layer counts work
        split_parts.append(part)
        assigned.append(
            {
                "id": b.id,
                "device_key": b.device_key,
                "endpoint": b.endpoint,
                "kind": b.kind,
                "total_mib": b.total_mib,
                "free_mib": b.free_mib,
                "usable_mib": b.usable_mib,
                "weight_budget_mib": b.usable_mib,
                "weight": int(b.usable_mib),
                "share": share,
                "split": part,
                "layers": layers,
                "layer_range": [a, c],
                "estimated_weight_mib": need_i,
                "layer_ms": b.layer_ms,
                "rpc_rtt_ms": b.rpc_rtt_ms,
                "shared_group": b.shared_group,
                "predicted": True,
            }
        )

    # Devices not selected among eligible → excluded with reason
    selected_keys = {device_uid(d) for d in assigned}
    for b in eligible:
        if b.device_key not in selected_keys:
            plan.excluded.append(
                {
                    "endpoint": b.endpoint,
                    "kind": b.kind,
                    "reason": "Not selected by scheduler for this mode",
                }
            )

    plan.ok = True
    plan.devices = assigned
    plan.tensor_split = ",".join(str(p) for p in split_parts)
    plan.estimated_time_ms = comp + rpc if math.isfinite(obj) else None
    plan.rpc_overhead_ms = rpc
    return plan


def with_shares(
    raw: list[dict],
    size_mib: float,
    phone_hosts: set[str] | None = None,
    *,
    n_layers: int | None = None,
    mode: ScheduleMode = "fastest",
    ctx: int = 2048,
    kv_mib: float | None = None,
    online_endpoints: set[str] | None = None,
    layer_ms_by_endpoint: dict[str, float] | None = None,
    rtt_by_endpoint: dict[str, float] | None = None,
    layer_ms_by_device: dict[str, float] | None = None,
    rtt_by_device: dict[str, float] | None = None,
    min_devices: int = 2,
    layer_sizes_mib: list[float] | None = None,
) -> list[dict]:
    """Compatibility wrapper: place `size_mib` across online devices.

    Only online RPC workers are eligible. Raises InsufficientCapacity if the
    model cannot be placed under the chosen mode.
    """
    layers = n_layers
    if layers is None:
        # Heuristic block count when GGUF profile is unavailable.
        layers = max(1, int(round(size_mib / 80.0))) if size_mib > 0 else 1

    # If caller didn't pass online set, treat worker==down / online==False as offline;
    # devices without those flags stay eligible (RPC list implies they answered).
    plan = schedule_layers(
        raw,
        model_mib=size_mib,
        n_layers=layers,
        layer_sizes_mib=layer_sizes_mib,
        mode=mode,
        ctx=ctx,
        kv_mib=kv_mib,
        phone_hosts=phone_hosts,
        online_endpoints=online_endpoints,
        layer_ms_by_endpoint=layer_ms_by_endpoint,
        rtt_by_endpoint=rtt_by_endpoint,
        layer_ms_by_device=layer_ms_by_device,
        rtt_by_device=rtt_by_device,
        min_devices=min_devices,
    )
    if not plan.ok:
        raise InsufficientCapacity(plan.need_mib or size_mib, plan.have_mib, plan.error)
    return plan.devices


def list_devices() -> list[dict]:
    proc = ssh(f"{LLAMA_CLI} --rpc {RPC_ENDPOINTS} --list-devices", timeout=30)
    if proc.returncode != 0:
        raise SystemExit(proc.stderr or proc.stdout or "list-devices failed")
    raw = []
    for line in proc.stdout.splitlines():
        match = re.search(
            r"(RPC\d+):\s+(\S+)\s+\((\d+)\s+MiB,\s+(\d+)\s+MiB free\)",
            line,
        )
        if not match:
            continue
        raw.append(
            {
                "id": match.group(1),
                "endpoint": match.group(2),
                "total_mib": int(match.group(3)),
                "free_mib": int(match.group(4)),
            }
        )
    if not raw:
        raise SystemExit("no RPC devices")
    return raw


def model_mib() -> float:
    proc = ssh(f"stat -c %s {MODEL}", timeout=20)
    if proc.returncode != 0:
        raise SystemExit(proc.stderr or "could not stat the model")
    return int(proc.stdout.strip()) / (1024 * 1024)


def assign(devices: list[dict], size_mib: float) -> list[int]:
    """Legacy helper: proportional split by usable_mib (no GPU boost), capped."""
    weights = [max(0, int(d.get("weight") or d.get("usable_mib") or 0)) for d in devices]
    caps = [
        min(1.0, float(d["usable_mib"]) / size_mib) if size_mib > 0 else 1.0
        for d in devices
    ]
    total_w = sum(weights) or 1
    fractions = [w / total_w for w in weights]
    for _ in range(len(devices) + 1):
        excess = 0.0
        room = 0.0
        for i, fraction in enumerate(fractions):
            if fraction > caps[i] + 1e-9:
                excess += fraction - caps[i]
                fractions[i] = caps[i]
            elif fraction < caps[i] - 1e-9:
                room += weights[i]
        if excess <= 1e-6 or room <= 0:
            break
        for i, fraction in enumerate(fractions):
            if fraction < caps[i] - 1e-9:
                fractions[i] = fraction + excess * (weights[i] / room)
    scale = 1000
    parts = [max(0, round(fraction * scale)) for fraction in fractions]
    if sum(parts) == 0:
        parts = weights[:]
    for device, fraction, part in zip(devices, fractions, parts):
        device["share"] = fraction
        device["split"] = part
    return parts


def main() -> None:
    size = model_mib()
    try:
        devices = with_shares(list_devices(), size)
    except InsufficientCapacity as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc
    parts = [device["split"] for device in devices]
    print(f"model {size:.1f} MiB")
    for device in devices:
        print(
            f"{device.get('id',''):5} {device['kind']:11} {device.get('total_mib',0):5} MiB  "
            f"usable {device.get('usable_mib',0):.0f}  share {device['share'] * 100:5.1f}%  "
            f"layers {device.get('layers', '?')}  split {device['split']}"
        )
    split = ",".join(str(part) for part in parts)
    print(f"tensor-split {split}")
    if "--print" in sys.argv:
        return
    remote = (
        f"{LLAMA_CLI} -m {MODEL} --rpc {RPC_ENDPOINTS} -ngl 99 "
        f"--split-mode layer --tensor-split {split} -n 16 -c 64 "
        f'-p "Once upon a time" --single-turn --no-warmup --seed 1 --temp 0'
    )
    proc = ssh(remote, timeout=180)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
