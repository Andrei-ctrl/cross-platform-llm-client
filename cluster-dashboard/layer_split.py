#!/usr/bin/env python3
"""Split llama.cpp layers by the free memory of the devices that answered.

Each device's weight is its free memory. A GPU, including the phone, counts
that memory three times so a small card is not lost under a large CPU.
A device that did not answer is absent and gets nothing. Nobody is given
more of the model than its own memory can hold; the leftover moves to
devices that still have room, in proportion to the same weights.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envfile import env

SSH_HOST = env("SSH_HOST")
LLAMA_CLI = env("LLAMA_CLI")
RPC_ENDPOINTS = env("RPC_ENDPOINTS")
MODEL = env("MODEL_PATH")

PHONE_HOST = env("PHONE_HOST")
PC_HOST = env("PC_HOST")
SERVER_HOSTS = {host.strip() for host in env("SERVER_HOSTS").split(",") if host.strip()}

GPU_KINDS = {"gpu", "server-gpu", "phone", "extra-gpu"}
# A GPU's free memory is worth more than the same amount of CPU memory,
# otherwise a 16 GB CPU would take almost every layer from a 2 GB card.
GPU_BOOST = 3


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


def classify(endpoint: str, total_mib: int, seen_pc: int) -> tuple[str, int]:
    """Return (kind, updated seen_pc count for this PC)."""
    host = endpoint.rsplit(":", 1)[0]
    if host == PHONE_HOST:
        return "phone", seen_pc
    if host in SERVER_HOSTS:
        # The 960M advertises about 2 GB. System RAM is about 16 GB.
        return ("server-gpu" if total_mib < 8000 else "server-cpu"), seen_pc
    if host == PC_HOST:
        kind = "gpu" if seen_pc == 0 else "pc-cpu"
        return kind, seen_pc + 1
    # A worker found on the tailnet, outside the three configured machines.
    # A small buffer is a GPU; a large one is that machine's RAM.
    return ("extra-gpu" if 0 < total_mib < 8000 else "extra-cpu"), seen_pc


def resource_weight(kind: str, free_mib: int, total_mib: int) -> int:
    """Free memory is the resource. Empty devices fall back to their total."""
    usable = free_mib if free_mib > 0 else max(total_mib, 0)
    if usable <= 0:
        return 0
    if kind in GPU_KINDS:
        usable *= GPU_BOOST
    return usable


def with_shares(raw: list[dict], size_mib: float) -> list[dict]:
    """Copy RPC device rows and set each one's layer share for this model size."""
    devices = []
    seen_pc = 0
    for dev in raw:
        endpoint = dev["endpoint"]
        total = int(dev["total_mib"])
        free = int(dev["free_mib"])
        kind, seen_pc = classify(endpoint, total, seen_pc)
        devices.append(
            {
                "id": dev.get("id") or "",
                "endpoint": endpoint,
                "total_mib": total,
                "free_mib": free,
                "kind": kind,
                "weight": resource_weight(kind, free, total),
            }
        )
    devices = [device for device in devices if device["weight"] > 0]
    if devices:
        assign(devices, size_mib)
    return devices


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
    """Return relative tensor-split integers, one per device, in list order."""
    weights = [d["weight"] for d in devices]
    caps = [min(1.0, d["total_mib"] / size_mib) if size_mib > 0 else 1.0 for d in devices]
    total_w = sum(weights)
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
    devices = with_shares(list_devices(), size)
    parts = [device["split"] for device in devices]
    print(f"model {size:.1f} MiB")
    for device in devices:
        print(
            f"{device['id']:5} {device['kind']:11} {device['total_mib']:5} MiB  "
            f"weight {device['weight']}  share {device['share'] * 100:5.1f}%  "
            f"split {device['split']}"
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
