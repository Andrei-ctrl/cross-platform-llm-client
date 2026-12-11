#!/usr/bin/env python3
"""Split llama.cpp layers by device power, capped by each device's memory.

Target shares while the model fits on every device:

- this PC, 50% total: GTX 1050 40%, CPU 10%
- server, the remaining 38%: GTX 960M 22.8%, CPU 15.2%
- iPhone Metal: 12%

Inside each computer the GPU still gets more than the CPU. A device never
receives a larger share than its memory can hold; the leftover moves to
devices that still have room, in proportion to these weights.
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

WEIGHT = {
    "gpu": 400,
    "pc-cpu": 100,
    "server-gpu": 228,
    "server-cpu": 152,
    "phone": 120,
    "cpu": 100,
}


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
    return "cpu", seen_pc


def with_shares(raw: list[dict], size_mib: float) -> list[dict]:
    """Copy RPC device rows and set each one's layer share for this model size."""
    devices = []
    seen_pc = 0
    for dev in raw:
        endpoint = dev["endpoint"]
        kind, seen_pc = classify(endpoint, int(dev["total_mib"]), seen_pc)
        devices.append(
            {
                "id": dev.get("id") or "",
                "endpoint": endpoint,
                "total_mib": dev["total_mib"],
                "free_mib": dev["free_mib"],
                "kind": kind,
                "weight": WEIGHT[kind],
            }
        )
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
