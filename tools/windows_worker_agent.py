#!/usr/bin/env python3
"""Opt-in Windows worker agent for the Compute Kombinat worker API.

The agent only registers and reports telemetry. It does not launch, stop, or
reconfigure llama.cpp. The current deployment remains unchanged until an
operator starts this script explicitly.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class AgentConfig:
    server_url: str
    device_id: str
    lan_endpoint: str | None = None
    tailscale_endpoint: str | None = None
    rpc_endpoint: str | None = None
    interval_s: float = 5.0
    reserve_ram_gib: float = 4.0
    pause_file: Path | None = None
    token_file: Path | None = None


def memory_status_mib() -> tuple[int | None, int | None]:
    """Return (available_mib, total_mib) from Windows GlobalMemoryStatusEx."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong), ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong), ("pagefile_total", ctypes.c_ulonglong), ("pagefile_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return (
                int(status.available // (1024 * 1024)),
                int(status.total // (1024 * 1024)),
            )
    return None, None


def available_memory_mib() -> int | None:
    return memory_status_mib()[0]


def total_memory_mib() -> int | None:
    return memory_status_mib()[1]


def collect_metrics(config: AgentConfig) -> dict[str, Any]:
    """Return numeric telemetry only; descriptive metadata lives in capabilities."""
    available_mib = available_memory_mib()
    total_mib = total_memory_mib()
    paused = bool(config.pause_file and config.pause_file.exists())
    metrics: dict[str, Any] = {
        "memory_reserve_mib": int(max(0.0, config.reserve_ram_gib) * 1024),
        "paused": 1 if paused else 0,
    }
    cpu_count = os.cpu_count()
    if cpu_count is not None:
        metrics["cpu_count"] = int(cpu_count)
    if available_mib is not None:
        metrics["memory_available_mib"] = int(available_mib)
    if total_mib is not None:
        metrics["memory_total_mib"] = int(total_mib)
    return metrics


class WorkerApiClient:
    def __init__(self, config: AgentConfig, *, opener: Callable[..., Any] | None = None) -> None:
        self.config = config
        self.token: str | None = self._load_token()
        self._opener = opener or urllib.request.urlopen

    def _load_token(self) -> str | None:
        path = self.config.token_file
        if not path:
            return None
        try:
            token = path.read_text(encoding="utf-8").strip()
        except (FileNotFoundError, OSError, UnicodeError):
            return None
        return token or None

    def _save_token(self) -> None:
        path = self.config.token_file
        if not path or not self.token:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.token + "\n", encoding="utf-8")
        try:
            # Restrict POSIX token files. Windows inherits the directory ACL.
            os.chmod(path, 0o600)
        except OSError:
            pass

    def _request(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.config.server_url.rstrip("/") + path,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with self._opener(request, timeout=10) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"worker API request failed: {type(exc).__name__}: {exc}") from exc

    def register(self) -> dict[str, Any]:
        payload = {
            "device_id": self.config.device_id,
            "platform": "windows",
            "name": platform.node() or self.config.device_id,
            "endpoints": {"lan": self.config.lan_endpoint, "tailscale": self.config.tailscale_endpoint},
            "rpc_endpoint": self.config.rpc_endpoint,
            "capabilities": {
                "rpc": bool(self.config.rpc_endpoint),
                "target": bool(self.config.rpc_endpoint),
                "draft": False,
                "platform": platform.system().lower(),
                "os_version": platform.version(),
                "agent_version": "1",
            },
            "resource_policy": {"reserve_ram_gib": self.config.reserve_ram_gib},
        }
        if self.token:
            payload["registration_token"] = self.token
        result = self._request("/api/v1/workers/register", payload)
        self.token = str(result.get("registration_token") or "") or None
        self._save_token()
        return result

    def heartbeat(self, state: str) -> dict[str, Any]:
        if not self.token:
            raise RuntimeError("register before heartbeat")
        return self._request(f"/api/v1/workers/{self.config.device_id}/heartbeat", {"registration_token": self.token, "state": state})

    def metrics(self, values: dict[str, Any]) -> dict[str, Any]:
        if not self.token:
            raise RuntimeError("register before metrics")
        return self._request(f"/api/v1/workers/{self.config.device_id}/metrics", {"registration_token": self.token, "metrics": values})

    def unregister(self) -> dict[str, Any]:
        if not self.token:
            raise RuntimeError("register before unregister")
        return self._request(f"/api/v1/workers/{self.config.device_id}/unregister", {"registration_token": self.token})


def run_agent(client: WorkerApiClient, *, once: bool = False) -> None:
    client.register()
    while True:
        paused = bool(client.config.pause_file and client.config.pause_file.exists())
        client.heartbeat("paused" if paused else "ready")
        client.metrics(collect_metrics(client.config))
        if once:
            return
        time.sleep(client.config.interval_s)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--device-id", required=True)
    parser.add_argument("--lan-endpoint")
    parser.add_argument("--tailscale-endpoint")
    parser.add_argument("--rpc-endpoint")
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--reserve-ram-gib", type=float, default=4.0)
    parser.add_argument("--pause-file", type=Path)
    parser.add_argument("--token-file", type=Path, help="Optional local file for the worker registration token")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.interval <= 0 or args.reserve_ram_gib < 0:
        parser.error("interval must be positive and reserve-ram-gib cannot be negative")
    config = AgentConfig(args.server_url, args.device_id, args.lan_endpoint, args.tailscale_endpoint, args.rpc_endpoint, args.interval, args.reserve_ram_gib, args.pause_file, args.token_file)
    if args.dry_run:
        print(json.dumps({"config": config.__dict__, "metrics": collect_metrics(config)}, default=str, indent=2))
        return 0
    run_agent(WorkerApiClient(config), once=args.once)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
