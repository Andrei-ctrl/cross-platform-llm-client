#!/usr/bin/env python3
"""Local dashboard for the PrivateLM tailnet: machines, memory, and Ollama."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from datetime import datetime
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.etree import ElementTree

HOST = "127.0.0.1"
PORT = 8787
ROOT = Path(__file__).resolve().parent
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
    tracks = sorted(
        path for path in MUSIC_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in _AUDIO_TYPES
    )
    return tracks[0] if tracks else None


sys.path.insert(0, str(ROOT))
from envfile import env  # noqa: E402
from layer_split import SERVER_HOSTS, with_shares  # noqa: E402
OLLAMA = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
TAILSCALE = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"
SSH_HOST = env("SSH_HOST")
RPC_ENDPOINTS = env("RPC_ENDPOINTS")
LLAMA_CLI = env("LLAMA_CLI")
MODEL_PATH = env("MODEL_PATH")
PC_NAME = env("PC_NAME")
SERVER_NAME = env("SERVER_NAME")
PHONE_NAME = env("PHONE_NAME")
PC_ENDPOINT = env("PC_ENDPOINT")
PHONE_ENDPOINT = env("PHONE_ENDPOINT")
SERVER_ENDPOINT = env("SERVER_ENDPOINT")
SERVER_PROBE_HOST = env("SERVER_PROBE_HOST")
SERVER_PROBE_PORT = int(env("SERVER_PROBE_PORT", "50053") or "50053")
PHONE_PROBE_HOST = env("PHONE_PROBE_HOST")
PHONE_PROBE_PORT = int(env("PHONE_PROBE_PORT", "50052") or "50052")
PC_PROBE_PORT = int(env("PC_PROBE_PORT", "50052") or "50052")
# stories15M-q4_0.gguf. Small enough that every live device can hold it,
# so the shares stay on the power weights until a larger model is selected.
SPLIT_MODEL_MIB = 18.2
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
    "phone": "Metal",
    "cpu": "CPU",
    "extra-gpu": "GPU",
    "extra-cpu": "CPU",
}

# Tailscale names we know how to describe. Anything else still appears.
ROLES = {
    PC_NAME: "This PC · Ollama and a CPU worker",
    SERVER_NAME: "Ubuntu server · llama.cpp",
    PHONE_NAME: "iPhone 15 · PrivateLM worker",
    "cursor-cloud-agent": "Cloud agent",
}

_lock = threading.Lock()
_state_lock = threading.Lock()
_cache = {
    "rpc_at": 0.0,
    "rpc": [],
    "server": None,
    "state": None,
    "state_at": 0.0,
    "endpoints": "",
    "extra": [],
    "scanned_ips": [],
}
_job = {"running": False, "action": "", "ok": None, "message": "", "model": ""}


def run(args: list[str], timeout: float = 12) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def memory_status() -> tuple[int, int]:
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


def tailscale_peers() -> list[dict]:
    proc = run([str(TAILSCALE), "status"], timeout=8)
    peers = []
    for line in proc.stdout.splitlines():
        match = re.match(r"^(\d+\.\d+\.\d+\.\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)$", line.strip())
        if not match:
            continue
        ip, name, _user, os_name, status = match.groups()
        offline = status.lower().startswith("offline")
        peers.append(
            {
                "ip": ip,
                "name": name,
                "os": os_name,
                "status": status.strip(),
                "online": not offline,
                "role": ROLES.get(name, os_name),
            }
        )
    return peers


def server_stats() -> dict:
    remote = (
        "nproc; "
        "awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print t, a}' /proc/meminfo; "
        "df -B1 / | awk 'NR==2{print $2,$4}'; "
        "ss -ltn | awk '/:50052|:50053|:11434/{print $4}'; "
        "echo __NVIDIA__; "
        "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits || true"
    )
    try:
        proc = run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", SSH_HOST, remote],
            timeout=25,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout or "ssh failed").strip()}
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
    return [part.strip() for part in RPC_ENDPOINTS.split(",") if part.strip()]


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


def rpc_targets() -> str:
    saved = _cache.get("endpoints") or ""
    return saved or RPC_ENDPOINTS


def discover_extra_workers() -> dict:
    """Online Tailscale machines that are not the three configured workers."""
    peers = tailscale_peers()
    known_names = {name for name in (PC_NAME, SERVER_NAME, PHONE_NAME) if name}
    known_hosts = known_worker_hosts()
    others = []
    probes = []
    for peer in peers:
        if not peer.get("online"):
            continue
        if peer["name"] in known_names or peer["ip"] in known_hosts:
            continue
        others.append(peer)
        for port in worker_ports():
            probes.append((peer, port))

    def hit(item: tuple[dict, int]) -> dict | None:
        peer, port = item
        if not port_open(peer["ip"], port, timeout=1.2):
            return None
        return {
            "name": peer["name"],
            "ip": peer["ip"],
            "os": peer.get("os") or "",
            "port": port,
            "endpoint": f"{peer['ip']}:{port}",
        }

    added = []
    if probes:
        workers = min(8, len(probes))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(hit, probes):
                if row:
                    added.append(row)
    return {"others": others, "added": added}


def merge_rpc_endpoints(added: list[dict]) -> str:
    seen: set[str] = set()
    ordered = []
    for endpoint in configured_rpc_endpoints() + [row["endpoint"] for row in added]:
        if endpoint in seen:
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


def refresh_rpc(force: bool = False) -> list[dict]:
    now = time.time()
    with _lock:
        if not force and now - _cache["rpc_at"] < 20 and _cache["rpc"]:
            return list(_cache["rpc"])
        targets = rpc_targets()
    devices = []
    try:
        proc = run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                SSH_HOST,
                f"{LLAMA_CLI} --rpc {targets} --list-devices",
            ],
            timeout=25,
        )
        for line in proc.stdout.splitlines():
            match = re.search(
                r"(RPC\d+):\s+(\S+)\s+\((\d+)\s+MiB,\s+(\d+)\s+MiB free\)",
                line,
            )
            if match:
                devices.append(
                    {
                        "id": match.group(1),
                        "endpoint": match.group(2),
                        "total_mib": int(match.group(3)),
                        "free_mib": int(match.group(4)),
                    }
                )
    except (subprocess.TimeoutExpired, OSError):
        devices = []
    with _lock:
        if devices:
            _cache["rpc"] = devices
            _cache["rpc_at"] = time.time()
            return list(devices)
        if force:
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


def layer_note(machines: list[dict]) -> str:
    bits = []
    for machine in machines:
        share = machine.get("layer_share")
        if not share:
            continue
        parts = ", ".join(
            f"{part['name']} {part['share'] * 100:.1f}%" for part in machine.get("layer_parts") or []
        )
        label = f"{machine['name']} {share * 100:.0f}%"
        bits.append(f"{label} ({parts})" if parts else label)
    lead = (
        "Shares follow the free memory of devices that answered. "
        "A GPU counts its free memory three times. "
    )
    if not bits:
        return lead + "No RPC device answered, so nothing is assigned."
    return lead + " ".join(bits) + "."


def device_bytes(dev: dict) -> tuple[int, int]:
    scale = 1024 * 1024
    return dev["total_mib"] * scale, dev["free_mib"] * scale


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


def build_state() -> dict:
    peers = tailscale_peers()
    local_total, local_free = memory_status()
    srv = server_stats()
    if srv.get("ok"):
        _cache["server"] = srv
    elif _cache.get("server"):
        srv = dict(_cache["server"])
        srv["stale"] = True
    rpc = refresh_rpc()
    iphone_up = port_open(PHONE_PROBE_HOST, PHONE_PROBE_PORT) if PHONE_PROBE_HOST else False
    pc_rpc = port_open("127.0.0.1", PC_PROBE_PORT)
    server_rpc = port_open(SERVER_PROBE_HOST, SERVER_PROBE_PORT) if SERVER_PROBE_HOST else False
    ollama = ollama_state()
    gpus = nvidia_gpus()
    by_endpoint: dict[str, list[dict]] = {}
    for dev in rpc:
        by_endpoint.setdefault(dev["endpoint"], []).append(dev)
    split_by_endpoint: dict[str, list[dict]] = {}
    for dev in with_shares(rpc, SPLIT_MODEL_MIB):
        split_by_endpoint.setdefault(dev["endpoint"], []).append(dev)

    with _lock:
        extra_rows = list(_cache.get("extra") or [])
        scanned_ips = set(_cache.get("scanned_ips") or [])
        scan_message_text = _cache.get("scan_message") or ""
    extra_ips = {row["ip"] for row in extra_rows}
    known_names = {name for name in (PC_NAME, SERVER_NAME, PHONE_NAME) if name}

    machines = []
    for peer in peers:
        item = dict(peer)
        item["ram_total"] = None
        item["ram_free"] = None
        item["cores"] = None
        item["disk_total"] = None
        item["disk_free"] = None
        item["worker"] = None
        item["layer_share"] = None
        item["layer_parts"] = []
        parts = parts_for_peer(peer, split_by_endpoint)
        if parts:
            item["layer_share"] = sum(part["share"] for part in parts)
            item["layer_parts"] = [
                {"name": LAYER_NAMES.get(part["kind"], part["kind"]), "share": part["share"]}
                for part in parts
            ]
        if PC_NAME and peer["name"] == PC_NAME:
            item["ram_total"] = local_total
            item["ram_free"] = local_free
            item["cores"] = os.cpu_count()
            item["gpus"] = gpus
            devs = by_endpoint.get(PC_ENDPOINT, [])
            item["worker"] = "up" if pc_rpc else "down"
            item["devices"] = [
                {"endpoint": d["endpoint"], "total": d["total_mib"] * 1024 * 1024, "free": d["free_mib"] * 1024 * 1024}
                for d in devs
            ]
        elif SERVER_NAME and peer["name"] == SERVER_NAME:
            if srv.get("ok") or srv.get("total"):
                item["ram_total"] = srv["total"]
                item["ram_free"] = srv["free"]
                item["cores"] = srv["cores"]
                item["disk_total"] = srv["disk_total"]
                item["disk_free"] = srv["disk_free"]
            listening = any(":50053" in ln for ln in srv.get("listeners", []))
            item["worker"] = "up" if server_rpc or listening or SERVER_ENDPOINT in by_endpoint else "down"
            item["gpus"] = srv.get("gpus") or [{
                "name": "GTX 960M",
                "total": None,
                "free": None,
                "note": "Driver is installed, but nvidia-smi did not answer.",
            }]
        elif PHONE_NAME and peer["name"] == PHONE_NAME:
            item["worker"] = "up" if iphone_up else "down"
            devs = by_endpoint.get(PHONE_ENDPOINT, [])
            if devs:
                item["ram_total"] = devs[0]["total_mib"] * 1024 * 1024
                item["ram_free"] = devs[0]["free_mib"] * 1024 * 1024
            item["gpus"] = [{"name": "Apple GPU (Metal)", "total": item["ram_total"], "free": item["ram_free"]}] if item["worker"] == "up" else []
        elif peer["name"] not in known_names:
            if peer["ip"] in extra_ips:
                item["worker"] = "up"
            elif peer["ip"] in scanned_ips:
                item["worker"] = "down"
            extra_devs = [
                dev
                for endpoint, group in by_endpoint.items()
                if endpoint.rsplit(":", 1)[0] == peer["ip"]
                for dev in group
            ]
            if extra_devs:
                apply_extra_memory(item, extra_devs)
        machines.append(item)

    known = [m for m in machines if m["online"] and m["ram_total"] and not m.get("gpu_only")]
    # The phone's only pool is its Metal buffer, already stored as ram_*.
    # Discrete VRAM is extra memory on top of system RAM.
    discrete = [
        g
        for m in machines
        if m["name"] != PHONE_NAME
        for g in m.get("gpus") or []
        if g.get("total") and not g.get("note")
    ]
    phone_gpus = [
        g
        for m in machines
        if PHONE_NAME and m["name"] == PHONE_NAME
        for g in m.get("gpus") or []
        if g.get("total") and not g.get("note")
    ]
    discrete_total = sum(g["total"] for g in discrete)
    discrete_free = sum(g["free"] or 0 for g in discrete)
    gpu_total = discrete_total + sum(g["total"] for g in phone_gpus)
    gpu_free = discrete_free + sum(g["free"] or 0 for g in phone_gpus)
    with _lock:
        job = dict(_job)
    return {
        "updated": time.strftime("%H:%M:%S"),
        "machines": machines,
        "online": sum(1 for m in machines if m["online"]),
        "total_machines": len(machines),
        "ram_total": sum(m["ram_total"] for m in known) + discrete_total,
        "ram_free": sum(m["ram_free"] or 0 for m in known) + discrete_free,
        "gpu_total": gpu_total,
        "gpu_free": gpu_free,
        "workers_up": sum(1 for m in machines if m.get("worker") == "up"),
        "rpc": rpc,
        "ollama": ollama,
        "ollama_bind": listen_addresses(11434),
        "cluster_models": [
            {
                "name": "stories15M Q4_0",
                "where": f"{SERVER_NAME}:{MODEL_PATH}" if SERVER_NAME and MODEL_PATH else MODEL_PATH,
                "note": "Tiny cluster test model, not served by Ollama.",
            }
        ],
        "job": job,
        "layer_note": layer_note(machines),
        "scan_message": scan_message_text,
        "error": None if srv.get("ok") or srv.get("total") or server_rpc else srv.get("error"),
    }


def docx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        xml = archive.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    paragraphs = []
    for paragraph in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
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


def pdf_text(data: bytes) -> str:
    """Read the PDF text layer. Scans without embedded text stay empty."""
    try:
        import PyPDF2
    except ImportError:
        PyPDF2 = None
    pages: list[str] = []
    if PyPDF2 is not None:
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(data))
        except Exception:  # noqa: BLE001
            reader = None
        if reader is not None:
            for index, page in enumerate(reader.pages, start=1):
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
    lower = name.lower()
    if lower.endswith(".docx"):
        text = docx_text(data)
    elif lower.endswith(".pdf"):
        text = pdf_text(data)
    else:
        text = data.decode("utf-8", errors="replace")[:100000]
    if not readable_text(text):
        raise ValueError(
            "No readable text in that file. A scanned PDF needs its pages attached as images."
        )
    return text


def current_state() -> dict:
    """One refresh at a time. A second poll gets the last finished snapshot."""
    if not _state_lock.acquire(blocking=False):
        cached = _cache.get("state")
        if cached:
            return cached
        with _state_lock:
            return _cache.get("state") or build_state()
    try:
        state = build_state()
        _cache["state"] = state
        _cache["state_at"] = time.time()
        return state
    finally:
        _state_lock.release()


def start_ollama() -> str:
    if port_open("127.0.0.1", 11434, timeout=0.6):
        return "Ollama is already running on port 11434."
    if not OLLAMA.exists():
        raise FileNotFoundError(f"Ollama was not found at {OLLAMA}")
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "0.0.0.0:11434"
    subprocess.Popen(
        [str(OLLAMA), "serve"],
        env=env,
        cwd=str(OLLAMA.parent),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(20):
        if port_open("127.0.0.1", 11434, timeout=0.4):
            return "Ollama is up on port 11434."
        time.sleep(0.4)
    return "Ollama was started, but port 11434 is not open yet."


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


def run_job(action: str, model: str = "") -> None:
    try:
        if action == "start":
            message = start_ollama()
        elif action == "load":
            message = load_model(model)
        else:
            raise ValueError(action)
        with _lock:
            _job.update(running=False, ok=True, message=message)
    except Exception as exc:  # noqa: BLE001 - surface the failure in the dashboard
        with _lock:
            _job.update(running=False, ok=False, message=str(exc))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, payload: dict | str, content_type: str) -> None:
        body = payload if isinstance(payload, bytes) else (
            payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        )
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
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
        if path in ("/", "/index.html"):
            self._send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/march.mp3":
            track = music_file()
            if track is None:
                self._send(404, {"error": "not found"}, "application/json")
                return
            self._send_file(track, _AUDIO_TYPES[track.suffix.lower()])
            return
        if self.path == "/api/state":
            try:
                self._send(200, current_state(), "application/json")
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"error": str(exc)}, "application/json")
            return
        self._send(404, {"error": "not found"}, "application/json")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "bad json"}, "application/json")
            return
        if self.path == "/api/layers/rebalance":
            self._rebalance()
            return
        if self.path == "/api/tailnet/scan":
            self._scan_tailnet()
            return
        if self.path == "/api/extract":
            self._extract(data)
            return
        if self.path == "/api/chat":
            self._proxy_chat(data)
            return
        if self.path not in ("/api/ollama/start", "/api/ollama/load"):
            self._send(404, {"error": "not found"}, "application/json")
            return
        with _lock:
            if _job["running"]:
                self._send(409, {"error": "Something is already running.", "job": dict(_job)}, "application/json")
                return
            action = "start" if self.path.endswith("start") else "load"
            model = str(data.get("model") or "")
            _job.update(running=True, action=action, ok=None, message="Working…", model=model)
        threading.Thread(target=run_job, args=(action, model), daemon=True).start()
        self._send(202, {"ok": True, "message": "Started."}, "application/json")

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
        devices = refresh_rpc(force=True)
        if not devices:
            self._send(502, {"error": "No RPC device answered."}, "application/json")
            return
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
                "devices": len(devices),
                "note": state.get("layer_note") or "",
            },
            "application/json",
        )

    def _extract(self, data: dict) -> None:
        name = str(data.get("name") or "file")
        raw = data.get("data") or ""
        if not isinstance(raw, str) or not raw:
            self._send(400, {"error": "Attach a file first."}, "application/json")
            return
        try:
            text = extract_attachment(name, base64.b64decode(raw))
        except Exception as exc:  # noqa: BLE001
            self._send(400, {"error": str(exc)}, "application/json")
            return
        self._send(200, {"text": text}, "application/json")

    def _proxy_chat(self, data: dict) -> None:
        model = str(data.get("model") or "")
        messages = data.get("messages") or []
        if not model or not isinstance(messages, list):
            self._send(400, {"error": "Choose a loaded model and send a message."}, "application/json")
            return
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
            self._send(exc.code, {"error": detail or f"Ollama returned {exc.code}"}, "application/json")
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._send(502, {"error": str(exc)}, "application/json")
            return
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while True:
                chunk = upstream.read(4096)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


def main() -> None:
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Cluster dashboard at http://{HOST}:{PORT}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
