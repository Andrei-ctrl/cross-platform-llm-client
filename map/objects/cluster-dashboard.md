---
type: object
cluster: cluster
universe: live
status: verified
verified_at: 5f49cb5
entity: ../../cluster-dashboard/server.py
---

# Cluster dashboard

The Python dashboard exposes operator APIs for worker health, placement, capacity, scheduling and recovery.

## Why this shape

The dashboard is the coordination boundary: it turns worker observations into safe placement and recovery decisions without hiding runtime evidence.

## Shape

- `server.py` serves the dashboard and API.
- `distributed.py` owns distributed placement, profile selection and coordinator state.
- `core_profile.py` defines the ordered `core` membership and the explicit
  `server-only` fallback profile; profile selection is recorded in launch and
  reuse fingerprints.
- `layer_split.py` keeps stable host/backend `device_key` values and accepts per-device
  measured layer and network costs, so CPU and GPU backends sharing one endpoint stay distinct.
  Tiny one-layer catalog models relax the normal two-worker minimum because a contiguous
  split cannot assign one layer to multiple devices.
- `distributed.py` derives a subset launch's RPC list and local `RPC0..` ids from the
  selected placement, preventing a global joint-probe id from targeting the wrong endpoint.
- `scheduler_policy.py` provides pure reload break-even and rebalance hysteresis decisions
  for the adaptive scheduler.
- `role_assignment.py` ranks coordinator, target, draft and standby roles from a measured
  resource snapshot without changing a live deployment.
- `transport.py` keeps stable device identity separate from LAN/Tailscale endpoint
  selection; its resolver is pure and does not change an active deployment.
- `device_profiles.py` persists measured backend identity and exposes endpoint-level and
  device-level timing maps for the scheduler.
- `worker_states.py` keeps advisory platform, capability, resource and qualification
  metadata separate from inference membership.
- `tools/windows_worker_agent.py` is an opt-in Windows registration and telemetry
  client. It does not start or stop llama.cpp.
- `worker_registry.py` provides stable device registration, token-protected
  heartbeat/metrics lifecycle and optional atomic JSON persistence. Registration
  does not promote a worker into inference membership. `/api/state` merges
  fresh registry memory telemetry into matching machine rows without changing
  RPC membership.
- `mdns_discovery.py` performs dependency-free DNS-SD discovery of
  `_privatelm._tcp.local`. The dashboard attaches the phone worker's advertised
  `ram` (measured available MiB) and optional `total` to the matching mobile
  machine row; it does not synthesize a missing total or admit the phone into
  RPC placement.
- `security.py` requires a dashboard bearer token before a non-loopback bind is
  allowed to serve API requests and requires a TLS certificate pair for LAN
  binds. Browser sessions are issued through the login endpoint.
- `mobile_worker.py` classifies Android and iOS lifecycle/resource telemetry
  without promoting a device into inference membership.
- Recovery and diagnostics are separate modules consumed by the server.
- Dashboard-owned llama.cpp loads use a bounded timeout from
  `COMPUTE_KOMBINAT_LOAD_TIMEOUT` and clean up an unready coordinator before
  reporting failure.
- Linux selects native llama.cpp paths and LAN core endpoints by platform
  default. Windows keeps its local CUDA paths and can select LAN explicitly.
- The current validated native runtime is llama.cpp b13501 (commit
  `76559a2ae`); the RPC wrapper prefers its versioned binary and keeps an
  older unversioned binary only as a fallback.
- Runtime placement evidence combines the live coordinator command with model
  buffer observations from verbose llama.cpp logs. Command arguments alone are
  classified as launch evidence.
- `deploy/systemd/` contains Linux dashboard, local RPC, ordered target and
  updater templates. The updater provisions native llama.cpp binaries and
  restarts RPC before the dashboard.
- `model_manager.py` owns server-side GGUF downloads. It resumes `.part`
  files, verifies the catalog size and optional SHA256, then atomically
  activates the model in the configured models directory.
- On the Linux server, `server.py` probes coordinator host metrics locally first;
  SSH is only a fallback. This keeps memory calculation independent of a stale
  Tailscale address and avoids an SSH timeout on every LAN refresh. The guarded Linux updater also deploys the shared
  repository `music/` assets beside the dashboard so `/march.mp3` remains a
  real runtime resource after an update.
- `LAN_PEERS` provides an explicit LAN inventory that is merged with Tailscale
  status. It reports LAN reachability without admitting an unqualified mobile
  worker into the mandatory RPC placement list.
- `tools/start_windows_rpc.ps1` is the Windows-side worker lifecycle entry
  point. `tools/install_windows_rpc_task.ps1` can bind it to user logon without
  creating a second dashboard process.
- `server_diagnostics.py` validates opt-in `LLAMA_FLASH_ATTN` and
  `LLAMA_NO_WARMUP` flags and records them with placement artifacts. The
  separate `COMPUTE_KOMBINAT_SAFE_RUNTIME=1` switch overrides unit-level
  values for bounded recovery/canary launches and is recorded as
  `safe_runtime`/`fit=off`.
  A validated `COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT` may pin a measured canary
  split into the launch plan when the device count matches; it is never used
  by default scheduling.
- Browser POST authentication accepts HTTPS origins and parses the session body
  before authorization. Dashboard-facing qualification tools can trust the
  configured private CA through `COMPUTE_KOMBINAT_CA_CERT`.
- `gguf_inspect.py` reports exact GGUF block metadata including transformer and
  next-token prediction blocks. `distributed.build_placement_preview()` and
  `distributed.inspect_model_metadata()` feed `/api/placement/preview` and the
  Model Factory; previews use the same GGUF/layer/memory-admission engine as
  launch, never the removed 18.2 MiB fallback, and carry a fingerprint that
  `/api/llama/load` validates (409 stale, 422 actionable capacity rejection).
- Host-RAM RPC pools are capped by fresh OS/worker telemetry in
  `memory_accounting.apply_host_memory_caps()` (Linux `/proc/meminfo`
  `MemAvailable`, Windows worker reserve); GPU/VRAM and mobile candidate RAM
  are accounted separately. The launch joint probe applies the same caps so
  preview and deployment plans agree.
- `/api/state` exposes `auth` role state, `placement_preview`,
  `deployment_history`, and enriched `gguf_models`; `/api/deployments/history`
  reads the persistent SQLite history. Session cookies support an explicit
  seven-day trusted-workstation `remember` flag, while viewers without an
  administrator session receive structured `admin_required` errors and the UI
  prompts inline without losing model selection.
- Load jobs publish explicit lifecycle stages, support cooperative cancellation,
  run a short inference canary after placement verification, and only enter
  `READY` after the canary succeeds. Deployment history records request IDs,
  stages, placement verification, and verified actual layers.
- `cluster-dashboard/layer_split.py::classify` recognizes configured server and
  PC endpoints so CPU/GPU pool kinds stay consistent between preview,
  accounting, and launch admission.

Citations: `README.md:65`, `cluster-dashboard/server.py:1600`, `cluster-dashboard/distributed.py:2139`

## Connected to

- **owns:** operator API and cluster state presentation
- **owned-by:** RPC workers and runtime observations
- **joins:** native runtimes and inference validation
- **looks-like-but-is-not:** the simulated GitHub Pages demo

## If you change this

- **Hits:** dashboard API tests, runtime evidence gates and operator workflows.
- **Does not hit:** Flutter rendering unless a public API schema changes.

## Surfaces

| Surface | Role |
|---|---|
| `cluster-dashboard/server.py` | serves APIs and UI |
| `cluster-dashboard/distributed.py` | places and schedules work |
| `cluster-dashboard/layer_split.py` | computes memory-aware plans from per-device costs |
| `cluster-dashboard/scheduler_policy.py` | evaluates reload cost and rebalance policy |
| `cluster-dashboard/role_assignment.py` | plans measured device roles offline |
| `cluster-dashboard/transport.py` | resolves LAN/Tailscale endpoints by stable device identity |
| `cluster-dashboard/device_profiles.py` | persists measured backend and network costs |
| `cluster-dashboard/worker_states.py` | tracks qualification and device metadata |
| `cluster-dashboard/worker_registry.py` | registers worker identity and telemetry |
| `cluster-dashboard/model_manager.py` | resumable, verified model downloads and activation |
| `cluster-dashboard/recovery.py` | records recovery actions |
| `deploy/systemd/` | Linux service and startup templates |

## See

- Source: `../../cluster-dashboard/server.py`
- Source: `../../cluster-dashboard/distributed.py`
