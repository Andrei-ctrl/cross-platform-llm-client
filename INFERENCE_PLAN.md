# Compute Kombinat validation and performance plan

Revised 2026-12-16. This replaces the Ollama-first roadmap. Keep llama.cpp RPC as the default, with Ollama available only by explicit choice. Preserve Qwen2.5-14B-Instruct-Q4_K_M.gguf as the reference and rollback model.

## Evidence and scope

Recomputed from D:/models/diagnostics/stage_a_results.json. Rates are medians of individual requests. Wall rate includes time spent processing the prompt.

| Workload | Successful | Output tokens per request | Decode tok/s | Wall tok/s |
| --- | ---: | ---: | ---: | ---: |
| Short | 10/10 | 6–32 | 1.6245 | 1.064 |
| Long | 3/3 | 128, 192, 256 | 1.510 | 1.379 |
| Intermittent soak | 11/11 | 4–16 | 1.714 | 0.899 |

Stage A passed light chat. The soak spent 102.591 seconds in requests over approximately 600 seconds. The runner paused 30–60 seconds between calls. No sustained-load, mobile inference, comparative speed or recovery claim follows. Health passed at both ends. The earlier malformed RPC response is evidence of a failure, with the responsible peer and root cause unresolved.

The allocation table in stage_a_baseline.md totals 8,148 MiB of weights, including 1,294 MiB on GPUs. The server holds 5,930 MiB (72.8%) including Vulkan. Its CPU pool alone holds 65.1%. RPC offload includes CPU layers. Weight share cannot establish time spent per device.

## 1. Make the known configuration reproducible

- In server.py and distributed.py introduce named profiles for the desktop baseline and qualified mobile workers. Resolve addresses from configuration. Keep unqualified phones out of serving placement until their device and recovery checks pass. Preserve the current working server if candidate validation fails.
- Freeze an ordered endpoint list per launch. Require a successful joint probe with expected device identities on that exact list. Per-peer fallback is diagnostic only. Reject missing or duplicate IDs and guessed four-slot mappings. Build --rpc, --device and --tensor-split from the same ordered snapshot. Verify actual buffers and layers after load. Include endpoint order and placement in reuse checks.
- Add mock tests for a phone appearing during refresh, a missing required server, individual successes with joint failure, reordered IDs and changing profiles while the same model is loaded. No unapproved endpoint may enter the command.
- Bring the separate diagnostics/stage_a_runner.py behavior into tools/stage_a_workload.py. Keep original reports immutable. Save unique JSON and Markdown per run with hashes, builds, flags, prompts, effective device order, placement, coordinator PID, logs and failure reasons. Verify identity on --skip-load. Mark skipped phases incomplete.
- Fail on invalid/empty completions, transport errors, failed health checks, changed PID, shortened soak or missing required runs. Persist partial results on exceptions. Measure first visible text from streaming events with a monotonic clock. Keep prompt_ms separate. Add a deterministic correctness check and flag output truncation separately from throughput tests.

## 2. Establish sustained stability before tuning

Use context 2048, batch 128, microbatch 64, one slot, fixed sampling and the recorded four-device placement. Repeat the original short and long cases, then run 30 minutes of back-to-back long completions without intentional sleeps. Record duty cycle, actual output lengths, decode, prefill, wall time, peak committed memory, VRAM, paging and network traffic. Capture temperatures where available. Avoid intrusive joint probes during generation.

Require all requests valid, no peer loss, restart or RPC error, verified placement and final health. Compare first and last ten minutes on equivalent cases. Investigate over 10% median decode degradation before promotion. Repeat for 60 minutes on the selected production profile. These durations and thresholds are proposed gates.

## 3. Identify the fastest stable 14B configuration

1. Test native PC CPU and CPU + CUDA, then native server CPU and CPU + Vulkan. Record configurations that cannot fit safely. These are isolated benchmark controls only.
2. Repeat the PC configuration through loopback RPC with matching placement to estimate RPC overhead. Compare both hosts CPU-only, both GPUs plus CPUs, then remove one GPU at a time. Hold coordinator, prompt cache policy and context constant for distributed comparisons.
3. Vary CPU threads and transfer a few layers at a time from server CPU to PC CPU or available GPU space. Change one factor per trial and verify actual allocation. Run one warmup and five paired repetitions per workload in alternating order. Separate cold loads from warm requests. Use fixed token counts for speed and natural stopping for chat quality.
4. Store results in benchmark_db.py. Rank successful configurations by median end-to-end latency at matched output length. Report time to first visible text separately. Retain failed repetitions for audit, but exclude them from rankings and adaptive-profile eligibility. RPC adapters must report the ordered active endpoints so persisted network fingerprints can be compared with the dashboard's verified coordinator.
5. Populate device_profiles.py only with measured device data. Never assign one aggregate decode rate to each device. Invalidate profiles after model, context, runtime, network or hardware changes. Keep manual selection and rollback.

### Offline performance evidence gate

Use `tools/performance_report.py` to compare saved benchmark JSON without probing workers or changing hardware. The report rejects records older than the selected freshness window, future-dated records, measurement errors, incomplete model/context identity and any placement evidence below `runtime_verified`. Rankings use median end-to-end latency and report decode throughput separately. Pass `--now` explicitly when generating a report so the result is reproducible in CI and audits.

### Prompt-length and TTFT profiling

Use `tools/ttft_profile.py` for a focused prompt-length sweep before comparing
decode optimizations. The command is offline by default. Add `--live` only for
an explicitly scheduled measurement window. It records the server's actual
prompt token count, median first-visible-token latency, server-reported prompt
time, and failed or empty responses for each length. The default sweep covers
16, 64, 128, 256, 512 and 1024 target tokens with three repetitions. TTFT and
prefill results stay separate from decode throughput rankings.

### Offline quality gate

`tools/quality_suite.py` defines the fixed 30-case suite and
`tools/quality_eval.py` evaluates saved responses without contacting a model.
The suite covers math, logic, language, coding, structured JSON and inference
operations. A configuration is eligible for quality comparison only when all
cases are present and pass. Missing or empty responses fail closed.

### Speculative decoding profitability gate

Use `tools/speculation_profitability.py` to compare saved draft runs with the
stable decode baseline. The calculation divides committed tokens by the full
draft, verification, communication and overhead time. It records acceptance
rate and classifies a run as `disable`, `pilot`, `candidate` or `priority`.
The helper is pure and does not infer a benefit from draft speed alone.

## 4. Qualify recovery before expanding membership

Test the recovery state machine with mocks first. In an isolated test session add S23 alone to the core, verify it holds layers, run a short and long correctness check, then a 30-minute sustained soak. Simulate worker loss during load and generation separately. Record detection and restoration times.

On loss, mark interrupted output incomplete, save diagnostics, quarantine the failed peer and perform at most one clean reload of the validated core profile if it fits. Require health, placement and a canary completion before accepting requests. Otherwise stop with an actionable error. Never replay a user request automatically or switch engines. Require explicit requalification before rejoining. Repeat independently for S10 and iPhone before any combined test.

## 5. Evaluate larger models with mobile participation isolated

After the desktop baseline passes sustained testing and mobile membership is isolated by profile, evaluate a specific 30–32B GGUF across the qualified hardware. Check build support and per-device free memory against actual weights, KV, compute buffers, process overhead and OS reserve. Avoid double-counting shared pools. If insufficient, defer. If sufficient, test load, verified allocation, valid short and long outputs, then 60 minutes sustained with no paging pressure or restarts. Report capacity and interactive speed separately. Restore 14B on failure. A mobile-inclusive profile requires prior device and recovery qualification.

## Dashboard and documentation

Show selected versus active profile, engine, actual layer allocation, probe age and worker states (discovered, jointly verified, serving, quarantined). Separate light and sustained results. Show decode and wall rates with sample counts and first visible text latency when measured. Preserve the industrial styling. Update the README's obsolete Ollama-only chat description. Defer other engine integrations until these measurements identify a need.

## Implementation status

### A0 preparation wave

- **A0.1:** Stage A+ reads `/api/state` from the dashboard process and validates coordinator PID, model/config identity, active RPC workers, device order, and exposed placement. Unavailable status is reported as unknown rather than a server crash.
- **A0.2:** The B1-B10 runner now requires an explicit preparation adapter, checks observed configuration and allocation before warmup, then records one warmup and five measurements per cell. No safe per-cell launch recipes are present in this repository, so live matrix execution remains blocked until an operator supplies the adapter and the required host/binary/model/device/allocation values.
- **A0.3:** Stage A, A+, and B use streaming first-visible-text timing. A focused test confirms TTFT is captured before the stream completes.
- **A0.4:** Mobile qualification CLI output is CP1252-safe while its UTF-8 report retains Unicode; the B-matrix refusal message is also ASCII-safe.
- **A0.5:** Mocked tests cover dashboard-owned status, placement rejection, streaming TTFT, and CP1252 output.
- **A+ preflight:** `tools/stage_a_plus_sustained.py --smoke --allow-live-inference` is a fixed 120-second integration mode with strict coordinator/actual-placement checks, a separate `SMOKE_HEALTHY` verdict, persisted reports, and per-request timeout bounded by the smoke deadline. Dry-run requires no live opt-in.

Live readiness check on 2026-12-16: the dashboard was restarted from the current source and now reports `backend_info.api_schema_version=2` with `source_stale=false`. The release warning is resolved. The coordinator remains an external/orphan process with no owned PID, RPC list, or actual allocation. Both core RPC endpoints are still unreachable, so the diagnostic verdict is `needs_attention`. An `ggml-rpc-server.exe` process without a successful TCP and device handshake does not establish worker readiness. No model load, inference request, or RPC restart was performed in this check. The previous A+ smoke stopped before warmup; no 30-minute run has been qualified. A read-only S23 probe passed individual `--list-devices`, but joint discovery failed while the local core RPC endpoint was unreachable. Capacity remains unknown without a verified core baseline, and no 32B GGUF is present locally.

Wave 3 integration status: Stage A+ verdicts are fail-closed and distinguish pass, fail, and inconclusive; PASS requires the full requested duration, valid coordinator/model/placement/health evidence, and comparable first/last-window degradation data. B1-B10 now uses an explicit operator preparation adapter and verified cell configuration; the ten-cell dry-run passed, but live execution remains blocked until verified per-cell launch/observe/restore values are supplied. Successful streaming TTFT measurement is shared across Stage A, A+, and B. Recovery is integrated into chat/generation and load-time failure handling; load recovery requires a validated last-known-good placement and structured evidence for exactly one failed core endpoint, while ambiguous failures do not trigger recovery or request replay. Recovery, mobile gates, and capacity workflows have mock/unit coverage only: Stage C+ failure recovery, Stage D membership, mobile qualification, and 30–32B loading remain unqualified on hardware. Final local verification: dashboard suite 191/191, tools suite 142/142 (including CP1252 console tests), Python compileall and `git diff --check` passed, and the B-matrix dry-run enumerated all ten cells. No local 32B GGUF is present. Flutter tests remain unrun because the Flutter CLI is unavailable.

Wave: Stage E capacity planning (30–32B) + Stage F adaptive profile stubs (no 30B GGUF download/load in this wave).

| Module | Role |
| --- | --- |
| `cluster-dashboard/capacity.py` | Per-device pool calculator: Required = weights + KV + compute buffers + RPC overhead + OS reserve; separate CPU RAM vs VRAM; no double-count unified mobile pools; independent `can_load` vs `usable_speed` verdicts; worked examples for known 14B (~9 GiB) and placeholder 32B Q4 (~18–22 GiB) against ~32 GiB RAM + ~4 GiB VRAM |
| `cluster-dashboard/test_capacity.py` | Unit tests for the capacity calculator |
| `cluster-dashboard/stage_e_preflight.py` | Offline CLI that profiles an explicit local GGUF and compares its measured weight with an operator-supplied local memory-pool snapshot; it neither probes devices nor loads models |
| `cluster-dashboard/test_stage_e_preflight.py` | Tests for local-path validation, GGUF profiling, memory-snapshot validation, and separate capacity/speed verdicts |
| `tools/stage_e_memory_snapshot.py` / `tools/test_stage_e_memory_snapshot.py` | Read-only local-dashboard collector, freshness/source validation, explicit pool selection, and pools-json export tests; no host probing or inference |
| `cluster-dashboard/model_profile.py` / `layer_split.py` | Per-layer placement weights include GGUF tensors outside transformer blocks; scheduling rejects supplied layer totals that do not match total model weight |
| `cluster-dashboard/schedule_profiles.py` | Express / Balanced / Maximum capacity stubs: select validated configs from `benchmark_db` when present, manual override, fingerprint invalidation on model/ctx/runtime/network/hardware change; never invent per-device decode rates |
| `cluster-dashboard/test_schedule_profiles.py` | Unit tests for schedule profile selection and invalidation |

Stage F only exposes automatic profiles when the dashboard owns a healthy coordinator with verified actual placement and a complete model/context/runtime/network/hardware fingerprint. B-matrix RPC observations persist the same ordered-endpoint network key; runs with recorded errors remain auditable but are excluded from history charts, rankings, cache reuse, and profile eligibility.

Related existing modules used (not owned exclusively by this wave): `model_profile.py`, `memory_accounting.py`, `benchmark_db.py`, `device_profiles.py`, `layer_split.py`.

## Latest execution status

- Dashboard was restarted from the current source. `/api/state` now reports `backend_info.api_schema_version=2` and `source_stale=false`; the release warning is resolved.
- The local RPC worker was restarted with `CUDA0,CPU` and passed a real `--list-devices` handshake. The andruserver Vulkan worker was started with `Vulkan0,CPU` and passed an endpoint probe. Mobile devices are first-class targets, but remain in a separate unqualified profile until their live placement and recovery checks pass.
- The RPC probe now requests `--verbose`. Recent llama.cpp builds otherwise omit RPC devices from the listing and can produce an incomplete placement snapshot.
- The launch command resolves selected placement slots against the complete device enumeration of the exact ordered `--rpc` endpoint list (endpoint order outer, each server's `Devices:` order inner) and never renumbers selected subsets to local `RPC0..` ids. Persistent `device_key` values (for joint probe rows, `endpoint|RPCn`) remain stable while global `runtime_device_id` (`RPCk`) and `placement_index` are separate fields. `--device` carries the resolved global ids and `--tensor-split` stays in placement slot order; admission and runtime evidence validate the same mapping. Runtime buffer logs use per-endpoint local `RPCn` ids, which are mapped through the complete enumeration; tensor-split weights are planned configuration and are never copied into observed layer counts. Evidence distinguishes device/memory observation from exact observed layer placement, and only explicit layer-assignment logs can produce `runtime_verified`.
- Local dashboard and tools suites pass after these changes. No valid A+ result exists yet. 14B loading still needs a dashboard-owned coordinator and a confirmed post-load placement. The current external coordinator is orphaned and the live load attempt did not produce owned placement, so B, C+, D and E remain gated.

## Stage P v3 implementation status

The first implementation wave is complete and has passed its offline gates.

- **P0 measurement integrity:** placement evidence now distinguishes `health_verified` from `runtime_verified`; a silent llama.cpp build cannot promote a launch plan to observed device placement. Stage A timing records first SSE event and client-visible overhead separately from server prompt timing.
- **P2 scheduler foundation:** layer and RPC costs can be keyed by stable `endpoint|device-id` identity, so CPU and GPU backends sharing one RPC endpoint no longer inherit the same measured cost.
- **TTFT profiling:** `tools/ttft_profile.py` provides an offline-by-default prompt-length sweep and an explicit `--live` mode for scheduled measurements. It records actual prompt token counts and server timing when available.
- **P1 mobile registry:** worker metadata now exposes platform, capabilities, resource samples and qualification state without granting inference membership automatically. Android and iOS remain explicit qualification candidates.
- **P3A rebalance policy:** `cluster-dashboard/scheduler_policy.py` provides tested cooldown, confirming-sample, minimum-improvement and reload break-even decisions. The live launch path does not rebalance until a measured candidate is available.
- **P0.4 quality suite:** `tools/quality_suite.py` and `tools/quality_eval.py` provide a fixed 30-case offline suite with math, logic, coding, structured JSON and Russian-language cases.
- **Validation:** dashboard and tools suites pass, the ICM link check passes, Python compilation passes, and the TTFT dry-run was verified.

The next live gate is full-device discovery and calibration. It must run under normal workstation load, qualify Android and iOS workers individually, and collect RPC and prefill timing before adaptive scheduling or speculative decoding is promoted. The latest A+ run remains a stability result. Its placement is not a valid runtime allocation result when the active llama.cpp build emits no device-level allocation evidence.

The launch path now exposes an explicit `server-only` profile for a controlled
Linux-only fallback. It must be qualified independently from the default
`core` PC+server profile. `LLAMA_FLASH_ATTN` and `LLAMA_NO_WARMUP` are
diagnostic launch flags and are part of the runtime fingerprint when set; a
run with either flag is not interchangeable with the default profile.

On 2026-12-18, a direct LAN tiny-model canary produced runtime layer evidence
on both RPC endpoints (`audit_current/lan_runtime_canary_20261218.md`). This
clears the transport/runtime-evidence gate for the tiny model only. Qwen 14B
now also has a successful diagnostic load with explicit `--device` and
`--tensor-split` values (`audit_current/lan_qwen_runtime_canary_20261218.md`).
The default-flag comparison and full A+ qualification remain open.

The latest read-only probes discover S23, S10 and iPhone individually and jointly with the restored PC/server core. Joint identity validation now treats `endpoint + backend/device id` as the identity, so CUDA+CPU backends on one host are not incorrectly rejected as duplicates. These are discovery/capacity results only: no mobile was joined to the running model, and live qualification still requires an explicit launch adapter, model identity, thermal evidence and recovery checks.

## Server-centric architecture and LAN migration status

The server-centric migration is now in implementation waves. The LAN audit and
read-only benchmark are available in `docs/LAN_MIGRATION_AUDIT_2026-12-17.md`
and `tools/lan_network_audit.py`. Transport-independent device identity is
implemented in `cluster-dashboard/transport.py` with explicit `lan`,
`tailscale` and `auto` policies. The Linux deployment templates in
`deploy/systemd/` are opt-in and start the local RPC worker before the
dashboard. The worker registry and authenticated lifecycle API are available
under `/api/v1/workers`; registration and telemetry do not promote a device to
inference membership. The Windows worker agent is opt-in and reports resource
reserve information without starting or stopping llama.cpp.

The migration now has a working LAN maintenance path. Linux systemd starts
the RPC worker and dashboard, and the guarded updater can restart both
services. The Windows coordinator has loaded Qwen2.5-14B through
`127.0.0.1:50052` and `192.168.1.14:50053`, with model, KV and compute buffers
observed for all four RPC devices in the diagnostic log. Linux runtime defaults
point at native llama.cpp binaries and LAN endpoints. The dashboard keeps a
loopback bind until a bearer token is installed. Phones remain discovery and
capacity candidates until worker registration, thermal and recovery gates pass.
`LAN_RPC_ENDPOINTS` and `TAILSCALE_RPC_ENDPOINTS` remain explicit lists so
rollback stays available.

Model lifecycle is now server-owned. `cluster-dashboard/model_manager.py`
downloads catalogued GGUF files into `MODELS_DIR`, resumes interrupted `.part`
files, verifies expected size and optional SHA256, and atomically activates the
file. The dashboard exposes this through `GET /api/models` and
`POST /api/models/download`; installation must grant the dashboard account
write access to the model directory.

## Server Platform v1.0 implementation wave

- Systemd target lifecycle now owns the dashboard and RPC worker, with worker
  binding and platform-level startup timeout assertions.
- LAN dashboard authentication supports bearer tokens and browser sessions.
  Non-loopback binds require both authentication and a configured TLS
  certificate pair. A configured trusted LAN CIDR can skip the token for
  local development while Tailscale remains authenticated by default.
- GGUF catalog responses expose a consistent `ready` field alongside the
  compatibility `present` field.
- The Linux host still requires deployment of the latest unit files and a
  real token and certificate pair before LAN browser access is enabled.
- Runtime model loading, mobile qualification, B-matrix experiments and the
  sustained A+ gates remain live validation work.
- `tools/linux_coordinator_canary.py` now provides the controlled Linux
  Coordinator entry gate. It requests a model load through Dashboard API and
  refuses success unless the coordinator is healthy, placement matches and
  evidence is `runtime_verified`.
