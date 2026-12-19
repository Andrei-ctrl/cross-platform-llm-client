# Track 4 — Cluster architecture & scheduling for storage-backed / hybrid mobile workers

Scope: read-only architecture research in `cluster-dashboard/`. No production code changed.
Date: 2026-12-19. Status: design draft; nothing below is implemented or qualified.

## 1. Current capabilities (facts from source)

| Area | What exists today | Key refs |
|---|---|---|
| Memory pools | Only `cpu_ram`, `vram`, `unified`; capacity = weights + KV + compute + RPC + OS/safety reserves; unified mobile pool counted once; separate `can_load` vs measured `usable_speed` | `capacity.py:27,49-99,221-294,297-377` |
| Memory accounting | Per-backend allocatable weight budget after reserves; mobile RPC free memory corrected with OS heuristics when `free≈total`; only online non-handshake-failed RPC endpoints deployable | `memory_accounting.py:31-133,219-246,273-365,464-504` |
| Static layer placement | Contiguous layer partitions over online backends; budget check against `usable_mib` only; cost = `layer_ms` (default 1.0) + RPC hop; modes fastest/max_capacity/balanced/all_workers; emits `layer_range`, `layers`, `tensor_split` | `layer_split.py:73-91,134-153,229-254,257-339,378-418,503-682` |
| Placement evidence | `launch_plan.py` has `PlacementObservation` (free/total/usable, transport, provenance, assumptions, layer_ms/rtt), `PlannedSlot`, `PlacementPlan` with `promotion_eligible`/`serving_eligible`, measured-memory provenance gate, LAN-only transports by default, deterministic fingerprints/command compile. As of post-13:56 integration, `distributed.py` imports and uses it for launch command validation (`_prepare_launch_plan_rows`/`_compile_launch_plan_command`); storage-mode fields are not yet added. | `launch_plan.py:40-50,272-438,522-731,1193-1415`; `distributed.py` |
| Membership | `membership_policy.py` gates transport, freshness, qualification, memory provenance/quality with stable exclusion reasons. `Capabilities` = `rpc_compatible`, `mobile`, `backends` only (no storage fields yet). `core_profile.py` now imports it for migrated policy helpers; it is not yet the launch authority for storage modes. | `membership_policy.py:38-65,131-230,267-381,472-499`; `core_profile.py` |
| Runtime launch | `distributed.estimate_placement` calls `schedule_layers`; `prepare_launch_plan` does joint probe → freeze membership → estimate → optional split override; argv uses `-ngl 999`, `--split-mode layer`, `--rpc`, `--device`, `--tensor-split`; no storage/load-mode/mode flags | `distributed.py:590-702,784-850,962-1044,1996-2129` |
| State building | `server.build_state` merges peers, RPC devices, mDNS, registry; mobile RAM from mDNS/registry telemetry; `disk_total/disk_free` populated only for the local server host; exposes `schedule_plan`, `memory_accounting`, `worker_ladder` | `server.py:1710-1765,1781-2117` |
| Mobile telemetry | `mobile_worker.py` classifies network/thermal/memory/battery/foreground into discovered/ready/standby/thermal_limit/memory_pressure/offline; pure, never promotes membership. Worker resources have RAM/VRAM fields only. | `mobile_worker.py:20-63`, `worker_states.py:62-89` |
| Profiles / fingerprints | Device profiles store measured `layer_ms`, `decode_tok_s`, `rtt_ms`, RAM/VRAM, thermal; null when unmeasured, invalidation helpers. Schedule profile fingerprints model/ctx/runtime/network/hardware. No storage fields. | `device_profiles.py:24-53,214-267`, `schedule_profiles.py:515-548` |
| Transport / registry | `transport.DeviceEndpoint` has stable `device_id` + LAN/Tailscale addresses + free-form metadata; worker registry has heartbeat, capabilities, metrics (no storage schema). | `transport.py:31-116`, `worker_registry.py:23-120` |
| Model file handling | Single-file resumable HTTP download with Range, size + optional SHA256 verify, `.part` atomic rename | `model_manager.py:55-104` |
| Explicit gaps | No storage capability anywhere; no worker mode concept; no storage bandwidth/IOPS; no MoE/expert metadata; no shard manifest/chunk CAS; no prefetch/double-buffer reservation; no storage cost term in placement; no mobile storage qualification; dashboard `disk_*` for phones absent and must stay separate from `ram_*`. |

Architecture note (updated after 14:16 integration): `launch_plan.py`, `membership_policy.py`, `device_inventory.py`, and `runtime_session.py` exist and have initial integrations (`launch_plan` in `distributed.py`; `membership_policy` in `core_profile.py`; telemetry validation in `worker_registry.py`). Storage-mode capability/placement fields are still not implemented; wiring them into `server.py`/`distributed.py` launch policy remains an explicit later step, not assumed. Some line references above predate these integrations.

## 2. Proposed worker modes (new)

Mode is per backend (and constrained per device), never inferred from storage size alone.

- **`ram_only`** (existing behavior; default): all placed layer weights must fit in allocatable inference memory. Unchanged math.
- **`hybrid`**: a bounded hot set of weights is resident in RAM; remaining weights stay in verified local storage and are streamed/prefetched into a reserved RAM cache at runtime. Requires explicit RAM cache budget `C` (bytes), measured sustained storage read bandwidth, and runtime support for the chosen load/mmap mode.
- **`storage_backed`**: minimal resident weight budget; all transformer weights are streamed from local storage per token. Only legal when measured sustained read bandwidth can meet an explicit minimum interactive/cold-load bound (or is explicitly accepted as non-interactive). Still needs RAM for KV, compute buffers, RPC overhead, OS/safety, and double-buffer/prefetch staging.

Hard invariants:

1. **Storage capacity is never inference memory.** Total/free storage contributes zero to `usable_mib`, allocatable MiB, `can_load` memory comparison, or headroom. Storage adds *cold weight capacity* to a backend only after a separate storage gate passes.
2. **RAM budget remains authoritative.** `hybrid`/`storage_backed` still subtract OS reserves, safety margin, KV, compute buffers, RPC overhead, and prefetch/double-buffer RAM from measured available RAM. Hot weights + cache + buffer + reserves must fit.
3. **No unverified advertised storage.** A device advertising "256 GB storage" or a bandwidth number without measurement provenance/freshness is `candidate_only`, never schedulable. Fail closed (like `UNMEASURED_SOURCES` and `DEFAULT_MEMORY_QUALITIES=("measured",)` already do).
4. **Cache budget is a cap, not guaranteed residency.** Scheduler treats `C` as an upper bound and accounts occupancy; it never claims cold layers are resident.
5. **Mode is explicit evidence + qualification.** A worker's mode support must be declared, measured, qualified, and allowed by feature flag/profile.

## 3. Capability schema extension (new, versioned)

Add a separate `storage` measurement object and extend capabilities; do not overload memory fields. Every numeric measurement carries provenance, quality, observed_at, stale/ttl, and method/version.

### Device-level `capabilities` (schema_version → 2)

- `memory`: `ram_total_bytes`, `ram_available_bytes`, `vram_total_bytes`, `vram_available_bytes`, `unified` flag, `provenance`, `quality`, `observed_at`, `stale` (extend existing `MemoryMeasurement`; preserve current mobile RAM semantics).
- `storage`: list of volumes/shards:
  - `volume_id`, `class` (`nvme`, `ufs`, `emmc`, `sd`, ...), `total_bytes`, `free_bytes`, `usable_for_models_bytes` (after OS/low-space reserve),
  - `sustained_read_mib_s` (sequential, measured), `sustained_write_mib_s`, `random_read_iops`, `latency_ms_p50/p95` (optional),
  - `thermal_throttle_read_mib_s` (measured under sustained load, optional but required for phones to claim sustained),
  - `encryption/fs_type`, `removable`, `provenance` (`measured_local_benchmark`, `os_reported`, `worker_registry`, `advertised_unverified`), `quality`, `method`, `observed_at`, `stale`.
- `compute`: CPU arch/cores/ISA features, GPU backend(s), accelerator memory kind.
- `runtime`: llama/ggml build hash/version, supported `--load-mode` values, supported archs, RPC compatibility.
- `energy`: charging state, battery %, measured sustained power/thermal limits (extend `MobileSnapshot`).
- `preferred_storage_cache_budget_bytes`: operator/device preference; scheduler clamps to `min(preferred, free_ram_after_reserves, policy_cap)`.
- `reliability`: observed success ratio, heartbeat/peer-loss history, quirk flags; already a scalar in `MembershipCandidate.reliability`.
- `modes`: declared+verified mode support (`ram_only`, `hybrid`, `storage_backed`), per backend.

### Backend-level (RPC device rows)

- Existing `endpoint`, `device_id`/`backend_id`, memory pool kind/total/free, measured `layer_ms`, `rtt_ms`, measured network throughput/transport.
- New: `storage_volume_id` (which volume holds its shards), `storage` measurement reference, `mode_capabilities`, `backend_kind` (cpu/gpu/vulkan/metal), `max_resident_weight_bytes` (optional runtime cap), `prefetch_supported`, `mmap_supported`, `expert_shard_supported`.

Provenance policy: only `measured_local_benchmark` (signed/authenticated worker report with method/version and fresh timestamp) satisfies storage gates; `os_reported` may show UI info but not qualify; `advertised_unverified`/missing is excluded with a stable reason. Apply same timestamp/freshness/clock-skew checks as `membership_policy.py:63-65,895-1002`.

## 4. Placement math (new, pure)

Define per backend `i`:

- `R_i` = current RAM weight budget (`usable_mib` after reserves) minus prefetch reservation `B_i` when streaming.
- `C_i` = allowed hot-cache budget (≤ preferred, ≤ `R_i`, ≥ 0).
- `S_i` = verified usable storage bytes on the volume holding shards.
- `BW_i` = derated sustained read bandwidth (measured sequential × throttle factor × contention factor). Use measured throttled value if available; never nominal.
- Layer `l` has `w_l` bytes (from GGUF profile; align to shard/chunk boundaries) and compute time `t_l` (measured `layer_ms` or unknown).

Capacity:
- RAM-only: contiguous range fits iff `Σ w_l ≤ R_i`.
- Hybrid: hot contiguous ranges fit in `R_i` (hot weights + staging `B_i` reserved); cold ranges need only `Σ w_l ≤ S_i` and are streamed. Effective device capacity for feasibility = `R_i` resident + verified storage coverage (bounded by `S_i`), but latency uses bandwidth.
- Storage-backed: resident ≈ KV+buffers+reserves+`B_i`; weights all cold; feasible only if `S_i` holds shards and bandwidth gate passes.

Dense streaming lower bound (per token, decode):
- Cold weight bytes read per token `W_cold = Σ_{l cold} w_l` (minus expert/cache hits).
- `T_storage ≥ W_cold / BW_eff`; `T_token ≥ max(T_compute, W_cold / BW_eff)` (assuming full overlap; add prompt prefill is compute-bound separately).
- Absolute lower bound / upper-bound tok/s: `tok_s_max = BW_eff / W_cold`. Cold first-token latency adds initial prefetch `≤ shard_bytes / BW_eff`.
- With double buffering of chunk size `U` (e.g., one layer or sub-layer tile) and `B_i ≥ 2U` RAM: pipeline time for `N` cold layers `≈ max(Σ t_compute, W_cold/BW_eff) + first_tile_latency`; if `t_compute < w_l/BW_eff`, bandwidth-bound and additional RAM only helps via caching, not streaming throughput.

MoE active-expert caching:
- Need model metadata: `n_experts`, `top_k`, per-expert bytes per layer, router/shared bytes, expert index map in GGUF.
- Expected cold bytes/token: `Σ_l ((1 - h_l) * top_k_l * e_l + shared_l)`, where expert cache hit rate `h_l` depends on `C_expert` (hot expert slots = `C_i / avg_expert_bytes`, or hot set from historical trace). Prefetch at expert granularity (not whole layer) when runtime supports it; otherwise layer streaming bound applies.
- Placement may pin frequently used experts hot and stream rare ones; scheduler must stay conservative when expert traces are unmeasured (assume `h=0`).

Contiguous placement & shard locality:
- Keep contiguous layer ranges (existing `layer_range` output) and map each range to stable shard/byte ranges so a worker's hot/cold set changes minimally across launches. Prefer keeping a layer on the same device across plans (locality bonus / avoid re-transfer) and align shard boundaries to layer boundaries to avoid reading unrelated bytes.
- Cross-device boundaries still cost one RPC hop (`_rpc_cost_ms`). Storage-streamed local layers avoid RPC hops.

Network vs storage tradeoff:
- Cost per token for placing layer on remote RAM worker ≈ compute_remote + activation transfer/network latency + hop/RPC overhead (needs measured network throughput, currently only `rtt_ms` exists).
- Cost for streaming locally ≈ `w_l / BW_i` (bandwidth-bound) or overlapped compute.
- Scheduler chooses the cheaper legal option subject to RAM budgets, adding a storage cost term (and confidence penalty for unknown measurements). Never assume storage faster than network or vice versa without measurements; unknown costs fail closed for experimental modes or use conservative bounds.

Extend scheduler objective: `total = compute_ms + rpc_ms + storage_io_ms + first_load_penalty`; retain modes and existing `as_dict` fields; add `worker_mode`, `storage_bytes_read_per_token`, `bandwidth_bound`, `prefetch_buffer_mib`, `cache_budget_mib`, `provenance`, `predicted` flags. Unknown layer cost stays neutral/unknown, never invented.

## 5. Local model shard distribution (new)

- **Manifest** (versioned, content-addressed): model id/hash/quant, GGUF/tensor metadata, `n_layers`, per-layer byte size/offset, shard list with chunk hashes, runtime compatibility (build hash, load-mode support, arch), tokenizer/config, schema version, total bytes, created_by/coordinator signature or digest. Chunk size fixed (e.g., 8–32 MiB) aligned to layer boundaries where possible.
- **Layer ranges**: manifest maps `layer_range → chunk ids`; placement plan references layer range + manifest id; worker activates only chunks needed for its range (hot set can be fully resident; cold set remains in local store).
- **Checksums**: SHA256 per chunk and whole-file/per-layer; verify on receipt, before activation, and periodically/on first read; fail closed and quarantine shard on mismatch. Reuse `model_manager.py` style verification but chunk-level and resumable.
- **Resumable/chunked transfer**: chunk bitmap persisted per device + manifest id; Range/chunk requests; retry with backoff; never re-download verified chunks; atomic write to staging; coordinator can serve or peer can donate verified chunks (dedupe).
- **Dedupe across phones**: content-addressed chunk store; identical chunks stored once per device; shard refs point to CAS chunks; dedupe only within same manifest hash and runtime compatibility; track which chunks are complete/verified; avoid dedupe across different quant/builds.
- **Atomic activation**: write chunks to staging dir, fsync, verify checksums/size, then atomically switch manifest pointer (rename/symlink or DB transaction). Keep previous active version until no session uses it; never expose partial/torn files to mmap/llama; lock per model.
- **Version/runtime compatibility**: require exact GGUF arch support + runtime build + valid load mode for that build (per Qwen3.5 audit, b13501 uses `--load-mode {auto,none,mmap,mlock,mmap+mlock,dio}`, no `--no-mmap`/`--direct-io`); incompatible manifest chunks can be reused only if hash/format identical; add manifest/runtime hash to `ConfigFingerprint` and invalidate device profiles/schedule profiles on change.
- **Cleanup / wear-aware policy**: enforce minimum free-storage reserve + quota (`usable_for_models_bytes`); evict unpinned inactive chunks LRU; never evict active/next-launch pinned shards; avoid rewriting unchanged chunks; batch/sequential writes; on phones defer non-urgent downloads to charging/idle/foreground policy; log retained versions; honor thermal/energy `MobileSnapshot`; optional wear counters; cap write amplification and retries.

## 6. State, qualification, API, UI, feature flags (proposed)

- **worker_states**: keep ladder unchanged. Add separate per-backend `mode_qualification` evidence (ram_only default; hybrid/storage_backed unqualified until measured + canary + sustained gate). Storage capability never auto-promotes membership. Quarantine on storage checksum/IO failure / thermal limit as peer failure.
- **server.py state**: keep `ram_*` and `disk_*` strictly separate. Add `storage` object per machine (volumes, measured bandwidth/IOPS, provenance, freshness, mode caps), and `worker_mode`/`storage_qualified` per backend. Do not reuse `disk_free` as inferable memory. Extend `schedule_plan` with mode and storage evidence; preserve existing fields.
- **Request/launch API**: explicit mode field (default `ram_only`) and cache budget; reject hybrid/storage_backed if flag disabled, evidence missing/stale, transport not allowed, or profile disallows. `launch_plan.placement_eligible/serving_eligible` false for experimental/unqualified modes; command compile must pass runtime load-mode flags only when validated for build.
- **UI**: show per-device mode badge, storage class/capacity/free/sustained read, provenance/freshness, cache budget, "storage ≠ inference RAM" separation, qualification/exclusion reason; no deceptive combined "capacity" number that adds disk to RAM.
- **Feature flags** (default off; env/config + policy flags): `WORKER_MODES_ENABLED=ram_only`, `HYBRID_WORKERS_ENABLED`, `STORAGE_BACKED_WORKERS_ENABLED`, `MOBILE_STORAGE_WORKERS_ENABLED`, plus profile allow-list. Keep experimental workers out of `core` production launch membership until verified; `membership_policy.allow_mobile` and launch profile remain authoritative.

## 7. Go/no-go gates & tests

Unit/mock (fast, fail-closed):
- Schema: missing/stale/unmeasured/advertised-unverified storage excluded; storage never alters `usable_mib`/`can_load` memory math; provenance/freshness checks; mobile RAM correction unaffected.
- Placement: hybrid RAM budget includes KV+reserves+cache+double buffer; no overcommit of shared unified pool; dense lower bound; bandwidth-bound vs compute-bound regimes; MoE hit/miss byte math; contiguous ranges + locality; network-vs-storage choice; unknown costs fail closed; existing `layer_split` tests unchanged.
- Manifest/CAS: chunk checksum mismatch rejected; resume from partial set; dedupe identical chunks, no cross-manifest dedupe; atomic activation leaves old version intact; runtime/version mismatch rejected; quota/eviction never evicts pinned/active chunks.
- Lifecycle/state: thermal/memory-pressure/battery standby excludes worker; storage IO failure quarantines; feature flag off → mode rejected; launch plan rejects unqualified mode; no storage capacity added to dashboard RAM totals.

Live qualification gates (required before promotion; unit tests never sufficient):
1. Storage benchmark per device (sustained sequential read, random/IOPS, throttled read under 30-min load, thermal/battery).
2. Manifest transfer/resume interruption test + checksum corruption test + atomic rollback to prior model.
3. Hybrid/storage-backed canary: cold load, TTFT, decode tok/s vs predicted bound; verify actual runtime placement/allocation evidence (`runtime_verified`), no prefetch stalls, no OOM/thermal throttle.
4. 30–60 min sustained soak per `INFERENCE_PLAN.md` stability rules; monitor paging, memory pressure, thermal, throughput degradation, restart/recovery.
5. Mobile-specific: foreground/screen/charging/thermal policy, storage wear/quota respected, recovery after worker loss; explicit requalification required.
6. Only after gates: enable flag for one profile/device; keep one-step rollback to ram_only/known-good model.

## 8. Prioritized implementation plan

1. **P0 (pure contracts, no behavior change)**: add versioned capability/storage schema + provenance validation module (or extend `membership_policy.py`/new `worker_capabilities.py`), pure placement-math module (storage cost, cache/double-buffer, MoE, network-vs-storage), feature flags default `ram_only`; unit tests. Keep production paths unchanged.
2. **P1 (evidence/telemetry)**: extend worker registry/mdns ingestion and mobile telemetry to carry measured storage fields with provenance/freshness; local storage benchmark tool/probe; dashboard state shows storage separately from RAM; do not schedule yet.
3. **P2 (planner integration behind flags)**: extend `PlacementObservation`/`PlacementPlan` with mode/storage evidence and validation; extend `schedule_layers` (or wrapper) with optional storage term and mode constraints; reject unmeasured/unqualified; integrate into `launch_plan` and only then into `distributed.prepare_launch_plan` for non-production profiles.
4. **P3 (shard distribution)**: manifest format + chunk CAS + resumable/verified transfer + dedupe + atomic activation + wear-aware cleanup, reusing `model_manager.py` patterns; device agent storage adapter; mock tests before live.
5. **P4 (qualification & UI rollout)**: UI mode/provenance/qualification views, mode-specific launch flags/runtime compatibility, live per-device gates, canary + soak, then enable via flag/profile allow-list; keep experimental workers out of production launch until runtime evidence passes.

Suggested new/changed seams (later tasks, not done here): `cluster-dashboard/worker_modes.py` or extension of `capacity.py`/`membership_policy.py`/`launch_plan.py`; `cluster-dashboard/shard_manifest.py` + device storage agent; `server.py` state/API; `distributed.py` launch command; tests alongside each module.
