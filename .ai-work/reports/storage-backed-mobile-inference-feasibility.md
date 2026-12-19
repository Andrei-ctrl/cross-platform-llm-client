# Compute Kombinat — Storage-backed mobile inference feasibility report

Date: 2026-12-19
Status: discovery / feasibility only. No production services, phones, or launch paths were modified for storage-backed inference.

## Executive summary

Out-of-core / storage-backed inference means keeping model weights (or part of them) in phone internal storage and streaming them into a bounded RAM working set instead of requiring every assigned layer to stay resident in RAM. The CPU still needs RAM for KV/cache/compute buffers and a staging window; disk is not a substitute for RAM.

**Verdict today: NO-GO for production storage-backed phone layers.**

1. The current phone workers speak llama.cpp **RPC protocol 7.0.0** (vendored llama.cpp 0.5.0-dev, GGML 0.25.1), while the live Linux coordinator b13501 uses **protocol 12.0.0** (GGML 1.3.0). The handshake is a hard failure; phones are not placement workers today.
2. Stock llama.cpp RPC allocates remote buffers in **RAM** on the worker and receives weights over the network via `SET_TENSOR`. The coordinator's `mmap` maps only the coordinator file. The existing `-c`/cache directory is a persistent byte cache copied into a full-size RAM buffer, not out-of-core execution.
3. Dense Qwen2.5-14B Q4_K_M (~8.99 GB) streamed from phone storage with only a few GB RAM is storage-bandwidth limited: with ~3 GiB hot RAM and ~5.8 GB cold weights per token, I/O-only ceiling is roughly 0.16–0.43 tok/s at 0.9–2.5 GB/s, before CPU compute and thermal effects.
4. MoE Qwen3.5-35B-A3B Q3_K_M is the better research target: only top-8 of 256 experts activate, so active routed-expert bytes are far lower (~0.49 GB/token full-model; ~0.17 GB/token for a half-model shard with ~32% expert cache at 3 GiB, or ~0.25 GB/token before cache hits). It is still gated by phone CPU compute, 40 routing-dependent fetches, cold prefill, thermals, and the missing RPC storage path.
5. No ADB/USB/SSH/iOS debug bridge exists on this host, so on-device storage measurements cannot be performed yet without an isolated test application or operator workstation.

## Track 1 — llama.cpp / GGML RPC facts

Full report: [storage-track1-llama-rpc.md](storage-track1-llama-rpc.md)

- Phone vendored tree: `local_plugins/llama_flutter_android/android/src/main/cpp/llama.cpp` — llama.cpp 0.5.0-dev, GGML 0.25.1, RPC protocol 7.0.0, `GGML_OP_COUNT == 101`; Android worker exposes CPU backend only. iOS worker advertises `v=rpc7`.
- Linux live runtime `/opt/compute-kombinat/bin/llama-server`: 1.2.0-dev build 13501, commit `76559a2ae`, GGML 1.3.0, RPC protocol 12.0.0.
- Linux b11200 binary/runtime is protocol 7.0.0 (legacy binary tree; no source inspection), matching the phone major, but b13501's handshake layout and command surface are not compatible; version-check patching is not viable.
- `rpc_server::alloc_buffer` allocates full remote buffers in RAM (`ggml-rpc.cpp`), `buffer_from_host_ptr=false`, and weights are uploaded by the coordinator through `SET_TENSOR`; the RPC server never opens a model file.
- Existing `-c` cache is a persistent byte cache for large weight tensors; server `set_tensor_hash` reads the cache file and copies it into an already-allocated RAM buffer. No eviction, no streaming.
- Local `lazy_read` exists for local CPU mmap, not RPC. Remote RPC tensor allocation is a separate problem.

Feasibility options:

| Option | Protocol change | Storage-backed? | Complexity / risk |
|---|---|---|---|
| Existing RPC with aligned protocol | No protocol change for RAM-only, but v7/v12 must be aligned | No — RAM only | Low-medium / RAM OOM risk |
| Protocol-preserving mmap `ALLOC_BUFFER` | No | Quasi: OS page-cache backed after full disk write; weights still sent over network | Medium / medium-high |
| Server-side local GGUF/file allocation | Yes | Yes if layout is mapped | High / high |
| Local shard on phone + remote graph compute | Yes | Yes for weights; KV/compute still RAM | Very high / critical |

## Track 2 — Mobile out-of-core research

Full report: [storage-track2-research.md](storage-track2-research.md)

- Stock llama.cpp RPC remote workers cannot use phone-local storage for weights today; `--load-mode mmap` maps coordinator files only, and RPC's cache is a load-time transfer cache.
- Dense Qwen2.5-14B Q4_K_M with a few GB RAM is a no-go for interactive streaming; a 50% layer shard still reads ~1.27 GB/token at zero cache hits, capping near ~1.4 tok/s at 1.8 GB/s before compute.
- MoE Qwen3.5-35B-A3B Q3_K_M is conditional/pilot only; upstream b13501 has MoE cache/direct-I/O support (including iOS `F_NOCACHE`) and is the best local non-RPC measurement target first.
- Reusable open-source references: llama.cpp (MIT), SmallThinker/PowerInfer repo (MIT; expert bundles/LRU/`io_uring`, tied to sparse custom models), Mixtral offloading (MIT; LRU/speculative prefetch, PyTorch/CUDA), MoE-Infinity (Apache-2.0; activation-aware cache policy/simulator), Fiddler (Apache-2.0; CPU expert execution). PowerInfer-2 and Apple "LLM in a Flash" are paper-only with no public code found and rely on sparse models / rooted Android or specific sparsity.
- Recommended pilot: native llama.cpp b13501+ on one phone with Qwen3.5-35B-A3B Q3_K_M and MoE cache/direct-I/O, verifying the actual binary supports `--moe-cache-*` first.

## Track 3 — Device access and benchmark plan

Full report: [storage-track3-benchmark.md](storage-track3-benchmark.md)

Verified:
- No `adb`, `fastboot`, `idevice*`, or USB phones on this host; no SSH/ADB/shell ports on S10/S23/iPhone (only RPC 50052 and Android NSD/QR; iPhone TCP 62078 was not exercised).
- S10 advertised `ram=4561 MiB`, `bw=20.0`; S23 `ram=3566 MiB`, `bw=31.9`. `bw` is a 64 MiB **RAM** read bandwidth measurement, not storage bandwidth.
- No storage total/free, CPU/ABI, thermal, or free-space data is exported by the worker today. iPhone had no live `_privatelm` mDNS row at probe time.
- Android worker runs `ggml_backend_rpc_start_server` CPU-only and does not load a local model file.

Safe benchmark protocol (not executed):
1. Use a dedicated debug/test harness or dedicated test device, operator ADB/Xcode workstation, no root, no OS changes, no swap/RAM Plus.
2. Phase A snapshot: ABI/cores/RAM/storage/battery/thermal.
3. Phase B storage bandwidth: 3 cold sequential passes + 5-minute sustained reads; random 4K/64K QD1/QD4; p50/p95/p99, IOPS, `read_bytes` vs `rchar`, page faults. Require free space ≥ model size + 2 GiB and ≥10% of total; avoid repeated flash writes.
4. Phase C local mmap CPU inference with model > RAM: cold/warm 64-token trials + 30-minute soak; TTFT, decode/wall tok/s, peak RSS/PSS, page faults, storage bytes/token, thermal/battery/stability.
5. Gates: valid telemetry/cache evidence; 5-minute read degradation ≤15%; no OOM/thermal abort; last-10-minute decode ≥90% of first 10 minutes; storage bandwidth adequate for target tok/s; proposed interactive target ≥1.0 tok/s.
6. Isolation: one phone at a time, no RPC/dashboard load, stop on safety guard, verify cluster before/after.

## Track 4 — Architecture and scheduler proposal

Full report: [storage-track4-scheduler.md](storage-track4-scheduler.md)

Current code has no storage concept in capacity/placement; `launch_plan.py` and `membership_policy.py` are the fail-closed integration seams, and `model_manager.py` provides a resumable checksummed transfer pattern.

Proposed worker modes (per backend, explicit):
- `ram_only` (default, unchanged): all weights fit allocatable RAM.
- `hybrid`: bounded hot weights in RAM plus cold weights in verified local storage with an explicit RAM cache budget; requires measured storage read bandwidth and runtime support.
- `storage_backed`: minimal resident weights; stream per token only when measured storage bandwidth meets explicit interactive/cold-load bounds; still needs RAM for KV, compute, RPC, OS reserves, and double-buffer staging.

Hard invariants:
1. Storage capacity/free contributes **zero** to inference RAM/usable_mib/headroom. Storage adds cold capacity only after a separate storage qualification gate.
2. RAM budget remains authoritative (OS/safety/KV/compute/RPC/prefetch buffers deducted from measured available RAM).
3. Unverified advertised storage is candidate-only and never schedulable.
4. Cache budget is an upper bound, never guaranteed residency.
5. Mode support must be declared, measured, qualified, and feature-flagged; experimental workers stay out of production launch membership until verified.

Capability schema v2: separate `storage` measurements (`volume_class`, `total_bytes`, `free_bytes`, `usable_bytes`, sustained/random read/write, IOPS, thermal-throttled read, quality/provenance/freshness) plus compute/runtime (`load_mode` support, build hash), energy/thermal constraints, cache budget, reliability, supported modes. Keep RAM and storage fields structurally separate.

Placement math: per-backend RAM budget `R_i` (minus prefetch staging), cache budget `C_i`, verified storage bytes `S_i`, derated sustained bandwidth `BW_i`. Dense streaming lower bound `T_token ≥ max(T_compute, W_cold / BW_eff)`, `tok/s ≤ BW_eff / W_cold`; double-buffer staging `B ≥ 2U` with pipeline `max(Σt_compute, W_cold/BW_eff) + first_tile`. MoE bytes/token derived from `top_k`, per-expert bytes, and cache hit rate (zero hits when unmeasured). Contiguous layer placement aligned to shard boundaries; remote-RAM network/RPC cost compared against local storage I/O using measured values only.

Shard distribution: versioned manifest (model hash, layer ranges, chunk hashes, runtime compatibility), layer-range→chunk mapping, chunk-level SHA256 verify on receipt/activation, resumable chunk bitmap, content-addressed dedupe for identical manifests, atomic staging→rename activation, LRU eviction with a minimum free-storage reserve and quota (`usable_for_models_bytes`) never evicting active/pinned shards. Reuse `model_manager.py` Range/SHA256/atomic-rename patterns.

State/UI: add per-machine `storage` fields separately from `ram_*`, worker mode/provenance, mode qualification evidence, and feature flags defaulting off (`hybrid`/`storage_backed`/`mobile_storage`). Extend `launch_plan.py`/`membership_policy.py` gates so storage modes are ineligible until measured evidence exists.

## Prioritized implementation plan

- **P0 (now):** Align phone RPC protocol with coordinator (upgrade phone vendored llama.cpp to b13501/proto-12 or temporarily use b11200 proto-7 end-to-end); update hardcoded `v=rpc7` advertisement and tests; quarantine stale `local_plugins/llama_flutter_android/ios/llama_cpp_src`. Keep existing RAM-only launch behavior and fail closed on storage claims.
- **P1:** Add storage/compute/thermal capability schema and read-only telemetry export (storage total/free, measured sustained read bandwidth, mode support) to worker agents; never put storage into `ram_*`; add feature flags and qualification state.
- **P2:** Build isolated on-device measurement harness; run Phase A/B/C on S23/S10 Android CPU first with Qwen3.5-35B-A3B Q3_K_M native llama.cpp b13501+ MoE cache/direct-I/O; record results and go/no-go against gates.
- **P3:** Prototype protocol-preserving file-backed/mmap `ALLOC_BUFFER` / local shard runner in an isolated fork/worktree behind a flag; measure RSS/page faults/thermals/storage reads; integrate the evidence gates from `launch_plan.py` and follow-on runtime-session integration.
- **P4:** Only after successful pilot + repeated sustainable results: implement shard manifest/transfer, hybrid/storage modes in scheduler/UI, and allow experimental phone placement under explicit policy. Never promote benchmarks without verified runtime placement evidence.

## Go / no-go criteria

Proceed to a prototype only if:
- protocol-aligned phone worker can connect cleanly with no handshake errors;
- inference placement remains LAN-only (`TRANSPORT_MODE=lan` / `LAN_RPC_ENDPOINTS`); Tailscale telemetry/control reachability never enters RPC placement unless explicitly qualified;
- a single-phone local harness measures sustained storage bandwidth and shows the target model runs stably within RAM/thermal limits for 30 minutes, with 5-minute read degradation ≤15%;
- MoE pilot meets an agreed interactive/cold-load latency threshold (e.g. ≥1 tok/s decode with no thermal abort and ≥90% sustained retention over the last 10 minutes);
- measured storage read bandwidth supports the target bytes/token with the chosen cache budget and headroom;
- promotion requires `runtime_verified` placement evidence plus raw reproducible telemetry/benchmark artifacts matching the current model/runtime/backend/path fingerprint;
- no OOM/thermal abort, no swap/RAM Plus dependency, no root/OS modification, no corruption on interrupted transfer.

If any gate fails, remain RAM-only for mobile layers and consider reducing assigned layers/model size rather than relying on storage streaming.
