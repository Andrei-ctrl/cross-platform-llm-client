# Track 1 — llama.cpp / GGML RPC architecture for storage-backed phone inference

Date: 2026-12-19  
Scope: read-only feasibility discovery. No production code, services, deployment, or commits changed.  
Sources inspected: phone vendored llama.cpp under `local_plugins/llama_flutter_android/android/src/main/cpp/llama.cpp`; Linux installed binaries/source trees under `/opt/compute-kombinat`, `/home/cursor/src/llama-*`, and `/home/cursor/llama.cpp`.

## 1. Exact versions found (verified)

| Runtime / tree | Version facts | RPC protocol | Evidence |
|---|---|---|---|
| Phone vendored llama.cpp | `llama.cpp 0.5.0-dev`, `GGML 0.25.1`, `GGML_OP_COUNT == 101`; outer repo tracks files directly, no nested `.git`/submodule entry; `BUILD_NUMBER 0`, `BUILD_COMMIT unknown` | **7.0.0** | `llama.cpp/CMakeLists.txt:6-10`; `llama.cpp/ggml/CMakeLists.txt:6-8`; `llama.cpp/ggml/include/ggml-rpc.h:9-14`; `llama.cpp/cmake/build-info.cmake:1-2`; `.gitmodules` has no llama.cpp entry |
| Phone worker mDNS/Bonjour | advertises `v=rpc7` | **7** | Android `ClusterWorkerService.kt:194`; iOS `ClusterChannel.swift:126`; dashboard test `cluster-dashboard/test_mdns_discovery.py:29` |
| Linux b11200 (legacy binary tree) | `0.5.0-dev (build 11200, commit 81bc6b83f)`; `libggml-base.so.0.25.3` | **7.0.0** | `/home/cursor/src/llama-b11200/llama-server --version`; disassembly of `rpc_server::hello` in `/home/cursor/src/llama-b11200/libggml-rpc.so` at `0x13df0` writes `7,0,0` |
| Linux b13501 (installed runtime) | `1.2.0-dev (build 13501, commit 76559a2ae)`; `libggml-base.so.1.3.0`; no matching source checkout found locally (binary/headers only) | **12.0.0** | `/opt/compute-kombinat/bin/llama-server --version`; disassembly of `_ZN10rpc_server5helloER17rpc_msg_hello_rsp` in `/opt/compute-kombinat/bin/libggml-rpc.so` at `0x19430` writes bytes `0x0c,0x00,0x00`; live log `/var/lib/compute-kombinat/rpc-start.log:77` says `Starting RPC server v12.0.0` |
| Linux b10000 | build 10000 (`47a39665e`) | **4.0.2** | `/home/cursor/src/llama-b10000/llama-server --version`; `rpc_server::hello` disassembly at `0x9cf0` |
| Stale iOS source copy | `GGML 0.9.11`, RPC **4.0.0** | **4** | `local_plugins/llama_flutter_android/ios/llama_cpp_src/ggml/include/ggml-rpc.h:9`; not referenced by podspec/build script (`local_plugins/llama_flutter_android/scripts/build_llama_ios.sh` builds from the Android tree) |

The Android worker process exposes **CPU only** to RPC (`jni_wrapper.cpp:455-481`, `ggml_backend_rpc_start_server(..., 1, &cpu)`). The iOS worker chooses Metal GPU / iGPU / CPU fallback (`ios/Classes/LlamaClusterWorker.mm:83-106`). The phone tree has only one explicit PrivateLM patch marker in `ggml-rpc.cpp:2145` (logger forwarding), no storage-related fork changes found. The deployed Linux RPC service pins the b13501 runtime and passes `-c` (local cache): `deploy/systemd/compute-kombinat-rpc.service:15-16`, `cluster-dashboard/rpc-start.sh:26-29`.

## 2. RPC protocol, tensor storage, and transfer paths (verified from source)

### 2.1 Wire protocol and hard blocker: 7.0.0 vs 12.0.0

Phone (`ggml-rpc.h:9-11`) defines `RPC_PROTO_MAJOR_VERSION 7`, minor 0, patch 0. b13501 library returns **12.0.0** (disassembly above; live log confirms). Both sides enforce major-version equality in `negotiate_hello`:

- Client check: `ggml/src/ggml-rpc/ggml-rpc.cpp:347-363`; rejects if `response.major != RPC_PROTO_MAJOR_VERSION`, logging `RPC server version mismatch: %d.%d.%d` at `:356-359`.
- Server HELLO check: `ggml-rpc.cpp:1813-1839`; expects `RPC_CMD_HELLO` first, validates hello request size against its own `rpc_msg_hello_req`, then replies.
- v7 command set: `RPC_CMD_ALLOC_BUFFER=0` ... `HELLO=14`, `GRAPH_RECOMPUTE`, `MEMSET_TENSOR` (`ggml-rpc.cpp:60-84`). v7 `rpc_msg_hello_rsp` is `{major, minor, patch, padding, conn_caps[24]}` (`:89-99`).
- b13501 binary has a changed handshake layout (hello response byte 3 is set from `cache_dir != nullptr`, not just padding) and an expanded RPC surface: symbols include `supports_op`, `supports_op_batch`, `set_tensor_2d`, `get_tensor_2d`, `comm_init`, `comm_allreduce`, `comm_free`, plus existing `alloc_buffer`, `set_tensor_hash`, `get_cached_file`, `graph_compute`.

Therefore:
- b13501 coordinator/client ↔ phone worker (v7) fails with major mismatch.
- Phone client (v7) ↔ b13501 RPC worker fails with major mismatch (`12.0.0` unexpected).
- Patching only the version check is not viable: request/response structs and command table changed. Phone and Linux must run a common protocol tree. b11200 binary is protocol 7.0.0 and is the only matching Linux runtime found locally for phone v7, though phone source is GGML 0.25.1 vs b11200 libs 0.25.3 (near, not exact).

### 2.2 Where remote tensors live

- **Coordinator allocates remote buffers by sending `ALLOC_BUFFER {device, size}`**: client `ggml_backend_rpc_buffer_type_alloc_buffer` at `ggml-rpc.cpp:800-818`; response gives opaque `remote_ptr`/`remote_size`; `BUFFER_GET_BASE` retrieves server base address (`:611-622`).
- **Server allocates a full in-RAM buffer up front**: `rpc_server::alloc_buffer` at `ggml-rpc.cpp:1240-1259` calls `ggml_backend_get_default_buffer_type(backends[dev_id])` and `ggml_backend_buft_alloc_buffer(buft, request.size)`. No file path, mmap, lazy, or file-backed buffer logic.
- On Android CPU default buffer `ggml_backend_cpu_buffer_type_alloc_buffer` calls `ggml_aligned_malloc(size)` (`ggml/src/ggml-backend.cpp:2447-2456`); its free calls `ggml_aligned_free` (`:2362-2365`). So phone Android worker remote weights live in anonymous RAM, sized to the entire remote weight buffer. On iOS remote tensors use the selected Metal/iGPU/CPU backend default buffer (`LlamaClusterWorker.mm:83-106`).
- b13501 binary `rpc_server::alloc_buffer` disassembly (`0x2fa00`) likewise calls `ggml_backend_get_default_buffer_type` then `ggml_backend_buft_alloc_buffer`; no file/mmap allocation call. Exact b13501 source is unavailable locally; this is binary-level verification.
- Phone CPU device reports `free = total` from `sysconf` (`ggml/src/ggml-cpu/ggml-cpu.cpp` memory getter around `:368-384`), which is why placement heuristics elsewhere must not treat that as true free RAM.

### 2.3 Are weights sent from coordinator to phone or loaded locally on phone?

**Sent from coordinator over TCP; not loaded locally on phone** (verified):

1. Coordinator loads GGUF itself. `llama_model_loader` sets `use_mmap` for `mmap`/`auto` (`src/llama-model-loader.cpp:559`). `llama_model_default_params` default is `load_mode=AUTO`, `lazy_mode=AUTO` (`src/llama-model.cpp:2793-2794`).
2. `llama_model_base::load_tensors` (`src/llama-model.cpp:1432`) checks whether it can map the file directly as a backend buffer (`:1776-1796`). RPC device capabilities set `buffer_from_host_ptr=false`, `host_buffer=false` (`ggml/src/ggml-rpc/ggml-rpc.cpp:2176-2190`), so this path is skipped for RPC devices. It allocates a real RPC buffer with `ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)` (`src/llama-model.cpp:1797-1806`) and marks it `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` (`:1822-1825`).
3. `llama_model_loader::load_all_data` (`src/llama-model-loader.cpp:1493-1775`) iterates tensors; when mmap is active it reads bytes from the coordinator's mapping (`mapping->addr() + weight->offs`, `:1640-1648`). For a non-host RPC buffer, `cur->data` is the remote base-derived pointer, so it takes `ggml_backend_tensor_set(cur, data, 0, n_size)` (`:1656-1670`).
4. Client `ggml_backend_rpc_buffer_set_tensor` (`ggml-rpc.cpp:720-740`) sends serialized `SET_TENSOR` containing `rpc_tensor + cache_flag + offset + raw bytes`; server `rpc_server::set_tensor` (`:1421-1474`) deserializes the tensor against an already allocated server buffer, validates bounds, and copies into remote RAM via `ggml_backend_tensor_set` (`:1472`).

The server never opens the model GGUF. `ggml_backend_rpc_start_server` only receives endpoint, cache dir, threads, and device list (`ggml-rpc.cpp:2081-2105`); the server's own state is just `backends`, `cache_dir`, `buffers` (`rpc_server` class around `:1146-1188`).

### 2.4 Graph compute vs tensor data

- `GRAPH_COMPUTE` payload contains only device id, node IDs, and `rpc_tensor` descriptors (id, type, buffer remote pointer, data remote pointer, dims, op, sources); no tensor bytes. See `serialize_graph` (`ggml-rpc.cpp:1003-1029`) and `ggml_backend_rpc_graph_compute` (`:1031-1048`).
- Server `rpc_server::graph_compute` (`:1705-1776`) rebuilds the graph from descriptors, looks up tensors' server-side buffers in `buffers`, and calls `ggml_backend_graph_compute(backends[device], graph)` (`:1772`). `GRAPH_RECOMPUTE` reuses stored graph (`:1778-1791`).
- Therefore once loaded, weights stay resident on the phone and only graph metadata/activations move over RPC. Compute/KV/activation buffers placed on RPC devices also use the same `ALLOC_BUFFER` RPC mechanism (non-weight buffers do not use the weight hash cache), so the phone still needs RAM for them in addition to weights.

### 2.5 Existing mmap, file-backed buffers, lazy materialization, and cache

- **Coordinator-side mmap** exists only for local model tensors (`llama-model-loader.cpp:559, 1410-1437`); it cannot back an RPC device because RPC lacks `buffer_from_host_ptr` (`ggml-rpc.cpp:2182-2190`).
- **`lazy_read` / lazy tensor materialization** exists in llama.cpp source (`include/llama.h:218-221`, `llama-model-loader.cpp:1080-1108`, invoked at `:1342-1344`), but `lazy_read::buft()` always returns the local CPU device buffer type (`:1080-1085`) and `buft_for_tensor` returns it before device selection (`:1211-1212`). It is a local CPU mmap feature for tensors marked `TENSOR_READ_LAZY` (auto only above 4 GiB, `:1094-1096`), **not an RPC server feature**. b13501 binary strings similarly contain `lazy read enabled` / expert direct-I/O messages in libllama, but `libggml-rpc.so` has no lazy/mmap buffer allocation symbols; exact b13501 loader wiring is not locally source-verified.
- **Existing `-c` / cache_dir is a persistent byte cache, not out-of-core**:
  - Client only attempts hash cache for `size > HASH_THRESHOLD` (10 MiB, `ggml-rpc.cpp:87`) and `tensor->buffer->usage == WEIGHTS` (`rpc_use_hash_cache`, `:712-718`; weights marked at `src/llama-model.cpp:1825`).
  - Server `set_tensor` optionally writes received bytes to `cache_dir/<fnv64>` (`ggml-rpc.cpp:1462-1471`); `set_tensor_hash` checks file existence (`get_cached_file`, `:1476-1494`), **reads the entire file into a vector**, then copies it into the already-allocated RAM buffer via `ggml_backend_tensor_set` (`:1496-1535`). `response.result=1` only avoids re-sending over network; RAM allocation and RAM copy still happen.
  - Phone workers always pass a cache directory: Android `ClusterWorkerService.kt:106` (`filesDir/cluster_cache`) → `jni_wrapper.cpp:480-481`; iOS `ClusterChannel.swift:101-102` (`Caches/cluster_cache`) → `ClusterWorker.mm:94-105`. There is no eviction/GC/size cap, hash is non-cryptographic FNV (`ggml-rpc.cpp:248`), and server trusts hash filename/size without tensor-name model identity binding.
  - Linux b13501 service also passes `-c` (`rpc-start.sh:28`); active log shows local cache `/var/lib/compute-kombinat/.cache/llama.cpp/rpc` (`rpc-start.log:79`). b13501 symbols (`get_cached_file`, `set_tensor_hash`, `rpc_set_tensor_from_cache`) and strings (`cache hit`, `cache miss`, `local cache`) plus disassembly of `set_tensor_hash` calling `get_cached_file` then `ggml_backend_tensor_set` confirm the same copy-into-RAM semantics at binary level.

## 3. Feasibility options and required changes

### (a) Use existing RPC without protocol changes

- **What works (after protocol alignment):** in-RAM layer sharding only. Phone must have enough RAM for its weight buffer + compute/KV buffers + OS reserve. Weights are transferred once per load (or skipped over TCP on reload for >10 MiB weights if phone cache already has matching FNV hash), but always end up copied into phone RAM. Existing `-c` cache reduces repeated network transfer; it is not storage-backed inference.
- **Required changes for storage backing:** none possible without server code/protocol changes; existing RPC cannot read weights from phone storage.
- **Protocol blocker:** phone v7 vs b13501 v12 is a hard incompatibility today. To use existing RPC as-is, either run a proto-7 coordinator/worker stack (b11200 lineage) end-to-end, or upgrade phone vendored tree and both app platforms to b13501/proto 12 and update mDNS `v`/dashboard assumptions. A partial mix does not work.
- **Complexity/risk:** code complexity low (no storage work), but current protocol blocker is critical; phone RAM OOM/LMK risk remains. Hash cache is unbounded disk growth and gives no RAM relief.

### (b) Add server-side file-backed / mmap RPC tensor allocation

Two distinct designs:

**b1. Protocol-preserving mmap backing of existing `ALLOC_BUFFER` (phone server change only)**
- Change `rpc_server::alloc_buffer` (`ggml-rpc.cpp:1240-1259`) to allocate a file in `cache_dir`, `ftruncate`/preallocate `request.size`, `mmap(MAP_SHARED)`, and return a `ggml_backend_buffer_t` whose interface provides `get_base`, `set_tensor`/`get_tensor`/`memset`/`clear`, and a custom `free_buffer` that `msync`/`munmap`/closes/removes (the existing CPU buffer interface hardcodes `ggml_aligned_free`, `ggml-backend.cpp:2362-2365, 2447-2456`; `ggml_backend_cpu_buffer_from_ptr` has `free_buffer=NULL`, `:2423-2433`). `rpc_tensor`/wire messages need no format change: `BUFFER_GET_BASE`, `SET_TENSOR`, `SET_TENSOR_HASH`, and `GRAPH_COMPUTE` already operate through buffer interfaces.
- Protocol compatibility still requires peers on a matching RPC version (same mismatch as (a) if phone remains v7 and server is b13501 client).
- Semantics: coordinator still mmaps its GGUF and sends every weight over TCP on cold load; server writes every byte into the mapped file (dirty page cache/writeback, disk space equal to shard size, plus existing hash cache duplicates unless disabled/reworked). Compute then reads through mmap pages, so the OS can evict/reload clean pages under pressure — **quasi out-of-core/page-cache-backed at rest, not GGUF-layout streaming**. Not a load-time network win. Android CPU path is relatively straightforward; iOS Metal path would not use a CPU mmap buffer for Metal compute without a Metal host-pointer/unified-memory strategy (needs device validation; CPU fallback possible).
- **Complexity/risk:** medium complexity, medium-high risk (SIGBUS/storage full, dirty-writeback stalls, page-fault latency during decode, duplicate disk, Android storage quota/background file behavior, iOS sandbox/lifecycle). No protocol blocker beyond existing version alignment.

**b2. True local-file/GGUF-backed server allocation (new protocol capability required)**
- Current `ALLOC_BUFFER` carries only `{device, size}` (`ggml-rpc.cpp:119-127`); `rpc_tensor` has no file identity/GGUF offset; server has no model path or tensor registry; `deserialize_tensor` requires each tensor's `buffer` pointer to be a server-registered `ggml_backend_buffer_t` and its `data` range to fall inside that buffer (`rpc_server::deserialize_tensor`, `:1371-1417`); `set_tensor`/`get_cached_file` cache entries are per-tensor chunks, not a contiguous buffer layout.
- Requires new/extended handshake capability + new RPC command(s) to bind a local model/shard (path or pre-provisioned model id/hash + tensor layout), server-side GGUF/mmap tensor mapping, path allowlisting/security, coordinator-side skip of `SET_TENSOR` for bound tensors, layout/hash validation, and coordinated release of both Linux/Windows coordinator and phone apps. Also requires obtaining/building b13501 source (commit `76559a2ae`) since installed Linux runtime is binary-only locally.
- **Complexity/risk:** high/high. Not achievable without protocol changes.

### (c) Load model shard locally on phone and only compute remote graphs

- Existing protocol cannot express this. Phone worker only calls `ggml_backend_rpc_start_server(endpoint, cache_dir, threads, devices)` (`jni_wrapper.cpp:455-482`; iOS `LlamaClusterWorker.mm:94-105`); `rpc_server` has no llama model, model path, or local tensor loader. `SET_TENSOR` is the only weight ingress (`ggml-rpc.cpp:720-741, 1421-1474`); `GRAPH_COMPUTE` carries only descriptors whose buffer/data pointers must reference server-registered RPC buffers (`rpc_server::graph_compute`, `:1705-1776`; `deserialize_tensor`, `:1371-1417`).
- Required changes: phone-side worker model manager/shard loader that opens local GGUF shard and creates backend buffers from file/mmap; registration of local tensors/buffers; RPC protocol extension/version bump to tell server about local shard/model hash and let coordinator skip weight allocation/transfer for that worker; coordinator `load_all_data`/RPC client changes to skip sending bound weights while still allocating compute/KV buffers remotely; model/shard manifest and hash validation; storage provisioning/UI/cleanup; matching coordinator runtime (b13501 source + Windows b13501 build if used). Even with local weights, phone still needs RAM for its compute/KV buffers and activations; dense transformer layers read all weights every token, so reading from flash each token is usually far slower than RAM — plausible only for hybrid hot-set/RAM cache designs or sparse/MoE expert patterns where only a subset of large expert tensors is touched per token (llama.cpp `lazy_read` targets such huge tensors >4 GiB locally, `llama-model-loader.cpp:1080-1108`). This needs measurement before promising.
- **Complexity/risk:** very high / critical (custom fork on both ends, new protocol with no auth/TLS, model mismatch correctness risk, iOS/Android storage/lifecycle, benchmark uncertainty). It is the only option that removes weight transfer on load and can support true out-of-core shards, but it is a separate project, not a config flag.

### Ranking summary

| Option | Protocol change? | Network weight send on cold load | True storage-backed? | Complexity | Main risk |
|---|---|---|---|---|---|
| (a) Existing RPC, proto aligned | No (but v7/v12 must be aligned) | Yes, all weights | No — RAM only; disk hash cache is copy-to-RAM | Low | Phone RAM OOM; version mismatch blocks today |
| (b1) Protocol-preserving mmap `ALLOC_BUFFER` | No (still need peer version alignment) | Yes, all weights | Quasi: OS page-cache-backed after full write; not GGUF streaming | Medium | Disk write/SIGBUS/IO stalls; duplicates cache; iOS Metal |
| (b2) Server-side local file/GGUF allocation | Yes | Can skip bound weights | Yes if implemented with local layout mapping | High | Protocol fork, path/security, layout consistency, b13501 source |
| (c) Local shard on phone + graph compute only | Yes | No for bound layers | Yes for weights; KV/compute still RAM | Very high | Full-stack fork, provisioning, performance, correctness |

## 4. Prioritized recommendation

1. **P0 — resolve RPC version identity before any storage work.** Pick one target runtime tree. Since production is pinned to b13501/proto 12 and it supports current Qwen targets, the clean path is upgrading the phone vendored llama.cpp (Android build and iOS static lib generated from the same tree via `scripts/build_llama_ios.sh`) to a b13501-compatible tree, rebuilding both platforms, and changing advertised `v` from hardcoded `rpc7` plus dashboard test expectations. Remove or clearly quarantine stale `ios/llama_cpp_src` (proto 4) so it cannot be mistaken for the build source. Until that lands, only a proto-7 end-to-end stack (b11200 lineage) can talk to current phones; never mix b13501 clients with phone v7 workers. Verify HELLO, device discovery, CPU/Metal RPC, and failure behavior before storage experiments.
2. **P1 — use existing RPC only for RAM-fit shards; harden cache operationally.** Keep `-c` for load-time network savings, but add bounded cache/GC policy and model/hash provenance checks; do not claim storage-backed capacity. Establish measured phone RAM/page-fault/load baselines after P0.
3. **P2 — if phone anonymous RAM pressure is the immediate problem, prototype (b1) protocol-preserving file-backed `ALLOC_BUFFER` on Android CPU only behind a flag, after P0.** Measure anonymous vs file-backed RSS, page-fault latency during decode, writeback/thermal/disk consumption, and correctness under low storage/memory pressure. Treat it as an OS-eviction aid, not true streaming; defer iOS Metal until host-pointer mapping is proven.
4. **P3 — pursue (b2)/(c) only as a separate, explicitly scoped milestone if hybrid/storage-backed mobile workers are still required after P1/P2 measurements.** First validate the workload benefit (especially MoE/sparse expert access vs dense per-token weight reads), obtain b13501 source and a coordinated Linux/Windows/phone release plan, and design capability negotiation + model manifest/hash + file allowlist + skip-weight protocol together. Do not fork protocol v7 ad hoc; otherwise prefer cheaper levers (smaller quant, fewer remote layers, RAM expansion, local CPU layers).

## 5. Verified facts vs hypotheses / open questions

**Verified from source/binaries/logs**
- Phone tree versions (llama 0.5.0-dev, GGML 0.25.1, protocol 7.0.0), no nested git/submodule pin; Android worker CPU-only, iOS worker Metal/iGPU/CPU; cache dirs always passed; mDNS/Bonjour advertise `rpc7`.
- Linux b13501 runtime version/build/commit, GGML 1.3.0 library, RPC protocol 12.0.0 (disassembly + live `Starting RPC server v12.0.0` log), service pins b13501 and enables `-c`; b11200 is protocol 7.0.0; b10000 is 4.0.2; stale iOS source tree is 4.0.0/GGML 0.9.11.
- v7 wire commands/structs and handshake major-version rejection (`ggml-rpc.cpp:60-205, 344-364, 1813-1839`).
- Remote `ALLOC_BUFFER` allocates full default backend buffer (`rpc_server::alloc_buffer`, `:1240-1259`); Android CPU buffer is `ggml_aligned_malloc` RAM (`ggml-backend.cpp:2447-2456`).
- Coordinator reads GGUF via mmap and sends weights over `SET_TENSOR` because RPC `buffer_from_host_ptr=false` (`ggml-rpc.cpp:2182-2190`; `llama-model.cpp:1776-1806, 1825`; `llama-model-loader.cpp:1640-1670`; `ggml-rpc.cpp:720-741`).
- Existing cache writes hash-named files but copies whole file back into RAM buffer (`ggml-rpc.cpp:1462-1535`); no eviction; FNV hash; weight-only >10 MiB on client.
- `lazy_read` exists for local CPU mmap tensors and forces CPU buffer (`llama-model-loader.cpp:1080-1108, 1211-1212`); RPC server has no model loader/mmap path.
- `GRAPH_COMPUTE` sends graph/tensor descriptors only (`ggml-rpc.cpp:1003-1048, 1705-1776`).

**Hypotheses / needs runtime or source confirmation**
- Exact b13501 source line references cannot be given because only binary/runtime libs are present locally; b13501 behavior conclusions are from disassembly, symbols, strings, and logs (not a matching source checkout).
- Actual phone memory benefit of mmap-backed RPC buffers, behavior of Android page cache/LMK/thermal throttling under decode page faults, storage bandwidth impact, and dirty-writeback latency are unmeasured.
- iOS Metal compute over file-backed/mmap CPU buffers is not proven and likely needs backend-specific handling; CPU fallback would change performance.
- Whether b13501's newer protocol 12 has additional load/streaming hooks beyond observed symbols/strings is not fully ruled out; binary evidence shows no local model/file-backed `alloc_buffer` path, but full source inspection is still needed.
- Performance feasibility of dense vs MoE local-shard streaming and the exact KV/compute buffer RAM overhead on phones need measurement (only source-level expectation established here).
- A live-mismatch log line was not found in inspected repo/audit files; the mismatch is derived from verified protocol constants/binaries (7.0.0 vs 12.0.0) and enforced by `negotiate_hello`.
