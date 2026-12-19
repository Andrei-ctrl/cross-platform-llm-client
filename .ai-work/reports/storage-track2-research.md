# Track 2 — Mobile out-of-core / storage-backed inference research

Date: 2026-12-19  
Scope: literature, upstream-code, and licensing research only. No production code, service, configuration, or deployment was changed.  
Project context: Compute Kombinat uses llama.cpp RPC phone workers (Android UFS + CPU, iOS storage) and is evaluating dense Qwen2.5-14B-Instruct Q4_K_M vs MoE Qwen3.5-35B-A3B Q3_K_M on workers with only a few GB of RAM.

## 1. Executive verdict

| Question | Verdict | Main reason |
|---|---|---|
| Can stock llama.cpp RPC phone workers use phone-local storage as an out-of-core weight store? | **No-go today** | RPC exposes remote devices, not remote model files. The coordinator loads the GGUF and uploads tensors into worker RAM buffers over RPC. `--load-mode mmap/dio` applies to the coordinator's file, not to a worker-local GGUF. The RPC server's `-c` cache is only a load-time transfer cache and still materializes tensors in RAM. |
| Dense Qwen2.5-14B Q4_K_M on a few-GB-RAM phone with storage streaming | **No-go** | Canonical Q4_K_M weights are 8.99 GB (8.37 GiB). With an optimistic 3 GiB weight budget, a full-model phone must read ~5.8 GB per generated token; the I/O-only ceiling is ~0.16–0.43 tok/s for 0.9–2.5 GB/s effective UFS. CPU compute makes it worse. Even a 50% layer shard reads ~1.27 GB/token at 3 GiB and is capped near ~1.4 tok/s at 1.8 GB/s. |
| MoE Qwen3.5-35B-A3B Q3_K_M as a storage-backed phone worker | **Conditional / pilot only** | Routed experts are ~92% of the 17.12 GB file, but only top-8 of 256 experts activate per layer. Active routed-expert bytes are only ~0.49 GB/token for the full model (~0.17 GB/token for a 50% layer shard), giving a much higher I/O ceiling (~4–11 tok/s at 1.8 GB/s depending on shard/cache). However, phone CPU compute, 40 sequential routing-dependent layer fetches, cold-prefill misses, thermal limits, and the missing storage-backed RPC path still need custom work. |
| Native llama.cpp (not RPC) on a phone with MoE direct-I/O cache | **Go for a measurement pilot** | Upstream b13501 already has MoE expert cache + direct-I/O handling for models larger than RAM, including iOS `F_NOCACHE`; upstream reported iPhone 17e gains on 30–35B MoE models. This is the fastest way to obtain real device evidence before touching RPC. |
| Practical serving change now | **Do not add storage-backed phone layers** | Keep phones limited to RAM-resident shards that fit with verified headroom. Use smaller models/quantizations or desktop/server capacity for the rest. |

The decisive difference is **bytes fetched per token**, not total file size:

- Dense 14B: almost every assigned weight is needed for every token. Once the shard exceeds RAM, the overflow is read every token.
- MoE 35B-A3B: only 8 routed experts per layer (plus the shared expert) are needed per token, so a shard much larger than RAM can still have a modest per-token read volume. Prefill and cold caches remain expensive.

## 2. System-by-system findings

### 2.1 PowerInfer-2 (smartphone flash-backed LLM inference)

Sources: Xue et al., *PowerInfer-2: Fast Large Language Model Inference on a Smartphone*, arXiv:2406.06282v3, 12 Dec 2024 ([paper](https://arxiv.org/abs/2406.06282), [HTML](https://arxiv.org/html/2406.06282v3)); project announcement ([powerinfer.ai/v2](https://powerinfer.ai/v2)); PowerInfer repository ([Tiiny-AI/PowerInfer](https://github.com/Tiiny-AI/PowerInfer)).

**Architecture**

- Weights live in phone flash/UFS; only a working subset is held in DRAM. The unit is a **neuron cluster**, not a matrix or whole layer.
- **Prefill:** NPU handles dense matrix work; a dedicated big CPU core prefetches the next layer sequentially from UFS into shared memory.
- **Decode:** dense/hot neuron clusters go to the NPU; sparse/cold clusters stay on CPU with an online activation predictor. Attention and KV cache are retained in a fixed hot region.
- **Cache:** three regions — fixed (attention/KV), hot NPU clusters (cluster-level LRU), cold CPU neurons (neuron-level LRU).
- **Pipeline/double-buffering:** a neuron-cluster-level pipeline overlaps UFS reads for one cluster with compute of another, even across matrix boundaries. A CPU I/O thread and several compute threads execute the pipeline.
- **Selective loading:** only predicted-active cold neurons are fetched; Gate/Up/Down rows for the same neuron index are bundled because they are co-activated. For 4-bit bundles, loading is split into two 4 KB reads to improve random-read throughput.
- **Compression/quantization:** supports INT4 with hybrid precision for outliers (INT8 outliers, INT4 per-channel remainder) for NPU compatibility; evaluates sparse ReLU and SiLU models.

**Hardware and reported performance**

- OnePlus 12: Snapdragon 8 Gen 3, 24 GB DRAM / 19 GB available, UFS 4.0. OnePlus Ace 2: Snapdragon 8+ Gen 1, 16 GB / 11 GB available, UFS 3.1.
- TurboSparse-Mixtral-47B: **11.68 tok/s** with 19 GB available; **2.13 tok/s** with only 7 GB available (in that 7 GB setup only 400 MB remained for the neuron cache, 1.8% of FFN weights).
- Reported average speedups on OnePlus 12: **24.6× over llama.cpp**, **3.84× over LLMFlash**; 7B SiLU Mistral reached 5.3 tok/s vs 11.1 tok/s for ReLU-sparse Bamboo-7B when 50% of FFN weights were offloaded.
- The CPU/NPU hybrid uses NPU for dense operations and CPU for sparse operations. GPU was generally slower for this workload and not used for the main path.

**Practical UFS findings from the paper**

- UFS 4.0 sequential reads measured ~4 GB/s with 512 KB blocks but only ~450 MB/s with 4 KB blocks.
- 4 KB random reads reached ~1 GB/s within a 128 MB range and fell below ~850 MB/s across a 512 MB range.
- UFS has a single command queue; using multiple CPU cores for I/O degraded throughput by up to 40% through contention. I/O core choice mattered (big core ~1 GB/s vs little core ~760 MB/s for 4 KB random reads).

**Availability/licensing and applicability**

- **No PowerInfer-2 source release was found.** The repository's v2 tracking issue remained open with no release update through May 2025 ([issue #194](https://github.com/Tiiny-AI/PowerInfer/issues/194)); the public repo is PowerInfer v1 / SmallThinker code, MIT licensed ([LICENSE](https://github.com/Tiiny-AI/PowerInfer/blob/main/LICENSE)), not the 12K-LoC PowerInfer-2 mobile engine. The paper itself is CC BY 4.0.
- The public PowerInfer README states it supports ReLU/ReGLU/Squared-ReLU sparse models, not stock SwiGLU/SiLU Llama/Qwen/Mistral checkpoints ([repo README](https://github.com/Tiiny-AI/PowerInfer)).
- It required rooted Android for privileged APIs such as `mlock`. It relies on Qualcomm NPU/CPU co-execution and a model-system co-design with offline activation profiling.
- **Applicability to CK:** high-value design evidence for neuron caching and I/O/compute pipelining; **not a drop-in backend** for stock GGUF Qwen2.5/Qwen3.5 on generic Android CPU or iOS. Its headline result also depends on 19 GB available DRAM, NPU access, and Strong activation sparsity from TurboSparse models.

### 2.2 Apple "LLM in a Flash"

Sources: Alizadeh et al., *LLM in a flash: Efficient Large Language Model Inference with Limited Memory*, arXiv:2312.11514v3, 30 Jul 2024 / ACL 2024 ([paper](https://arxiv.org/abs/2312.11514), [Apple Research](https://machinelearning.apple.com/research/efficient-large-language)).

**Architecture**

- Full model weights remain in flash; selected FFN weights are loaded on demand into DRAM. Embeddings and attention matrices are retained in DRAM (about one-third of model size).
- **Selective loading:** a small low-rank predictor estimates which FFN intermediate neurons will be non-zero after ReLU; only those rows/columns are fetched.
- **Windowing:** DRAM caches the union of neurons activated by the last `k` tokens (e.g., `k=5`), so each new token only incrementally loads neurons not already hot.
- **Row-column bundling:** stores the up-projection column and down-projection row for the same neuron contiguously, doubling read chunk size and amortizing flash latency.
- **DRAM management:** preallocates per-layer storage and compacts pointers/rows to avoid large reallocations.
- **Compression:** evaluated 16-bit models; quantization is described as orthogonal, not the primary mechanism.

**Hardware and reported performance**

- Tested on Apple M1 Max, M2 Ultra, and an NVIDIA RTX 4090 machine, always with one sequence at a time and roughly half the model in DRAM.
- OPT-6.7B: flash reads fell from 13.4 GB/token to 0.2 GB/token with predictor+windowing+bundling; per-token latency fell from 3,182 ms to 669 ms on CPU (about 4.8×) and from 2,218 ms to 84 ms on GPU (about 26×). Sparse reads achieved ~1.25 GiB/s vs ~6.1 GiB/s for dense reads on M1 Max; 32 KiB+ reads across multiple threads were needed for good throughput.
- Not tested on smartphones; authors explicitly list prompt processing, multi-batch serving, power, smartphone implementation, and thermal behavior as limitations.

**Availability/licensing and applicability**

- **No official Apple implementation/code release was found**; the paper is the artifact. Paper license: CC BY-SA 4.0. Several third-party reimplementations exist but are not authoritative.
- The approach depends on **ReLU-like activation sparsity** and predictor training. Stock Qwen2.5/Qwen3.5 use SiLU/SwiGLU and are not strongly ReLU-sparse, so the predictor/windowing benefit is not directly transferable without model surgery or a different sparsity signal.
- **Applicability to CK:** useful design lessons (bundle by co-activation, cache recent active units, read large chunks, avoid small random reads). It does not solve dense 14B storage streaming and is not a phone/RPC implementation.

### 2.3 FlexGen

Sources: Sheng et al., *FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU*, ICML 2023, arXiv:2303.06865 ([paper](https://arxiv.org/abs/2303.06865)); [FMInference/FlexGen](https://github.com/FMInference/FlexGen).

**Architecture**

- Aggregates GPU, CPU RAM, and disk. Weights, activations, and KV cache can each be partitioned across the three tiers.
- Uses a linear-programming cost model to choose compute schedule, tensor placement, and CPU/GPU delegation.
- **Block/zig-zag schedule** reuses each weight across a large effective batch, with overlapping I/O and compute; this is throughput-oriented, not single-token interactive.
- **Compression:** group-wise 4-bit weight and KV-cache quantization, dequantized before compute.
- Disk tensors are file-backed/mapped; it does not implement fine-grained neuron/expert selection or phone storage.

**Hardware and reported performance**

- OPT-175B on one 16 GB NVIDIA T4, 208 GB CPU DRAM, 1.5 TB SSD: ~1 token/s with effective batch size 144 (1.12 token/s with compression reported in the repo table). Generation throughput, not single-request latency, is the target.
- Supports mainly OPT-family models in the released implementation; Python/PyTorch, CUDA-centric.

**Availability/licensing and applicability**

- [Apache-2.0](https://github.com/FMInference/FlexGen/blob/main/LICENSE); code available, but not a mobile/GGML runtime.
- **Applicability to CK:** useful ideas for tier placement and block scheduling, but CK needs latency-oriented batch-1 decoding and GGUF/RPC integration. FlexGen's small-batch performance is poor by design, and it has no selective expert loading.

### 2.4 DeepSpeed-Inference / ZeRO-Inference

Sources: Aminabadi et al., *DeepSpeed Inference*, arXiv:2207.00032, 30 Jun 2022 ([paper](https://arxiv.org/abs/2207.00032)); *ZeRO-Inference: Democratizing massive model inference*, 9 Sep 2022 ([blog](https://www.deepspeed.ai/2022/09/09/zero-inference.html)); [DeepSpeed config docs](https://www.deepspeed.ai/docs/config-json/); [DeepSpeed repo](https://github.com/deepspeedai/DeepSpeed).

**Clarifying the names**

- **DeepSpeed-Inference** is primarily a multi-GPU inference system for models that fit in aggregate GPU memory (tensor parallelism, kernel optimizations, quantization, MoE support). Its abstract also describes a heterogeneous CPU/NVMe offload path for models that do not fit.
- **ZeRO-Inference** is the offload mechanism: pin all weights in CPU RAM or NVMe and stream them layer-by-layer into the GPU.

**Architecture**

- Weights live in CPU or NVMe; a layer is copied to GPU, computed, released, then the next layer is fetched.
- **Prefetch:** layers ahead are fetched and overlapped with current-layer compute. For NVMe, overlapping NVMe→CPU with CPU→GPU transfers improved throughput by roughly 1.13×–1.21× on OPT-30B/175B and BLOOM-176B in the 2022 measurements.
- CPU offload uses pinned host memory; NVMe offload uses DeepNVMe (Linux `libaio`, optional NVIDIA GPUDirect Storage) and benefits from RAID 0 to aggregate NVMe bandwidth.
- Designed for **throughput-oriented, large-batch** serving where GPU memory is better spent on batch size than on resident weights.

**Hardware and reported performance**

- 2022 blog: OPT-30B on one 32 GB V100, full offload achieved ~43 tok/s from CPU and ~30 tok/s from NVMe (large batch), beating partial offload.
- Later DeepNVMe measurements scale with NVMe bandwidth (e.g., Llama3-70B generation on H100 increased from 7 tok/s with four Gen4 NVMe to 17–26 tok/s with four/eight Gen5 NVMe, batch 96, short output).
- No phone/ARM CPU-only path; CUDA/ROCm GPU and Linux NVMe focus.

**Availability/licensing and applicability**

- Apache-2.0 ([LICENSE](https://github.com/deepspeedai/DeepSpeed/blob/master/LICENSE)).
- **Applicability to CK:** layer prefetch/double-buffering and explicit memory-tier accounting are reusable concepts. The runtime is not reusable on Android/iOS; for CK phone workers the CPU/GPU split is already absent, and the bottleneck is worker-local UFS to CPU compute, not PCIe H2D.

### 2.5 llama.cpp mmap / direct-I/O / MoE behavior

Sources: llama.cpp b13501 [CLI docs](https://github.com/ggml-org/llama.cpp/blob/b13501/tools/cli/README.md), [MoE cache docs](https://github.com/ggml-org/llama.cpp/blob/b13501/docs/moe-cache.md), [RPC README](https://github.com/ggml-org/llama.cpp/blob/b13501/tools/rpc/README.md), [release b13501](https://github.com/ggml-org/llama.cpp/releases/tag/b13501); source at b13501 ([model loader](https://github.com/ggml-org/llama.cpp/blob/b13501/src/llama-model-loader.cpp#L1886-L1923), [RPC backend](https://github.com/ggml-org/llama.cpp/blob/b13501/ggml/src/ggml-rpc/ggml-rpc.cpp#L1263-L1272)).

**Load modes (b13501)**

- `--load-mode auto|none|mmap|mlock|mmap+mlock|dio` (older `--mmap`, `--no-mmap`, `--mlock`, `--direct-io` flags were migrated/deprecated; use `--load-mode` on current builds).
- `auto` uses mmap unless the device does not support it. `mmap` maps the GGUF; pages are file-backed, faulted in on access, and evictable under memory pressure. `mlock`/`mmap+mlock` pin pages and require memlock limits. `none` reads weights into private memory.
- `--lazy-mode` can read certain tensors (e.g., very large per-layer embeddings) row-by-row on demand, requiring mmap.
- `dio` is a **model-load I/O mode** (bypass page cache; read into memory) and should not be confused with per-token out-of-core streaming. The MoE cache has a separate direct-I/O reader.

**MoE offload and cache (upstream b13501)**

- `--cpu-moe` keeps all MoE expert weights on CPU; `--n-cpu-moe N` keeps experts of the first N layers on CPU; `--override-tensor` provides regex-based placement ([PR #15077](https://github.com/ggml-org/llama.cpp/pull/15077)).
- `--moe-cache-mib N` keeps hot experts in a device cache for small batches; `--moe-cache-cpu-share F` lets CPU compute a share of cache misses; `--moe-cache-fit` selects arguments automatically.
- **Models larger than RAM:** when unpinned mmap'd host experts exceed ~1.2× available memory, the MoE cache reads expert misses with direct I/O (`O_DIRECT` on Linux, unbuffered reads on Windows, `F_NOCACHE` on iOS) using 8 threads, a ring of slots, and 64 MiB staging buffers, overlapping reads with uploads. This only applies to experts that are in host/mmap-backed buffers and consumed by the MoE cache; it is not a generic RPC storage backend.
- Upstream PR [#34038](https://github.com/ggml-org/llama.cpp/pull/34038) (merged 8 Dec 2026, included in b13109+) enabled iOS direct-I/O MoE caching. The PR reports on an iPhone 17e with 1.5 GB device cache: Qwen3-30B-A3B Q4_K_M 1.03 → 2.63 tok/s, and Qwen4-35B-A3B Q2_K 2.64 → 6.96 tok/s (generation), with prompt processing also improving ~2.7–2.8×. These are upstream-maintainer device measurements, not CK device measurements.

**Critical RPC finding**

Stock llama.cpp RPC does **not** run the model from the worker's local file:

1. `ggml-rpc-server` exposes backend devices. It has no model path and no file-backed tensor allocation.
2. The coordinator's model loader maps/reads the coordinator-hosted GGUF. For each tensor assigned to an RPC device, the target buffer is an RPC buffer allocated on the worker (`RPC_CMD_ALLOC_BUFFER`), and the loader calls `ggml_backend_tensor_set()`; this serializes and sends the weight bytes over RPC ([model loader lines 1886–1923](https://github.com/ggml-org/llama.cpp/blob/b13501/src/llama-model-loader.cpp#L1886-L1923)).
3. The RPC buffer type does not advertise `is_host` (`/* .is_host = */ NULL`), and the RPC server allocates buffers with the default backend buffer type rather than a file-mapped buffer ([RPC backend](https://github.com/ggml-org/llama.cpp/blob/b13501/ggml/src/ggml-rpc/ggml-rpc.cpp#L1263-L1272), [allocation](https://github.com/ggml-org/llama.cpp/blob/b13501/ggml/src/ggml-rpc/ggml-rpc.cpp#L1875-L1881)).
4. Even with `--load-mode mmap` on the coordinator, a tensor in an RPC buffer does not overlap the coordinator's local mapping, so the `buf_mmap` branch is false and the fallback `ggml_backend_tensor_set` path transfers it. `mmap` affects the coordinator, not the phone.
5. `ggml-rpc-server -c` stores tensor bytes in a worker-side disk cache keyed by hash to avoid re-transferring weights on a later load, but the cached bytes are still read back into the worker's RAM tensor buffer; it is not out-of-core execution ([RPC README](https://github.com/ggml-org/llama.cpp/blob/b13501/tools/rpc/README.md)).

Therefore, in the current CK design, a phone worker must hold its assigned model buffer in RAM. Storage-backed phone inference requires either a custom RPC/GGML storage buffer or a different worker architecture (local model runner exchanging activations).

### 2.6 MoE expert caching, prediction, and prefetch

**Mixtral offloading — Eliseev & Mazur, Dec 2023** ([paper](https://arxiv.org/abs/2312.17238), [repo](https://github.com/dvmazur/mixtral-offloading))

- PyTorch/CUDA implementation for Mixtral-8x7B on consumer GPUs, MIT licensed.
- Keeps attention and a subset of experts on GPU; experts live in CPU memory. Per-layer LRU cache of active experts; mixed HQQ quantization (2–4 bit experts/attention).
- Predicts next-layer experts from current-layer hidden states and speculatively loads 1–2 likely experts; reported 2–4 tok/s on T4/RTX 3060/RTX 3080 Mobile with 12–16 GB VRAM.
- **Use for:** cache/prefetch design and evidence that routing has short-range locality. **Not reusable directly:** CUDA/PyTorch, experts sourced from CPU RAM (not phone UFS), no GGML/RPC.

**MoE-Infinity — Xue et al., Jan 2024 (v3 Mar 2025)** ([paper](https://arxiv.org/abs/2401.14361), [repo](https://github.com/EfficientMoE/MoE-Infinity))

- Host-memory and SSD expert offloading with activation-aware expert cache, request-level activation traces, and trace-guided replacement/prefetching.
- Reports 3.1–16.7× per-token latency improvements over vLLM, Ollama, DeepSpeed, and BrainStorm on DeepSeek/Mixtral models on a single GPU.
- Apache-2.0. Current repo includes an offline expert-cache simulator for LRU/LFU/etc. and a serving path; Linux/CUDA-centric, single-server multi-GPU, not mobile/RPC.
- **Use for:** eviction/prefetch policy ideas and simulation methodology; not a mobile backend.

**Fiddler — Kamahori et al., Feb 2024 / ICLR 2025** ([paper](https://arxiv.org/abs/2402.07033), [repo](https://github.com/efeslab/fiddler))

- Uses CPU compute for missed experts instead of copying weights to GPU: move the much smaller activations to CPU, execute the expert there, return outputs.
- Reported >3 tok/s for unquantized Mixtral-8x7B (>90 GB) on a single 24 GB GPU with large host CPU; Apache-2.0.
- **Use for:** validates CPU-side expert execution for batch-1 MoE; on a CPU-only phone worker this is already what would happen, so the remaining problem is feeding CPU experts from UFS rather than RAM.

**KTransformers — SOSP 2025** ([repo](https://github.com/kvcache-ai/ktransformers), [paper](https://dl.acm.org/doi/10.1145/3731569.3764843))

- Hybrid CPU/GPU MoE inference with AMX/AVX-optimized CPU expert kernels and asynchronous CPU-GPU scheduling; Apache-2.0.
- Server x86 CPU focus (AMX/AVX-512), not phone ARM. Useful only as evidence that CPU expert computation can be viable when experts fit in RAM and kernels are optimized.

**llama.cpp native MoE cache — b13501 / current upstream**

- Already discussed in §2.5. This is the most directly reusable implementation for a **local** phone runner: `--cpu-moe`, `--moe-cache-mib`, direct-I/O reader, and iOS `F_NOCACHE`.
- Important version note: the local `/home/cursor/llama.cpp/build/bin/llama-server` in this workspace identifies itself as **build 11200**, and its `--help` does not list `--moe-cache-*`. Upstream **b13501** documentation does list them. Before any test, verify the actual target binary/version with `--version` and `--help`; do not assume the b13501 feature set from the compatibility report applies to an older local binary.

**SmallThinker / PowerInfer subtree — released Jul 2025** ([README](https://github.com/Tiiny-AI/PowerInfer/tree/main/smallthinker), [LICENSE](https://github.com/Tiiny-AI/PowerInfer/blob/main/smallthinker/LICENSE))

- MIT-licensed llama.cpp-derived on-device MoE framework for SmallThinker sparse Q4_0 models.
- Its memory-efficient path writes an **expert bundle** file, runs a GGUF with MoE weights removed, and caps RAM with `MAX_N_CACHED`. The `moe_sparse_pipeline` source has per-expert matrix metadata, an LRU cache, an `io_uring`-based async read path, and prefetch APIs (`prefetch(layer_id, ..., n_predicted_experts, ...)`) — i.e., an expert file + async I/O + LRU + prediction pipeline ([config](https://github.com/Tiiny-AI/PowerInfer/blob/main/smallthinker/powerinfer/moe_sparse_pipeline/moe_sparse_pipeline/config.hpp), [expert cache](https://github.com/Tiiny-AI/PowerInfer/blob/main/smallthinker/powerinfer/moe_sparse_pipeline/moe_sparse_pipeline/expert_cache.hpp)).
- Requires sparse ReLU models, custom conversion/quantization (Q4_0), libaio/liburing, and Termux root for the memory-efficient run. Not drop-in for stock Qwen3.5 GGUF or the RPC worker.
- **Use for:** concrete study/reuse of expert-bundle layout, LRU, async UFS reads, and pipeline structure. It is the closest MIT-licensed mobile-MoE storage code found.

**SpecMD / recent expert-cache research (optional design input)**

- SpecMD (2026) reports that MoE expert access follows layer-sequential patterns and that standard LRU/LFU can perform poorly; it proposes a "Least-Stale" policy and reports ~88% hit rate on OLMoE at ~5% VRAM cache capacity ([PMLR](https://proceedings.mlr.press/v306/hoang26d.html)). Treat this as a research pointer, not a tested CK design. A first implementation should start with per-layer LRU/hot-expert caching and measure real routing traces before adding predictors.

## 3. Applicability to llama.cpp RPC phone workers

### 3.1 What works today

- Phone workers can execute assigned layers if their assigned model buffers fit in RAM and the RPC build exposes a CPU backend. This is the current, conservative role.
- `--load-mode mmap` on the coordinator does not save phone RAM; only assigning fewer layers does.
- Layer splitting is the practical control knob: shrink each phone's assigned layer count until its resident buffers fit with OS/thermal headroom. A phone that holds 25% of a 14B model (about 2.25 GB of Q4_K_M weights) can fit in a 3 GiB budget; a phone holding 50% cannot.

### 3.2 Android vs iOS realities

**Android (UFS + CPU)**

- UFS bandwidth is real but not NVMe-server-class, and small/random reads are much slower than marketing sequential numbers. PowerInfer-2's UFS 4.0 measurements show 450 MB/s at 4 KB vs ~4 GB/s at 512 KB blocks, with single-queue contention and up to 40% degradation from multi-core I/O ([paper §2.3.2](https://arxiv.org/html/2406.06282v3)).
- Independent phone tests show wide spread: Android Authority measured ~0.91–0.98 GB/s sequential read on Pixel 9 (UFS 3.1) and ~1.62–2.13 GB/s on UFS 4.0 phones, with much lower 4 KB random throughput ([21 Aug 2024](https://www.androidauthority.com/pixel-9-ufs-storage-3473676)); Android Police lists benchmark averages ~1.84 GB/s (UFS 3.1) and ~3.49 GB/s (UFS 4.0) ([28 Apr 2024](https://www.androidpolice.com/ufs-40-vs-31-does-it-matter)).
- `O_DIRECT`/direct I/O on Android is not universally available for app-scoped storage paths; scoped storage/content URIs and filesystem behavior can complicate direct file access. PowerInfer-2 used rooted Android; SmallThinker's memory-efficient path notes root/Termux requirements.

**iOS**

- iOS uses custom NVMe-backed storage rather than UFS. Recent Jazz Disk Bench data shows roughly 1.4–1.6 GB/s sequential read on older/base iPhones and ~2.8–3.1 GB/s on some newer high-capacity models, with 4 KB random Q1T1 far lower (tens of MB/s) ([iOS rankings](https://www.jazzdiskbench.com/rankings/ios/)).
- iOS app memory is tightly bounded by jetsam; mmap/file-backed pages become resident as touched and count against process memory pressure. Apps can be terminated under pressure; background execution is not a general sustained-compute environment ([Apple jetsam docs](https://developer.apple.com/documentation/xcode/identifying-high-memory-use-with-jetsam-event-reports), [low-memory warnings](https://developer.apple.com/documentation/xcode/responding-to-low-memory-warnings)).
- Upstream llama.cpp has an iOS-local direct-I/O MoE path (`F_NOCACHE`), and PR #34038 reports working gains on an iPhone 17e. That is a **local runner** result, not an RPC worker result. iOS RPC is currently unavailable in CK per project status, and background/lifecycle behavior remains a qualification gate.

### 3.3 What would require custom GGML/RPC work

To make a phone RPC worker storage-backed, at minimum:

1. **Worker-local tensor binding:** add an RPC command/buffer type that lets the worker open a local GGUF/shard file and map/allocate tensors by file offset instead of receiving bytes from the coordinator. The current protocol only allocates anonymous backend buffers and receives `SET_TENSOR` payloads.
2. **File-backed/lazy buffer implementation:** a custom `ggml_backend_buffer_type` on the worker that supports mmap, direct reads into aligned staging buffers, and explicit eviction/refill. It must handle GGML quant block alignment and any backend-specific repacking. `ggml_backend_rpc_buffer_type.is_host == NULL` and `rpc_server::alloc_buffer` using the default CPU buffer type would need to change or be bypassed.
3. **Expert-level access, not whole-tensor access:** stock GGUF stores expert tensors as large 3D tensors per layer. Reading one expert on demand requires either a storage buffer that can fault/fetch expert slices (with a layout aware of `n_expert_used`) or repacking experts into per-expert bundles/extra files, plus a custom MoE op/loader. The existing llama.cpp MoE cache is built around host/mmap-backed expert tensors and a coordinator-side model/context; the RPC server receives a serialized ggml graph, not a `llama_model` with routing metadata.
4. **Routing-aware fetch/prefetch:** the router selects top-8 experts inside the graph after the previous layer's output. A demand fetch can be inserted around expert execution; next-layer prefetch requires exposing routing outputs or training a predictor (Mixtral-offloading/MoE-Infinity style). Without prediction, each layer has a read-then-compute dependency.
5. **KV/state and model metadata:** Qwen3.5 uses hybrid Gated DeltaNet + attention and MoE; KV/recurrent state and non-expert buffers must remain correctly placed. RPC layer splitting must continue to account for this.
6. **Alternative architecture:** instead of extending ggml-device RPC, run a local llama.cpp shard/server on the phone (which can use native mmap/MoE cache) and exchange activations at layer boundaries with the coordinator. This may reuse more upstream code but requires a new pipeline protocol and changes to CK placement/health/recovery logic.

This is not a small flag change. It is a backend/protocol project with device qualification.

## 4. Performance model for the two CK targets

### 4.1 Assumptions (not device measurements)

- **Effective storage bandwidth:** 0.9 GB/s ("conservative UFS 3.1 / small reads / thermal"), 1.8 GB/s ("mid-range UFS 4.0 / large aligned reads"), 2.5 GB/s ("optimistic UFS 4.0 sequential"). These are scenario bands informed by the cited storage tests, not claims about S10/S23/iPhone units.
- **Weight budget `W`:** 3 GiB and 4 GiB available for model weights after OS reserve, KV cache, compute buffers, and runtime. These are optimistic "a few GB" budgets; for a 3 GB total-RAM device the real weight budget is lower and results are worse.
- **Layer-shard fraction `s`:** fraction of the model's layers assigned to one phone. Weights and per-token reads scale approximately with `s`; embeddings/output are not modeled separately.
- **No free page-cache magic:** bytes counted as streamed must come from storage each token (or miss the expert cache). This is a lower bound on traffic; page faults and random reads are usually slower.
- **MoE cache:** common (non-routed) weights are resident; remaining RAM is an expert cache. Routing is assumed uniform for the base estimate, so cached fraction ≈ cached expert bytes / assigned expert bytes. Hot-skew could improve this; sequential-layer effects could worsen it.
- **Compute:** dense 14B full model ≈ 28 GFLOPs/token; MoE active ≈ 3B params ≈ 6 GFLOPs/token (half-model shard ≈ 3 GFLOPs/token). Effective phone CPU throughput is device/build/quant dependent; 10/20/30 GFLOPS are used only as sensitivity assumptions, not measurements.

Model facts:

- **Qwen2.5-14B-Instruct Q4_K_M:** canonical GGUF is **8.99 GB** (8,988,110,976 bytes; 8.37 GiB) ([bartowski GGUF](https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/blob/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf)); 48 layers, 8 KV heads, hidden 5120, intermediate 13824 ([config](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/raw/main/config.json)). KV cache at 2048 context is ~384 MiB at FP16.
- **Qwen3.5-35B-A3B Q3_K_M:** GGUF is **17.12 GB** (17,117,951,808 bytes; 15.94 GiB) ([bartowski GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-35B-A3B-GGUF/blob/main/Qwen_Qwen3.5-35B-A3B-Q3_K_M.gguf)); 40 layers, 256 routed experts + 1 shared, top-8 routed + shared, hidden 2048, expert intermediate 512 ([model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B), [config](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)). Approximate decomposition at the file's average ~3.9 bits/param: routed experts ~32.2B params ≈ 15.75 GB (92%); common/non-routed ~2.8B params ≈ 1.37 GB; active routed experts ≈ 1.007B params ≈ **0.49 GB/token** for the full model. Actual per-tensor quant bits differ, so treat these as ±10–15% planning estimates.

> Local-file note: `/home/cursor/Qwen2.5-14B-Instruct-Q4_K_M.gguf` is 4,549,804,032 bytes, about half the canonical 8,988,110,976-byte file. The math below uses the canonical size. A partial/incorrect local file should not be used as a performance baseline.

### 4.2 Dense Qwen2.5-14B Q4_K_M

`streamed GB/token ≈ max(0, s × 8.99 − W)`. Values are **I/O-only ceilings** in tok/s at 0.9 / 1.8 / 2.5 GB/s; CPU compute and page-fault overhead reduce them.

| Phone layer share `s` | Assigned dense weights | W = 3 GiB: stream GB/token | W = 3 GiB ceiling (tok/s) | W = 4 GiB: stream GB/token | W = 4 GiB ceiling (tok/s) |
|---:|---:|---:|---:|---:|---:|
| 25% | 2.25 GB | 0 (fits) | RAM/compute-bound | 0 (fits) | RAM/compute-bound |
| 50% | 4.49 GB | 1.27 GB | 0.71 / 1.41 / 1.96 | 0.20 GB | 4.5 / 9.0 / 12.6 |
| 75% | 6.74 GB | 3.52 GB | 0.26 / 0.51 / 0.71 | 2.45 GB | 0.37 / 0.74 / 1.02 |
| 100% | 8.99 GB | 5.77 GB | 0.16 / 0.31 / 0.43 | 4.69 GB | 0.19 / 0.38 / 0.53 |

Interpretation:

- Ideally, keep a dense phone shard **at or below RAM** (e.g., ~25% of layers for a 3 GiB budget). Crossing the fit boundary creates a large, immediate per-token read cost.
- At 50% of layers with a 3 GiB budget, I/O alone caps generation near 1.4 tok/s at 1.8 GB/s; ~7B active parameters also need roughly 14 GFLOPs/token, so even at 10 GFLOPS the compute cost is ~1.4 s/token, pushing real speed well below 1 tok/s.
- Full-model storage streaming at 0.16–0.53 tok/s is not interactive and would likely also fail thermal/sustained-use expectations.

### 4.3 MoE Qwen3.5-35B-A3B Q3_K_M

For assigned layer share `s`, assigned routed experts ≈ `s × 15.75 GB`; assigned common weights ≈ `s × 1.37 GB`. With weight budget `W`, expert cache `C ≈ max(0, W − s×1.37)`. Active routed bytes per token ≈ `s × 0.49 GB × (1 − C / (s×15.75))` under uniform routing. Cold-prefill misses assume a full sweep of assigned experts minus cache.

| Phone layer share `s` | Assigned routed experts | W = 3 GiB: expert cache | W = 3 GiB: stream GB/token | W = 3 GiB I/O ceiling (tok/s) at 0.9/1.8/2.5 | W = 3 GiB cold-prefill miss | W = 4 GiB: stream GB/token | W = 4 GiB I/O ceiling |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% | 3.94 GB | 2.88 GB | 0.033 GB | 27 / 54 / 76 | 1.06 GB | 0 (fits, ~4.3 GB total) | fit |
| 50% | 7.88 GB | 2.54 GB | 0.167 GB | 5.4 / 10.8 / 15.0 | 5.34 GB | 0.133 GB | 6.8 / 13.5 / 18.8 |
| 75% | 11.81 GB | 2.19 GB | 0.300 GB | 3.0 / 6.0 / 8.3 | 9.62 GB | 0.267 GB | 3.4 / 6.7 / 9.4 |
| 100% | 15.75 GB | 1.85 GB | 0.434 GB | 2.1 / 4.1 / 5.8 | 13.90 GB | 0.401 GB | 2.2 / 4.5 / 6.2 |

Illustrative end-to-end sensitivity (sum of I/O and compute; real overlap may reduce this):

- Full model, W=3 GiB: at 1.8 GB/s and 20 effective GFLOPS, ~0.24 s I/O + ~0.30 s compute ≈ 0.54 s/token ≈ **1.8 tok/s**. At 0.9 GB/s and 10 GFLOPS: ~0.48 + 0.6 ≈ 1.08 s ≈ **0.9 tok/s**.
- 50% shard, W=3 GiB: at 1.8 GB/s and 20 GFLOPS, ~0.09 + 0.15 ≈ 0.24 s ≈ **4.1 tok/s**; at 0.9 GB/s and 10 GFLOPS, ~0.19 + 0.30 ≈ 0.49 s ≈ **2.0 tok/s**.
- These are **sensitivities, not forecasts**. Actual ARM CPU throughput for Q3_K dequant/GEMV, per-layer routing dependency, UFS random-read efficiency, and thermal throttling can move results substantially.

Key observations:

- Even a full-model MoE shard with a 3 GiB weight budget is far more suitable for storage backing than dense 14B: active routed bytes are ~0.49 GB/token instead of 5.8 GB/token. The full-model MoE I/O ceiling is ~2–6 tok/s across the bandwidth bands.
- Cold prefill is a major issue: a prompt that touches nearly all 256 experts per layer must sweep most of the assigned expert store. At 1.8 GB/s, cold prefill misses cost roughly 0.6 s (25% shard), 3.0 s (50%), 5.3 s (75%), or 7.7 s (100%) before compute. This hurts time-to-first-token; short prompts are not free.
- Caching helps modestly under uniform routing (e.g., 50% shard, W=3 GiB: ~32% of assigned expert bytes cached → ~0.167 GB/token vs ~0.246 GB without cache). Hot-expert skew may improve this; the real hit rate must be measured on CK prompts.
- Prefetch/double-buffering across layers is limited by routing dependency: layer `l+1`'s experts are unknown until layer `l`'s output exists. Within a layer, the 8 experts are known together after routing and can be read in parallel/overlapped with expert compute. Cross-layer prediction (Mixtral-offloading/MoE-Infinity) is a possible later optimization, not a first implementation.

### 4.4 Dense vs MoE and RPC networking

- **LAN/RPC transport is not the primary bottleneck.** For a layer-sharded model, RPC transfers activations per layer (small compared with weight reads). A 1 GbE / Wi-Fi LAN is unlikely to matter relative to 0.9–2.5 GB/s UFS and phone CPU. The real bottlenecks are worker-local storage and compute, plus the current RPC design forcing weights into worker RAM.
- **Dense 14B storage backing:** only potentially sensible for a small overflow beyond RAM (e.g., a shard that is just barely larger than the weight budget). The right operational response is to reduce assigned layers until the shard fits, not to stream it.
- **MoE 35B-A3B storage backing:** technically the more plausible target because only ~3% of routed experts activate per token. It is still unlikely to be fast, and prefill/TTFT requires attention. It is a capacity-extension mechanism, not a way to make phones fast.

## 5. Reuse and license constraints

| Project / artifact | License / availability | What is reusable | Constraints / missing work |
|---|---|---|---|
| **llama.cpp** (b13501+) | MIT ([LICENSE](https://github.com/ggml-org/llama.cpp/blob/b13501/LICENSE)) | Native `qwen35moe`, `--load-mode`, MoE offload flags, MoE cache + direct-I/O reader (Linux/Windows/iOS), Android/iOS builds | Stock RPC cannot bind worker-local files. Need custom RPC/buffer/loader work for storage-backed workers. Verify actual binary version before relying on `--moe-cache-*`. |
| **llama.cpp RPC** | MIT, same repo | Device discovery, layer split, activation transport, worker capability probes | Weights are coordinator-loaded and RAM-resident on workers; `-c` is only a load-time cache. |
| **PowerInfer-2** | Paper only; CC BY 4.0. No public v2 source found; [issue #194](https://github.com/Tiiny-AI/PowerInfer/issues/194) open | Architecture and evaluation lessons: neuron clusters, multi-region cache, UFS-aware loading, I/O pipeline | Cannot reuse code. Requires sparse model, rooted Android, Qualcomm NPU; not stock Qwen. |
| **PowerInfer v1 / SmallThinker** | MIT ([LICENSE](https://github.com/Tiiny-AI/PowerInfer/blob/main/LICENSE)) | Expert bundle file, LRU expert cache, `io_uring` async reads, pipeline/prefetch structure, Android NDK notes | Custom sparse ReLU models and Q4_0; custom conversion/removal of MoE weights; Termux/liburing/root caveats; not GGUF-standard/RPC. |
| **Apple LLM in a Flash** | Paper; no official code found; CC BY-SA 4.0 | Predictor + sliding-window cache + row-column bundling + cost-model ideas | Needs ReLU-like sparsity and trained predictors; no phone implementation; not dense 14B. |
| **FlexGen** | Apache-2.0 ([LICENSE](https://github.com/FMInference/FlexGen/blob/main/LICENSE)) | Tiered memory placement, LP cost model, block/zig-zag schedule, 4-bit weight/KV compression ideas | Throughput/large-batch oriented; OPT/PyTorch/CUDA; poor for single-token latency; no selective expert loading. |
| **DeepSpeed / ZeRO-Inference** | Apache-2.0 ([LICENSE](https://github.com/deepspeedai/DeepSpeed/blob/master/LICENSE)) | Layer-ahead prefetch/double-buffering, CPU/NVMe offload accounting, DeepNVMe tuning ideas | CUDA/ROCm + Linux NVMe; no mobile/ARM CPU-only runtime; large-batch throughput focus. |
| **Mixtral offloading** | MIT ([LICENSE](https://github.com/dvmazur/mixtral-offloading/blob/master/LICENSE)) | Per-layer LRU cache, speculative next-layer expert loading, mixed quantization layout | PyTorch/CUDA; experts in CPU RAM; not GGML/RPC/mobile. |
| **MoE-Infinity** | Apache-2.0 ([LICENSE](https://github.com/EfficientMoE/MoE-Infinity/blob/main/LICENSE)) | Activation-aware eviction/prefetch policies, offline cache simulator, host/SSD offload design | Linux/CUDA serving; single-server; not mobile/RPC. |
| **Fiddler** | Apache-2.0 ([LICENSE](https://github.com/efeslab/fiddler/blob/main/LICENSE)) | CPU execution of missed experts to avoid weight transfer; placement heuristics | Experts in CPU RAM; GPU+CPU server focus; no storage streaming or mobile runtime. |
| **KTransformers** | Apache-2.0 ([repo](https://github.com/kvcache-ai/ktransformers)) | CPU-optimized MoE kernels, hybrid scheduling, expert deferral ideas | x86 AVX/AMX server focus; not phone ARM or GGUF/RPC. |
| **Qwen2.5-14B / Qwen3.5-35B-A3B models** | Apache-2.0 (model cards) | Target models; Qwen3.5 MoE architecture is supported by llama.cpp `qwen35moe` | Model licensing is separate from runtime licensing; verify quant file hashes/completeness. |

## 6. Go/no-go recommendations

1. **No-go: storage-backed phone layers in the current RPC serving path.** Do not add storage-backed phone members to serving profiles. The present RPC backend cannot use phone-local model files, and assigning a shard larger than RAM would simply thrash page cache or fail allocation. Keep mobile membership limited to RAM-resident shards with verified placement, thermal, and recovery evidence.
2. **No-go: dense Qwen2.5-14B Q4_K_M as a storage-streamed few-GB phone worker.** The per-token traffic is too high; full-model streaming is sub-1 tok/s and even half-model shards are near or below 1 tok/s once compute is included. Use dense 14B only for shards that fit in RAM (roughly a quarter of the model at a 3 GiB weight budget), or reduce model size/quantization.
3. **Conditional go: native (non-RPC) llama.cpp measurement pilot on one phone.** Before any RPC changes, run a local llama.cpp **b13501+** on an Android or iOS device with Qwen3.5-35B-A3B Q3_K_M (or a smaller test model if memory/load time is prohibitive), `--moe-cache-mib` sized to a few GB or less, and default mmap vs direct-I/O. Record:
   - actual UFS sequential/random throughput and thermal behavior;
   - load success and peak RSS/jetsam;
   - decode tok/s, prefill tok/s/TTFT, cache hit rate, first/last 10-minute drift;
   - default vs direct-I/O (`LLAMA_MOE_CACHE_DIRECT_IO=1` or equivalent) and `--load-mode` behavior;
   - correctness/short chat output.
   This is the cheapest way to get device-specific evidence. It does not change CK production.
4. **Conditional go for a later prototype: custom worker-local storage buffer / pipeline shard.** Only if the native pilot shows acceptable speed and prefill latency on the target phones. Start with a separate fork/worktree and a narrow proof: one phone loads a local layer shard, coordinator sends activations, no weights cross the LAN during decode. Gate on:
   - 30-minute sustained generation without OOM/thermal collapse;
   - no weight transfer during decode (verify RPC traffic);
   - stable output and observable cache hit/miss accounting;
   - fail-closed behavior when storage is slow/unavailable.
5. **Dense overflow special case:** if a phone shard is only slightly larger than RAM, first try reducing attached layers or using a smaller context/quantization. Storage streaming of a dense overflow is a last resort and should not be promoted without device evidence.
6. **iOS:** treat local storage-backed MoE as a measurement target, not a production worker. iOS RPC is unavailable in CK, background execution and jetsam limit sustained work, and entitlements/thermal behavior need explicit qualification. The upstream `F_NOCACHE` MoE results are encouraging but are not evidence for CK's iPhones or RPC path.

## 7. Bottom line

The literature agrees on the central mechanism: **storage-backed inference works when only a small, predictable subset of weights is needed per token and reads are large/parallel enough to approach sequential flash bandwidth.** PowerInfer-2 and Apple rely on activation sparsity plus fine-grained caches/predictors; FlexGen and ZeRO-Inference rely on large batches to amortize layer streaming. None of them makes dense 14B weights cheap on a few-GB phone.

For CK's two candidate models, the MoE Qwen3.5-35B-A3B is the only credible storage-backed phone target because routing reduces per-token weight traffic by roughly an order of magnitude. Even then, the practical path is: **(a)** measure native llama.cpp MoE direct-I/O on the actual phones first, **(b)** if promising, build a custom worker-local storage/expert cache path in a fork, and **(c)** keep dense Qwen2.5-14B limited to RAM-resident layer shards.
