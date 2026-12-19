# Track 3 — Android/iPhone hardware capability and benchmark feasibility for storage-backed inference

- **Status:** read-only feasibility discovery + proposed experiment design. **No phone benchmarks, installs, root, OS changes, swap/RAM Plus changes, cluster restarts, model loads, or RPC handshakes were performed.**
- **Discovery window:** 2026-12-19 13:54–13:59 UTC.
- **Host:** `andruserver` (`192.168.1.14`, Tailscale `100.119.147.60`), Linux x86_64.
- **Production context:** existing `stories15M` coordinator on `127.0.0.1:8080` (PID 105298) and dashboard on `https://127.0.0.1:8787` were left untouched. Only `GET /api/state`, `ss`, `ps`, `lsusb`, and short TCP connect probes were used.

## 1. Executive verdict

**Direct device experimentation from this host is blocked.** The host has no `adb`, `fastboot`, `idevice*`, or `iproxy` tooling and no phone attached over USB. All three phones are reachable only as network endpoints:

- **Galaxy S10** and **Galaxy S23** expose the PrivateLM `_privatelm._tcp` mDNS/NSD service and TCP/50052 (ggml RPC) only. TCP/22 (SSH), TCP/5555 (ADB), and common HTTP status ports were closed/refused during the probe window.
- **iPhone 15** exposes TCP/50052 (RPC) and TCP/62078 at probe time, but no mDNS/NSD record, no RAM/bandwidth telemetry, and no shell/SSH/ADB port. The dashboard's worker health for it fluctuated between handshake failure, unreachable, and absent.
- **No live storage, thermal, CPU-core, ABI, or total-RAM telemetry exists in the phone advertisement or dashboard.** `ram` and `bw` in the TXT record are Android `ActivityManager.MemoryInfo.availMem` and a 64 MiB **RAM** read benchmark respectively; `bw` is **not** storage bandwidth.
- **The current phone RPC worker cannot answer the storage-backed-inference question.** The Android worker starts a ggml RPC server with the **CPU backend only** and receives tensors from a coordinator; the model file stays on the coordinator. Storage-backed local inference must be exercised by a separate on-device local-inference harness (or a dedicated test build using the existing local llama.cpp path), not by the existing RPC worker.
- **Feasibility is therefore unproven, not disproven.** Public model specs suggest all three devices have less physical RAM than the catalogued 8.37 GiB Qwen2.5-14B Q4_K_M model, so a storage-backed/mmap test is technically meaningful. However, storage capacity/free space, sustained read bandwidth, thermal behavior, OOM survival, and tok/s cannot be established from the host.

## 2. Verified facts (observed, not inferred)

### 2.1 Host tooling and USB

| Check | Result |
|---|---|
| `which adb` / `fastboot` / `idevice_id` / `ideviceinfo` / `iproxy` | none installed |
| `lsusb` | hubs, Chicony webcam, Atheros Bluetooth; **no phone** |
| `/dev/bus/usb` | only hub/webcam/Bluetooth USB devices |
| Available helpers | `ssh`, `curl`, `jq`, `lsusb`, `tailscale`; no `avahi-browse`, `dns-sd`, `nmap` |
| Host CPU | x86_64, Intel i5-4200H, 4 logical CPUs (2 cores × 2 threads) |
| Host RAM | 16,652,283,904 B total (~15.5 GiB); ~15.0 GB available at check |
| Host root disk | 1,966,736,678,912 B total (~1.79 TiB), ~1.67 TiB free on `/dev/sda2`; separate unmounted NVMe listed |
| Host swap | 4 GiB configured on host; **not touched and not to be used for phone experiments** |

### 2.2 Phone network reachability (TCP connect only, 0.5–0.8 s timeout)

| Device | LAN IP | Tailscale IP | TCP/50052 (RPC) | TCP/22 (SSH) | TCP/5555 (ADB) | TCP/62078 | TCP/8080, 8000 | Dashboard worker state during window |
|---|---|---|---|---|---|---|---|---|
| Galaxy S10 (`SM-G973F`) | `192.168.1.17` | `100.64.110.84` | open (2.6 ms, repeated) | refused | refused | refused | refused | `HANDSHAKE_FAILED` — “port open but --list-devices failed”; machine marked online/worker up |
| Galaxy S23 (`SM-S911B`) | `192.168.1.16` | `100.87.95.74` | open (3.2 ms, repeated) | refused | refused | refused | refused | `HANDSHAKE_FAILED` — “port open but --list-devices failed”; machine marked online/worker up |
| iPhone 15 | `192.168.1.8` | `100.94.144.119` | open (4 ms, repeated) | refused | refused | **open** | refused | fluctuated: `HANDSHAKE_FAILED`, then `OFFLINE` (“TCP unreachable”); absent from final worker rows; machine summary still online/worker down |
| Windows desktop (context only) | `192.168.1.3` | `100.96.224.9` | timed out from this host | — | — | — | — | dashboard lists it active; **not probed further** |

Notes:

- TCP accept proves a listener only; it is **not** evidence of process identity, RPC handshake, shell access, or storage capability.
- Port 62078 on the iPhone accepted a connection. It was **not exercised** and is not treated as shell/SSH/ADB access.
- `tailscale status --json` showed S10, S23, iPhone, and desktop online; the iPhone peer hostname is `localhost` and OS is `iOS`.
- Dashboard `/api/state` at 13:59:29 UTC had `snapshot_age_ms` ~9.1 s, `telemetry.stale=true`, and `refresh_in_progress=true`; worker-state rows are therefore not a stable health oracle.

### 2.3 mDNS / NSD and QR data

Live `_privatelm._tcp.local` records collected by the dashboard:

| Device | Service instance | Host | Port | TXT keys (verbatim values) |
|---|---|---|---|---|
| Galaxy S10 | `PrivateLM SM-G973F._privatelm._tcp.local` | `Android.local` | 50052 | `v=rpc7`, `model=SM-G973F`, `ram=4561`, `bw=20.0`, `id=7070f4ba-1bae-48a2-9668-05003cc22d35` |
| Galaxy S23 | `PrivateLM SM-S911B._privatelm._tcp.local` | `Android_GIOU20FH.local` | 50052 | `v=rpc7`, `model=SM-S911B`, `ram=3566`, `bw=31.9`, `id=57560696-1bab-494f-88e3-aa51116853f6` |
| iPhone 15 | **no live mDNS row** | — | — | — |

- Neither Android TXT record contains `total`, storage capacity/free, CPU/ABI, thermal, battery, or throttling state. The current source sets an optional `total` TXT attribute, so the missing live `total` suggests the running app build differs from source (or the attribute is not exposed); do not assume source behavior matches the deployed build.
- **QR contents were not available in the dashboard/repo.** Source code constructs worker QR data on the phone as:
  `privatelm://worker?host=<wifi-ip>&port=50052&name=<device>&ram=<MiB>&bw=<GB/s>&id=<uuid>`
  The QR therefore duplicates NSD/worker metadata and provides no shell or storage telemetry.
- Worker status file (`filesDir/cluster_worker_status.json`, app-private) contains per source: `state`, `ramMb`, `totalRamMb`, `bandwidth`, `heldMb`, `throttled`, `peer`, optional `error`. It is not exposed over HTTP/NSD and cannot be read from this host without app/ADB/root access. No HTTP status endpoint was found on the probed ports (8080/8000) or in the source/dashboard.

### 2.4 What the current phone worker actually does (source inspection)

- **Android worker** (`ClusterWorkerService.kt` / `ClusterChannel.kt` / `jni_wrapper.cpp`):
  - Advertises the TXT keys above over NSD; `ramMb` comes from `ActivityManager.MemoryInfo.availMem`; `bw` comes from `nativeMemBandwidth`, a 64 MiB RAM buffer read (4 passes) — **memory bandwidth, not storage**.
  - `nativeServe` starts `ggml_backend_rpc_start_server` with `&cpu` only (`libggml-cpu-android_*` plus RPC backend). The cache directory is `filesDir/cluster_cache` for RPC working data. It does **not** load a local model file in worker mode.
  - Source manifest/permissions include foreground-service/network/storage-related permissions, but none of that exposes an ADB shell or a remote file API.
- **iOS worker** (`ClusterChannel.swift` / `LlamaClusterWorker.mm`):
  - Publishes `_privatelm._tcp` via Bonjour with `ram` = `min(os_proc_available_memory(), Metal recommendedMaxWorkingSetSize)`, `total` = `ProcessInfo.physicalMemory`, `bw` = memory bandwidth, `model`, `v`, `id`; starts `ggml_backend_rpc_start_server` using Metal GPU if present (CPU fallback); keeps screen idle timer disabled while running.
  - Live iPhone did not advertise, so these source-defined values are **not** observed live facts.
- **Android local llama.cpp path** (`jni_wrapper.cpp`):
  - `llama_model_default_params()` sets `load_mode = LLAMA_LOAD_MODE_AUTO` (resolves to mmap when supported). With `n_gpu_layers == 0`, the current code passes an empty device list to force CPU-only; otherwise it uses local GPU/cluster devices.
  - Model files are stored under the app documents directory `.../models/` (`download_native.dart`). There is **no storage bandwidth, page-fault, RSS/PSS, thermal, or benchmark report exporter** in the current UI/API.
  - App native build includes `arm64-v8a` and `armeabi-v7a` CPU variants; actual device ABI is not advertised.
- **iOS local llama.cpp wrapper** (`LlamaIosWrapper.mm`): uses `llama_model_default_params()` and `n_gpu_layers`; default path is Metal GPU-capable. A CPU-only storage test would need an explicit test-only CPU configuration, not the existing RPC worker.

### 2.5 Discovered hardware capability (live facts vs unknowns)

| Device | Model / OS (verified) | RAM available (verified) | RAM total | CPU arch / cores | Internal storage total / free | Thermal (verified) |
|---|---|---|---|---|---|---|
| Galaxy S10 | `SM-G973F`, Android | **4,561 MiB** (`ram=4561`; dashboard `ram_free=4,782,555,136 B`) | **unknown** (null; TXT omits `total`) | **unknown** (not advertised) | **unknown** (not advertised; dashboard null) | **unknown** (no data source exposed) |
| Galaxy S23 | `SM-S911B`, Android | **3,566 MiB** (`ram=3566`; dashboard `ram_free=3,739,222,016 B`) | **unknown** | **unknown** | **unknown** | **unknown** |
| iPhone 15 | iOS (dashboard/docs; no live mDNS model ID) | **unknown** (`ram_free=null`, no mDNS) | **unknown** | **unknown** | **unknown** | **unknown** |

**Model-name public-spec context only — not verified on these devices and must not be used as measured capacity:**

| Device | Public model family hint | RAM / storage variant hint (unverified) |
|---|---|---|
| SM-G973F (Galaxy S10) | Exynos 9820, 8 logical cores (2 prime + 2 performance + 4 efficiency), ARM64 | 8 GB RAM; 128/512 GB UFS 2.1 class; actual SKU/free unknown |
| SM-S911B (Galaxy S23) | Snapdragon 8 Gen 2, 8 logical cores (1 prime + 4 performance + 3 efficiency), ARM64 | 8 GB RAM; 128/256/512 GB UFS class; actual SKU/free unknown |
| iPhone 15 | Apple A16 Bionic, 6-core CPU (2 performance + 4 efficiency), ARM64 | 6 GB RAM; 128/256/512 GB NVMe; actual SKU/free unknown |

These hints only explain why the 8.37 GiB Qwen2.5-14B Q4_K_M model is expected to exceed physical RAM. Actual `totalMem`, free storage, ABI, core topology, and thermal behavior must be measured inside the app before scheduling anything.

### 2.6 Historical/saved configuration evidence (not live)

- Current live dashboard exposes no phone thermal, storage, cores, or total RAM.
- `tools/s23_cluster_lockdown.json` is a **saved snapshot dated 2026-12-16**, not a live reading. It records S23 settings including `global.ram_expand_size=0`, `global.low_power=0`, `global.protect_battery=0`, `global.wifi_power_save=0`, `global.stay_on_while_plugged_in=15`, and `global.adb_enabled=1`, plus `com.orailnoor.privatelm` in `batteryUnrestricted`. **None of this is verified current**, and the host must not change these settings.
- `docs/LAN_MIGRATION_STATUS_2026-12-18.md` reported S10 and S23 individually answering LAN RPC probes on that date. Live dashboard state on 2026-12-19 reports `HANDSHAKE_FAILED`; the cause was not investigated to avoid disturbing the workers.

## 3. What cannot be measured without ADB/root/app changes

| Measurement | Why unavailable now | Safe way to obtain it |
|---|---|---|
| CPU architecture/ABI, core count, allowed fast cores, max frequencies | Not in TXT/QR/dashboard; `/proc` and `Build` are device-local | Read inside test app (`Build.SUPPORTED_ABIS`, `/proc/self/status`, `/proc/cpuinfo`, cpufreq files) |
| Physical RAM total, available RAM over time | Only Android `availMem` is advertised at start, no total; iPhone absent | `ActivityManager.MemoryInfo.totalMem/availMem`; iOS `ProcessInfo.physicalMemory`, `os_proc_available_memory()` |
| Internal storage total/free, filesystem, storage class | Not advertised; dashboard fields null | `StatFs`/`StorageManager` on models dir; iOS `URLResourceValues`/`statfs`; do not infer controller class without evidence |
| Sustained sequential/random read bandwidth, IOPS/latency | No storage benchmark in app; host cannot reach device filesystem | Test app using read-only `pread`/`mmap` on an existing model file; storage read counters |
| RSS/PSS, peak memory, page faults, storage bytes read | No remote telemetry/status endpoint | `/proc/self/status`, `/proc/self/smaps_rollup`, `Debug.MemoryInfo`, `/proc/self/io`, `getrusage`; iOS `task_vm_info`, `getrusage`/`rusage_info` |
| Live SoC/board temperature, thermal throttling, battery temp/charging | No exposed field; Android `throttled` is app-private; iOS not advertised | `PowerManager`/`ThermalManager`, battery APIs, readable sysfs if permitted; iOS `ProcessInfo.thermalState` and battery APIs |
| Swap / RAM Plus / zram state | Not remote-readable; saved S23 config is stale | Inside app read `/proc/meminfo` `SwapTotal/SwapFree`, `/proc/swaps`, `/proc/vmstat` pswpin/pswpout, platform settings if readable; record unknown if denied |
| root/ADB/debug shell | No ADB/SSH/listener besides RPC; production app is not a debug shell | Only separate debuggable test build installed by operator via ADB/USB or Xcode; no root or `su` |

## 4. Experimental validation blockers

1. **Access blocker:** no phone USB connection or ADB/iOS tooling on this host; no SSH/ADB listener on any phone; no HTTP status endpoint. Only unauthenticated RPC and (for Android) NSD/QR are exposed.
2. **Instrumentation blocker:** no on-device storage/thermal/memory/page-fault benchmark harness or report export exists. Existing `mb`/`bw` numbers are not storage measurements.
3. **Storage safety blocker:** free capacity is unknown on every phone. Staging a 9–17 GB GGUF is a large one-time flash write and could exhaust storage or trigger OS cleanup; it must not be attempted blindly.
4. **Model/worker architecture blocker:** existing RPC workers do not load a model file; storage-backed inference requires local model execution (Android CPU test build; iOS CPU-only test harness, because current iOS defaults to Metal).
5. **Device availability blocker:** iPhone RPC reachability is intermittent and no mDNS telemetry appears; S10/S23 currently fail dashboard RPC handshake. Any benchmark must tolerate devices disappearing without interpreting absence as a valid result.
6. **Thermal/safety blocker:** no verified temperature limits for these specific units; vendor thermal throttling thresholds are unknown. The on-device harness needs an operator-configured hard limit and abort behavior.
7. **Production isolation blocker:** the host is actively serving an inference coordinator and dashboard. Heavy tests, RPC probes, restarts, or model loads on the same host/network during the active session are disallowed.

## 5. Proposed experiments (NOT executed)

### 5.1 Primary model and storage plan

- **Primary storage-backed model:** catalogued `Qwen2.5-14B-Instruct-Q4_K_M.gguf`, **8,988,110,976 bytes (8.37 GiB)**, already the project's reference model. If measured `totalMem` on a device is unexpectedly ≥ model size, use `Qwen3.5-35B-A3B-Q3_K_M.gguf` **17,117,951,808 bytes (15.94 GiB)** or another larger model rather than mislabeling a RAM-resident run as “larger than RAM.”
- **Do not copy models repeatedly.** Reuse an existing verified on-device GGUF if present. Otherwise stage exactly one model once during a maintenance window, after confirming free storage ≥ **model bytes + 2 GiB + 10% of total capacity**, and verify SHA-256 once. Record bytes written; no rewrite/trim/secure-erase loops.
- **Smoke validation first:** use a small model (e.g. `stories15M-q4_0.gguf`, ~19 MB) only to validate the harness, output correctness, and telemetry plumbing; it is not evidence for storage-backed inference.
- **No swap/RAM Plus:** do not enable, toggle, or use RAM Plus/zram/swap. Read and record `SwapTotal`, `/proc/swaps`, pswpin/pswpout, and platform RAM Plus setting if readable. If swap/RAM Plus is active or changes during a run, mark the run contaminated/inconclusive and do not attribute performance to storage.

### 5.2 Isolated harness design

Run on **dedicated test builds** (e.g. Android test flavor `com.orailnoor.privatelm.bench`, separate iOS bundle ID/signing) or dedicated test devices during an agreed maintenance window. The harness must:

- Run foreground with screen on, no RPC listener on 50052, no NSD/Bonjour advertisement, no connection to dashboard/coordinator, and no cluster discovery.
- Have no permissions beyond app-private file access and read-only system telemetry; **no root, no `su`, no system setting changes, no package disabling, no `drop_caches`, no mlock, no kernel changes**.
- Use local model execution through llama.cpp with **mmap pinned explicitly** (`LLAMA_LOAD_MODE_MMAP`, not `AUTO` fallback) and **CPU-only** device configuration for the primary test:
  - Android: `n_gpu_layers=0` with empty device list / CPU backend, as the current local path does; verify resolved log says `load_mode = mmap`.
  - iOS: build a test-only CPU backend configuration; if CPU-only is unavailable, label the result **Metal/GPU path**, not CPU, and do not mix it into Android CPU comparisons.
- Keep logs small (<10 MB total), write phase checkpoints/results as small JSON files, and export once; no continuous persistent logging to flash.

### 5.3 Phase A — capability and safety snapshot (inside app)

Record once at start and end:

- Device/model/build: `Build.MODEL`, `Build.DEVICE`, OS release/API, build fingerprint; iOS `utsname`/`hw.machine`, OS version; test app version; model filename/size/SHA-256.
- CPU: `Build.SUPPORTED_ABIS`; `/proc/cpuinfo` readable fields; `Cpus_allowed_list`; per-CPU max/current frequency if readable; online core count; `fastCoreCount` equivalent (iOS: `hw.ncpu`, `hw.perflevel0.physicalcpu`, `ProcessInfo.processorCount`/`activeProcessorCount`).
- Memory: `ActivityManager.MemoryInfo.totalMem`, `availMem`, `lowMemory`, `threshold`; process `VmRSS`, `VmHWM`; `/proc/meminfo`; `SwapTotal`, `SwapFree`; iOS `ProcessInfo.physicalMemory`, `os_proc_available_memory()`, `task_vm_info.phys_footprint`.
- Storage: `StatFs` on the model directory (`totalBytes`, `freeBytes`, `availableBytes`); iOS `URLResourceValues.volumeTotalCapacity`, `volumeAvailableCapacityForImportantUsage`, `volumeAvailableCapacity`; filesystem mount/type if readable; storage path.
- Thermal/battery: Android `PowerManager.currentThermalStatus`, `ThermalManager` if API 30+, battery level/charging/temperature; readable `/sys/class/thermal/thermal_zone*/temp` only if permitted; iOS `ProcessInfo.thermalState`, `UIDevice` battery level/state.
- Abort preconditions: model hash mismatch; free storage < model + 2 GiB; battery <50% and not charging; thermal not nominal; swap/RAM Plus active/unknown at a level that cannot be distinguished; app not foreground/screen-on.

### 5.4 Phase B — sustained sequential and random read

Use the verified model file (or an existing large file) opened read-only; no test-file writes needed.

**Sequential read:**
- Buffer 4 MiB aligned; open `O_RDONLY`; use `pread` loop over the whole file.
- Before each cold pass call `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` on the harness's own fd (non-root; may be ignored by the filesystem — verify with counters).
- Run 3 full-file cold passes; then a sustained read loop for **5 minutes** (or 30 full-file passes, whichever is longer), recording per-10 s throughput.
- Record elapsed monotonic time, bytes, `rchar`, `/proc/self/io read_bytes`, `getrusage` minflt/majflt, RSS/PSS, thermal/battery.

**Random read:**
- Test 4 KiB (page-sized) and 64 KiB reads at aligned offsets over the whole file; uniform random offsets from a fixed deterministic seed, shuffled full-file sweeps so repeated sweeps do not repeatedly hit the same hot pages.
- Queue depths **QD1** and **QD4** (add QD8 only if stable): thread pool issuing `pread`; record every latency, p50/p95/p99, IOPS, MB/s, total time, storage counters.
- Duration 60 s per cell, then a 5-minute sustained QD1 or QD4 run if the cells are healthy.
- Try `O_DIRECT` only as an optional tagged variant if the filesystem accepts aligned I/O; if `EINVAL`/not supported, record unsupported and keep buffered+fadvise as primary. Do not remount or root to force it.

**Caching interpretation:** report `read_bytes` (media read) alongside `rchar` (logical reads) and major faults. If `rchar` is much larger than `read_bytes` and faults are near zero, the test was cache-dominated; label it accordingly rather than presenting it as storage speed. Do not use a global `drop_caches` (requires root and would disturb the device/OS).

### 5.5 Phase C — mmap local CPU inference, model larger than RAM

1. **Load:** open model file; confirm `model_bytes > totalMem` using the in-app measured total RAM. Load via llama.cpp with `load_mode=MMAP`, CPU-only, no mlock, context 1024 (fall back to 512 only if KV/OOM requires; record exact value), batch 128, ubatch 64, threads = measured fast-core count (record; do not vary threads across primary comparisons), one sequence. Log resolved load mode, device list, model tensors, load time, bytes read, peak RSS/PSS, faults, and whether the process survives load.
2. **Cold/warm control:** before a cold trial call `posix_fadvise(modelFd, 0, 0, POSIX_FADV_DONTNEED)`; do not call it for the warm control. Run both and label them separately. The model exceeds RAM, but recent tensors/pages and shared page cache can still be hot, so never treat a warm run as cold storage evidence.
3. **Short trials:** one warmup generation (16 tokens, discarded), then 5 measured trials of 64 generated tokens each with KV reset, fixed 32-token prompt, temperature 0, fixed seed, and argmax. Rotate prompt text between trials so prefix caching does not bypass prefill; alternatively clear KV state before every trial and record that fact. Measure TTFT (monotonic timestamp of first token) separately from decode time.
4. **Sustained run:** 30 minutes continuous back-to-back 64-token generations (no intentional sleeps) with rotated prompts/KV clear, capturing 1 s telemetry throughout. Stop immediately on Android thermal status `SEVERE` or worse, iOS `.serious`/`.critical`, operator temperature limit, battery <15% not charging, critically low storage, memory-pressure trim, or process death. Record early-stop reason.
5. **Memory sampling:** a sampler thread every 100–1000 ms records `VmRSS`, `VmHWM`, `Pss`/`Pss_Anon`/`Pss_File` from `/proc/self/smaps_rollup` (fallback `Debug.MemoryInfo`/`ActivityManager`), plus `os_proc_available_memory()`/`phys_footprint` on iOS. Peak values must be sampled during the run; end-of-run snapshots alone are insufficient.
6. **Faults/storage:** record cumulative `getrusage` minflt/majflt and `/proc/self/io` `rchar`/`read_bytes` at start/end of load, each trial, and each sustained window. During decode, compute storage bytes read per generated token. Treat unavailable counters as **inconclusive**, not zero.

**Metrics:** decode tok/s (generated tokens minus prefill / decode interval), wall tok/s (all time including prefill), TTFT, peak RSS, peak PSS, minflt/majflt per phase and per token, storage bytes read per token, thermal status/battery temp over time, first-10-min vs last-10-min median decode and p95 latency, count of invalid/truncated outputs, process deaths/restarts. On iOS, use `task_vm_info`, `getrusage`, and `rusage_info_v4` disk-I/O counters only if actually exposed; otherwise mark storage bytes/fault interpretation unavailable.

### 5.6 ADB commands (operator workstation only — **not this host**)

These are read-only inspection plus installation of a **separate debuggable test package**, never the production app. No `adb root`, `su`, `settings put`, `pm disable`, `setprop`, `drop_caches`, or system changes.

```sh
# Read-only preflight
adb devices -l
adb shell getprop ro.product.model
adb shell getprop ro.product.cpu.abilist
adb shell getprop ro.build.version.release
adb shell df -h /data
adb shell cat /proc/meminfo | head -20
adb shell cat /proc/swaps 2>&1 | head
adb shell dumpsys battery
adb shell dumpsys thermalservice | head -80

# Separate test build only (manually approved maintenance window)
adb install -r /path/to/privatelm-bench-debug.apk
adb shell am instrument -w -e model_path /data/user/0/com.orailnoor.privatelm.bench/files/models/model.gguf \
  -e ctx 1024 -e threads 4 \
  com.orailnoor.privatelm.bench.test/androidx.test.runner.AndroidJUnitRunner

# Pull tiny JSON report (debug test package only; no root)
adb exec-out run-as com.orailnoor.privatelm.bench cat files/bench-result.json > s10-bench-result.json
# If the test app writes its own external files directory:
adb pull /sdcard/Android/data/com.orailnoor.privatelm.bench/files/bench/result.json ./s10-bench-result.json
```

`dumpsys` output is supplemental only; the authoritative measurements must come from the test app's own process counters and timestamps. Do not try to read production `com.orailnoor.privatelm` private files via `run-as`; a release app is not debuggable.

### 5.7 On-device harness pseudocode

```text
# Common telemetry sample
Snap(ts, rchar, read_bytes, minflt, majflt, rss_kb, pss_kb,
     pss_anon_kb, pss_file_kb, swap_in_pages, swap_out_pages,
     thermal_status, battery_temp_c, battery_pct, charging)

# Sequential read (own read-only fd; no root)
for round in 1..3:
    fadvise(fd, 0, 0, DONTNEED)
    before = snap()
    t0 = monotonic()
    off = 0
    while off < file_size:
        n = pread(fd, buf_4MiB, off)       # handle short reads
        off += n
    t1 = monotonic()
    after = snap()
    record(round, bytes=file_size, seconds=t1-t0,
           gbps=file_size/(t1-t0)/1e9,
           delta_read_bytes=after.read_bytes-before.read_bytes,
           delta_rchar=after.rchar-before.rchar,
           delta_majflt=after.majflt-before.majflt)

# Sustained sequential: repeat above until elapsed >= 5 min;
# emit 10-second samples and thermal/battery state.

# Random read (QD1 / QD4, 4 KiB and 64 KiB)
offsets = deterministic_shuffled_offsets(file_size, read_size, seed=0xC0FFEE)
for qd in [1, 4]:
    before = snap(); t0 = monotonic()
    workers = thread_pool(qd)
    for each pread(read_size, offsets.next()) record latency
    after = snap()
    record(io_size, qd, iops, mbps, p50/p95/p99, counters, thermal)

# Local mmap CPU inference
params = llama_model_default_params()
params.load_mode = MMAP                  # explicit; never AUTO/MLOCK
params.n_gpu_layers = 0                 # CPU-only test configuration
model = load_model(model_path, params)
assert log_confirms("load_mode = mmap" and CPU-only device list)
assert model_file_size > measured_total_ram

fadvise(model_fd, 0, 0, DONTNEED)
before_load = snap(); t0 = monotonic()
ctx = create_context(model, n_ctx=1024, n_batch=128, n_ubatch=64,
                     n_threads=fast_cores)
load_s = monotonic() - t0
after_load = snap(); record_load(load_s, counters, peaks)

generate(prompt_warmup, max_tokens=16)  # discard

for trial in 1..5:
    if trial is cold: fadvise(model_fd, 0, 0, DONTNEED)
    reset_kv_cache(ctx)
    before = snap(); t0 = monotonic()
    first_token_ts = none
    tokens = generate(prompt[trial % len(prompts)], max_tokens=64,
                      temp=0, seed=42, on_first=lambda: first_token_ts = monotonic())
    t1 = monotonic()
    after = snap()
    record(trial, ttft=first_token_ts-t0, decode_tok_s=..., wall_tok_s=...,
           peak_rss=..., peak_pss=..., deltas(before, after), thermal, battery,
           output_valid=tokens.count==64)

# Sustained 30 min: loop short generations with rotated prompts / KV reset;
# sampler every 1 s; abort on thermal SEVERE / battery <15% unplugged /
# free storage <2 GiB / critical memory trim / operator temperature limit.
# Save small JSON checkpoints after each phase and a final result once.
```

iOS uses the same phases with `open/pread/mmap` and `URLResourceValues`/`statfs`, `task_vm_info`, `os_proc_available_memory`, `getrusage` and `ProcessInfo.thermalState`; no shell or root path exists. If iOS CPU-only execution cannot be configured, mark CPU storage inference blocked and report any Metal run separately.

## 6. Proposed pass/fail criteria (proposed gates — not measured)

An operator must confirm thresholds and especially the thermal limit for their devices. Default proposal: abort at Android `thermalStatus >= SEVERE (3)` or iOS `thermalState` `.serious`/`.critical`, and at battery temperature **43°C** (adjust upward only with explicit operator approval; never bypass vendor shutdown).

| Gate | PASS | FAIL / INCONCLUSIVE |
|---|---|---|
| Isolation and safety | Dedicated test build/device in maintenance window; no RPC/NSD connection; cluster PID/model/placement unchanged before/after; no root/OS/swap/RAM Plus changes | Any cluster impact, phone modification, root use, or swap/RAM Plus use → **FAIL** |
| Model/storage precondition | Model hash and size verified; measured `totalMem < model_bytes`; free storage after staging ≥ model + 2 GiB and ≥10% of total; swap/RAM Plus inactive | Insufficient space, unknown capacity, hash mismatch, or swap active → **BLOCKED/INCONCLUSIVE** |
| Measurement validity | Sequential 3 cold passes CV ≤10%; storage `read_bytes`/fault counters present; cold runs show real media reads; peak RSS/PSS and thermal sampled; all 5 trials and outputs complete | Missing counters, cache-dominated cold run, process death with missing data, or <5 trials → **INCONCLUSIVE** (process death/OOM → **FAIL**) |
| Sustained read stability | 5-minute sequential throughput degradation ≤15% from first to last minute; random p50/p95/p99 and IOPS reported with QD; no thermal abort | Severe thermal abort or throughput collapse >15% → **FAIL**; missing valid cells → **INCONCLUSIVE** |
| Sustained inference stability | 30-minute run completes without OOM/kill/thermal abort; last-10-min median decode ≥90% of first-10-min median (10–15% decline = review/inconclusive); peak PSS does not grow unboundedly after warmup; zero/negligible swap growth | Abort/OOM → **FAIL**; 10–15% decline or noisy incomplete window → **INCONCLUSIVE**; >15% decline → **FAIL** |
| Storage feasibility for target | Measured sustained sequential bandwidth ≥ `bytes_read_per_token × target_tok_s / 0.8` (80% efficiency margin), using actual read counters during inference | Storage bandwidth below requirement → **FAIL (storage-bound)**; counters unavailable → **INCONCLUSIVE** |
| Interactive feasibility target | Sustained median decode **≥ 1.0 tok/s** (proposed configurable target; existing 14B project baseline was ~1.5 tok/s decode — median 1.577 in `audit_current/stage_a_plus_sustained_20261217-131136_dc41bb45.md`, not mobile data); TTFT reported; outputs valid | 0.2–1.0 tok/s stable → **stable capacity-only / not interactive**; <0.2 tok/s → **FAIL for interactive use**; invalid outputs → **FAIL** |
| Correctness | All measured outputs non-empty, complete 64 tokens, deterministic repeat matches on the same device (temp 0/argmax), no corrupt bytes | Any invalid/truncated/garbage output → **FAIL** |

A single result must additionally report measured test conditions: model SHA-256, context/batch/threads, foreground/screen-on state, battery/charging, starting/ending temperatures and thermal status, starting/ending free storage, and any cache effects. No result may be promoted to `device_profiles.py` or scheduling without raw telemetry and reproducible JSON.

## 7. Flash-wear, caching, and stability confounders

- **Flash wear:** read-only benchmarks do not significantly wear NAND. The largest writes are one-time model staging (8.99–17.12 GB), OS background writes, and logs. Never repeat model copies, expand swap, or store per-trial files; keep result JSON small and delete only harness-owned temp data after export. Avoid write benchmarks; if a read file is necessary, stage once and reuse.
- **Page cache:** OS page cache can serve reads without media access; a model larger than RAM makes full residency impossible but still leaves hot layers/pages cached. Use `read_bytes` vs `rchar`, major faults, cold (fadvise) vs warm controls, and storage read bytes per token; do not infer storage speed from a cache-hit run.
- **Unified memory / GPU:** Android/iOS share RAM between CPU/GPU/page cache and OS. Primary test is CPU-only to avoid GPU working-set/Metal effects. If GPU is tested, label it separately.
- **Compression/FS behavior:** Android f2fs/ext4 compression or inline data, filesystem readahead, and `fadvise` support can change results; record filesystem/mount and counter consistency if readable.
- **Thermal throttling:** sustained load can reduce CPU frequency and tok/s without changing storage speed. Track CPU frequencies (if readable), battery temp, Android thermal status / iOS thermalState, and compare first/last windows; do not attribute a thermal-driven decline to storage.
- **Background activity:** other apps, OS updates, network, and dashboard probing can perturb results. Keep test app foreground/screen-on, one phone at a time, record battery/charging/conditions, and do not modify system settings to “tune” the test.

## 8. Isolated execution plan without interrupting the running cluster

1. Schedule a maintenance or dedicated-device window; do not run while an active model load, benchmark, recovery, or production chat workload is in progress on the cluster.
2. Prefer dedicated test phones or, if using the existing phones, verify they are **not** serving any coordinator placement and do not stop/restart their production worker; run only the separate test app locally. Do not bind port 50052, do not advertise `_privatelm._tcp`, and do not call dashboard APIs from the test app.
3. Connect test devices only to an operator workstation with ADB/Xcode; do not attach USB devices to `andruserver` or start an ADB server on the production host.
4. Before and after each run, the operator records read-only cluster state (`/api/state` summary, active coordinator PID/model/placement) and verifies it is unchanged. Any change pauses the experiment.
5. Run one device at a time: S10 → S23 → iPhone 15, with S23/S10 Android CPU first; iPhone requires a separate iOS test build. Never combine a phone test with a coordinator model load or with tests on another phone concurrently with live inference.
6. If any safety guard trips, stop the harness, close files/model, export the partial JSON once, and do not retry automatically. Do not reboot, root, clear user data, enable/disable RAM Plus, change thermal settings, or modify production apps/services to recover.

## 9. Explicit unknowns to resolve before any live benchmark attempt

1. Actual free storage on S10, S23, and iPhone 15 — **must be measured in-app** before considering a 8.99 GB or 17.12 GB model copy.
2. Actual physical RAM totals and ABI/core topology — **must be measured in-app**, not inferred from model names.
3. Whether iPhone can run a CPU-only llama.cpp path with mmap; current iOS source defaults to Metal; if not, record iOS storage-backed CPU test as blocked and test Metal separately.
4. Whether pre-staged model files already exist on the devices; not discoverable from this host.
5. Actual thermal limits/behavior and acceptable battery-temperature guard for each physical unit.
6. Whether live S10/S23 workers are running an older app build (live TXT missing `total` despite source setting it) and why their dashboard RPC handshake currently fails; resolve only in a planned maintenance window, not by disrupting active inference.
