# Engineering decisions

## 2026-12-19 — Mobile RAM from advertised mDNS/registry telemetry

- The dashboard reads the phone worker's existing `_privatelm._tcp.local` TXT record (`ram` in measured available MiB, optional `total`) and merges fresh `WorkerRegistry` memory metrics when present.
- A phone's available RAM may be shown without a known total; `ram_total` stays null unless the worker actually reports it. Phones are not added to RPC placement targets.

## 2026-12-19 - Split inference transport from telemetry transport

- Keep inference/RPC placement on the trusted LAN (`TRANSPORT_MODE=lan`, `LAN_RPC_ENDPOINTS`).
- Allow worker agents to register and post RAM/VRAM telemetry through the Tailscale dashboard URL when LAN access is unreliable.
- Tailscale reachability alone is not memory telemetry and must not make a device deployable. Phones stay candidate-only until a worker agent posts metrics and qualification succeeds.
- The coordinator must continue to reject mobile endpoints from mandatory `--rpc` lists until their RPC handshake and runtime qualification are verified.

## 2026-12-19 — Codex/OpenCode boundary

Codex owns architecture, integration, security-sensitive changes, deployment,
and final validation. OpenCode may edit only explicitly assigned files inside a
dedicated worktree. Neither OpenCode nor its subagents may commit, push, deploy,
modify secrets, or alter production services.

## 2026-12-19 — Qwen3.5 target

The initial target is `Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf` from the bartowski
GGUF repository. The model is approximately 22.3 GB and must be treated as a
runtime experiment, not as a qualified benchmark. The known-good `stories15M`
profile remains the rollback target.
