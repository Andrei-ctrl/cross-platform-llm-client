# Compute Kombinat — delegated work queue

The Codex session is the lead integrator. OpenCode tasks are bounded, run in a
separate worktree, and must not commit, push, deploy, change secrets, or touch
production services.

| ID | Owner | Scope | Status | Acceptance |
|---|---|---|---|---|
| QWEN35-COMPAT | OpenCode | Check llama.cpp/Qwen3.5-35B-A3B GGUF support and required runtime flags | complete | Written report with exact model filename, compatibility result, and smoke-test command |
| QWEN35-CATALOG | Codex | Add model-manager catalog entry and validate model metadata | complete | Catalog/API tests pass; no fabricated size or URL |
| QWEN35-LIVE | Codex | Verify LAN RPC, memory budget, Q3_K_M download, load, health and one inference request | in progress | Runtime evidence captured; restore the known-good model on failure |
| RAM-TELEMETRY | OpenCode | Add tests for qualified/unqualified worker memory accounting | integrated | 29 focused tests pass; no fabricated mobile capacity |
| ORCHESTRATOR | Codex | Add repeatable task/status/report files and JSON runner | complete | Runner has timeout, report persistence, and no implicit deploy/push |
| PROD-READINESS-WAVES | OpenCode | Implement production-readiness audit waves: device state, GGUF admission, lifecycle/UI, mobile telemetry, benchmark API, security hardening, reports | complete | 499 cluster tests, deploy/tools tests pass; live stories15M verified with admission/runtime placement and measured benchmark |
| AUDIT-P0-PREVIEW-DEPLOY | Subagents + orchestrator | Fix deploy auth UX/errors/history, unified GGUF preview/planner, memory reconciliation/reserves, lifecycle canary/cancel, Model Factory redesign, benchmark/live verification, mobile protocol source guard | complete | 575 cluster tests + deploy/tools pass; live 0.3.0 deployed and stories15M verified with canary/lifecycle/history; Qwen35 preview 41 layers fits capacity and admission, live runtime failed with recorded RPC GPU buffer allocation error (unqualified); mobile runtime rebuild remains an operator/device blocker |

Do not mark a task complete from unit tests alone when it has a live-runtime
acceptance criterion.
