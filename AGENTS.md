# Compute Kombinat

Compute Kombinat is a Flutter client plus a Python RPC cluster dashboard and a simulated GitHub Pages demo.

## Where things live

| Area | Purpose |
|---|---|
| `lib/`, `test/` | Flutter application and tests |
| `cluster-dashboard/` | Live dashboard, coordinator, placement and recovery |
| `tools/` | Diagnostics, benchmarks and qualification runners |
| `docs/` | Public simulated demo |
| `map/` | ICM system map and change-impact routing |
| `INFERENCE_PLAN.md` | Validation gates and performance plan |
| `.agents/` | Agent skills and architecture method |
| `.ai-work/` | Delegated task queue, status, decisions, and OpenCode reports |

For architecture and change impact, start at [map/AGENTS.md](map/AGENTS.md). For validation gates, read [INFERENCE_PLAN.md](INFERENCE_PLAN.md).
For Codex/OpenCode coordination, keep [`.ai-work/TASKS.md`](.ai-work/TASKS.md),
`.ai-work/STATUS.md`, and `.ai-work/DECISIONS.md` current.

## Rules

Keep source files as the source of truth. Update the map when a load-bearing interface changes. Do not promote a benchmark without runtime placement evidence.

## Codex and OpenCode workflow

Codex is the lead developer: it owns architecture, task decomposition, integration,
security-sensitive changes, deployment, and final validation. OpenCode is a bounded
coding worker used for routine implementation, tests, documentation, and analysis.

Before delegating to OpenCode:

- Give it precise requirements, acceptance criteria, and relevant file paths.
- Use a separate Git worktree for every delegated code task.
- Do not edit the same files concurrently in the main worktree.
- Configure the narrowest required permissions.

OpenCode must not commit, push, deploy, change secrets, or alter production services.
It may edit files inside its assigned project worktree when Codex explicitly assigns
an implementation task. The assignment must name the allowed paths, acceptance
criteria, and test command; unrelated files remain out of scope. OpenCode may run
read-only inspection and the relevant test commands, but must not perform deployment
or production-service changes.

For large, decomposable tasks OpenCode may use its own subagents, provided that each
subtask has a bounded scope, uses a separate worktree when it edits code, and follows
the same no-commit/no-push/no-deploy rule. Codex remains responsible for reviewing
every subagent diff, resolving conflicts, running the full relevant test set, and
integrating only verified changes. No benchmark is promoted without runtime placement
evidence.
