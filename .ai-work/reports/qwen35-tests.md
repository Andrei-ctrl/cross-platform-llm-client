# OpenCode Qwen3.5 test task

OpenCode used a dedicated worktree and changed tests only. It reported 11
focused tests for model profiling and transport selection, plus 39 related
transport/server tests. The reviewed assertions were integrated into the main
worktree as `test_model_profile.py` and `test_transport_config.py` additions;
the complete dashboard suite then passed with 291 tests.

The tests cover `qwen35moe` metadata, conservative fallback for incomplete
GGUF headers, and the rule that LAN RPC selection never consults Tailscale
telemetry or replaces the LAN device identity.
