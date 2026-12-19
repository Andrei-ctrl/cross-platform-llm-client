# Qwen3.5-35B-A3B compatibility audit

OpenCode inspected the installed llama.cpp b13501 runtime and Qwen3.5 GGUF
metadata without changing or deploying production files.

- Runtime symbols for `qwen35` and `qwen35moe` are present.
- Supported controls include `--rpc`, `--device`, `--tensor-split`,
  `--split-mode layer`, `--fit off`, `-fa off`, `--no-warmup`, and
  `--load-mode {auto,none,mmap,mlock,mmap+mlock,dio}`.
- `--no-mmap` and `--direct-io` are not valid flags in b13501; use
  `--load-mode` instead.
- First smoke should use Q3_K_M, context 2048, one sequence, bounded prompt
  cache/checkpoints, and no speculative/MTP decoding.
- Q4_K_M weights are about 20.744 GiB before runtime overhead and are not safe
  with the current conservative host-memory budget.

This is compatibility evidence, not proof of a complete inference load. Q3
qualification remains gated on a complete download, model load, `/health` 200,
one completion, and runtime placement evidence.
