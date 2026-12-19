#!/usr/bin/env python3
"""Run a bounded OpenCode task and persist its JSON report.

This helper deliberately does not commit, push, deploy, change secrets, or
create production service changes. The caller supplies a dedicated worktree.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys


def _stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def run_task(
    *,
    task: str,
    worktree: Path,
    report_dir: Path,
    model: str | None,
    timeout_s: int,
    executable: str,
) -> int:
    worktree = worktree.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / f"opencode-{_stamp()}.jsonl"
    policy = (
        "You are a bounded coding worker. Work only inside the supplied worktree. "
        "Do not commit, push, deploy, change secrets, or alter production services. "
        "Run relevant tests and report changed files and results.\n\n" + task
    )
    command = [executable, "run", "--format", "json"]
    if model:
        command.extend(["--model", model])
    command.append(policy)
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    header = {
        "event": "start",
        "started_at": started,
        "worktree": str(worktree),
        "command": [*command[:-1], "<task>"],
        "timeout_s": timeout_s,
    }
    with report.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(header, ensure_ascii=False) + "\n")
        stream.flush()
        try:
            process = subprocess.Popen(
                command,
                cwd=worktree,
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
                env=os.environ.copy(),
            )
            return_code = process.wait(timeout=timeout_s)
            event = {"event": "finish", "returncode": return_code}
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            return_code = 124
            event = {"event": "timeout", "returncode": return_code}
        except OSError as exc:
            return_code = 127
            event = {"event": "error", "returncode": return_code, "error": str(exc)}
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report), **event}, ensure_ascii=False))
    return return_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="bounded task text")
    parser.add_argument("--worktree", required=True, type=Path)
    parser.add_argument("--report-dir", type=Path, default=Path(".ai-work/reports"))
    parser.add_argument("--model")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--executable", default="opencode")
    args = parser.parse_args(argv)
    return run_task(
        task=args.task,
        worktree=args.worktree,
        report_dir=args.report_dir,
        model=args.model,
        timeout_s=args.timeout,
        executable=args.executable,
    )


if __name__ == "__main__":
    raise SystemExit(main())
