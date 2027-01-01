#!/usr/bin/env python3
"""crew_worker — builder adapter for eval/run_eval.py: one sandboxed coding engine.

run_eval.py invokes its `--builder` shell command with cwd = the task workdir and
env EVAL_TASK_ID, EVAL_TASK_KIND, EVAL_WORKDIR, EVAL_PROMPT_FILE, EVAL_META_FILE.

This adapter drives ONE engine (opencode run | goose run | openhands headless)
inside the bubblewrap sandbox (sandbox_run.py) against that workdir, with only
the engine's model endpoint reachable over the allowlisted bridge, then writes
the builder_meta JSON the runner reads for tokens/retries/conflicts.

Usage:
  crew_worker.py --engine opencode --model opencode-go/deepseek-v4.1-flash
  crew_worker.py --engine goose    --model auto
  crew_worker.py --engine openhands --model deepseek-v4.1-flash
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

CREW = Path(__file__).resolve().parent
sys.path.insert(0, str(CREW))
from sandbox_run import run_sandbox  # noqa: E402

ROUTER = "127.0.0.1:8787"
OPENCODE_AI = "opencode.ai:443"


def read_env_file_key(name: str) -> str:
    p = Path.home() / ".hermes/.env"
    if not p.is_file():
        return ""
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(name + "="):
            v = line.split("=", 1)[1].strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            return v
    return ""


def engine_spec(engine: str, model: str, prompt: str, session: str):
    """Return (cmd, env, allow, opencode_auth)."""
    if engine == "opencode":
        # opencode needs the provider-qualified model id; a bare id resolves to a
        # different (broken) default and fails with "Unexpected server error".
        m = model or "opencode-go/deepseek-v4.1-flash"
        if "/" not in m:
            m = f"opencode-go/{m}"
        cmd = ["opencode", "run", "--auto", "--model", m, prompt]
        return cmd, {}, [ROUTER, OPENCODE_AI], True
    if engine == "goose":
        key = read_env_file_key("OPENCODE_GO_API_KEY")
        if not key:
            raise SystemExit("crew_worker: OPENCODE_GO_API_KEY not found in ~/.hermes/.env")
        cmd = ["goose", "run", "--no-session", "-t", prompt]
        env = {
            "GOOSE_PROVIDER": "openai",
            "GOOSE_MODEL": model or "deepseek-v4.1-flash",
            "OPENAI_HOST": "https://opencode.ai/zen/go",
            "OPENAI_API_KEY": key,
            # OpenCode Go requires the affinity header on every request
            "OPENAI_CUSTOM_HEADERS": f"x-opencode-session={session}",
            "GOOSE_MODE": "auto",
            "GOOSE_DISABLE_KEYRING": "true",
        }
        return cmd, env, [OPENCODE_AI], False
    if engine == "openhands":
        key = read_env_file_key("OPENCODE_GO_API_KEY")
        if not key:
            raise SystemExit("crew_worker: OPENCODE_GO_API_KEY not found in ~/.hermes/.env")
        cmd = ["openhands", "--headless", "--json", "--override-with-envs", "-t", prompt]
        env = {
            "LLM_API_KEY": key,
            "LLM_BASE_URL": "https://opencode.ai/zen/go/v1",
            "LLM_MODEL": f"openai/{model or 'deepseek-v4.1-flash'}",
            "OPENHANDS_EXTRA_HEADERS": json.dumps({"x-opencode-session": session}),
            "OPENHANDS_SUPPRESS_BANNER": "1",
        }
        return cmd, env, [OPENCODE_AI], False
    raise SystemExit(f"crew_worker: unknown engine {engine!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["opencode", "goose", "openhands"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=780)
    ap.add_argument("--prompt-extra", default="")
    a = ap.parse_args()

    workdir = os.environ.get("EVAL_WORKDIR") or os.getcwd()
    task_id = os.environ.get("EVAL_TASK_ID") or "unknown"
    prompt_file = Path(os.environ.get("EVAL_PROMPT_FILE") or Path(workdir) / "PROMPT.md")
    meta_file = os.environ.get("EVAL_META_FILE")

    task_text = ""
    if prompt_file.is_file():
        task_text = prompt_file.read_text(encoding="utf-8").strip()
    prompt = (
        "Read PROMPT.md in this directory. It contains a coding task for this repository. "
        "Implement it by editing the files in this directory. Keep changes focused and do not "
        "touch anything outside this project. Run the existing tests if they exist and make sure "
        "they pass. When the task is complete, stop.\n\n"
        "--- PROMPT.md ---\n" + task_text + "\n"
    )
    if a.prompt_extra:
        prompt += "\n" + a.prompt_extra + "\n"

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    session = f"crew-{a.engine}-{task_id}-{stamp}"
    cmd, env, allow, oc_auth = engine_spec(a.engine, a.model, prompt, session)
    run_id = f"{a.engine}-{task_id}-{stamp}"
    log_path = str(CREW / "runs" / f"{run_id}.log")
    Path(CREW / "runs").mkdir(exist_ok=True)

    meta = run_sandbox(
        workdir, cmd, allow=allow, env=env, opencode_auth=oc_auth,
        timeout=a.timeout, job_id=run_id, quiet=True, log_path=log_path,
    )
    builder_meta = {
        "engine": a.engine,
        "model": a.model,
        "task_id": task_id,
        "run_id": run_id,
        "rc": meta["rc"],
        "timed_out": meta["timed_out"],
        "seconds": meta["seconds"],
        "sandbox": {
            "mechanism": "bubblewrap --unshare-all + allowlisted unix-socket bridge",
            "allowed": allow,
            "run_dir": meta["run_dir"],
            "log": log_path,
            "session": session,
        },
        "tokens": None,
        "tokens_source": None,
        "retries": None,
        "conflicts": None,
    }
    if meta_file:
        Path(meta_file).write_text(json.dumps(builder_meta, indent=2) + "\n", encoding="utf-8")
    return 0 if meta["rc"] == 0 else int(meta["rc"] or 1)


if __name__ == "__main__":
    raise SystemExit(main())
