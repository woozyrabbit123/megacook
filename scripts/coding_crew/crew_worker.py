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
import math
import os
import re
import stat
import sys
import tempfile
import time
import uuid
from pathlib import Path

CREW = Path(__file__).resolve().parent
sys.path.insert(0, str(CREW))
from sandbox_run import run_sandbox  # noqa: E402

ROUTER = "127.0.0.1:8787"
OPENCODE_AI = "opencode.ai:443"

MAX_PROMPT_BYTES = 1024 * 1024
MAX_ENV_FILE_BYTES = 64 * 1024
MAX_TIMEOUT_SECONDS = 86400.0
# task/session ids end up in HTTP headers, run ids and log paths: strict
# allowlist only, no separators, whitespace, CR/LF or dot-only names.
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _fail(msg: str):
    raise SystemExit(f"crew_worker: {msg}")


def _validate_id(value: str, what: str, pattern=_ID_RE) -> str:
    if not isinstance(value, str) or not pattern.match(value) or ".." in value:
        _fail(f"invalid {what}: {value!r}")
    return value


def _read_regular_file_capped(path: Path, cap: int, what: str) -> bytes:
    """Read a regular non-symlink file, bounded. O_NOFOLLOW closes the
    check-then-open race on the final component."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as e:
        _fail(f"cannot open {what} {path}: {e.strerror or e}")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            _fail(f"{what} is not a regular file: {path}")
        if st.st_size > cap:
            _fail(f"{what} too large ({st.st_size} > {cap} bytes): {path}")
        data = os.read(fd, cap + 1)
        if len(data) > cap:
            _fail(f"{what} too large (> {cap} bytes): {path}")
        return data
    finally:
        os.close(fd)


def read_env_file_key(name: str) -> str:
    p = Path.home() / ".hermes/.env"
    try:
        # Bounded, symlink-refusing read; key values are never logged.
        raw = _read_regular_file_capped(p, MAX_ENV_FILE_BYTES, "env file")
    except SystemExit:
        return ""
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if line.startswith(name + "="):
            v = line.split("=", 1)[1].strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            return v
    return ""


def engine_spec(engine: str, model: str, prompt: str, session: str):
    """Return (cmd, env, allow, opencode_auth)."""
    # session lands in an HTTP header value: single-line allowlist or refuse
    _validate_id(session, "session", _SESSION_RE)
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


def _load_prompt(prompt_file: Path, workdir: Path) -> str:
    # Prompt must be a real file inside the workdir: a planted symlink (or a
    # path escaping the workdir) must never leak a host file into the engine
    # prompt. Missing/empty/oversized fails closed before any engine runs.
    if prompt_file.is_symlink():
        _fail(f"prompt file is a symlink, refusing: {prompt_file}")
    try:
        resolved = prompt_file.resolve(strict=True)
    except (OSError, RuntimeError):
        _fail(f"prompt file missing: {prompt_file}")
    if resolved != workdir and workdir not in resolved.parents:
        _fail(f"prompt file outside workdir, refusing: {prompt_file}")
    raw = _read_regular_file_capped(resolved, MAX_PROMPT_BYTES, "prompt file")
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        _fail(f"prompt file is not valid UTF-8: {prompt_file}")
    if not text:
        _fail(f"prompt file empty, refusing to burn an engine run: {prompt_file}")
    return text


def _validate_meta_target(meta_file: str | None) -> Path | None:
    if not meta_file:
        return None
    p = Path(meta_file)
    if p.is_symlink():
        _fail(f"meta file is a symlink, refusing: {p}")
    if p.exists() and not p.is_file():
        _fail(f"meta file exists and is not a regular file: {p}")
    parent = p.parent if str(p.parent) else Path(".")
    if not parent.is_dir():
        _fail(f"meta file parent does not exist: {parent}")
    return p


def _write_meta_atomic(path: Path, payload: str) -> None:
    # Re-check at write time, then temp+rename in the same directory: rename
    # replaces a planted symlink itself instead of truncating its target.
    if path.is_symlink():
        _fail(f"meta file is a symlink, refusing: {path}")
    parent = path.parent if str(path.parent) else Path(".")
    if not parent.is_dir():
        _fail(f"meta file parent does not exist: {parent}")
    fd, tmp = tempfile.mkstemp(prefix=".crew-meta-", dir=str(parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["opencode", "goose", "openhands"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=780)
    ap.add_argument("--prompt-extra", default="")
    a = ap.parse_args()

    if not math.isfinite(a.timeout) or not (0 < a.timeout <= MAX_TIMEOUT_SECONDS):
        _fail(f"invalid --timeout {a.timeout!r}: must be finite, > 0 and "
              f"<= {MAX_TIMEOUT_SECONDS:g}")
    if len(a.prompt_extra.encode("utf-8")) > MAX_PROMPT_BYTES:
        _fail("--prompt-extra too large")
    workdir_raw = Path(os.environ.get("EVAL_WORKDIR") or os.getcwd())
    if not workdir_raw.is_dir():
        _fail(f"workdir does not exist or is not a directory: {workdir_raw}")
    workdir = workdir_raw.resolve()
    task_id = _validate_id(os.environ.get("EVAL_TASK_ID") or "unknown", "task id")
    prompt_file = Path(os.environ.get("EVAL_PROMPT_FILE") or workdir / "PROMPT.md")
    # Validate meta target before launching the engine (no quota burn on a
    # planted symlink / missing parent), and again atomically at write time.
    meta_path = _validate_meta_target(os.environ.get("EVAL_META_FILE"))

    task_text = _load_prompt(prompt_file, workdir)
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
    # Unique per run (pid + random suffix): same-second duplicates must not
    # share a session header, run id or log file.
    uniq = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    session = f"crew-{a.engine}-{task_id}-{stamp}-{uniq}"
    cmd, env, allow, oc_auth = engine_spec(a.engine, a.model, prompt, session)
    run_id = f"{a.engine}-{task_id}-{stamp}-{uniq}"
    runs_dir = CREW / "runs"
    if runs_dir.is_symlink():
        _fail(f"runs dir is a symlink, refusing: {runs_dir}")
    runs_dir.mkdir(exist_ok=True)
    log_file = (runs_dir / f"{run_id}.log").resolve()
    if log_file.parent != runs_dir.resolve():
        _fail(f"log path escapes runs dir: {log_file}")
    log_path = str(log_file)

    meta = run_sandbox(
        str(workdir), cmd, allow=allow, env=env, opencode_auth=oc_auth,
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
    if meta_path is not None:
        _write_meta_atomic(meta_path, json.dumps(builder_meta, indent=2) + "\n")
    return 0 if meta["rc"] == 0 else int(meta["rc"] or 1)


if __name__ == "__main__":
    raise SystemExit(main())
