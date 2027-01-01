"""Shared helpers for the council scoreboard harness.

Stdlib only. No network here; the model client lives in model_client.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "council-scoreboard/1"
COUNCIL_DIR = Path(__file__).resolve().parent
REPO_ROOT = COUNCIL_DIR.parent
TASKS_DIR = COUNCIL_DIR / "tasks"
SCOREBOARD = COUNCIL_DIR / "scoreboard.jsonl"

SOLO_MODEL = "go/gpt-6-luna"
FALSIFIER_MODEL = "go/glm-5.3-flash"
ARBITER_MODEL = "go/claude-haiku-5-5"
GRADER_MODEL = "go/qwen3.8-flash"


def transport(model: str) -> str:
    """Which client serves a model id.

    go/<id>    -> OpenCode Go Plus API (https://opencode.ai/zen/go/v1)
    local/<id> -> local llama-server arbiter (127.0.0.1:8743)
    anything else -> local megacook router (free-only gate, 127.0.0.1:8787)
    """
    if model.startswith("go/"):
        return "opencode-go"
    if model.startswith("local/"):
        return "local-arbiter"
    return "megacook-router"


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def parse_json_answer(text, required_keys=()):
    """Extract the first JSON object from a model reply.

    Tolerates code fences and leading/trailing prose. Returns (obj, error).
    """
    if not isinstance(text, str):
        return None, "reply is not text"
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    decoder = json.JSONDecoder()
    best = None
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(s[i:])
        except ValueError:
            continue
        if isinstance(obj, dict):
            if not required_keys or all(k in obj for k in required_keys):
                return obj, None
            if best is None:
                best = obj
    if best is not None:
        missing = [k for k in required_keys if k not in best]
        return best, f"missing keys: {missing}"
    return None, "no JSON object found in reply"


def load_tasks():
    tasks = []
    for path in sorted(TASKS_DIR.glob("*.json")):
        tasks.append(json.loads(path.read_text(encoding="utf-8")))
    return tasks


def load_task(task_id: str):
    for t in load_tasks():
        if t["id"] == task_id:
            return t
    raise KeyError(f"unknown task: {task_id}")


def suite_sha256(tasks) -> str:
    return sha256_text(canonical_json(
        [{k: t[k] for k in ("id", "type", "prompt", "answer_hint", "verify")} for t in tasks]
    ))


def append_row(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = canonical_json(row)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_rows(path=None):
    path = Path(path or SCOREBOARD)
    if not path.exists():
        return []
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw:
            rows.append(json.loads(raw))
    return rows


def ensure_repo_on_path():
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
