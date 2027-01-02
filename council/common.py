"""Shared helpers for the council scoreboard harness.

Stdlib only. No network here; the model client lives in model_client.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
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


# --------------------------------------------------------------------------
# task inventory report (read-only)

TASKS_REPORT_SCHEMA = "council-tasks-report/1"
MAX_REPORT_TASKS = 256
MAX_REPORT_PROBLEMS = 100
MAX_REPORT_MODELS = 32
MAX_TASK_FILE_BYTES = 1_048_576
MAX_TASK_JSON_CHARS = 1_048_576
MAX_TASK_FIELD_CHARS = 100_000
_TASK_TYPES = ("bug", "design", "research")
_TASK_REQUIRED = ("id", "type", "title", "prompt", "answer_hint",
                  "ground_truth", "oracle", "verify", "evidence_kind")
_DEFAULT_MODELS = {"solo": SOLO_MODEL, "proposer": SOLO_MODEL,
                   "falsifier": FALSIFIER_MODEL, "arbiter": ARBITER_MODEL,
                   "grader": GRADER_MODEL}


class _DuplicateKey(ValueError):
    pass


def _no_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKey(key)
        obj[key] = value
    return obj


def _reject_constant(name):
    raise ValueError(f"non-finite constant {name}")


def _short_text(value, limit):
    return (isinstance(value, str) and 0 < len(value) <= limit
            and value.strip() == value
            and not any(ord(c) < 32 or ord(c) == 127
                        or 0xD800 <= ord(c) <= 0xDFFF for c in value))


def _validate_task(task, source, problems):
    """Append bounded problems for one task; True iff individually valid."""
    tid = task.get("id") if isinstance(task, dict) else None
    tid = tid if _short_text(tid, 128) else None

    def problem(code, detail):
        problems.append({"source": source, "id": tid, "code": code,
                         "detail": detail})

    if not isinstance(task, dict):
        problem("not_a_task", "task is not a JSON object")
        return False
    ok = True
    for field in _TASK_REQUIRED:
        if field not in task:
            problem("missing_field", f"missing required field: {field}")
            ok = False
    if not ok:
        return False
    if tid is None or any(c.isspace() for c in task["id"]):
        problem("invalid_field", "id must be a short whitespace-free string")
        ok = False
    if not _short_text(task["type"], 64):
        problem("invalid_field", "type must be a short string")
        ok = False
    elif task["type"] not in _TASK_TYPES:
        problem("unknown_type", f"unknown task type: {task['type'][:64]}")
        ok = False
    for field, limit in (("title", 500), ("evidence_kind", 64)):
        if not _short_text(task[field], limit):
            problem("invalid_field", f"{field} must be a short non-empty string")
            ok = False
    for field in ("prompt", "answer_hint", "ground_truth"):
        value = task[field]
        if (not isinstance(value, str) or not value.strip()
                or len(value) > MAX_TASK_FIELD_CHARS):
            problem("invalid_field",
                    f"{field} must be non-empty text within the size cap")
            ok = False
    oracle = task["oracle"]
    if oracle is None or (isinstance(oracle, (str, list, dict)) and not oracle):
        problem("invalid_field", "oracle must be a non-empty answer")
        ok = False
    verify = task["verify"]
    if not isinstance(verify, dict) or not _short_text(verify.get("kind"), 64):
        problem("invalid_field", "verify.kind must be a short non-empty string")
        ok = False
    elif "params" in verify and not isinstance(verify["params"], dict):
        problem("invalid_field", "verify.params must be an object")
        ok = False
    try:
        blob = json.dumps(task, sort_keys=True, ensure_ascii=False,
                          allow_nan=False)
        blob.encode("utf-8")  # reject lone surrogates json.loads can produce
    except (TypeError, ValueError, RecursionError, UnicodeEncodeError):
        problem("not_serialisable", "task is not finite JSON data")
        return False
    if len(blob) > MAX_TASK_JSON_CHARS:
        problem("invalid_field", "task exceeds the size cap")
        ok = False
    return ok


def _read_task_dir(tasks_dir, problems):
    """Return ([(source, task)], files, ignored); reads only, never creates."""
    if not isinstance(tasks_dir, (str, os.PathLike)):
        problems.append({"source": None, "id": None, "code": "invalid_dir",
                         "detail": "tasks_dir must be a path"})
        return [], None, None
    root = Path(tasks_dir)
    if root.is_symlink() or not root.is_dir():
        code = "missing_dir" if not root.exists() else "not_a_dir"
        problems.append({"source": None, "id": None, "code": code,
                         "detail": "tasks directory does not exist or is not a directory"})
        return [], 0, 0
    names, ignored = [], 0
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if len(names) + ignored >= 4096:
                    problems.append({"source": None, "id": None,
                                     "code": "too_many_files",
                                     "detail": "directory listing exceeds the cap"})
                    break
                if entry.name.endswith(".json"):
                    names.append(entry.name)
                else:
                    ignored += 1
    except OSError:
        problems.append({"source": None, "id": None, "code": "unreadable_dir",
                         "detail": "tasks directory cannot be listed"})
        return [], 0, ignored
    names.sort()
    if len(names) > MAX_REPORT_TASKS:
        problems.append({"source": None, "id": None, "code": "too_many_tasks",
                         "detail": f"more than {MAX_REPORT_TASKS} task files"})
        names = names[:MAX_REPORT_TASKS]
    loaded = []
    for name in names:
        path = root / name

        def problem(code, detail, name=name):
            problems.append({"source": name, "id": None, "code": code,
                             "detail": detail})

        try:
            if path.is_symlink():
                problem("symlink_file", "task file is a symlink; not followed")
                continue
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                         | getattr(os, "O_NONBLOCK", 0))
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode):
                    problem("not_a_file", "task entry is not a regular file")
                    continue
                if info.st_size > MAX_TASK_FILE_BYTES:
                    problem("file_too_large", "task file exceeds the size cap")
                    continue
                with os.fdopen(fd, "rb") as fh:
                    fd = None
                    raw = fh.read(MAX_TASK_FILE_BYTES + 1)
            finally:
                if fd is not None:
                    os.close(fd)
        except OSError:
            problem("unreadable_file", "task file cannot be read")
            continue
        if len(raw) > MAX_TASK_FILE_BYTES:  # grew between stat and read
            problem("file_too_large", "task file exceeds the size cap")
            continue
        try:
            task = json.loads(raw.decode("utf-8"),
                              object_pairs_hook=_no_duplicate_keys,
                              parse_constant=_reject_constant)
        except _DuplicateKey:
            problem("duplicate_key", "task file contains a duplicate JSON key")
            continue
        except (ValueError, RecursionError):
            problem("invalid_json", "task file is not valid finite JSON")
            continue
        loaded.append((name, task))
    # files counts every .json entry considered, including malformed ones
    return loaded, len(names), ignored


def tasks_report(tasks=None, *, tasks_dir=None, models=None) -> dict:
    """Read-only inventory of the council task suite.

    Counts valid tasks by type, verify kind and evidence kind, and the
    configured role models by transport (``models`` defaults to the five
    council roles). Duplicate ids/prompts and malformed tasks or files are
    reported as bounded ``problems`` instead of raising; ``suite_sha256``
    (order-independent) is only given for a clean suite, so a broken suite
    is never blessed with a hash. Reads only: nothing is created, appended
    or mutated, and every input is size-capped.
    """
    problems = []

    def problem(code, detail):
        problems.append({"source": None, "id": None, "code": code,
                         "detail": detail})

    files = ignored = None
    entries = []  # (source, task)
    if tasks is not None and tasks_dir is not None:
        problem("conflicting_inputs", "give tasks or tasks_dir, not both")
    elif tasks_dir is not None:
        entries, files, ignored = _read_task_dir(tasks_dir, problems)
    elif tasks is not None:
        if not isinstance(tasks, (list, tuple)):
            problem("invalid_tasks", "tasks must be a list of task objects")
        else:
            if len(tasks) > MAX_REPORT_TASKS:
                problem("too_many_tasks",
                        f"more than {MAX_REPORT_TASKS} tasks")
            entries = [(None, t) for t in tasks[:MAX_REPORT_TASKS]]
    else:
        entries, files, ignored = _read_task_dir(TASKS_DIR, problems)

    valid = []
    for source, task in entries:
        if _validate_task(task, source, problems):
            valid.append((source, task))
    total = files if files is not None else len(entries)
    if total == 0:
        problem("no_tasks", "no tasks found")

    by_id, by_prompt = {}, {}
    for _source, task in valid:
        by_id.setdefault(task["id"], []).append(task)
        by_prompt.setdefault(sha256_text(task["prompt"]), []).append(task["id"])
    duplicate_ids = sorted(tid for tid, group in by_id.items() if len(group) > 1)
    for tid in duplicate_ids:
        problems.append({"source": None, "id": tid, "code": "duplicate_id",
                         "detail": f"task id appears {len(by_id[tid])} times"})
    duplicate_prompts = [{"sha256": digest, "ids": sorted(ids)}
                         for digest, ids in sorted(by_prompt.items())
                         if len(ids) > 1]
    for dup in duplicate_prompts:
        problems.append({"source": None, "id": dup["ids"][0],
                         "code": "duplicate_prompt",
                         "detail": f"prompt shared by tasks: {', '.join(dup['ids'])}"})

    if models is None:
        models = _DEFAULT_MODELS
    clean_models, transports = {}, {}
    if not isinstance(models, dict) or not models:
        problem("invalid_models", "models must map role to model id")
    else:
        if len(models) > MAX_REPORT_MODELS:
            problem("too_many_models", f"more than {MAX_REPORT_MODELS} roles")
        for role, model in list(models.items())[:MAX_REPORT_MODELS]:
            if not _short_text(role, 64) or not _short_text(model, 256):
                problem("invalid_model", "role and model must be short strings")
                continue
            clean_models[role] = model
            transports[role] = transport(model)

    def counts(key):
        out = {}
        for _source, task in valid:
            value = key(task)
            out[value] = out.get(value, 0) + 1
        return dict(sorted(out.items()))

    by_transport = {}
    for name in transports.values():
        by_transport[name] = by_transport.get(name, 0) + 1

    ok = bool(valid) and not problems and len(valid) == total
    suite_ok = bool(valid) and len(valid) == total and not duplicate_ids \
        and not duplicate_prompts
    truncated = max(0, len(problems) - MAX_REPORT_PROBLEMS)
    return {
        "schema": TASKS_REPORT_SCHEMA,
        "ok": ok,
        "total": total,
        "valid": len(valid),
        "malformed": total - len(valid),
        "files": files,
        "ignored_files": ignored,
        "by_type": counts(lambda t: t["type"]),
        "by_verify_kind": counts(lambda t: t["verify"]["kind"]),
        "by_evidence_kind": counts(lambda t: t["evidence_kind"]),
        "models": dict(sorted(clean_models.items())),
        "transports": dict(sorted(transports.items())),
        "by_transport": dict(sorted(by_transport.items())),
        "duplicate_ids": duplicate_ids,
        "duplicate_prompts": duplicate_prompts,
        "suite_sha256": (suite_sha256(sorted((t for _s, t in valid),
                                              key=lambda t: t["id"]))
                         if suite_ok else None),
        "tasks": [{"id": t["id"], "type": t["type"],
                   "verify_kind": t["verify"]["kind"],
                   "evidence_kind": t["evidence_kind"], "source": source,
                   "prompt_chars": len(t["prompt"]),
                   "sha256": sha256_text(canonical_json(t))}
                  for source, t in sorted(valid, key=lambda e: e[1]["id"])],
        "problems": problems[:MAX_REPORT_PROBLEMS],
        "problems_truncated": truncated,
    }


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
