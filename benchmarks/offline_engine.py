"""Deterministic offline reference engine for the megacook benchmark.

This is the default runner: no network, no API keys, no model calls, zero
tokens. It exists so the benchmark instrument can be calibrated (every task
passes) and so ``--runner`` has a working example of the runner contract.

Contract: ``solve(task, workdir) -> dict`` writes the task's artifacts into
``workdir`` and returns an optional usage record with ``free_tokens`` and
``paid_tokens`` (always 0 here).

``plan_offline(tasks)`` is the read-only preflight for that contract: it
inventories which tasks this engine can solve, which have no solver, and
which are malformed or duplicated -- without calling a solver, copying task
payloads, or writing anything. Use it to fail before a run starts writing
artifacts for the tasks that happen to come first.
"""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import unicodedata
from pathlib import Path

ZERO_USAGE = {"free_tokens": 0, "paid_tokens": 0}


def slugify(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    norm = norm.lower()
    norm = re.sub(r"[\s_]+", "-", norm)
    norm = re.sub(r"[^a-z0-9-]", "", norm)
    norm = re.sub(r"-+", "-", norm)
    return norm.strip("-")


def _write_json(work: Path, name: str, obj) -> None:
    (work / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _solve_s01(data, work: Path) -> None:
    _write_json(work, "output.json", [slugify(t) for t in data["titles"]])


def _solve_s02(data, work: Path) -> None:
    paid_total = 0
    by_customer: dict[str, list[str]] = {}
    for order in data["orders"]:
        if order.get("status") != "paid":
            continue
        paid_total += order["amount"]
        by_customer.setdefault(order["customer"], []).append(order["id"])
    for ids in by_customer.values():
        ids.sort()
    _write_json(work, "output.json", {"paid_total": paid_total, "by_customer": by_customer})


def _solve_s03(data, work: Path) -> None:
    groups: dict[str, dict] = {}
    reader = csv.DictReader(io.StringIO(data["csv"]))
    for row in reader:
        dept = row["dept"]
        salary = int(row["salary"])
        g = groups.setdefault(dept, {"count": 0, "total": 0})
        g["count"] += 1
        g["total"] += salary
    for g in groups.values():
        g["avg"] = round(g["total"] / g["count"], 2)
    _write_json(work, "output.json", groups)


def _solve_s04(data, work: Path) -> None:
    manifest = []
    used: dict[str, int] = {}
    for entry in data["files"]:
        source = entry["name"]
        stem = Path(source.strip()).stem
        base = slugify(stem)
        n = used.get(base, 0) + 1
        used[base] = n
        target = f"{base}.md" if n == 1 else f"{base}-{n}.md"
        content = entry["content"]
        (work / target).write_text(content, encoding="utf-8")
        manifest.append({
            "source": source,
            "target": target,
            "lines": len(content.splitlines()),
        })
    manifest.sort(key=lambda item: item["target"])
    _write_json(work, "manifest.json", {"files": manifest})


def _solve_s05(data, work: Path) -> None:
    kept = []
    seen = set()
    for line in data["log"].splitlines():
        line = line.strip()
        if not line or line in seen:
            continue
        parts = line.split(None, 2)
        if len(parts) < 2 or parts[1] != "ERROR":
            continue
        seen.add(line)
        kept.append((parts[0], line))
    kept.sort(key=lambda item: item[0])
    text = "".join(line + "\n" for _, line in kept)
    (work / "output.txt").write_text(text, encoding="utf-8")


HANDLERS = {
    "s01-slugify-titles": _solve_s01,
    "s02-json-aggregate": _solve_s02,
    "s03-csv-summary": _solve_s03,
    "s04-file-transform": _solve_s04,
    "s05-log-filter": _solve_s05,
}

# Plan bounds mirror the harness limits in run_bench (MAX_TASKS / TASK_ID_RE)
# so a plan can never promise more than a run would accept.
MAX_PLAN_TASKS = 1000
MAX_TASK_ID_LEN = 128
_MAX_KIND_LEN = 64
_MAX_REFERENCE_LEN = 4096
_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
DEMO_SOLVER = "demo-reference"
# Shallow input shape each standard solver needs; checked by type only, the
# payload itself is never copied, walked or measured beyond ``len``-free
# type tests, so a huge input costs the plan nothing.
_REQUIRED_INPUT = {
    "s01-slugify-titles": ("titles", list),
    "s02-json-aggregate": ("orders", list),
    "s03-csv-summary": ("csv", str),
    "s04-file-transform": ("files", list),
    "s05-log-filter": ("log", str),
}


def offline_inventory() -> dict:
    """Registered offline solvers, without looking at any task."""
    return {
        "engine": "offline",
        "standard_solvers": sorted(HANDLERS),
        "demo_solver": DEMO_SOLVER,
        "max_plan_tasks": MAX_PLAN_TASKS,
        "usage": dict(ZERO_USAGE),
    }


def _task_stream(tasks):
    """Normalise plan input to an iterator of task entries.

    Accepts a suite mapping (``{"tasks": [...]}``), a single task mapping,
    or any non-string iterable of tasks (generators included; at most
    ``MAX_PLAN_TASKS + 1`` items are ever pulled from it).
    """
    if isinstance(tasks, dict):
        if "tasks" in tasks:
            entries = tasks["tasks"]
            if not isinstance(entries, (list, tuple)):
                raise TypeError("suite 'tasks' must be a list of tasks")
            return iter(entries)
        if "id" in tasks or "kind" in tasks:
            return iter([tasks])
        raise TypeError("expected a suite mapping with 'tasks' or a single task")
    if isinstance(tasks, (str, bytes, bytearray, set, frozenset)):
        raise TypeError("tasks must be a suite mapping or an iterable of tasks")
    try:
        return iter(tasks)
    except TypeError:
        raise TypeError(
            "tasks must be a suite mapping or an iterable of tasks") from None


def _valid_task_id(value) -> bool:
    # fullmatch, not match: "$" alone would let a trailing newline through.
    return (isinstance(value, str) and len(value) <= MAX_TASK_ID_LEN
            and ".." not in value and _TASK_ID_RE.fullmatch(value) is not None)


def _plan_row(index: int, task, seen: set) -> dict:
    """Classify one task entry. Never echoes unbounded/hostile values."""
    row = {"index": index, "id": None, "kind": None,
           "status": "invalid", "solver": None, "reason": ""}
    if not isinstance(task, dict):
        row["reason"] = "task is not an object"
        return row
    kind = task.get("kind")
    if isinstance(kind, str) and len(kind) <= _MAX_KIND_LEN:
        row["kind"] = kind
    task_id = task.get("id")
    if not _valid_task_id(task_id):
        row["reason"] = "task needs a safe 'id' (<=128 chars, no '..')"
        return row
    row["id"] = task_id
    if task_id in seen:
        row["status"] = "duplicate"
        row["reason"] = "duplicate task id"
        return row
    seen.add(task_id)
    if kind == "demo":
        reference = task.get("reference")
        if not isinstance(reference, (str, Path)) or not str(reference) \
                or len(str(reference)) > _MAX_REFERENCE_LEN \
                or "\x00" in str(reference):
            row["status"] = "missing_solver"
            row["reason"] = ("demo reference not resolved: solve() needs an "
                             "existing 'reference' artifact path")
            return row
        try:
            exists = Path(reference).is_file()
        except (OSError, ValueError):
            exists = False
        if not exists:
            row["status"] = "missing_solver"
            row["reason"] = "demo reference artifact is missing or not a file"
            return row
        row.update(status="solvable", solver=DEMO_SOLVER)
        return row
    if kind == "standard":
        if task_id not in HANDLERS:
            row["status"] = "missing_solver"
            row["reason"] = f"no offline solver registered for {task_id!r}"
            return row
        payload = task.get("input")
        if not isinstance(payload, dict):
            row["reason"] = "standard task needs an 'input' object"
            return row
        required = _REQUIRED_INPUT.get(task_id)
        if required is not None:
            key, want = required
            if not isinstance(payload.get(key), want):
                row["reason"] = (f"input.{key} must be a "
                                 f"{'list' if want is list else 'string'}")
                return row
        row.update(status="solvable", solver=task_id)
        return row
    row["status"] = "missing_solver"
    row["reason"] = ("unknown kind: offline engine solves 'demo' and "
                     "'standard' tasks only")
    return row


def plan_offline(tasks) -> dict:
    """Inventory/plan for ``tasks``: what the offline engine can solve.

    Solves nothing and writes nothing. Per-task problems (malformed entry,
    duplicate id, unknown kind, unregistered standard task, unresolved or
    missing demo reference) are reported in the plan, not raised; only a
    malformed top-level argument raises ``TypeError``. At most
    ``MAX_PLAN_TASKS`` entries are examined -- beyond that the plan is
    ``truncated`` (and not ``ok``) rather than consuming a huge iterable.

    ``ok`` is true only for a non-empty, untruncated plan where every task
    is solvable. The result is plain JSON data with bounded size: task
    payloads and hostile values are never copied into it.
    """
    stream = _task_stream(tasks)
    rows: list[dict] = []
    seen: set = set()
    truncated = False
    for index in range(MAX_PLAN_TASKS + 1):
        try:
            task = next(stream)
        except StopIteration:
            break
        except Exception:
            # A broken/hostile stream is a failed plan, not a crash; the
            # exception text is never echoed (it may be huge).
            if index < MAX_PLAN_TASKS:
                rows.append({"index": index, "id": None, "kind": None,
                             "status": "invalid", "solver": None,
                             "reason": "task stream raised while iterating"})
            truncated = True
            break
        if index == MAX_PLAN_TASKS:
            truncated = True
            break
        try:
            rows.append(_plan_row(index, task, seen))
        except Exception:
            rows.append({"index": index, "id": None, "kind": None,
                         "status": "invalid", "solver": None,
                         "reason": "task could not be inspected"})

    solvable = [r["id"] for r in rows if r["status"] == "solvable"]
    missing = [r["id"] for r in rows if r["status"] == "missing_solver"]
    invalid = [dict(r) for r in rows if r["status"] == "invalid"]
    duplicates = [r["id"] for r in rows if r["status"] == "duplicate"]
    by_kind = {bucket: {"total": 0, "solvable": 0, "missing_solver": 0,
                        "invalid": 0, "duplicate": 0}
               for bucket in ("demo", "standard", "other")}
    for row in rows:
        bucket = row["kind"] if row["kind"] in ("demo", "standard") else "other"
        by_kind[bucket]["total"] += 1
        by_kind[bucket][row["status"]] += 1
    used = sorted({r["solver"] for r in rows
                   if r["status"] == "solvable" and r["solver"] in HANDLERS})
    examined = len(rows)
    return {
        "engine": "offline",
        "ok": bool(examined) and not truncated
              and len(solvable) == examined,
        "total": None if truncated else examined,
        "examined": examined,
        "truncated": truncated,
        "limit": MAX_PLAN_TASKS,
        "solvable": solvable,
        "missing_solver_ids": missing,
        "invalid": invalid,
        "duplicates": duplicates,
        "by_kind": by_kind,
        "coverage": {
            "registered_solvers": sorted(HANDLERS),
            "used_solvers": used,
            "unused_solvers": sorted(set(HANDLERS) - set(used)),
            "demo_solver": DEMO_SOLVER,
            "demo_solvable": sum(1 for r in rows
                                 if r["solver"] == DEMO_SOLVER
                                 and r["status"] == "solvable"),
            "coverage_rate": (len(solvable) / examined) if examined else 0.0,
        },
        "tasks": rows,
        "usage": dict(ZERO_USAGE),
    }


def solvable_task_ids(tasks) -> list:
    """Just the ids ``plan_offline`` finds solvable, in input order."""
    return plan_offline(tasks)["solvable"]


def solve(task: dict, workdir: str) -> dict:
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    kind = task.get("kind")
    if kind == "demo":
        reference = Path(task["reference"])
        if not reference.is_file():
            raise FileNotFoundError(f"reference artifact missing: {reference}")
        shutil.copyfile(reference, work / "index.html")
    elif kind == "standard":
        handler = HANDLERS.get(task["id"])
        if handler is None:
            raise KeyError(f"offline engine has no handler for standard task {task['id']!r}")
        handler(task["input"], work)
    else:
        raise ValueError(f"unknown task kind: {kind!r}")
    return {"engine": "offline", "usage": dict(ZERO_USAGE)}
