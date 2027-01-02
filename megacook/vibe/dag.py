"""DAG stage: split the spec into small tasks with file ownership, dependencies and tests.

Invariants enforced here (the proof the pipeline relies on):

* every task owns a non-empty set of repo-relative files, a test id, and the
  acceptance-check ids it satisfies;
* dependencies exist, are acyclic, and no task depends on itself;
* every acceptance check is covered by at least one task, every task's test is
  one of the tests mapped to each check it claims, and every test a check maps
  to is owned by some task covering that check -- i.e. acceptance checks map
  exactly onto task tests, both directions;
* ``parallel_waves`` schedules tasks so two tasks that share a file are NEVER in
  the same wave, while tasks with disjoint files run together.
"""
from __future__ import annotations

import fnmatch
import re

from .client import VibeError, clean_path, is_test_ref, nonempty_str, valid_file_pattern

TASK_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")

DAG_SYSTEM = """You are the DAG stage of a vibe-coding pipeline. Split the specification into small build tasks a single worker can finish. You never write application code.

Rules:
- Each task has an id (T-1, T-2, ...), a short title, the exact files it may touch (repo-relative paths drawn from the spec's file list), the ids of the tasks it depends on, and ONE test id copied exactly from the spec's acceptance checks.
- A task lists the acceptance check ids it satisfies in "acceptance".
- The mapping must be exact in both directions: every acceptance check in the spec is covered by at least one task; every test a check maps to appears as some covering task's "test"; a task's "test" must be one of the tests mapped to every check in its "acceptance".
- Only reference acceptance check ids that exist in the spec.
- "files" must be non-empty; keep each task's file list as narrow and disjoint as possible: tasks for different modules must not share a file, and only a task that really edits a shared file (e.g. index.html) should list it. Two tasks that share a file must be ordered with "depends_on". Independent tasks stay dependency-free so they run in parallel. Aim for at most 8 tasks.
- Set "hard": true only on a task likely to need a best-of-3 attempt (tricky logic or integration); otherwise false.
- Never include secrets, credentials, keys or personal identifiers.
- Return ONLY one JSON object, compact: no indentation, no prose, no markdown fences."""

DAG_SCHEMA = """{
  "tasks": [
    {
      "id": "T-1",
      "title": "<short imperative title>",
      "files": ["index.html", "app.js"],
      "depends_on": [],
      "test": "tests/test_app.py::test_shell",
      "acceptance": ["AC-1"],
      "hard": false
    }
  ]
}"""


def build_dag_messages(spec: dict, repair: str | None = None) -> list:
    checks = spec.get("acceptance") or []
    files = ((spec.get("implementation") or {}).get("files")) or []
    payload = {
        "title": spec.get("title"),
        "summary": spec.get("summary"),
        "requirements": spec.get("requirements"),
        "files": files,
        "acceptance": checks,
    }
    import json as _json
    user = (
        "SPEC (JSON):\n" + _json.dumps(payload, indent=2)
        + "\n\nSplit this spec into build tasks. Copy acceptance ids and test ids EXACTLY as shown."
        + "\nReturn JSON with exactly this shape:\n" + DAG_SCHEMA
    )
    if repair:
        user += "\n\n" + repair
    return [{"role": "system", "content": DAG_SYSTEM},
            {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# File-conflict model
# ---------------------------------------------------------------------------

def _has_wildcard(path: str) -> bool:
    return any(c in path for c in "*?[")


def _fixed_prefix(path: str) -> str:
    idx = [path.find(c) for c in "*?[" if path.find(c) != -1]
    return path[:min(idx)] if idx else path


def _prefix_matches(prefix: str, path: str) -> bool:
    if not prefix:
        return False
    return path == prefix.rstrip("/") or path.startswith(prefix)


def paths_conflict(a: str, b: str) -> bool:
    """True when two file patterns may touch the same file (conservative).

    Exact matches, directory prefixes, fnmatch overlaps and glob patterns whose
    fixed prefixes overlap all count as a conflict.  Over-reporting is safe: the
    scheduler only serialises more, never less.
    """
    a = clean_path(a).rstrip("/")
    b = clean_path(b).rstrip("/")
    if not a or not b:
        return False
    if a == b:
        return True
    if a.startswith(b + "/") or b.startswith(a + "/"):
        return True
    if fnmatch.fnmatchcase(a, b) or fnmatch.fnmatchcase(b, a):
        return True
    wa, wb = _has_wildcard(a), _has_wildcard(b)
    if wa and _prefix_matches(_fixed_prefix(a), b):
        return True
    if wb and _prefix_matches(_fixed_prefix(b), a):
        return True
    if wa and wb:
        pa, pb = _fixed_prefix(a), _fixed_prefix(b)
        if pa and pb and (pa.startswith(pb) or pb.startswith(pa)):
            return True
    return False


def tasks_conflict(t1: dict, t2: dict) -> bool:
    return any(paths_conflict(a, b) for a in t1.get("files", ()) for b in t2.get("files", ()))


# ---------------------------------------------------------------------------
# Validation of the model's DAG reply
# ---------------------------------------------------------------------------

def _task_list(obj):
    if not isinstance(obj, dict):
        return None, ['top-level JSON must be an object with a "tasks" list']
    if "tasks" not in obj:
        return None, ['top-level JSON object must have a "tasks" list']
    tasks = obj["tasks"]
    if not isinstance(tasks, list):
        return None, ['"tasks" must be a list']
    return tasks, []


def validate_tasks(obj) -> list[str]:
    """Validate the raw DAG reply shape, ids, files, tests, dependencies and cycles."""
    tasks, errs = _task_list(obj)
    if tasks is None:
        return errs
    if not tasks:
        return ["tasks must contain at least one task"]
    seen: set[str] = set()
    ids: list[str] = []
    for i, t in enumerate(tasks):
        where = f"tasks[{i}]"
        if not isinstance(t, dict):
            errs.append(f"{where} must be an object")
            continue
        tid = t.get("id")
        if not isinstance(tid, str) or not TASK_ID_RE.match(tid.strip()):
            errs.append(f"{where}.id must be a short id like T-1")
        else:
            tid = tid.strip()
            if tid in seen:
                errs.append(f"duplicate task id {tid}")
            seen.add(tid)
            ids.append(tid)
            where = f"task {tid}"
        if not nonempty_str(t.get("title")):
            errs.append(f"{where}: title must be a non-empty string")
        files = t.get("files")
        if not isinstance(files, list) or not files:
            errs.append(f"{where}: files must be a non-empty list of repo-relative paths")
        else:
            cleaned = [clean_path(x) if isinstance(x, str) else x for x in files]
            for f in cleaned:
                if not valid_file_pattern(f):
                    errs.append(f"{where}: invalid file path {f!r} (relative, no spaces, no '..')")
            good = [f for f in cleaned if isinstance(f, str) and f.strip()]
            if len(set(good)) != len(good):
                errs.append(f"{where}: duplicate entries in files")
        deps = t.get("depends_on")
        if deps is None:
            errs.append(f"{where}: depends_on must be a list (use [] when none)")
        elif not isinstance(deps, list) or not all(isinstance(d, str) and d.strip() for d in deps):
            errs.append(f"{where}: depends_on must be a list of task ids")
        if not is_test_ref(t.get("test")):
            errs.append(f"{where}: test must be one concrete test id with no spaces "
                        "(e.g. tests/test_app.py::test_x)")
        acc = t.get("acceptance")
        if acc is None or not isinstance(acc, list) or not acc:
            errs.append(f"{where}: acceptance must be a non-empty list of acceptance check ids")
        elif not all(isinstance(a, str) and a.strip() for a in acc):
            errs.append(f"{where}: acceptance ids must be strings")
        if "hard" in t and not isinstance(t["hard"], bool):
            errs.append(f"{where}: hard must be true or false")

    # Dependency references and cycles, only over parseable ids.
    if ids:
        id_set = set(ids)
        graph: dict[str, set[str]] = {tid: set() for tid in ids}
        for t in tasks:
            if not isinstance(t, dict) or not isinstance(t.get("id"), str):
                continue
            tid = t["id"].strip()
            if tid not in graph:
                continue
            deps = t.get("depends_on")
            if not isinstance(deps, list):
                continue
            for d in deps:
                if not isinstance(d, str) or not d.strip():
                    continue
                d = d.strip()
                if d == tid:
                    errs.append(f"task {tid}: depends on itself")
                elif d not in id_set:
                    errs.append(f"task {tid}: unknown dependency {d}")
                else:
                    graph[tid].add(d)
        # Iterative DFS: the DAG comes from a model reply, so a dependency
        # chain longer than the recursion limit must still return errors
        # (or none), never raise RecursionError into the repair loop.
        mark: dict[str, int] = {}
        for tid in sorted(graph):
            if mark.get(tid) == 2:
                continue
            mark[tid] = 1
            stack = [tid]
            iters = [iter(sorted(graph.get(tid, ())))]
            while iters:
                advanced = False
                for d in iters[-1]:
                    state = mark.get(d)
                    if state == 1:
                        errs.append("dependency cycle: " + " -> ".join(stack + [d]))
                        continue
                    if state == 2:
                        continue
                    mark[d] = 1
                    stack.append(d)
                    iters.append(iter(sorted(graph.get(d, ()))))
                    advanced = True
                    break
                if not advanced:
                    mark[stack.pop()] = 2
                    iters.pop()
    return list(dict.fromkeys(errs))


def normalise_tasks(obj: dict) -> list[dict]:
    """Normalised task list (call only after ``validate_tasks`` passed)."""
    tasks = []
    for t in obj["tasks"]:
        files = []
        for f in t["files"]:
            f = clean_path(f)
            if f not in files:
                files.append(f)
        deps = []
        for d in t.get("depends_on") or []:
            d = d.strip()
            if d not in deps:
                deps.append(d)
        acc = []
        for a in t.get("acceptance") or []:
            a = a.strip().upper()
            if a not in acc:
                acc.append(a)
        tasks.append({
            "id": t["id"].strip(),
            "title": t["title"].strip(),
            "files": files,
            "depends_on": deps,
            "test": t["test"].strip(),
            "acceptance": acc,
            "hard": bool(t.get("hard", False)),
        })
    return tasks


def mapping_errors(spec: dict, tasks: list[dict]) -> list[str]:
    """Exact both-way mapping between acceptance checks (and their tests) and tasks."""
    errs: list[str] = []
    ac_by_id = {ac["id"]: ac for ac in spec.get("acceptance") or []}
    covered: dict[str, list[dict]] = {}
    for t in tasks:
        for ac_id in t.get("acceptance") or []:
            if ac_id not in ac_by_id:
                errs.append(f"task {t['id']}: unknown acceptance check {ac_id}")
                continue
            covered.setdefault(ac_id, []).append(t)
            if t["test"] not in ac_by_id[ac_id]["tests"]:
                errs.append(f"task {t['id']}: test {t['test']} is not mapped to {ac_id} in the spec")
    for ac_id, ac in ac_by_id.items():
        if ac_id not in covered:
            errs.append(f"{ac_id} is not covered by any task")
            continue
        owned = {t["test"] for t in covered[ac_id]}
        for test in ac["tests"]:
            if test not in owned:
                errs.append(f"{ac_id} maps to test {test} but no task covering {ac_id} owns that test")
    return list(dict.fromkeys(errs))


def validate_dag(obj, spec: dict) -> list[str]:
    """Full DAG validation: task shape/cycles plus the spec<->task test mapping."""
    errs = validate_tasks(obj)
    if errs:
        return errs
    return mapping_errors(spec, normalise_tasks(obj))


# ---------------------------------------------------------------------------
# Conflict-aware parallel scheduling
# ---------------------------------------------------------------------------

def parallel_waves(tasks: list[dict]) -> list[list[str]]:
    """Partition tasks into sequential waves.

    Within a wave no two tasks share a file and every dependency is already in
    an earlier wave, so a wave runs in parallel with zero file conflicts.
    Deterministic: depends only on the task set, not input order (ties break on
    task id).  Raises ``VibeError`` on a dependency cycle.
    """
    by_id = {t["id"]: t for t in tasks}
    indeg = {tid: len(set(t["depends_on"])) for tid, t in by_id.items()}
    children: dict[str, set[str]] = {tid: set() for tid in by_id}
    for t in tasks:
        for d in set(t["depends_on"]):
            if d in children:
                children[d].add(t["id"])
    ready = sorted(tid for tid, n in indeg.items() if n == 0)
    order: list[str] = []
    while ready:
        tid = ready.pop(0)
        order.append(tid)
        for c in sorted(children[tid]):
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
        ready.sort()
    if len(order) != len(by_id):
        raise VibeError("task DAG has a dependency cycle")
    waves: list[list[str]] = []
    wave_tasks: list[list[dict]] = []
    assigned: dict[str, int] = {}
    for tid in order:
        t = by_id[tid]
        lower = max((assigned[d] for d in set(t["depends_on"]) if d in assigned), default=-1) + 1
        w = lower
        while True:
            while len(waves) <= w:
                waves.append([])
                wave_tasks.append([])
            if not any(tasks_conflict(t, other) for other in wave_tasks[w]):
                break
            w += 1
        waves[w].append(tid)
        wave_tasks[w].append(t)
        assigned[tid] = w
    return [wave for wave in waves if wave]


def validate_waves(tasks: list[dict], waves: list[list[str]]) -> list[str]:
    """Check a stored wave partition against the task invariants."""
    errs: list[str] = []
    by_id = {t["id"]: t for t in tasks}
    seen: list[str] = []
    where: dict[str, int] = {}
    for wi, wave in enumerate(waves):
        if not isinstance(wave, list) or not wave:
            errs.append(f"wave {wi + 1} is empty or not a list")
            continue
        for tid in wave:
            if not isinstance(tid, str):
                errs.append(f"wave {wi + 1} has a non-string task id: {tid!r}")
                continue
            if tid not in by_id:
                errs.append(f"wave {wi + 1} names unknown task {tid}")
                continue
            if tid in where:
                errs.append(f"task {tid} appears in more than one wave")
                continue
            where[tid] = wi
            seen.append(tid)
        for i, a in enumerate(wave):
            for b in wave[i + 1:]:
                if (isinstance(a, str) and isinstance(b, str)
                        and a in by_id and b in by_id
                        and tasks_conflict(by_id[a], by_id[b])):
                    errs.append(f"tasks {a} and {b} share a file but are in the same wave {wi + 1}")
    missing = sorted(set(by_id) - set(where))
    if missing:
        errs.append("tasks missing from waves: " + ", ".join(missing))
    for tid, t in by_id.items():
        if tid not in where:
            continue
        for d in t["depends_on"]:
            if d in where and where[d] >= where[tid]:
                errs.append(f"task {tid} (wave {where[tid] + 1}) depends on {d} "
                            f"(wave {where[d] + 1}) which is not earlier")
    return list(dict.fromkeys(errs))


def render_dag_md(tasks: list[dict], waves: list[list[str]]) -> str:
    """Human-readable DAG view: the waves, then the task table."""
    lines = ["# Task DAG", "", "## Waves", ""]
    for i, wave in enumerate(waves, 1):
        lines.append(f"- Wave {i} (parallel): " + ", ".join(wave))
    lines += ["", "## Tasks", "",
              "| Task | Title | Files it may touch | Depends on | Test | Acceptance | Hard |",
              "|---|---|---|---|---|---|---|"]
    for t in tasks:
        files = ", ".join(f"`{f}`" for f in t["files"])
        deps = ", ".join(t["depends_on"]) or "—"
        acc = ", ".join(t["acceptance"])
        title = re.sub(r"[\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029]+", " ",
                       t["title"].replace("|", "\\|")).strip()
        lines.append(f"| {t['id']} | {title} | {files} | {deps} | `{t['test']}` | {acc} | "
                     f"{'yes' if t.get('hard') else 'no'} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Schedule analysis
# ---------------------------------------------------------------------------

_MAX_SCHEDULE_TASKS = 2000


def schedule_report(tasks: list[dict], limit: int = 20) -> dict:
    """Why a build takes as many waves as it does, and what to split first.

    ``parallel_waves`` gives the partition; this explains it: the critical
    path (longest dependency chain, so no schedule can beat it), each
    task's dependency depth vs its actual wave (the difference is delay
    caused purely by file conflicts), the widest wave, bottleneck tasks
    ranked by transitive dependents (delaying one delays all of those),
    and exact-file hotspots shared by several tasks.  Pure and read-only;
    malformed input (duplicate/unknown/self dependencies, cycles, absurd
    sizes) raises ``VibeError`` instead of producing a plausible report.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 1 <= limit <= 1000:
        raise VibeError("schedule report limit must be an integer in 1..1000")
    if not isinstance(tasks, list) or not tasks \
            or len(tasks) > _MAX_SCHEDULE_TASKS:
        raise VibeError(
            f"schedule report needs 1..{_MAX_SCHEDULE_TASKS} tasks")
    by_id: dict[str, dict] = {}
    for task in tasks:
        if not isinstance(task, dict):
            raise VibeError("schedule report tasks must be objects")
        tid = task.get("id")
        if not isinstance(tid, str) or not TASK_ID_RE.match(tid):
            raise VibeError("schedule report task id is invalid")
        if tid in by_id:
            raise VibeError(f"duplicate task id {tid}")
        deps = task.get("depends_on") or []
        files = task.get("files") or []
        if not isinstance(deps, list) or not isinstance(files, list) \
                or len(deps) > _MAX_SCHEDULE_TASKS or len(files) > 1000 \
                or not all(isinstance(d, str) for d in deps) \
                or not all(isinstance(f, str) and len(f) <= 512 for f in files):
            raise VibeError(f"task {tid}: depends_on/files are malformed")
        if tid in deps:
            raise VibeError(f"task {tid} depends on itself")
        by_id[tid] = {"id": tid, "depends_on": sorted(set(deps)),
                      "files": list(dict.fromkeys(files))}
    for tid, task in by_id.items():
        unknown = [d for d in task["depends_on"] if d not in by_id]
        if unknown:
            raise VibeError(f"task {tid} depends on unknown task(s)")
    clean = [by_id[tid] for tid in sorted(by_id)]
    waves = parallel_waves(clean)  # raises VibeError on a cycle
    wave_of = {tid: i for i, wave in enumerate(waves) for tid in wave}

    # Dependency depth + critical path (ties break on smallest id).
    depth: dict[str, int] = {}
    predecessor: dict[str, str | None] = {}

    # Iterative in wave order (dependencies sit in earlier waves): a deep
    # chain must not hit the recursion limit.
    for wave in waves:
        for tid in wave:
            deps = by_id[tid]["depends_on"]
            if deps:
                best = min(deps, key=lambda d: (-depth[d], d))
                depth[tid] = depth[best] + 1
                predecessor[tid] = best
            else:
                depth[tid] = 1
                predecessor[tid] = None
    end = min(by_id, key=lambda t: (-depth[t], t))
    critical_path = []
    cursor: str | None = end
    while cursor is not None:
        critical_path.append(cursor)
        cursor = predecessor[cursor]
    critical_path.reverse()

    # Transitive dependents via bitsets over the sorted id index.
    index = {tid: i for i, tid in enumerate(sorted(by_id))}
    children: dict[str, list[str]] = {tid: [] for tid in by_id}
    for tid, task in by_id.items():
        for dep in task["depends_on"]:
            children[dep].append(tid)
    dependents: dict[str, int] = {}

    for wave in reversed(waves):
        for tid in wave:
            bits = 0
            for child in children[tid]:
                bits |= (1 << index[child]) | dependents[child]
            dependents[tid] = bits
    bottlenecks = sorted(
        ({"id": tid, "transitive_dependents": dependents[tid].bit_count(),
          "depth": depth[tid], "wave": wave_of[tid] + 1}
         for tid in by_id),
        key=lambda r: (-r["transitive_dependents"], -r["depth"], r["id"]),
    )[:limit]

    file_tasks: dict[str, list[str]] = {}
    for tid in sorted(by_id):
        for path in by_id[tid]["files"]:
            file_tasks.setdefault(path, []).append(tid)
    hotspots = sorted(
        ({"file": path, "tasks": tids} for path, tids in file_tasks.items()
         if len(tids) > 1),
        key=lambda r: (-len(r["tasks"]), r["file"]),
    )[:limit]

    delayed = sorted(
        ({"id": tid, "depth": depth[tid], "wave": wave_of[tid] + 1,
          "conflict_delay_waves": wave_of[tid] - (depth[tid] - 1)}
         for tid in by_id if wave_of[tid] > depth[tid] - 1),
        key=lambda r: (-r["conflict_delay_waves"], r["id"]),
    )[:limit]
    return {
        "tasks": len(by_id),
        "waves": len(waves),
        "wave_sizes": [len(wave) for wave in waves],
        "max_parallelism": max(len(wave) for wave in waves),
        "critical_path": critical_path,
        "critical_path_length": len(critical_path),
        "conflict_delayed": delayed,
        "bottlenecks": bottlenecks,
        "file_hotspots": hotspots,
        "summary": (
            f"{len(by_id)} tasks in {len(waves)} waves "
            f"(max {max(len(wave) for wave in waves)} parallel); "
            f"critical path {len(critical_path)}: "
            + " -> ".join(critical_path)
            + (f"; {len(delayed)} task(s) delayed by file conflicts"
               if delayed else "; no file-conflict delay")),
    }
