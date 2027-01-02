"""Offline council dry-run flow: plan a council run without running it.

Composes the three council pieces that already exist, and nothing else:

  * ``council.common``  -- task inventory (``load_tasks``/``load_task``),
    seat model defaults, transports, suite hashing;
  * ``council.verify``  -- the protected artifacts (scoreboard/rollup) a
    planned output must not clobber, snapshotted by hash, never echoed;
  * ``council.rollup``  -- ``build_rollup([])`` as the skeleton the real
    run's scoreboard rows would later fill in.

Given council task inputs (task dicts, task ids from the inventory, or
``None`` for the whole inventory) it produces one JSON-able plan: the
seat/task assignment (solo, proposer, falsifier, arbiter, grader -- the
``run_council`` call order), a protected-path verdict for every planned
output, and the rollup skeleton with the planned tasks in place.

It runs no models (``council.model_client``/``run_council`` are never
imported), sends nothing, writes nothing, and never echoes task contents
(prompts, titles, ground truth): only ids, types, sizes and hashes.
Malformed input raises :class:`CouncilDryRunError` naming the field and
index, never the offending value.

The ``council`` package lives at the repo root, not inside ``megacook``,
so this module works from a repo checkout (like ``tests/test_council.py``).

    python3 -m megacook.council_dry_run [--task ID ...] [--out PATH ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

try:
    from council import common, verify
    from council.rollup import build_rollup
except ImportError as exc:  # installed megacook without the repo checkout
    raise ImportError(
        "megacook.council_dry_run needs the repo checkout: the council/ "
        "package (common/verify/rollup) is not part of the installed "
        "megacook package") from exc

SCHEMA = "council-dry-run/1"
MAX_TASKS = 512
MAX_TEXT_CHARS = 1_000_000
MAX_MODEL_CHARS = 200

# run_council.CALL_ROLES order; defaults are the same common.* constants
# run_council.DEFAULT_MODELS is built from (solo and proposer share a model
# by design; every other seat must differ -- see _SEAT_CONFLICTS).
SEAT_ORDER = ("solo", "proposer", "falsifier", "arbiter", "grader")
DEFAULT_MODELS = {
    "solo": common.SOLO_MODEL,
    "proposer": common.SOLO_MODEL,
    "falsifier": common.FALSIFIER_MODEL,
    "arbiter": common.ARBITER_MODEL,
    "grader": common.GRADER_MODEL,
}
_SEAT_CONFLICTS = (
    ("proposer", "falsifier"), ("proposer", "arbiter"), ("falsifier", "arbiter"),
    ("solo", "grader"), ("proposer", "grader"), ("falsifier", "grader"),
    ("arbiter", "grader"),
)
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}\Z")
_TYPE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_REQUIRED_TEXT = ("title", "prompt", "answer_hint", "ground_truth")


class CouncilDryRunError(ValueError):
    """Malformed dry-run input. Messages name fields/indexes, never values."""


def _blind_labels(run_id, task_id):
    """Same deterministic X/Y mapping as run_council.blind_map.

    Replicated (not imported) so the dry run never loads the model client;
    tests pin this against the real function so the two cannot drift.
    """
    digest = hashlib.sha256(f"{run_id}:{task_id}".encode()).hexdigest()
    if int(digest[:8], 16) % 2 == 0:
        return {"X": "solo", "Y": "council"}
    return {"X": "council", "Y": "solo"}


def _validate_task(task, index):
    where = f"tasks[{index}]"
    if not isinstance(task, dict):
        raise CouncilDryRunError(f"{where} must be a task object or task id")
    tid = task.get("id")
    if not isinstance(tid, str) or not _ID_RE.match(tid):
        raise CouncilDryRunError(f"{where}.id must be a slug-like string")
    ttype = task.get("type")
    if not isinstance(ttype, str) or not _TYPE_RE.match(ttype):
        raise CouncilDryRunError(f"{where}.type must be a slug-like string")
    for field in _REQUIRED_TEXT:
        value = task.get(field)
        if not isinstance(value, str) or not value.strip():
            raise CouncilDryRunError(f"{where}.{field} must be non-empty text")
        if len(value) > MAX_TEXT_CHARS:
            raise CouncilDryRunError(f"{where}.{field} exceeds {MAX_TEXT_CHARS} chars")
    spec = task.get("verify")
    if not isinstance(spec, dict):
        raise CouncilDryRunError(f"{where}.verify must be an object")
    if not isinstance(spec.get("kind"), str) or spec["kind"] not in verify.VERIFIERS:
        raise CouncilDryRunError(
            f"{where}.verify.kind must be one of {sorted(verify.VERIFIERS)}")
    if "params" in spec and not isinstance(spec["params"], dict):
        raise CouncilDryRunError(f"{where}.verify.params must be an object")
    try:  # the plan hashes verify; it must be plain JSON data
        common.canonical_json(spec)
    except (TypeError, ValueError, RecursionError):
        raise CouncilDryRunError(f"{where}.verify must be JSON-serialisable") from None
    return task


def _resolve_tasks(tasks):
    """Return (task dicts, source) for None / ids / dicts; reject the rest."""
    if tasks is None:
        loaded = common.load_tasks()
        return [_validate_task(t, i) for i, t in enumerate(loaded)], "council/tasks"
    if isinstance(tasks, (str, bytes, dict)) or not hasattr(tasks, "__iter__"):
        raise CouncilDryRunError("tasks must be None or an iterable of tasks/task ids")
    items = list(tasks)
    if not items:
        raise CouncilDryRunError("tasks must not be empty (use None for the inventory)")
    if len(items) > MAX_TASKS:
        raise CouncilDryRunError(f"tasks exceeds {MAX_TASKS} entries")
    resolved, origins = [], set()
    for i, item in enumerate(items):
        if isinstance(item, str):
            try:
                item = common.load_task(item)
            except KeyError:
                raise CouncilDryRunError(f"tasks[{i}] is not a known council task id") from None
            origins.add("council/tasks")
        else:
            origins.add("supplied")
        resolved.append(_validate_task(item, i))
    seen = set()
    for i, task in enumerate(resolved):
        if task["id"] in seen:
            raise CouncilDryRunError(f"tasks[{i}] duplicates an earlier task id")
        seen.add(task["id"])
    source = origins.pop() if len(origins) == 1 else "mixed"
    return resolved, source


def _resolve_models(models):
    resolved = dict(DEFAULT_MODELS)
    if models is None:
        return resolved
    if not isinstance(models, dict):
        raise CouncilDryRunError("models must be an object mapping seat to model id")
    for seat, model in models.items():
        if seat not in SEAT_ORDER:
            raise CouncilDryRunError(f"models has an unknown seat (expected {list(SEAT_ORDER)})")
        if (not isinstance(model, str) or not model or len(model) > MAX_MODEL_CHARS
                or any(ch.isspace() or ord(ch) < 32 for ch in model)):
            raise CouncilDryRunError(f"models.{seat} must be a model id without whitespace")
        resolved[seat] = model
    return resolved


def _resolve_paths(paths, field):
    """Normalise planned/protected paths; relative ones anchor at the repo."""
    if paths is None:
        return []
    if isinstance(paths, (str, Path)):
        paths = [paths]
    if not hasattr(paths, "__iter__"):
        raise CouncilDryRunError(f"{field} must be a path or iterable of paths")
    resolved = []
    for i, raw in enumerate(paths):
        if not isinstance(raw, (str, Path)) or not str(raw).strip() or "\0" in str(raw):
            raise CouncilDryRunError(f"{field}[{i}] must be a non-empty path")
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = common.REPO_ROOT / path
        # resolve() follows symlinks for the existing part, so a link onto a
        # protected artifact is caught, and ../ segments are normalised.
        try:
            resolved.append(path.resolve())
        except (OSError, RuntimeError):  # e.g. symlink loop
            raise CouncilDryRunError(f"{field}[{i}] cannot be resolved") from None
    return resolved


def _display(path):
    try:
        return path.relative_to(common.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _protected_verdict(output_paths, extra_protected):
    """Verdict per planned output against verify's protected artifacts.

    The scoreboard is the one protected file a real run appends to on
    purpose (guarded by snapshot/restore during grading), so planning to
    append there is ``guarded_append``; planning to write the rollup, an
    extra-protected path, a directory, or the same output twice blocks.
    """
    protected = [p.resolve() for p in verify.protected_paths()]
    extra = _resolve_paths(extra_protected, "extra_protected")
    scoreboard = common.SCOREBOARD.resolve()
    outputs, blocked, seen = [], [], set()
    for path in output_paths:
        match = next((p for p in protected
                      if path == p or path.is_relative_to(p)), None)
        extra_match = next((p for p in extra
                            if path == p or path.is_relative_to(p)), None)
        if path in seen:
            verdict = "blocked_duplicate"
        elif path.is_dir():
            verdict = "blocked_directory"
        elif extra_match is not None:
            verdict = "blocked_protected"
            match = match if match is not None else extra_match
        elif match is not None and match == scoreboard and path == scoreboard:
            verdict = "guarded_append"
        elif match is not None:
            verdict = "blocked_protected"
        else:
            verdict = "clear"
        seen.add(path)
        if verdict.startswith("blocked"):
            blocked.append(f"output_{verdict}:{_display(path)}")
        outputs.append({
            "path": _display(path),
            "verdict": verdict,
            "protected_match": _display(match) if match is not None else None,
            "exists": path.exists(),
        })
    # Snapshot the protected artifacts by hash/size only; bytes are dropped,
    # contents never enter the plan. Unreadable artifacts fail closed.
    snapshot, unreadable = {}, False
    try:
        snapshot = verify.snapshot_protected()
    except OSError:
        unreadable = True
    entries = []
    for path in verify.protected_paths():
        data = snapshot.get(str(path))
        entries.append({
            "path": _display(path.resolve()),
            "exists": data is not None,
            "size_bytes": len(data) if data is not None else None,
            "sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
        })
    if unreadable:
        blocked.append("protected_snapshot_unreadable")
    return {
        "ok": not blocked,
        "protected": entries,
        "extra_protected": [_display(p) for p in extra],
        "outputs": outputs,
    }, blocked


def _rollup_skeleton(tasks, models, by_type):
    """build_rollup([]) shaped for the planned tasks; nothing scored yet."""
    skeleton = build_rollup([])
    skeleton.update({
        "dry_run": True,
        "status": "planned_not_scored",
        "generated_at": None,  # a dry run is deterministic; no clock read
        "tasks_planned": len(tasks),
        "keep": [],
        "drop": [],
        "by_task": [{
            "task_id": t["id"], "task_type": t["type"], "status": "planned",
            "winner": None, "score_solo": None, "score_council": None,
            "proposal_score": None, "agree": None, "grader_agrees": None,
            "calls_solo": None, "calls_council": None,
            "time_s": {"solo": None, "council": None},
            "falsifier_verdict": None, "arbiter_changed": None,
        } for t in tasks],
        "routing": {
            ttype: {"council": 0, "solo": 0, "tie": 0,
                    "planned": count, "recommend": "hold"}
            for ttype, count in sorted(by_type.items())
        },
    })
    planned_models = {}
    for seat in SEAT_ORDER:
        entry = planned_models.setdefault(models[seat], {
            "roles": [], "tasks": 0, "wins": 0, "losses": 0, "ties": 0,
            "planned_tasks": len(tasks)})
        entry["roles"].append(seat)
    skeleton["models"] = planned_models
    skeleton["cost"]["planned_calls"] = {
        "solo": len(tasks), "council": 3 * len(tasks),
        "grader": len(tasks), "total": len(SEAT_ORDER) * len(tasks),
    }
    return skeleton


def council_dry_run(tasks=None, *, models=None, run_id="dry-run",
                    output_paths=None, extra_protected=()):
    """Plan a council run offline. See module docstring for the contract.

    ``output_paths=None`` plans the default scoreboard append; pass ``[]``
    for no planned outputs. Relative paths anchor at the repo root.
    """
    if (not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 128
            or any(ord(ch) < 32 for ch in run_id)):
        raise CouncilDryRunError("run_id must be a short non-empty string")
    resolved_tasks, source = _resolve_tasks(tasks)
    resolved_models = _resolve_models(models)
    planned_outputs = ([common.SCOREBOARD.resolve()] if output_paths is None
                       else _resolve_paths(output_paths, "output_paths"))
    protected, blocked = _protected_verdict(planned_outputs, extra_protected)

    conflicts = [f"seat_conflict:{a}={b}" for a, b in _SEAT_CONFLICTS
                 if resolved_models[a] == resolved_models[b]]
    blocked = conflicts + blocked
    by_type = Counter(t["type"] for t in resolved_tasks)
    n = len(resolved_tasks)
    return {
        "schema": SCHEMA,
        "dry_run": True,
        "ready": not blocked,
        "blocked_reasons": blocked,
        "run_id": run_id,
        "inventory": {
            "source": source,
            "tasks": n,
            "by_type": dict(sorted(by_type.items())),
            "by_verify_kind": dict(sorted(
                Counter(t["verify"]["kind"] for t in resolved_tasks).items())),
            "suite_sha256": common.suite_sha256(resolved_tasks),
        },
        "seats": [{
            "seat": seat,
            "model": resolved_models[seat],
            "transport": common.transport(resolved_models[seat]),
            "tasks": n,
            "calls_planned": n,
        } for seat in SEAT_ORDER],
        "assignments": [{
            "task_id": t["id"],
            "task_type": t["type"],
            "verify_kind": t["verify"]["kind"],
            "status": "planned",
            "prompt_chars": len(t["prompt"]),
            "answer_hint_chars": len(t["answer_hint"]),
            "task_sha256": common.sha256_text(common.canonical_json(
                {"id": t["id"], "prompt": t["prompt"], "verify": t["verify"]})),
            "blind_labels": _blind_labels(run_id, t["id"]),
            "seats": dict(resolved_models),
            "calls_planned": len(SEAT_ORDER),
        } for t in resolved_tasks],
        "protected_paths": protected,
        "rollup_skeleton": _rollup_skeleton(resolved_tasks, resolved_models, by_type),
        "totals": {
            "tasks": n,
            "model_calls_planned": len(SEAT_ORDER) * n,
            "model_calls_made": 0,
            "writes_made": 0,
            "spend_planned_usd": 0.0,
        },
    }


def format_council_dry_run(plan):
    """One-screen text summary of a plan (ids/seats/verdicts only)."""
    lines = [
        f"council dry-run {plan['run_id']}: "
        f"{'READY' if plan['ready'] else 'BLOCKED'} "
        f"({plan['inventory']['tasks']} tasks from {plan['inventory']['source']}, "
        f"{plan['totals']['model_calls_planned']} model calls planned, "
        "0 made, 0 writes, $0)",
    ]
    for seat in plan["seats"]:
        lines.append(f"  seat {seat['seat']:<10} {seat['model']} "
                     f"via {seat['transport']} x{seat['calls_planned']}")
    for assignment in plan["assignments"]:
        lines.append(f"  task {assignment['task_id']} [{assignment['task_type']}] "
                     f"verify={assignment['verify_kind']} "
                     f"prompt={assignment['prompt_chars']} chars")
    for output in plan["protected_paths"]["outputs"]:
        lines.append(f"  output {output['path']}: {output['verdict']}")
    for reason in plan["blocked_reasons"]:
        lines.append(f"  blocked: {reason}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Offline council dry-run: seat/task plan, protected-path "
                    "verdict and rollup skeleton. No models, no writes.")
    ap.add_argument("--task", action="append", default=[],
                    help="council task id (repeatable; default: whole inventory)")
    ap.add_argument("--out", action="append", default=None,
                    help="planned output path (repeatable; default: scoreboard)")
    ap.add_argument("--extra-protected", action="append", default=[],
                    help="extra path a planned output must not touch")
    ap.add_argument("--run-id", default="dry-run")
    ap.add_argument("--format", choices=("json", "text"), default="json")
    for seat in SEAT_ORDER:
        ap.add_argument(f"--{seat}-model", default=None)
    args = ap.parse_args(argv)
    models = {seat: getattr(args, f"{seat}_model") for seat in SEAT_ORDER
              if getattr(args, f"{seat}_model") is not None}
    try:
        plan = council_dry_run(
            args.task or None, models=models or None, run_id=args.run_id,
            output_paths=args.out, extra_protected=args.extra_protected)
    except CouncilDryRunError as exc:
        print(f"council dry-run: {exc}", file=sys.stderr)
        return 2
    if args.format == "text":
        print(format_council_dry_run(plan))
    else:
        print(json.dumps(plan, indent=1, sort_keys=True))
    return 0 if plan["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
