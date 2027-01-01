"""Offline vibe build-plan flow: spec + DAG plan -> ordered build stages.

Composes the existing vibe stages without running any of them:

* spec summary/structure -- ``vibe.spec.validate_spec`` / ``normalise_spec``
  plus a rendered ``spec.md`` re-checked with ``check_spec_md`` (the same
  artifact proof ``vibe.plan.check_run_dir`` applies on disk);
* plan structure -- the spec's ordered ``plan_steps`` and implementation file
  list, cross-checked against the tasks that claim to build them;
* DAG scheduling -- ``vibe.dag.validate_tasks`` / ``mapping_errors`` /
  ``parallel_waves`` / ``validate_waves`` (file-conflict aware waves).

From a spec/plan input it produces the ordered build stages (one per wave),
the parallelism waves, blockers, and an estimated free-worker slot budget
(peak slots, cap-batched rounds, best-of-3 attempts for hard tasks).

It builds, sends and writes nothing: no I/O, no network, no model calls, and
the input is never mutated.  Payload text (titles, summaries, statements,
purposes, file paths, test ids) is never echoed back -- only structural ids
(task / acceptance ids, which are regex-validated upstream) and counts.
Anything malformed fails closed: ``status="blocked"``, no stages, and
blockers named by code with an error count, never by quoting the input.
A spec on its own blocks too -- tasks are never invented from plan steps.
"""
from __future__ import annotations


from .vibe.client import VibeError
from .vibe.dag import (
    mapping_errors,
    normalise_tasks,
    parallel_waves,
    paths_conflict,
    tasks_conflict,
    validate_tasks,
    validate_waves,
)
from .vibe.spec import (
    KNOWN_SECTIONS,
    check_spec_md,
    normalise_spec,
    render_spec_md,
    validate_spec,
)

__all__ = ["compose_vibe_build_plan"]

# Bounds so a hostile/huge input cannot make scheduling quadratic without
# limit (parallel_waves compares file conflicts within waves).
_MAX_TASKS = 512
_MAX_ACCEPTANCE = 256
_MAX_SPEC_FILES = 1024
_MAX_WORKER_CAP = 1024


def _blocker(code: str, detail: str, count: int = 1) -> dict:
    return {"code": code, "detail": detail, "count": count}


def _blocked(blockers: list[dict], *, spec_summary=None, cap=None) -> dict:
    return {
        "status": "blocked",
        "ready": False,
        "spec": spec_summary,
        "phases": [],
        "plan": None,
        "waves": [],
        "stages": [],
        "worker_slots": {
            "requested_cap": cap if isinstance(cap, int) and not isinstance(cap, bool) else None,
            "estimated_peak_slots": 0,
            "estimated_rounds": 0,
            "estimated_task_attempts": 0,
        },
        "blockers": blockers,
        "warnings": [],
    }


def _split_input(spec, plan):
    """Accept ``(spec, plan)`` or one combined ``{"spec":..., "dag"/"plan":...}``."""
    if plan is None and isinstance(spec, dict) and isinstance(spec.get("spec"), dict):
        combined = spec
        plan = combined.get("dag", combined.get("plan"))
        if plan is None and "tasks" in combined:
            plan = {"tasks": combined.get("tasks"), "waves": combined.get("waves")}
        spec = combined["spec"]
    if isinstance(plan, dict) and isinstance(plan.get("dag"), dict):
        plan = plan["dag"]
    if isinstance(plan, list):
        plan = {"tasks": plan}
    return spec, plan


def _spec_summary(spec: dict) -> dict:
    return {
        "sections": list(KNOWN_SECTIONS),
        "goals": len(spec["goals"]),
        "non_goals": len(spec["non_goals"]),
        "requirements": len(spec["requirements"]),
        "plan_steps": len(spec["plan_steps"]),
        "conventions": len(spec["implementation"]["conventions"]),
        "implementation_files": len(spec["implementation"]["files"]),
        "converge_items": len(spec["converge"]),
        "acceptance_checks": len(spec["acceptance"]),
        "mapped_tests": sum(len(ac["tests"]) for ac in spec["acceptance"]),
    }


def _classify_task_errors(errors: list[str]) -> list[dict]:
    """Group validate_tasks errors by cause; raw messages may quote payload."""
    groups = {"missing_dependency": 0, "dependency_cycle": 0, "invalid_tasks": 0}
    for err in errors:
        if "unknown dependency" in err:
            groups["missing_dependency"] += 1
        elif "cycle" in err or "depends on itself" in err:
            groups["dependency_cycle"] += 1
        else:
            groups["invalid_tasks"] += 1
    details = {
        "missing_dependency": "a task depends on a task id that does not exist",
        "dependency_cycle": "task dependencies form a cycle",
        "invalid_tasks": "task list failed DAG validation",
    }
    return [_blocker(code, details[code], n) for code, n in groups.items() if n]


def _ac_key(ac_id: str):
    suffix = ac_id.rsplit("-", 1)[-1]
    return (0, int(suffix)) if suffix.isdigit() else (1, ac_id)


def compose_vibe_build_plan(spec, plan=None, *, max_free_workers=None) -> dict:
    """Compose a spec + DAG plan into ordered build stages.  Pure and offline.

    ``spec`` is a raw/normalised vibe spec dict (or a combined
    ``{"spec": ..., "dag": ...}`` dict); ``plan`` is ``{"tasks": [...]}``
    with optional stored ``"waves"``, or a bare task list.
    ``max_free_workers`` optionally caps how many free workers may run at
    once; waves wider than the cap are batched into sequential rounds.
    """
    spec, plan = _split_input(spec, plan)
    blockers: list[dict] = []

    cap = max_free_workers
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int)
                            or not 1 <= cap <= _MAX_WORKER_CAP):
        blockers.append(_blocker(
            "invalid_worker_cap",
            f"max_free_workers must be an integer between 1 and {_MAX_WORKER_CAP}"))

    # --- spec summary / structure -------------------------------------------
    normalised_spec = None
    spec_summary = None
    if not isinstance(spec, dict):
        blockers.append(_blocker("invalid_spec", "spec must be an object"))
    else:
        acceptance = spec.get("acceptance")
        impl = spec.get("implementation")
        files = impl.get("files") if isinstance(impl, dict) else None
        if isinstance(acceptance, list) and len(acceptance) > _MAX_ACCEPTANCE:
            blockers.append(_blocker("input_too_large", "too many acceptance checks",
                                     len(acceptance)))
        elif isinstance(files, list) and len(files) > _MAX_SPEC_FILES:
            blockers.append(_blocker("input_too_large", "too many implementation files",
                                     len(files)))
        else:
            errors = validate_spec(spec)
            if errors:
                blockers.append(_blocker("invalid_spec",
                                         "spec failed validation", len(errors)))
            else:
                normalised_spec = normalise_spec(spec)
                spec_summary = _spec_summary(normalised_spec)
                paths = [f["path"] for f in normalised_spec["implementation"]["files"]]
                if len(set(paths)) != len(paths):
                    blockers.append(_blocker(
                        "duplicate_spec_files",
                        "spec implementation file list contains duplicates",
                        len(paths) - len(set(paths))))

    # --- plan structure / DAG ------------------------------------------------
    tasks = None
    supplied_waves = None
    if not isinstance(plan, dict) or "tasks" not in plan:
        blockers.append(_blocker(
            "missing_tasks",
            "a DAG plan with a tasks list is required; tasks are not invented"))
    elif isinstance(plan["tasks"], list) and len(plan["tasks"]) > _MAX_TASKS:
        blockers.append(_blocker("input_too_large", "too many tasks",
                                 len(plan["tasks"])))
    else:
        errors = validate_tasks({"tasks": plan["tasks"]})
        if errors:
            blockers.extend(_classify_task_errors(errors))
        else:
            tasks = normalise_tasks({"tasks": plan["tasks"]})
            supplied_waves = plan.get("waves")

    if blockers:
        return _blocked(blockers, spec_summary=spec_summary, cap=cap)
    assert normalised_spec is not None and tasks is not None  # blockers empty

    # --- composed cross-checks the single stages do not do alone ------------
    mapping = mapping_errors(normalised_spec, tasks)
    if mapping:
        blockers.append(_blocker(
            "mapping_mismatch",
            "acceptance checks and task tests do not map exactly both ways",
            len(mapping)))

    spec_paths = [f["path"] for f in normalised_spec["implementation"]["files"]]
    task_paths = sorted({f for t in tasks for f in t["files"]})
    uncovered = [p for p in spec_paths
                 if not any(paths_conflict(p, tp) for tp in task_paths)]
    if uncovered:
        blockers.append(_blocker(
            "uncovered_spec_files",
            "spec implementation files owned by no task", len(uncovered)))
    unknown = [p for p in task_paths
               if not any(paths_conflict(p, sp) for sp in spec_paths)]
    if unknown:
        blockers.append(_blocker(
            "unknown_task_files",
            "task files absent from the spec implementation file list", len(unknown)))

    # --- scheduling -----------------------------------------------------------
    waves = None
    waves_source = "computed"
    computed_waves = None
    try:
        computed_waves = parallel_waves(tasks)
    except VibeError:
        blockers.append(_blocker("dependency_cycle",
                                 "task dependencies form a cycle"))
    if supplied_waves is not None:
        wave_errors = (validate_waves(tasks, supplied_waves)
                       if isinstance(supplied_waves, list)
                       else ["waves must be a list"])
        if wave_errors:
            blockers.append(_blocker("invalid_waves",
                                     "supplied waves failed validation",
                                     len(wave_errors)))
        else:
            waves = [list(wave) for wave in supplied_waves]
            waves_source = "supplied"
    elif computed_waves is not None:
        waves = computed_waves

    # Artifact proof: the spec.md this plan would hand to BUILD must re-parse.
    if waves is not None:
        rendered_errors = check_spec_md(
            render_spec_md(normalised_spec, tasks, waves))
        if rendered_errors:
            blockers.append(_blocker(
                "spec_render_invalid",
                "rendered spec.md failed its acceptance-check proof",
                len(rendered_errors)))

    if blockers or waves is None:
        return _blocked(blockers, spec_summary=spec_summary, cap=cap)

    # --- stages, warnings, worker-slot estimate ------------------------------
    by_id = {t["id"]: t for t in tasks}
    width = max((len(wave) for wave in waves), default=0)
    effective_cap = cap if cap is not None else width
    stages = []
    rounds = 0
    for index, wave in enumerate(waves, 1):
        batches = [wave[i:i + effective_cap]
                   for i in range(0, len(wave), effective_cap)] if wave else []
        rounds += len(batches)
        stages.append({
            "stage": index,
            "kind": "build_wave",
            "task_ids": list(wave),
            "task_count": len(wave),
            "batches": batches,
            "depends_on_task_ids": sorted(
                {d for tid in wave for d in by_id[tid]["depends_on"]}),
            "acceptance_ids": sorted(
                {ac for tid in wave for ac in by_id[tid]["acceptance"]},
                key=_ac_key),
            "hard_task_ids": [tid for tid in wave if by_id[tid]["hard"]],
            "file_count": len({f for tid in wave for f in by_id[tid]["files"]}),
            "worker_slots_needed": len(wave),
        })

    # Longest dependency chain; waves guarantee deps sit in earlier stages.
    depth: dict[str, int] = {}
    for wave in waves:
        for tid in wave:
            deps = by_id[tid]["depends_on"]
            depth[tid] = 1 + max((depth[d] for d in deps), default=0)
    hard = sum(1 for t in tasks if t["hard"])

    warnings: list[dict] = []
    conflict_pairs = sum(
        1 for i, a in enumerate(tasks) for b in tasks[i + 1:]
        if tasks_conflict(a, b))
    if conflict_pairs:
        warnings.append(_blocker(
            "file_conflicts_serialised",
            "task pairs sharing a file are serialised into different waves",
            conflict_pairs))
    if cap is not None and width > cap:
        warnings.append(_blocker(
            "worker_cap_queues_tasks",
            "widest wave exceeds the free-worker cap; excess tasks queue "
            "into later rounds", width - cap))
    if (waves_source == "supplied" and computed_waves is not None
            and len(waves) > len(computed_waves)):
        warnings.append(_blocker(
            "supplied_waves_not_minimal",
            "supplied waves use more sequential stages than the computed "
            "schedule", len(waves) - len(computed_waves)))
    if hard:
        warnings.append(_blocker(
            "hard_tasks_best_of_3",
            "hard tasks are budgeted best-of-3 attempts", hard))

    return {
        "status": "ready",
        "ready": True,
        "spec": spec_summary,
        "phases": [
            {"phase": "specify",
             "acceptance_checks": spec_summary["acceptance_checks"],
             "mapped_tests": spec_summary["mapped_tests"]},
            {"phase": "plan",
             "plan_steps": spec_summary["plan_steps"],
             "implementation_files": spec_summary["implementation_files"]},
            {"phase": "build", "tasks": len(tasks), "waves": len(waves)},
            {"phase": "converge",
             "converge_items": spec_summary["converge_items"],
             "acceptance_checks": spec_summary["acceptance_checks"]},
        ],
        "plan": {
            "tasks": len(tasks),
            "hard_tasks": hard,
            "waves": len(waves),
            "max_wave_width": width,
            "critical_path_tasks": max(depth.values(), default=0),
            "waves_source": waves_source,
            "ideal_parallel_speedup": round(len(tasks) / len(waves), 3) if waves else 0,
        },
        "waves": waves,
        "stages": stages,
        "worker_slots": {
            "requested_cap": cap,
            "estimated_peak_slots": min(effective_cap, width),
            "estimated_rounds": rounds,
            "estimated_task_attempts": len(tasks) + 2 * hard,
            "sequential_waves": len(waves),
        },
        "blockers": [],
        "warnings": warnings,
    }
