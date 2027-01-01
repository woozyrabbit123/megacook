"""megacook vibe-coding plan stage: INTAKE -> SPEC -> DAG.

Turns one plain-language request into the three artifacts every later stage
(BUILD / TEST / SEE / REVIEW / PR) reads from:

``01-intake.json``
    the normalised request: filled-in defaults recorded as assumptions, plus
    questions kept only when the answer would change the build.
``spec.md`` / ``02-spec.json``
    a testable specification in Spec Kit order (Specify, Plan, Tasks,
    Implement, Converge) whose acceptance checks each map to concrete tests.
``dag.json``
    the task DAG: every task owns its files, dependencies and test; tasks that
    share a file are serialised into different waves, the rest run in parallel.

Only free models from the local megacook router are used, and nothing is
written outside the run directory.

Public API::

    from megacook.vibe import plan_request, check_run_dir, RouterClient, VibeError
"""
from .client import (
    ROLE_PREFS,
    VIBE_ROLES,
    RouterClient,
    VibeError,
    available_free_models,
    stage_candidates,
)
from .dag import (
    mapping_errors,
    parallel_waves,
    paths_conflict,
    render_dag_md,
    tasks_conflict,
    validate_dag,
    validate_tasks,
    validate_waves,
)
from .build import VibeBuildError, build_plan, build_status, scope_violations
from .intake import normalise_intake, run_intake, validate_intake
from .plan import check_run_dir, plan_request
from .spec import (
    check_spec_md,
    parse_spec_md,
    render_spec_md,
    validate_spec,
)

__all__ = [
    "ROLE_PREFS",
    "VIBE_ROLES",
    "RouterClient",
    "VibeError",
    "available_free_models",
    "stage_candidates",
    "mapping_errors",
    "parallel_waves",
    "paths_conflict",
    "render_dag_md",
    "tasks_conflict",
    "validate_dag",
    "validate_tasks",
    "validate_waves",
    "normalise_intake",
    "run_intake",
    "validate_intake",
    "check_run_dir",
    "plan_request",
    "check_spec_md",
    "parse_spec_md",
    "render_spec_md",
    "validate_spec",
    "VibeBuildError",
    "build_plan",
    "build_status",
    "scope_violations",
]
