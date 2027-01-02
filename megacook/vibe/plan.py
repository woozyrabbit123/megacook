"""Run the INTAKE -> SPEC -> DAG pipeline and check the artifacts on disk."""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ..config import state_dir
from .client import VibeError, ask_json, clean_path, nonempty_str
from .dag import (
    build_dag_messages,
    mapping_errors,
    normalise_tasks,
    parallel_waves,
    paths_conflict,
    render_dag_md,
    validate_dag,
    validate_tasks,
    validate_waves,
)
from .intake import run_intake, validate_intake
from .spec import check_spec_md, parse_spec_md, render_spec_md, run_spec, validate_spec


def run_dag(spec: dict, client, cfg: dict, *, calls: list, task_id: str,
            max_rounds: int = 3):
    """Run the DAG stage.  Returns ``(tasks, waves, model_used)``."""
    raw, used = ask_json(
        "dag", client, cfg,
        lambda repair: build_dag_messages(spec, repair),
        lambda obj: validate_dag(obj, spec),
        calls=calls, task_id=task_id, max_rounds=max_rounds,
    )
    tasks = normalise_tasks(raw)
    leftover = mapping_errors(spec, tasks)
    if leftover:  # defensive: validation passed, so this would be an internal bug
        raise VibeError("internal DAG mapping check failed: " + "; ".join(leftover[:6]))
    waves = parallel_waves(tasks)
    wave_errs = validate_waves(tasks, waves)
    if wave_errs:
        raise VibeError("internal scheduler check failed: " + "; ".join(wave_errs[:6]))
    return tasks, waves, used


RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_run_id(run_id) -> str:
    """A run id is a single safe path component: no separators or traversal."""
    if not isinstance(run_id, str) or not run_id:
        raise VibeError("run_id must be a non-empty string")
    if not RUN_ID_RE.match(run_id) or ".." in run_id:
        raise VibeError("run_id must be 1-128 chars of letters, digits, '.', '_' or '-' "
                        "and must not contain path separators or '..'")
    return run_id


def _generated_run_id(now: datetime) -> str:
    """A fresh run id: readable UTC second plus 64 CSPRNG bits.

    Never derived from the request text: a deterministic id (the old
    timestamp + sha1(request)[:6]) made two plans for the same request in the
    same second share one run directory and clobber each other's artifacts,
    collided across different requests at 24 bits, and let anyone who knew
    the request predict and pre-plant the run directory.
    """
    return "vibe-" + now.strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(8)


def _claim_run_dir(root: Path, run_id: str, now: datetime,
                   generated: bool) -> tuple[str, Path]:
    """Atomically claim ``root/<run-id>``; return the (id, dir) actually claimed.

    ``mkdir`` without ``exist_ok`` is the claim: an existing directory, file
    or symlink at the candidate path is never written into or followed. A
    generated id retries with a fresh one (bounded); an explicit id the
    operator chose fails closed instead of overwriting the earlier run.
    """
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VibeError(f"cannot create vibe run root {root}: {exc}") from None
    for _ in range(8 if generated else 1):
        out = root / run_id
        try:
            out.mkdir(exist_ok=False)
            return run_id, out
        except FileExistsError:
            if not generated:
                raise VibeError(
                    f"vibe run {run_id!r} already exists at {out}; "
                    "pick a fresh --run-id") from None
            run_id = _generated_run_id(now)
        except OSError as exc:
            raise VibeError(f"cannot create vibe run directory {out}: {exc}") from None
    raise VibeError("could not claim a fresh vibe run directory; retry the plan")


def _write(out: Path, artifacts: list, name: str, text: str) -> None:
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text.rstrip() + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    artifacts.append(name)


def plan_request(request: str, client, *, cfg: dict, out_root=None, run_id=None,
                 now=None, max_rounds: int = 3) -> dict:
    """Run INTAKE -> SPEC -> DAG for ``request`` and write the run directory.

    Status is ``"planned"`` when the spec and DAG are written and pass their own
    artifact check, or ``"needs_input"`` when intake found a question whose
    answer changes the build (then the spec and DAG are not attempted).
    Raises ``VibeError`` on any unvalidated output or failed artifact check.
    """
    if not nonempty_str(request):
        raise VibeError("request is empty")
    request = request.strip()
    now = now or datetime.now(timezone.utc)
    generated = run_id is None
    if generated:
        run_id = _generated_run_id(now)
    run_id = validate_run_id(run_id)
    if out_root:
        # Operator-chosen directory: reusable exactly as before.
        root = Path(out_root).resolve()
        out = Path(out_root)
        if out.resolve() != root and root not in out.resolve().parents:
            raise VibeError("run directory escapes the vibe output root")
        out.mkdir(parents=True, exist_ok=True)
    else:
        root = (Path(state_dir(cfg)) / "vibe").resolve()
        run_id, out = _claim_run_dir(root, run_id, now, generated)

    calls: list[dict] = []
    artifacts: list[str] = []
    _write(out, artifacts, "00-request.md", "# Request\n\n" + request)

    intake = run_intake(request, client, cfg, calls=calls, task_id=run_id,
                        max_rounds=max_rounds)
    intake_record = {k: intake[k] for k in (
        "request", "summary", "assumptions", "questions", "dropped_questions", "status", "model")}
    _write(out, artifacts, "01-intake.json", json.dumps(intake_record, indent=2))

    if intake["questions"]:
        state = {
            "run_id": run_id, "status": "needs_input", "request": request,
            "summary": intake["summary"], "assumptions": intake["assumptions"],
            "questions": intake["questions"], "calls": calls,
            "artifacts": artifacts + ["state.json"],
        }
        _write(out, artifacts, "state.json", json.dumps(state, indent=2))
        return {"run_id": run_id, "status": "needs_input", "out_dir": str(out),
                "summary": intake["summary"], "assumptions": intake["assumptions"],
                "questions": intake["questions"], "calls": calls,
                "artifacts": state["artifacts"]}

    spec = run_spec(request, intake, client, cfg, calls=calls, task_id=run_id,
                    max_rounds=max_rounds)
    spec_model = spec.pop("model")
    _write(out, artifacts, "02-spec.json", json.dumps(spec, indent=2))

    tasks, waves, dag_model = run_dag(spec, client, cfg, calls=calls, task_id=run_id,
                                      max_rounds=max_rounds)
    _write(out, artifacts, "dag.json", json.dumps({"tasks": tasks, "waves": waves}, indent=2))
    _write(out, artifacts, "spec.md", render_spec_md(spec, tasks, waves, intake))
    _write(out, artifacts, "dag.md", render_dag_md(tasks, waves))

    problems = check_run_dir(out)
    if problems:
        raise VibeError("plan failed its own artifact check: " + "; ".join(problems[:8]))

    models = {"intake": intake.get("model"), "spec": spec_model, "dag": dag_model}
    state = {
        "run_id": run_id, "status": "planned", "request": request,
        "title": spec["title"], "models": models,
        "assumptions": len(intake["assumptions"]),
        "acceptance_checks": len(spec["acceptance"]),
        "mapped_tests": sum(len(ac["tests"]) for ac in spec["acceptance"]),
        "tasks": len(tasks), "waves": len(waves),
        "calls": calls, "artifacts": artifacts + ["state.json"],
    }
    _write(out, artifacts, "state.json", json.dumps(state, indent=2))
    return {
        "run_id": run_id, "status": "planned", "out_dir": str(out),
        "title": spec["title"], "models": models,
        "assumptions": intake["assumptions"],
        "acceptance_checks": state["acceptance_checks"],
        "mapped_tests": state["mapped_tests"],
        "tasks": len(tasks), "waves": waves, "calls": calls,
        "artifacts": state["artifacts"],
    }


def _norm_ws(text) -> str:
    return " ".join(str(text or "").split())


def check_run_dir(path) -> list[str]:
    """Verify a vibe run directory.

    Proof for the stage: ``spec.md`` has the Spec Kit sections in order, every
    acceptance check maps to concrete tests (and matches ``02-spec.json``), the
    DAG tasks pass validation, the spec<->task test mapping is exact in both
    directions, and the stored waves contain no file conflicts and respect
    dependencies.  Returns a list of problems; empty means the run verifies.
    """
    p = Path(path)
    errs: list[str] = []
    md_path = p / "spec.md"
    if not md_path.is_file():
        return [f"{p}: missing spec.md"]
    text = md_path.read_text(encoding="utf-8")
    errs += [f"spec.md: {e}" for e in check_spec_md(text)]
    parsed_md = parse_spec_md(text)

    spec = None
    spec_path = p / "02-spec.json"
    if spec_path.is_file():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except ValueError as e:
            errs.append(f"02-spec.json: unreadable JSON: {e}")
            spec = None
        if isinstance(spec, dict):
            errs += [f"02-spec.json: {e}" for e in validate_spec(spec)]
            json_acc = {a["id"]: a for a in spec.get("acceptance") or []
                        if isinstance(a, dict) and isinstance(a.get("id"), str)}
            md_acc = {a["id"]: a for a in parsed_md["acceptance"]}
            if set(json_acc) != set(md_acc):
                errs.append("spec.md acceptance-check ids differ from 02-spec.json")
            else:
                for cid, row in md_acc.items():
                    other = json_acc[cid]
                    if row["tests"] != list(other.get("tests") or []):
                        errs.append(f"spec.md tests for {cid} differ from 02-spec.json")
                    if _norm_ws(row["statement"]) != _norm_ws(other.get("statement")):
                        errs.append(f"spec.md statement for {cid} differs from 02-spec.json")
        elif spec is not None:
            errs.append("02-spec.json: must be a JSON object")
            spec = None
    else:
        errs.append(f"{p}: missing 02-spec.json")

    dag_path = p / "dag.json"
    if not dag_path.is_file():
        errs.append(f"{p}: missing dag.json")
        return errs
    try:
        dag = json.loads(dag_path.read_text(encoding="utf-8"))
    except ValueError as e:
        errs.append(f"dag.json: unreadable JSON: {e}")
        return errs
    if not isinstance(dag, dict):
        errs.append("dag.json: must be an object with tasks and waves")
        return errs
    tasks_obj = {"tasks": dag.get("tasks")}
    task_errs = validate_tasks(tasks_obj)
    errs += [f"dag.json: {e}" for e in task_errs]
    if task_errs:
        return errs
    tasks = normalise_tasks(tasks_obj)
    if isinstance(spec, dict) and not validate_spec(spec):
        errs += [f"mapping: {e}" for e in mapping_errors(spec, tasks)]
    waves = dag.get("waves")
    if not isinstance(waves, list):
        errs.append("dag.json: waves must be a list of task-id lists")
    else:
        errs += [f"waves: {e}" for e in validate_waves(tasks, waves)]
    return list(dict.fromkeys(errs))


# ---------------------------------------------------------------------------
# Offline plan report: structural summary of a plan directory.
#
# ``check_run_dir`` answers only "is it valid?"; ``build_status`` answers
# "what has the build done?".  Neither tells an operator, before spending a
# single worker on a plan, how the work is phased, how parallel it really
# is, where the critical path and file conflicts sit, or whether intake is
# still blocking.  ``plan_report`` fills that gap from the artifacts alone:
# it runs nothing, calls no model and writes nothing.
#
# Hostile-input rules (artifacts are model-written, so treat them as
# untrusted): every file is read through a directory fd with O_NOFOLLOW,
# must be a regular file (symlinks and FIFOs are refused, never followed or
# blocked on), and is size-capped before parsing; task/acceptance/wave
# counts are capped before any pairwise conflict work; duplicate JSON keys
# and non-finite constants are rejected; corrupt or mutually inconsistent
# artifacts fail closed with a generic error.  The report itself carries
# only structural metadata (ids, paths, test ids, counts) -- never free
# text such as the request, summaries, titles, statements, assumptions or
# questions -- so it is safe to paste into a log or PR.
# ---------------------------------------------------------------------------

_REPORT_MAX_BYTES = 1024 * 1024
_REPORT_MAX_TASKS = 256
_REPORT_MAX_ACCEPTANCE = 256
_REPORT_MAX_FILES = 512
_REPORT_MAX_PER_TASK = 64
_REPORT_MAX_WAVES = 256
_REPORT_MAX_CONFLICTS_SHOWN = 100
_REPORT_MAX_HOTSPOTS_SHOWN = 50


def _report_fail(message: str):
    raise VibeError(f"invalid vibe plan: {message}")


def _read_artifact(dir_fd: int, name: str):
    """Bounded, no-follow read of one artifact; ``None`` when absent."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=dir_fd)
    except FileNotFoundError:
        return None
    except OSError:
        _report_fail(f"{name} cannot be read safely")
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            _report_fail(f"{name} is not a regular file")
        if info.st_size > _REPORT_MAX_BYTES:
            _report_fail(f"{name} exceeds the {_REPORT_MAX_BYTES}-byte report limit")
        chunks, total = [], 0
        while total <= _REPORT_MAX_BYTES:
            chunk = os.read(fd, min(65536, _REPORT_MAX_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > _REPORT_MAX_BYTES:
            _report_fail(f"{name} exceeds the {_REPORT_MAX_BYTES}-byte report limit")
    except OSError:
        _report_fail(f"{name} cannot be read safely")
    finally:
        os.close(fd)
    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError:
        _report_fail(f"{name} is not valid UTF-8")


def _parse_artifact_json(text: str, name: str) -> dict:
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    def no_constants(value):
        raise ValueError("non-finite constant")

    try:
        data = json.loads(text, object_pairs_hook=no_duplicates,
                          parse_constant=no_constants)
    except (ValueError, RecursionError):
        _report_fail(f"{name} is not valid JSON")
    if not isinstance(data, dict):
        _report_fail(f"{name} must be a JSON object")
    return data


def _cap_list(value, cap: int, label: str) -> None:
    if isinstance(value, list) and len(value) > cap:
        _report_fail(f"{label} exceeds the report limit of {cap}")


def _intake_counts(intake):
    """(assumptions, questions) from a stored intake, or (None, None)."""
    if intake is None:
        return None, None
    _cap_list(intake.get("assumptions"), _REPORT_MAX_ACCEPTANCE, "assumptions")
    _cap_list(intake.get("questions"), _REPORT_MAX_ACCEPTANCE, "questions")
    _cap_list(intake.get("dropped_questions"), _REPORT_MAX_ACCEPTANCE,
              "dropped_questions")
    if "dropped_questions" in intake and not isinstance(
            intake["dropped_questions"], list):
        _report_fail("01-intake.json dropped_questions must be a list")
    if validate_intake(intake):
        _report_fail("01-intake.json fails intake validation")
    if any(q.get("changes_build") is not True for q in intake["questions"]):
        _report_fail("01-intake.json questions are not build-changing")
    questions = len(intake["questions"])
    status = intake.get("status")
    if status is not None and status != ("needs_input" if questions else "ready"):
        _report_fail("01-intake.json status disagrees with its questions")
    return len(intake["assumptions"]), questions


def _state_count(state, key):
    """A non-negative int count recorded in state.json, or None."""
    if state is None or key not in state:
        return None
    value = state[key]
    if isinstance(value, list):
        _cap_list(value, _REPORT_MAX_ACCEPTANCE, f"state.json {key}")
        return len(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _report_fail(f"state.json {key} must be a non-negative count")
    return value


def plan_report(path) -> dict:
    """Offline structural report for a vibe plan directory; runs nothing.

    Returns phases (intake/spec/dag), per-wave and per-task structure,
    relative work estimates (a normal task is 1 unit, a hard task 3 --
    a scheduling comparison, not a time or cost prediction), the critical
    path, serialised file conflicts and hotspots, acceptance coverage and
    blockers.  A plan still waiting on intake questions reports
    ``needs_input`` with empty spec/dag phases.  Raises ``VibeError`` --
    without echoing artifact content -- on any corrupt, oversized,
    symlinked or mutually inconsistent artifact.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise VibeError("invalid vibe plan: plan directory cannot be opened")
    try:
        dir_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    except (OSError, TypeError, ValueError):
        raise VibeError("invalid vibe plan: plan directory cannot be opened") from None
    try:
        texts = {name: _read_artifact(dir_fd, name) for name in (
            "01-intake.json", "02-spec.json", "dag.json", "spec.md", "state.json")}
    finally:
        os.close(dir_fd)

    intake = (_parse_artifact_json(texts["01-intake.json"], "01-intake.json")
              if texts["01-intake.json"] is not None else None)
    state = (_parse_artifact_json(texts["state.json"], "state.json")
             if texts["state.json"] is not None else None)
    assumptions, questions = _intake_counts(intake)
    if assumptions is None:
        assumptions = _state_count(state, "assumptions")
    if questions is None:
        questions = _state_count(state, "questions")

    run_id = None
    state_status = None
    if state is not None:
        if state.get("run_id") is not None:
            try:
                run_id = validate_run_id(state["run_id"])
            except VibeError:
                _report_fail("state.json run_id is not a valid run id")
        state_status = state.get("status")
        if state_status is not None and state_status not in ("planned", "needs_input"):
            _report_fail("state.json status is not planned or needs_input")

    have_spec = texts["02-spec.json"] is not None or texts["spec.md"] is not None
    have_dag = texts["dag.json"] is not None
    blocked = bool(questions) or state_status == "needs_input"
    if not have_spec and not have_dag:
        if not blocked:
            _report_fail("missing spec.md, 02-spec.json and dag.json")
        return _needs_input_report(run_id, assumptions, questions or 0, state)
    if blocked:
        _report_fail("intake/state say needs_input but spec or dag artifacts exist")
    if texts["spec.md"] is None or texts["02-spec.json"] is None or not have_dag:
        _report_fail("incomplete plan: spec.md, 02-spec.json and dag.json are all required")
    if state_status is not None and state_status != "planned":
        _report_fail("state.json status disagrees with the plan artifacts")

    spec = _parse_artifact_json(texts["02-spec.json"], "02-spec.json")
    dag = _parse_artifact_json(texts["dag.json"], "dag.json")
    _cap_list(spec.get("acceptance"), _REPORT_MAX_ACCEPTANCE, "acceptance checks")
    impl = spec.get("implementation")
    if isinstance(impl, dict):
        _cap_list(impl.get("files"), _REPORT_MAX_FILES, "spec files")
    if isinstance(spec.get("acceptance"), list):
        for check in spec["acceptance"]:
            if isinstance(check, dict):
                _cap_list(check.get("tests"), _REPORT_MAX_PER_TASK, "tests per check")
    _cap_list(dag.get("tasks"), _REPORT_MAX_TASKS, "tasks")
    _cap_list(dag.get("waves"), _REPORT_MAX_WAVES, "waves")
    if isinstance(dag.get("tasks"), list):
        for task in dag["tasks"]:
            if isinstance(task, dict):
                for key in ("files", "depends_on", "acceptance"):
                    _cap_list(task.get(key), _REPORT_MAX_PER_TASK,
                              f"task {key} entries")
    if isinstance(dag.get("waves"), list):
        entries = 0
        for wave in dag["waves"]:
            _cap_list(wave, _REPORT_MAX_TASKS, "tasks per wave")
            entries += len(wave) if isinstance(wave, list) else 0
        if entries > _REPORT_MAX_TASKS:
            _report_fail("wave entries exceed the report task limit")

    if validate_spec(spec):
        _report_fail("02-spec.json fails spec validation")
    if check_spec_md(texts["spec.md"]):
        _report_fail("spec.md fails the spec check")
    parsed_md = parse_spec_md(texts["spec.md"])
    json_acc = {a["id"].strip().upper(): a for a in spec["acceptance"]}
    md_acc = {a["id"]: a for a in parsed_md["acceptance"]}
    if set(json_acc) != set(md_acc) or any(
            md_acc[cid]["tests"] != [t.strip() for t in json_acc[cid]["tests"]]
            or _norm_ws(md_acc[cid]["statement"]) != _norm_ws(json_acc[cid]["statement"])
            for cid in md_acc):
        _report_fail("spec.md acceptance checks differ from 02-spec.json")

    if validate_tasks({"tasks": dag.get("tasks")}):
        _report_fail("dag.json tasks fail validation")
    tasks = normalise_tasks({"tasks": dag["tasks"]})
    if mapping_errors(spec, tasks):
        _report_fail("spec acceptance checks and dag tasks do not map exactly")
    waves = dag.get("waves")
    if not isinstance(waves, list) or validate_waves(tasks, waves):
        _report_fail("dag.json waves fail validation")

    acceptance = [{
        "id": check["id"].strip().upper(),
        "tests": [t.strip() for t in check["tests"]],
        "tasks": [t["id"] for t in tasks
                  if check["id"].strip().upper() in t["acceptance"]],
    } for check in spec["acceptance"]]
    mapped_refs = sum(len(row["tests"]) for row in acceptance)
    for key, actual in (("tasks", len(tasks)), ("waves", len(waves)),
                        ("acceptance_checks", len(acceptance)),
                        ("mapped_tests", mapped_refs),
                        ("assumptions", assumptions)):
        recorded = _state_count(state, key)
        if recorded is not None and actual is not None and recorded != actual:
            _report_fail(f"state.json {key} disagrees with the plan artifacts")

    return _planned_report(run_id, assumptions, questions, spec, tasks, waves,
                           acceptance, mapped_refs)


def _base_report(run_id, status, ready, assumptions, questions):
    return {
        "schema_version": 1,
        "kind": "vibe-plan-report",
        "status": status,
        "ready_to_build": ready,
        "run_id": run_id,
        "execution": {"performed": False, "model_calls": 0, "spend_gbp": 0},
        "phases": [],
        "totals": {
            "assumptions": assumptions, "questions": questions,
            "acceptance_checks": 0, "mapped_test_refs": 0, "unique_tests": 0,
            "tasks": 0, "waves": 0, "hard_tasks": 0,
            "files_touched": 0, "spec_files": 0,
        },
        "waves": [], "tasks": [], "acceptance": [],
        "estimates": {
            "basis": "relative units (normal task = 1, hard task = 3); "
                     "not time, tokens or cost",
            "total_work_units": 0, "parallel_wave_units": 0,
            "parallelism_ratio": 0, "max_parallelism": 0,
            "critical_path": [], "critical_path_units": 0,
            "scheduler_waves": 0, "waves_vs_scheduler": 0,
        },
        "conflicts": {"total": 0, "pairs": [], "hotspots": []},
        "files": {"spec_files_not_touched": [], "task_files_not_in_spec": []},
        "blockers": [],
    }


def _needs_input_report(run_id, assumptions, questions, state):
    recorded = _state_count(state, "questions")
    if recorded is not None and recorded != questions:
        _report_fail("state.json questions disagrees with 01-intake.json")
    report = _base_report(run_id, "needs_input", False, assumptions, questions)
    report["phases"] = [
        {"name": "intake", "status": "blocked",
         "assumptions": assumptions, "questions": questions},
        {"name": "spec", "status": "not_started", "acceptance_checks": 0,
         "mapped_test_refs": 0, "spec_files": 0, "plan_steps": 0},
        {"name": "dag", "status": "not_started", "tasks": 0, "waves": 0,
         "hard_tasks": 0},
    ]
    report["blockers"] = [
        f"intake has {questions} unanswered build-changing question(s)"]
    return report


def _planned_report(run_id, assumptions, questions, spec, tasks, waves,
                    acceptance, mapped_refs):
    by_id = {t["id"]: t for t in tasks}
    wave_of = {tid: i + 1 for i, wave in enumerate(waves) for tid in wave}
    dependents = {t["id"]: sorted(o["id"] for o in tasks
                                  if t["id"] in o["depends_on"]) for t in tasks}
    units = {t["id"]: 3 if t["hard"] else 1 for t in tasks}

    # Depth / critical path in stored-wave order (dependencies are earlier).
    depth, best_units, best_path = {}, {}, {}
    for wave in waves:
        for tid in wave:
            deps = by_id[tid]["depends_on"]
            depth[tid] = 1 + max((depth[d] for d in deps), default=0)
            candidates = [(best_units[d], best_path[d]) for d in deps]
            if candidates:
                top = max(u for u, _ in candidates)
                path = min(p for u, p in candidates if u == top)
                best_units[tid] = top + units[tid]
                best_path[tid] = path + [tid]
            else:
                best_units[tid] = units[tid]
                best_path[tid] = [tid]
    downstream = {}
    for wave in reversed(waves):
        for tid in wave:
            downstream[tid] = max(
                (1 + downstream[o] for o in dependents[tid]), default=0)
    critical_units = max(best_units.values())
    critical_path = min(best_path[t] for t in best_path
                        if best_units[t] == critical_units)

    ancestors = {}
    for wave in waves:
        for tid in wave:
            seen = set()
            for dep in by_id[tid]["depends_on"]:
                seen.add(dep)
                seen.update(ancestors[dep])
            ancestors[tid] = seen

    pairs, total_conflicts = [], 0
    for i, first in enumerate(tasks):
        for second in tasks[i + 1:]:
            shared = sorted({f for f in first["files"]
                             if any(paths_conflict(f, g) for g in second["files"])})
            if not shared:
                continue
            total_conflicts += 1
            if len(pairs) < _REPORT_MAX_CONFLICTS_SHOWN:
                pairs.append({
                    "tasks": [first["id"], second["id"]], "files": shared,
                    "waves": [wave_of[first["id"]], wave_of[second["id"]]],
                    "ordered_by_dependency": (
                        first["id"] in ancestors[second["id"]]
                        or second["id"] in ancestors[first["id"]]),
                })
    touchers = {}
    for task in tasks:
        for path in task["files"]:
            touchers.setdefault(path, []).append(task["id"])
    hotspots = [{"path": path, "tasks": ids, "count": len(ids)}
                for path, ids in sorted(touchers.items(),
                                        key=lambda kv: (-len(kv[1]), kv[0]))
                if len(ids) > 1][:_REPORT_MAX_HOTSPOTS_SHOWN]

    spec_files = list(dict.fromkeys(
        clean_path(f["path"]) for f in spec["implementation"]["files"]))
    task_files = sorted(touchers)
    total_units = sum(units.values())
    wave_units = sum(max(units[tid] for tid in wave) for wave in waves)
    scheduler = len(parallel_waves(tasks))

    report = _base_report(run_id, "planned", True,
                          assumptions, questions if questions is not None else 0)
    report["phases"] = [
        {"name": "intake",
         "status": "complete" if assumptions is not None else "unknown",
         "assumptions": assumptions,
         "questions": questions if questions is not None else 0},
        {"name": "spec", "status": "complete",
         "acceptance_checks": len(acceptance), "mapped_test_refs": mapped_refs,
         "spec_files": len(spec_files), "plan_steps": len(spec["plan_steps"])},
        {"name": "dag", "status": "complete", "tasks": len(tasks),
         "waves": len(waves), "hard_tasks": sum(t["hard"] for t in tasks)},
    ]
    report["totals"].update({
        "acceptance_checks": len(acceptance), "mapped_test_refs": mapped_refs,
        "unique_tests": len({t for row in acceptance for t in row["tests"]}),
        "tasks": len(tasks), "waves": len(waves),
        "hard_tasks": sum(t["hard"] for t in tasks),
        "files_touched": len(task_files), "spec_files": len(spec_files),
    })
    report["waves"] = [{
        "wave": i + 1, "tasks": list(wave), "width": len(wave),
        "hard_tasks": sum(by_id[tid]["hard"] for tid in wave),
        "files": sorted({f for tid in wave for f in by_id[tid]["files"]}),
    } for i, wave in enumerate(waves)]
    report["tasks"] = [{
        "id": t["id"], "wave": wave_of[t["id"]], "files": list(t["files"]),
        "depends_on": list(t["depends_on"]), "dependents": dependents[t["id"]],
        "test": t["test"], "acceptance": list(t["acceptance"]),
        "hard": t["hard"], "work_units": units[t["id"]],
        "depth": depth[t["id"]], "downstream_tasks": downstream[t["id"]],
    } for t in tasks]
    report["acceptance"] = acceptance
    report["estimates"].update({
        "total_work_units": total_units,
        "parallel_wave_units": wave_units,
        "parallelism_ratio": round(total_units / wave_units, 3) if wave_units else 0,
        "max_parallelism": max(len(wave) for wave in waves),
        "critical_path": critical_path,
        "critical_path_units": critical_units,
        "scheduler_waves": scheduler,
        "waves_vs_scheduler": len(waves) - scheduler,
    })
    report["conflicts"] = {"total": total_conflicts, "pairs": pairs,
                           "hotspots": hotspots}
    report["files"] = {
        "spec_files_not_touched": sorted(
            p for p in spec_files
            if not any(paths_conflict(p, f) for f in task_files)),
        "task_files_not_in_spec": sorted(
            f for f in task_files
            if not any(paths_conflict(f, p) for p in spec_files)),
    }
    return report


_REPORT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REPORT_PATH_RE = re.compile(r"^[A-Za-z0-9_@+~.\-/*?]{1,512}$")
_REPORT_TEST_RE = re.compile(r"^[A-Za-z0-9_./\-\[\]:]{4,200}$")


def _render_fail(field: str):
    raise VibeError(f"malformed vibe plan report: {field}")


def _render_id(value, field: str) -> str:
    if not isinstance(value, str) or not _REPORT_ID_RE.match(value):
        _render_fail(field)
    return value


def _render_path(value, field: str) -> str:
    if (not isinstance(value, str) or not _REPORT_PATH_RE.match(value)
            or value.startswith(("/", "~"))
            or any(part in ("", ".", "..") for part in value.split("/"))):
        _render_fail(field)
    return value


def _render_test_ref(value, field: str) -> str:
    if (not isinstance(value, str) or not _REPORT_TEST_RE.match(value)
            or value.startswith("/") or ".." in value):
        _render_fail(field)
    return value


def _render_count(value, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= 1_000_000:
        _render_fail(field)
    return value


def _render_list(value, field: str, cap: int = _REPORT_MAX_TASKS) -> list:
    if not isinstance(value, list) or len(value) > cap:
        _render_fail(field)
    return value


def render_plan_report(report) -> str:
    """Render a ``plan_report`` dict as deterministic plain text.

    Only known structural fields are rendered, each re-validated, so a
    forged or hand-edited report cannot smuggle free text or terminal
    control sequences into the output.
    """
    if not isinstance(report, dict) or report.get("kind") != "vibe-plan-report" \
            or report.get("schema_version") != 1 \
            or report.get("status") not in ("planned", "needs_input"):
        _render_fail("kind/status")
    totals, estimates = report.get("totals"), report.get("estimates")
    if not isinstance(totals, dict) or not isinstance(estimates, dict):
        _render_fail("totals/estimates")
    lines = [f"vibe plan report: status: {report['status']}"]
    if report.get("run_id") is not None:
        lines.append(f"run: {_render_id(report['run_id'], 'run_id')}")
    for phase in _render_list(report.get("phases"), "phases", 8):
        if not isinstance(phase, dict) \
                or phase.get("name") not in ("intake", "spec", "dag") \
                or phase.get("status") not in (
                    "complete", "blocked", "not_started", "unknown"):
            _render_fail("phases")
        lines.append(f"phase {phase['name']}: {phase['status']}")
    for key in ("tasks", "waves", "hard_tasks", "acceptance_checks",
                "mapped_test_refs", "files_touched"):
        lines.append(f"{key}: {_render_count(totals.get(key), 'totals.' + key)}")
    ratio = estimates.get("parallelism_ratio")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) \
            or not math.isfinite(ratio) or not 0 <= ratio <= 1000:
        _render_fail("estimates.parallelism_ratio")
    lines.append(
        f"estimates: total {_render_count(estimates.get('total_work_units'), 'estimates')} units, "
        f"parallel waves {_render_count(estimates.get('parallel_wave_units'), 'estimates')} units, "
        f"parallelism x{ratio:g}, "
        f"max width {_render_count(estimates.get('max_parallelism'), 'estimates')}")
    critical = [_render_id(t, "critical_path") for t in
                _render_list(estimates.get("critical_path"), "critical_path")]
    lines.append(
        "critical path: " + (" -> ".join(critical) if critical else "(none)")
        + f" ({_render_count(estimates.get('critical_path_units'), 'estimates')} units)")
    for wave in _render_list(report.get("waves"), "waves", _REPORT_MAX_WAVES):
        if not isinstance(wave, dict):
            _render_fail("waves")
        ids = [_render_id(t, "waves.tasks") for t in
               _render_list(wave.get("tasks"), "waves.tasks")]
        lines.append(f"wave {_render_count(wave.get('wave'), 'waves.wave')}: "
                     + ", ".join(ids))
    # Validate task rows even though waves already name them: a forged
    # report must not carry unchecked ids past the renderer.
    for task in _render_list(report.get("tasks"), "tasks"):
        if not isinstance(task, dict):
            _render_fail("tasks")
        _render_id(task.get("id"), "tasks.id")
        _render_test_ref(task.get("test"), "tasks.test")
        for path in _render_list(task.get("files"), "tasks.files",
                                 _REPORT_MAX_PER_TASK):
            _render_path(path, "tasks.files")
    conflicts = report.get("conflicts")
    if not isinstance(conflicts, dict):
        _render_fail("conflicts")
    lines.append(f"file conflicts serialised: "
                 f"{_render_count(conflicts.get('total'), 'conflicts.total')}")
    for pair in _render_list(conflicts.get("pairs"), "conflicts.pairs",
                             _REPORT_MAX_CONFLICTS_SHOWN):
        if not isinstance(pair, dict):
            _render_fail("conflicts.pairs")
        ids = [_render_id(t, "conflicts.tasks") for t in
               _render_list(pair.get("tasks"), "conflicts.tasks", 2)]
        files = [_render_path(f, "conflicts.files") for f in
                 _render_list(pair.get("files"), "conflicts.files",
                              _REPORT_MAX_PER_TASK)]
        if len(ids) != 2:
            _render_fail("conflicts.tasks")
        lines.append(f"conflict: {ids[0]} / {ids[1]} share " + ", ".join(files))
    for row in _render_list(report.get("acceptance"), "acceptance",
                            _REPORT_MAX_ACCEPTANCE):
        if not isinstance(row, dict):
            _render_fail("acceptance")
        ids = [_render_id(t, "acceptance.tasks") for t in
               _render_list(row.get("tasks"), "acceptance.tasks")]
        lines.append(f"{_render_id(row.get('id'), 'acceptance.id')}: tasks "
                     + ", ".join(ids))
    blockers = _render_list(report.get("blockers"), "blockers", 8)
    for blocker in blockers:
        if not isinstance(blocker, str) or not re.fullmatch(
                r"intake has \d+ unanswered build-changing question\(s\)", blocker):
            _render_fail("blockers")
        lines.append(f"blocker: {blocker}")
    if not blockers:
        lines.append("blockers: none")
    lines.append("execution: none (offline report, £0 spent)")
    return "\n".join(lines) + "\n"
