"""Run the INTAKE -> SPEC -> DAG pipeline and check the artifacts on disk."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ..config import state_dir
from .client import VibeError, ask_json, nonempty_str
from .dag import (
    build_dag_messages,
    mapping_errors,
    normalise_tasks,
    parallel_waves,
    render_dag_md,
    validate_dag,
    validate_tasks,
    validate_waves,
)
from .intake import run_intake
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
    if run_id is None:
        run_id = ("vibe-" + now.strftime("%Y%m%dT%H%M%SZ") + "-"
                  + hashlib.sha1(request.encode("utf-8")).hexdigest()[:6])
    run_id = validate_run_id(run_id)
    if out_root:
        root = Path(out_root).resolve()
        out = Path(out_root)
    else:
        root = (Path(state_dir(cfg)) / "vibe").resolve()
        out = root / run_id
    if out.resolve() != root and root not in out.resolve().parents:
        raise VibeError("run directory escapes the vibe output root")
    out.mkdir(parents=True, exist_ok=True)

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
