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


# Plan artifacts are model/agent-written and gate ``vibe build``; cap each at
# the same 8 MiB the build stage already allows its resume state.
MAX_ARTIFACT_BYTES = 8 * 1024 * 1024


def read_artifact_text(path: Path) -> str:
    """Read one plan artifact bounded and no-follow, or raise ``VibeError``.

    A planted symlink/FIFO/device/hardlink, an oversized file, or non-UTF-8
    bytes are refused instead of being followed, blocking on, buffered
    unbounded, or crashing the check with a raw ``UnicodeDecodeError``.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise VibeError(f"{path.name}: unreadable artifact: {e}") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
            raise VibeError(
                f"{path.name}: unreadable artifact: not a plain private file")
        chunks, remaining = [], MAX_ARTIFACT_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except VibeError:
        raise
    except OSError as e:
        raise VibeError(f"{path.name}: unreadable artifact: {e}") from e
    finally:
        os.close(fd)
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise VibeError(
            f"{path.name}: unreadable artifact: exceeds the "
            f"{MAX_ARTIFACT_BYTES}-byte cap")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise VibeError(f"{path.name}: unreadable artifact: not UTF-8 text: {e}") from e


def parse_artifact_json(text: str):
    """Strict JSON for plan artifacts: no duplicate keys, no non-finite numbers.

    Plain ``json.loads`` silently keeps the last duplicate key and accepts
    ``NaN``/``Infinity``/``1e999``, so the artifact checked could differ from
    the one a human (or another parser) reads.  Raises ``ValueError`` (or
    ``RecursionError`` on pathological nesting) for the caller to report.
    """
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate key {key!r:.80}")
            obj[key] = value
        return obj

    def finite_float(raw):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"non-finite number {raw!r:.80}")
        return value

    def no_constant(raw):
        raise ValueError(f"non-finite constant {raw!r:.80}")

    return json.loads(text, object_pairs_hook=no_duplicates,
                      parse_float=finite_float, parse_constant=no_constant)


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
    if not os.path.lexists(md_path):
        return [f"{p}: missing spec.md"]
    try:
        text = read_artifact_text(md_path)
    except VibeError as e:
        return [str(e)]
    errs += [f"spec.md: {e}" for e in check_spec_md(text)]
    parsed_md = parse_spec_md(text)

    spec = None
    spec_path = p / "02-spec.json"
    if os.path.lexists(spec_path):
        try:
            spec = parse_artifact_json(read_artifact_text(spec_path))
        except VibeError as e:
            errs.append(str(e))
            spec = None
        except (ValueError, RecursionError) as e:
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
    if not os.path.lexists(dag_path):
        errs.append(f"{p}: missing dag.json")
        return errs
    try:
        dag = parse_artifact_json(read_artifact_text(dag_path))
    except VibeError as e:
        errs.append(str(e))
        return errs
    except (ValueError, RecursionError) as e:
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
