"""megacook vibe plan stage (INTAKE -> SPEC -> DAG): assumptions, spec.md checks, DAG waves."""
import copy
import json
from datetime import datetime, timezone

import pytest

from megacook import cli
from megacook.vibe import (
    VibeError,
    available_free_models,
    check_run_dir,
    mapping_errors,
    parallel_waves,
    parse_spec_md,
    paths_conflict,
    plan_request,
    render_dag_md,
    stage_candidates,
    validate_dag,
    validate_intake,
    validate_spec,
    validate_tasks,
    validate_waves,
)
from megacook.vibe.client import is_test_ref
from megacook.vibe.dag import normalise_tasks
from megacook.vibe.spec import KNOWN_SECTIONS, normalise_spec

T0 = datetime(2026, 12, 30, 5, 0, 0, tzinfo=timezone.utc)

INTAKE_OK = {
    "summary": "A habit tracker that stores daily ticks in the browser.",
    "assumptions": [
        {"text": "Where habits are stored", "default": "browser localStorage",
         "why": "no backend requested"},
        {"text": "App shape", "default": "plain HTML/CSS/JS single page",
         "why": "smallest stack for a browser-only app"},
    ],
    "questions": [],
}

INTAKE_QUESTION = {
    "summary": "A habit tracker that may or may not sync across devices.",
    "assumptions": [
        {"text": "App shape", "default": "plain HTML/CSS/JS single page", "why": "smallest stack"},
    ],
    "questions": [
        {"question": "Should habits sync across devices?",
         "changes_build": True, "why": "would add a backend and accounts"},
        {"question": "Dark mode by default?",
         "changes_build": False, "why": "preference only"},
    ],
}

SPEC_OK = {
    "title": "Habit tracker",
    "summary": "Track daily habits in the browser with streaks.",
    "goals": ["Add habits", "Tick a habit for today", "Show streaks that survive reload"],
    "non_goals": ["Cross-device sync"],
    "requirements": [
        "A habit can be added and appears in the list",
        "Ticking a habit records today's tick and persists across reload",
        "The page renders the habit list",
    ],
    "stack": "plain HTML/CSS/JS with localStorage",
    "approach": "One static page; a small store module owns localStorage; streak maths is a pure function.",
    "plan_steps": ["Write the storage module", "Write the streak function", "Build the page shell",
                   "Wire the add-habit form", "Style the list"],
    "implementation": {
        "conventions": ["No external libraries", "All state in localStorage"],
        "files": [
            {"path": "index.html", "purpose": "page shell and habit list"},
            {"path": "src/store.js", "purpose": "load/save habits in localStorage"},
            {"path": "src/streaks.js", "purpose": "consecutive-day streak counting"},
            {"path": "src/app.js", "purpose": "add-habit form and rendering"},
            {"path": "styles.css", "purpose": "layout and list styles"},
        ],
    },
    "converge": ["All acceptance checks pass", "The static page loads without console errors"],
    "acceptance": [
        {"id": "AC-1", "statement": "Adding a habit stores it and shows it in the list.",
         "tests": ["tests/test_habits.py::test_add_habit"]},
        {"id": "AC-2", "statement": "Ticking a habit for today increments its streak and survives reload.",
         "tests": ["tests/test_habits.py::test_tick_and_persist",
                   "tests/test_habits.py::test_streak_counts_consecutive_days"]},
        {"id": "AC-3", "statement": "The page renders the habit list with no console errors.",
         "tests": ["tests/test_ui.py::test_page_renders"]},
    ],
}

DAG_OK = {
    "tasks": [
        {"id": "T-1", "title": "Storage module", "files": ["src/store.js"], "depends_on": [],
         "test": "tests/test_habits.py::test_tick_and_persist", "acceptance": ["AC-2"], "hard": False},
        {"id": "T-2", "title": "Streak function", "files": ["src/streaks.js"], "depends_on": ["T-1"],
         "test": "tests/test_habits.py::test_streak_counts_consecutive_days",
         "acceptance": ["AC-2"], "hard": True},
        {"id": "T-3", "title": "Add-habit form and render", "files": ["src/app.js", "index.html"],
         "depends_on": ["T-1"], "test": "tests/test_habits.py::test_add_habit",
         "acceptance": ["AC-1"], "hard": False},
        {"id": "T-4", "title": "Page shell", "files": ["index.html"], "depends_on": [],
         "test": "tests/test_ui.py::test_page_renders", "acceptance": ["AC-3"], "hard": False},
        {"id": "T-5", "title": "Styles", "files": ["styles.css"], "depends_on": [],
         "test": "tests/test_ui.py::test_page_renders", "acceptance": ["AC-3"], "hard": False},
    ]
}


class FakeVibeClient:
    """Deterministic free-model stub; records every call and prompt."""

    def __init__(self, replies=None):
        self.replies = replies or {}
        self.calls = []
        self.counts = {}

    def complete(self, role, model, messages, task_id):
        idx = self.counts.get(role, 0)
        self.counts[role] = idx + 1
        self.calls.append({"stage": role, "model": model, "task_id": task_id,
                           "system": messages[0]["content"], "user": messages[1]["content"]})
        plan = self.replies.get(role)
        if plan is None:
            value = {"intake": INTAKE_OK, "spec": SPEC_OK, "dag": DAG_OK}[role]
        elif callable(plan):
            value = plan(idx, messages)
        elif isinstance(plan, list):
            value = plan[min(idx, len(plan) - 1)]
        else:
            value = plan
        if isinstance(value, str):
            return value, model
        return json.dumps(value), model


def _plan(cfg, tmp_path, client, **kw):
    return plan_request(kw.pop("request", "Build a habit tracker that saves in the browser"),
                        client, cfg=cfg, out_root=tmp_path / "run", run_id="vibe-test",
                        now=T0, **kw)


# ---------------------------------------------------------------------------
# INTAKE
# ---------------------------------------------------------------------------

def test_intake_records_assumptions_and_drops_non_build_questions(cfg, tmp_path):
    intake = copy.deepcopy(INTAKE_OK)
    intake["questions"] = [{"question": "Dark mode by default?", "changes_build": False,
                            "why": "preference only"}]
    client = FakeVibeClient({"intake": intake})
    res = _plan(cfg, tmp_path, client)
    assert res["status"] == "planned"
    saved = json.loads((tmp_path / "run" / "01-intake.json").read_text())
    assert saved["status"] == "ready"
    assert [a["id"] for a in saved["assumptions"]] == ["A-1", "A-2"]
    assert saved["assumptions"][0]["default"] == "browser localStorage"
    assert saved["questions"] == []
    assert len(saved["dropped_questions"]) == 1  # never asked, never blocking
    assert [c["stage"] for c in client.calls] == ["intake", "spec", "dag"]


def test_intake_asks_only_when_the_answer_changes_the_build(cfg, tmp_path):
    client = FakeVibeClient({"intake": copy.deepcopy(INTAKE_QUESTION)})
    res = _plan(cfg, tmp_path, client)
    assert res["status"] == "needs_input"
    assert [c["stage"] for c in client.calls] == ["intake"]  # spec/dag not attempted
    saved = json.loads((tmp_path / "run" / "01-intake.json").read_text())
    assert saved["status"] == "needs_input"
    assert [q["id"] for q in saved["questions"]] == ["Q-1"]
    assert "sync across devices" in saved["questions"][0]["question"]
    assert len(saved["dropped_questions"]) == 1
    assert not (tmp_path / "run" / "spec.md").exists()
    assert (tmp_path / "run" / "state.json").is_file()


def test_validate_intake_rejects_malformed_output():
    bad = {"summary": "", "assumptions": [{"text": "x"}],
           "questions": [{"question": "q?", "changes_build": "yes"}]}
    errs = validate_intake(bad)
    assert any("summary" in e for e in errs)
    assert any("default" in e for e in errs)
    assert any("changes_build" in e for e in errs)
    # a build-changing question must explain why it changes the build
    errs2 = validate_intake({"summary": "ok", "assumptions": [],
                            "questions": [{"question": "Which DB?", "changes_build": True}]})
    assert any("why" in e for e in errs2)


# ---------------------------------------------------------------------------
# SPEC: Spec Kit order and every acceptance check mapped to a test
# ---------------------------------------------------------------------------

def test_spec_md_has_spec_kit_sections_in_order_and_mapped_checks(cfg, tmp_path):
    res = _plan(cfg, tmp_path, FakeVibeClient())
    assert res["status"] == "planned"
    text = (tmp_path / "run" / "spec.md").read_text()
    parsed = parse_spec_md(text)
    assert parsed["sections"] == list(KNOWN_SECTIONS)
    assert [a["id"] for a in parsed["acceptance"]] == ["AC-1", "AC-2", "AC-3"]
    expected = {a["id"]: a["tests"] for a in SPEC_OK["acceptance"]}
    assert {a["id"]: a["tests"] for a in parsed["acceptance"]} == expected
    for row in parsed["acceptance"]:
        assert row["tests"], row["id"]
        assert row["statement"]
    # the INTAKE assumptions are carried into the spec
    assert "browser localStorage" in text and "A-1" in text
    # the message-free proof: the rendered artifact itself passes its check
    assert check_run_dir(tmp_path / "run") == []


def test_missing_test_mapping_is_refused(cfg, tmp_path):
    broken = copy.deepcopy(SPEC_OK)
    broken["acceptance"][0]["tests"] = []
    assert any("at least one test" in e for e in validate_spec(broken))
    client = FakeVibeClient({"spec": broken})
    with pytest.raises(VibeError) as exc:
        _plan(cfg, tmp_path, client, max_rounds=2)
    assert "failed validation" in str(exc.value)
    assert not (tmp_path / "run" / "spec.md").exists()


def test_repair_round_sends_validation_errors_back(cfg, tmp_path):
    broken = copy.deepcopy(SPEC_OK)
    broken["acceptance"][0]["tests"] = ["manual check"]  # not a concrete test id
    client = FakeVibeClient({"spec": [broken, SPEC_OK]})
    res = _plan(cfg, tmp_path, client)
    assert res["status"] == "planned"
    spec_calls = [c for c in client.calls if c["stage"] == "spec"]
    assert len(spec_calls) == 2
    assert "REJECTED" in spec_calls[1]["user"]
    assert "test id" in spec_calls[1]["user"]
    assert spec_calls[0]["task_id"].endswith(":spec:r1")
    assert spec_calls[1]["task_id"].endswith(":spec:r2")


def test_tampered_spec_md_is_caught_by_check_run_dir(cfg, tmp_path):
    _plan(cfg, tmp_path, FakeVibeClient())
    run = tmp_path / "run"
    assert check_run_dir(run) == []
    text = (run / "spec.md").read_text()
    good_row = "| AC-1 | Adding a habit stores it and shows it in the list. | `tests/test_habits.py::test_add_habit` |"
    assert good_row in text
    tampered = text.replace(good_row, "| AC-1 | Adding a habit stores it and shows it in the list. |  |")
    (run / "spec.md").write_text(tampered)
    errs = check_run_dir(run)
    assert any("AC-1" in e and ("no test" in e or "differ" in e) for e in errs), errs


def test_spec_prompt_requires_a_test_for_every_check(cfg, tmp_path):
    client = FakeVibeClient()
    _plan(cfg, tmp_path, client)
    spec_call = next(c for c in client.calls if c["stage"] == "spec")
    assert "at least one concrete test id" in spec_call["system"]
    assert "AC-1" in spec_call["user"] and "Specify, Plan, Tasks, Implement, Converge" in spec_call["system"]
    dag_call = next(c for c in client.calls if c["stage"] == "dag")
    assert "Copy acceptance ids and test ids EXACTLY" in dag_call["user"]


# ---------------------------------------------------------------------------
# DAG: validation and exact spec<->task mapping
# ---------------------------------------------------------------------------

def _mutated_dag(fn):
    dag = copy.deepcopy(DAG_OK)
    fn(dag)
    return dag


@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d["tasks"][0].update({"depends_on": ["T-9"]}), "unknown dependency T-9"),
    (lambda d: (d["tasks"][0].update({"depends_on": ["T-2"]}),
                d["tasks"][1].update({"depends_on": ["T-1"]})), "dependency cycle"),
    (lambda d: d["tasks"][0].update({"depends_on": ["T-1"]}), "depends on itself"),
    (lambda d: d["tasks"][0].update({"acceptance": ["AC-9"]}), "unknown acceptance check AC-9"),
    (lambda d: d["tasks"][0].update({"test": "manual check"}), "one concrete test id"),
    (lambda d: d["tasks"][0].update({"files": []}), "files must be a non-empty list"),
    (lambda d: d["tasks"][0].update({"files": ["../id_rsa"]}), "invalid file path"),
    (lambda d: d["tasks"][0].update({"test": "tests/test_other.py::test_nope"}),
     "is not mapped to AC-2 in the spec"),
    (lambda d: d["tasks"].append(copy.deepcopy(d["tasks"][0])), "duplicate task id T-1"),
])
def test_validate_dag_rejects_bad_task_graphs(mutate, needle):
    dag = _mutated_dag(mutate)
    errs = validate_dag(dag, normalise_spec(copy.deepcopy(SPEC_OK)))
    assert any(needle in e for e in errs), (needle, errs)


def test_mapping_is_exact_in_both_directions():
    spec = normalise_spec(copy.deepcopy(SPEC_OK))
    tasks = normalise_tasks(copy.deepcopy(DAG_OK))
    assert mapping_errors(spec, tasks) == []

    # 1. drop the only task owning AC-2's second test -> unmapped test is caught
    fewer = [t for t in tasks if t["id"] != "T-2"]
    errs = mapping_errors(spec, fewer)
    assert any("AC-2 maps to test tests/test_habits.py::test_streak_counts_consecutive_days" in e
               and "no task covering AC-2" in e for e in errs), errs

    # 2. drop every task covering a check -> uncovered check is caught
    no_ac3 = [t for t in tasks if "AC-3" not in t["acceptance"]]
    assert any("AC-3 is not covered by any task" in e for e in mapping_errors(spec, no_ac3))

    # 3. a task claiming a check with a test that check does not map -> caught
    wrong = copy.deepcopy(tasks)
    wrong[2]["test"] = "tests/test_habits.py::test_tick_and_persist"  # T-3 claims AC-1
    assert any("task T-3: test tests/test_habits.py::test_tick_and_persist is not mapped to AC-1"
               in e for e in mapping_errors(spec, wrong))


def test_dag_repair_round_recovers_from_unmapped_task(cfg, tmp_path):
    bad = copy.deepcopy(DAG_OK)
    bad["tasks"][0]["test"] = "tests/test_habits.py::test_not_in_spec"
    client = FakeVibeClient({"dag": [bad, DAG_OK]})
    res = _plan(cfg, tmp_path, client)
    assert res["status"] == "planned"
    dag_calls = [c for c in client.calls if c["stage"] == "dag"]
    assert len(dag_calls) == 2 and "is not mapped to AC-2 in the spec" in dag_calls[1]["user"]


# ---------------------------------------------------------------------------
# DAG scheduling: parallel disjoint tasks, serialised shared files
# ---------------------------------------------------------------------------

def test_eight_disjoint_tasks_run_in_one_parallel_wave():
    tasks = [{"id": f"T-{i}", "title": f"Task {i}", "files": [f"src/mod{i}.js"],
              "depends_on": [], "test": f"tests/test_m{i}.py::test_it",
              "acceptance": [], "hard": False} for i in range(1, 9)]
    waves = parallel_waves(tasks)
    assert waves == [[f"T-{i}" for i in range(1, 9)]]
    assert validate_waves(tasks, waves) == []
    # deterministic regardless of input order
    assert parallel_waves(list(reversed(tasks))) == waves


def test_shared_files_are_serialised_and_dependencies_respected():
    tasks = normalise_tasks(copy.deepcopy(DAG_OK))
    waves = parallel_waves(tasks)
    assert validate_waves(tasks, waves) == []
    where = {tid: wi for wi, wave in enumerate(waves) for tid in wave}
    assert len(waves) == 2
    assert set(waves[0]) == {"T-1", "T-4", "T-5"}
    assert set(waves[1]) == {"T-2", "T-3"}
    # T-3 and T-4 both touch index.html -> never in the same wave
    assert where["T-3"] != where["T-4"]
    # dependencies sit in strictly earlier waves
    assert where["T-2"] > where["T-1"] and where["T-3"] > where["T-1"]
    # a tampered partition putting two index.html owners together is caught
    bad_waves = [["T-1", "T-4", "T-5", "T-3"], ["T-2"]]
    errs = validate_waves(tasks, bad_waves)
    assert any("T-3" in e and "T-4" in e and "same wave" in e for e in errs), errs
    # a dependency placed after its dependent is caught
    errs2 = validate_waves(tasks, [["T-2", "T-4", "T-5"], ["T-1"], ["T-3"]])
    assert any("depends on" in e for e in errs2)


def test_paths_conflict_is_conservative():
    assert paths_conflict("index.html", "index.html")
    assert paths_conflict("src/app.js", "index.html") is False
    assert paths_conflict("src/a.js", "src/b.js") is False
    assert paths_conflict("src/*.js", "src/app.js")
    assert paths_conflict("src", "src/app.js")
    assert paths_conflict("./src/app.js", "src/app.js")


# ---------------------------------------------------------------------------
# Artifacts, CLI check, routing
# ---------------------------------------------------------------------------

def test_plan_writes_all_artifacts_and_cli_check_passes(cfg, tmp_path, capsys):
    res = _plan(cfg, tmp_path, FakeVibeClient())
    run = tmp_path / "run"
    for name in ("00-request.md", "01-intake.json", "02-spec.json", "spec.md", "dag.json",
                 "dag.md", "state.json"):
        assert (run / name).is_file(), name
    assert res["artifacts"] == ["00-request.md", "01-intake.json", "02-spec.json", "dag.json",
                                "spec.md", "dag.md", "state.json"]
    state = json.loads((run / "state.json").read_text())
    assert state["status"] == "planned" and state["tasks"] == 5 and state["waves"] == 2
    assert state["acceptance_checks"] == 3 and state["mapped_tests"] == 4
    assert state["models"]["spec"]

    assert cli.main(["vibe", "check", str(run)]) == 0
    out = capsys.readouterr().out
    assert "OK:" in out and "acceptance checks all map to tests" in out

    # falsifier: a tampered acceptance row makes the CLI check fail (non-zero exit)
    p = run / "spec.md"
    row = ("| AC-1 | Adding a habit stores it and shows it in the list. | "
           "`tests/test_habits.py::test_add_habit` |")
    assert row in p.read_text()
    p.write_text(p.read_text().replace(row, "| AC-1 | Adding a habit stores it and shows it in the list. |  |"))
    assert cli.main(["vibe", "check", str(run)]) == 1
    assert "FAIL:" in capsys.readouterr().out


def test_check_run_dir_reports_missing_artifacts(tmp_path):
    assert check_run_dir(tmp_path / "nothing")[0].endswith("missing spec.md")
    d = tmp_path / "half"
    d.mkdir()
    (d / "spec.md").write_text("# X\n\n## Specify\n\ntext\n")
    errs = check_run_dir(d)
    assert any("missing Spec Kit sections" in e for e in errs)
    assert any("no acceptance-check table" in e for e in errs)


def test_vibe_models_are_free_only_and_honour_stage_routes(cfg):
    avail = available_free_models(cfg)
    cands = stage_candidates("spec", cfg)
    assert cands and all(m in avail for m in cands)
    assert not any(m.startswith("opencode-go/") for m in cands)  # not configured on main yet
    assert "nous" not in " ".join(cands)
    # [roles.spec].model wins when it names a configured free model
    routed = copy.deepcopy(cfg)
    routed["roles"]["spec"] = {"model": "cloudflare/@cf/openai/gpt-oss-20b"}
    assert stage_candidates("spec", routed)[0] == "cloudflare/@cf/openai/gpt-oss-20b"
    # once the Go Plus provider is configured, directive routing puts DeepSeek Flash first
    with_go = copy.deepcopy(cfg)
    with_go["providers"]["opencode-go"] = {"enabled": True, "models": [
        {"id": "hy4-flash", "free": True}, {"id": "deepseek-v4.1-flash", "free": True}]}
    assert stage_candidates("spec", with_go)[0] == "opencode-go/deepseek-v4.1-flash"
    assert stage_candidates("dag", with_go)[1] == "opencode-go/hy4-flash"
    # a paid (free=False) or disabled model never becomes a candidate
    paid = copy.deepcopy(cfg)
    for p in paid["providers"].values():
        for m in p.get("models") or []:
            m["free"] = False
    with pytest.raises(VibeError):
        stage_candidates("spec", paid)


def test_router_failover_to_next_free_candidate(cfg, tmp_path):
    class FailFirst(FakeVibeClient):
        def complete(self, role, model, messages, task_id):
            if role == "intake" and self.counts.get("intake", 0) == 0:
                self.counts["intake"] = 1
                self.calls.append({"stage": role, "model": model, "task_id": task_id,
                                   "system": messages[0]["content"], "user": messages[1]["content"]})
                raise VibeError("router HTTP 429 for intake")
            return super().complete(role, model, messages, task_id)

    client = FailFirst()
    res = _plan(cfg, tmp_path, client)
    assert res["status"] == "planned"
    intake_calls = [c for c in client.calls if c["stage"] == "intake"]
    assert len(intake_calls) == 2
    assert intake_calls[0]["model"] != intake_calls[1]["model"]
    assert any(not c["ok"] for c in res["calls"])


def test_stage_candidates_prefer_models_with_room_for_the_stage(cfg):
    avail = available_free_models(cfg)
    assert avail["cloudflare/@cf/openai/gpt-oss-20b"]["max_output_tokens"] == 1024
    spec_cands = stage_candidates("spec", cfg)
    intake_cands = stage_candidates("intake", cfg)
    # intake is small enough for the 1024-cap model (first preference)
    assert intake_cands[0] == "cloudflare/@cf/openai/gpt-oss-20b"
    # spec needs room: every >=2000-cap model precedes the 1024-cap one
    cap = spec_cands.index("cloudflare/@cf/openai/gpt-oss-20b")
    assert all(avail[m]["max_output_tokens"] >= 2000 for m in spec_cands[:cap])
    assert all(avail[m]["max_output_tokens"] < 2000 for m in spec_cands[cap:])


def test_truncated_reply_fails_over_instead_of_validating_garbage(cfg, tmp_path):
    from megacook.vibe.client import extract_json, RouterClient

    # a reply cut mid-JSON must not salvage an inner object
    good = json.dumps({"summary": "x", "assumptions": [], "questions": []}, indent=2)
    cut = good[: good.index('"assumptions"') + 20]
    with pytest.raises(ValueError):
        extract_json(cut)
    assert extract_json("here it is:\n```json\n" + json.dumps({"a": 1}) + "\n```") == {"a": 1}

    class FakeResp:
        def __init__(self, finish):
            self.headers = {"X-Megacook-Model": "m"}
            self._body = json.dumps({"choices": [{"message": {"content": '{"trunc": '},
                                                  "finish_reason": finish}]}).encode()
            self._pos = 0

        def read(self, size=-1):
            if size is None or size < 0:
                size = len(self._body) - self._pos
            chunk = self._body[self._pos:self._pos + size]
            self._pos += len(chunk)
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    import urllib.request

    class FakeOpener:
        def open(self, req, timeout=None):
            return FakeResp("length")

    real = urllib.request.build_opener
    urllib.request.build_opener = lambda *handlers: FakeOpener()
    try:
        with pytest.raises(VibeError, match="truncated"):
            RouterClient().complete("spec", "cloudflare/@cf/openai/gpt-oss-20b",
                                    [{"role": "user", "content": "x"}], "t")
    finally:
        urllib.request.build_opener = real

    # and a truncating first model is skipped for the next candidate
    class TruncFirst(FakeVibeClient):
        def complete(self, role, model, messages, task_id):
            if role == "spec" and model == stage_candidates("spec", cfg)[0]:
                self.counts["spec"] = self.counts.get("spec", 0) + 1
                self.calls.append({"stage": role, "model": model, "task_id": task_id,
                                   "system": messages[0]["content"], "user": messages[1]["content"]})
                raise VibeError("reply truncated at the model output limit for spec")
            return super().complete(role, model, messages, task_id)

    client = TruncFirst()
    res = _plan(cfg, tmp_path, client)
    assert res["status"] == "planned"
    spec_calls = [c for c in client.calls if c["stage"] == "spec"]
    assert len(spec_calls) == 2 and spec_calls[0]["model"] != spec_calls[1]["model"]

def test_acceptance_statement_with_pipe_round_trips_through_spec_md(cfg, tmp_path):
    spec = copy.deepcopy(SPEC_OK)
    spec["acceptance"][0]["statement"] = "Adding a habit stores it and shows ok | fail in the list."
    res = _plan(cfg, tmp_path, FakeVibeClient(replies={"spec": spec}))
    assert res["status"] == "planned"
    parsed = parse_spec_md((tmp_path / "run" / "spec.md").read_text())
    assert parsed["acceptance"][0]["statement"] == "Adding a habit stores it and shows ok | fail in the list."
    assert parsed["acceptance"][0]["tests"] == spec["acceptance"][0]["tests"]


def test_model_level_enabled_false_is_not_a_candidate(cfg):
    c = copy.deepcopy(cfg)
    first_p = next(iter(c["providers"].values()))
    first_m = first_p["models"][0]
    first_m["free"] = True
    first_m["enabled"] = False
    avail = available_free_models(c)
    assert f"{first_m['id']}" not in " ".join(avail)
    assert all(first_m["id"] not in key for key in avail)


def test_provider_level_enabled_false_is_not_a_candidate(cfg):
    c = copy.deepcopy(cfg)
    c["providers"]["opencode-go"] = {"enabled": True, "models": [
        {"id": "hy4-flash", "free": True, "enabled": True}]}
    assert "opencode-go/hy4-flash" in available_free_models(c)
    c["providers"]["opencode-go"]["enabled"] = False
    avail = available_free_models(c)
    assert "opencode-go/hy4-flash" not in avail
    assert all(not m.startswith("opencode-go/") for m in stage_candidates("spec", c))


def test_validate_waves_rejects_non_string_entries_without_typeerror():
    tasks = normalise_tasks(copy.deepcopy(DAG_OK))
    errs = validate_waves(tasks, [[{"id": "T-1"}]])
    assert any("non-string task id" in e for e in errs), errs
    errs2 = validate_waves(tasks, [["T-1"], [["T-2"]]])
    assert any("wave 2" in e and "non-string" in e for e in errs2), errs2
    assert all(isinstance(e, str) for e in errs + errs2)


def test_tampered_wave_dict_is_reported_not_typeerror(cfg, tmp_path):
    _plan(cfg, tmp_path, FakeVibeClient())
    run = tmp_path / "run"
    dag = json.loads((run / "dag.json").read_text())
    dag["waves"] = [[{"id": "T-1"}]]
    (run / "dag.json").write_text(json.dumps(dag))
    errs = check_run_dir(run)
    assert any("non-string task id" in e for e in errs), errs


@pytest.mark.parametrize("sep", ["\r", "\r\n", "\u2028", "\u2029"])
def test_acceptance_statement_line_separators_round_trip(cfg, tmp_path, sep):
    spec = copy.deepcopy(SPEC_OK)
    spec["acceptance"][0]["statement"] = f"Adding a habit stores it{sep}and shows it in the list."
    res = _plan(cfg, tmp_path, FakeVibeClient(replies={"spec": spec}))
    assert res["status"] == "planned"
    text = (tmp_path / "run" / "spec.md").read_text()
    parsed = parse_spec_md(text)
    assert parsed["acceptance"][0]["statement"] == "Adding a habit stores it and shows it in the list."
    assert parsed["acceptance"][0]["tests"] == spec["acceptance"][0]["tests"]


@pytest.mark.parametrize("bad", ["../escaped", "..", "a/b", "a\\b", "/abs", "",
                                 "run id", "x" * 129])
def test_run_id_validation_rejects_unsafe_ids(cfg, tmp_path, bad):
    client = FakeVibeClient()
    with pytest.raises(VibeError, match="run_id"):
        plan_request("Build a habit tracker", client, cfg=cfg, now=T0, run_id=bad)
    assert client.calls == []
    assert not (tmp_path / "state").exists()
    assert not (tmp_path / "escaped").exists()


def test_run_id_with_out_root_rejects_path_traversal(cfg, tmp_path):
    client = FakeVibeClient()
    with pytest.raises(VibeError, match="run_id"):
        plan_request("Build a habit tracker", client, cfg=cfg,
                     out_root=tmp_path / "out", run_id="../escaped", now=T0)
    assert client.calls == []
    assert not (tmp_path / "out").exists() and not (tmp_path / "escaped").exists()


def test_cli_rejects_unsafe_run_id(capsys):
    assert cli.main(["vibe", "plan", "--run-id", "../escaped", "build x"]) == 2
    assert "run_id" in capsys.readouterr().err


def test_is_test_ref_rejects_traversal_and_absolute_paths():
    assert not is_test_ref("../../etc/passwd::test")
    assert not is_test_ref("/etc/passwd::test")
    assert not is_test_ref("tests/../test_app.py::test_x")
    assert not is_test_ref("tests\\test_app.py::test_x")
    assert not is_test_ref("tests//test_app.py::test_x")
    assert is_test_ref("tests/test_app.py::test_x")
    assert is_test_ref("e2e/app.spec.ts")


def test_dag_md_title_pipe_is_escaped_not_lost(cfg, tmp_path):
    dag = copy.deepcopy(DAG_OK)
    dag["tasks"][0]["title"] = "Storage | cache module"
    res = _plan(cfg, tmp_path, FakeVibeClient(replies={"dag": dag}))
    assert res["status"] == "planned"
    text = (tmp_path / "run" / "dag.md").read_text()
    assert "| T-1 | Storage \\| cache module |" in text
    assert "Storage / cache module" not in text
    assert "| T-1 | Storage \\| cache module |" in render_dag_md(
        normalise_tasks(dag), parallel_waves(normalise_tasks(dag)))
