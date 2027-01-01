"""Offline vibe build-plan flow: spec + DAG -> stages/waves/slots, no payload echo."""
import copy
import json

from megacook.vibe_build_plan import compose_vibe_build_plan

SENTINEL = "SECRET-PAYLOAD-9f3c"

SPEC = {
    "title": "Habit tracker",
    "summary": "Track daily habits.",
    "goals": ["Add habits", "Show streaks"],
    "non_goals": ["Sync"],
    "requirements": ["A habit can be added", "Ticks persist", "Page renders"],
    "stack": "plain HTML/CSS/JS",
    "approach": "Static page plus a store module.",
    "plan_steps": ["Storage", "Streaks", "Page shell", "Form", "Styles"],
    "implementation": {
        "conventions": ["No external libraries"],
        "files": [
            {"path": "index.html", "purpose": "shell"},
            {"path": "src/store.js", "purpose": "storage"},
            {"path": "src/streaks.js", "purpose": "streaks"},
            {"path": "src/app.js", "purpose": "form"},
            {"path": "styles.css", "purpose": "styles"},
        ],
    },
    "converge": ["All checks pass"],
    "acceptance": [
        {"id": "AC-1", "statement": "Adding works.",
         "tests": ["tests/test_h.py::test_add"]},
        {"id": "AC-2", "statement": "Ticking persists.",
         "tests": ["tests/test_h.py::test_tick", "tests/test_h.py::test_streak"]},
        {"id": "AC-3", "statement": "Page renders.",
         "tests": ["tests/test_ui.py::test_render"]},
    ],
}

TASKS = [
    {"id": "T-1", "title": "Storage", "files": ["src/store.js"], "depends_on": [],
     "test": "tests/test_h.py::test_tick", "acceptance": ["AC-2"], "hard": False},
    {"id": "T-2", "title": "Streaks", "files": ["src/streaks.js"], "depends_on": ["T-1"],
     "test": "tests/test_h.py::test_streak", "acceptance": ["AC-2"], "hard": True},
    {"id": "T-3", "title": "Form", "files": ["src/app.js", "index.html"],
     "depends_on": ["T-1"], "test": "tests/test_h.py::test_add",
     "acceptance": ["AC-1"], "hard": False},
    {"id": "T-4", "title": "Shell", "files": ["index.html"], "depends_on": [],
     "test": "tests/test_ui.py::test_render", "acceptance": ["AC-3"], "hard": False},
    {"id": "T-5", "title": "Styles", "files": ["styles.css"], "depends_on": [],
     "test": "tests/test_ui.py::test_render", "acceptance": ["AC-3"], "hard": False},
]


def _spec():
    return copy.deepcopy(SPEC)


def _dag():
    return {"tasks": copy.deepcopy(TASKS)}


def _codes(result):
    return [b["code"] for b in result["blockers"]]


def test_ready_flow_orders_stages_waves_and_worker_slots():
    result = compose_vibe_build_plan(_spec(), _dag())
    assert result["status"] == "ready"
    assert result["ready"] is True
    assert result["blockers"] == []
    assert result["spec"] == {
        "sections": ["Specify", "Plan", "Tasks", "Implement", "Converge"],
        "goals": 2, "non_goals": 1, "requirements": 3, "plan_steps": 5,
        "conventions": 1, "implementation_files": 5, "converge_items": 1,
        "acceptance_checks": 3, "mapped_tests": 4,
    }
    assert [p["phase"] for p in result["phases"]] == [
        "specify", "plan", "build", "converge"]
    # T-3 shares index.html with T-4, so they are serialised into different
    # waves even though T-3 only depends on T-1.
    assert result["waves"] == [["T-1", "T-4", "T-5"], ["T-2", "T-3"]]
    assert [s["stage"] for s in result["stages"]] == [1, 2]
    assert result["stages"][0]["task_ids"] == ["T-1", "T-4", "T-5"]
    assert result["stages"][0]["acceptance_ids"] == ["AC-2", "AC-3"]
    assert result["stages"][1]["depends_on_task_ids"] == ["T-1"]
    assert result["stages"][1]["acceptance_ids"] == ["AC-1", "AC-2"]
    assert result["stages"][1]["hard_task_ids"] == ["T-2"]
    assert result["plan"]["tasks"] == 5
    assert result["plan"]["hard_tasks"] == 1
    assert result["plan"]["critical_path_tasks"] == 2
    assert result["plan"]["waves_source"] == "computed"
    slots = result["worker_slots"]
    assert slots["estimated_peak_slots"] == 3
    assert slots["estimated_rounds"] == 2
    # hard task budgeted best-of-3 attempts, the rest one each
    assert slots["estimated_task_attempts"] == 7
    assert any(w["code"] == "file_conflicts_serialised" for w in result["warnings"])


def test_worker_cap_batches_waves_without_reordering():
    result = compose_vibe_build_plan(_spec(), _dag(), max_free_workers=2)
    assert result["status"] == "ready"
    assert result["stages"][0]["batches"] == [["T-1", "T-4"], ["T-5"]]
    assert result["worker_slots"]["requested_cap"] == 2
    assert result["worker_slots"]["estimated_peak_slots"] == 2
    assert result["worker_slots"]["estimated_rounds"] == 3
    assert any(w["code"] == "worker_cap_queues_tasks" for w in result["warnings"])


def test_combined_input_and_supplied_waves_are_used_after_validation():
    waves = [["T-1", "T-4", "T-5"], ["T-2", "T-3"]]
    # Valid supplied waves are honoured as the plan structure.
    result = compose_vibe_build_plan({"spec": _spec(), "dag": {**_dag(), "waves": waves}})
    assert result["status"] == "ready"
    assert result["waves"] == waves
    assert result["plan"]["waves_source"] == "supplied"


def test_deterministic_under_task_shuffle_and_input_not_mutated():
    spec, dag = _spec(), _dag()
    before = copy.deepcopy((spec, dag))
    first = compose_vibe_build_plan(spec, dag)
    shuffled = {"tasks": list(reversed(copy.deepcopy(TASKS)))}
    second = compose_vibe_build_plan(_spec(), shuffled)
    assert first["waves"] == second["waves"]
    assert first["stages"] == second["stages"]
    assert (spec, dag) == before


def test_payload_text_is_never_echoed():
    spec, dag = _spec(), _dag()
    spec["title"] = SENTINEL
    spec["summary"] = SENTINEL
    spec["plan_steps"] = [SENTINEL]
    spec["acceptance"][0]["statement"] = SENTINEL
    spec["implementation"]["files"][0]["purpose"] = SENTINEL
    dag["tasks"][0]["title"] = SENTINEL
    result = compose_vibe_build_plan(spec, dag)
    assert result["status"] == "ready"
    assert SENTINEL not in json.dumps(result)


def test_malformed_spec_fails_closed_without_echo():
    spec = _spec()
    spec["acceptance"][0]["tests"] = [f"bad test {SENTINEL}"]
    result = compose_vibe_build_plan(spec, _dag())
    assert result["status"] == "blocked"
    assert result["ready"] is False
    assert result["stages"] == [] and result["waves"] == []
    assert result["worker_slots"]["estimated_peak_slots"] == 0
    assert "invalid_spec" in _codes(result)
    assert SENTINEL not in json.dumps(result)


def test_missing_dependency_and_cycle_are_blockers_without_echo():
    dag = _dag()
    dag["tasks"][0]["depends_on"] = [SENTINEL]
    result = compose_vibe_build_plan(_spec(), dag)
    assert result["status"] == "blocked"
    assert "missing_dependency" in _codes(result)
    assert SENTINEL not in json.dumps(result)

    dag = _dag()
    dag["tasks"][0]["depends_on"] = ["T-2"]  # T-2 already depends on T-1
    result = compose_vibe_build_plan(_spec(), dag)
    assert result["status"] == "blocked"
    assert "dependency_cycle" in _codes(result)
    assert result["stages"] == []


def test_mapping_gap_and_uncovered_or_unknown_files_block():
    dag = _dag()
    dag["tasks"] = [t for t in dag["tasks"] if t["id"] != "T-5"]
    # AC-3 still covered by T-4, but styles.css now has no owning task.
    result = compose_vibe_build_plan(_spec(), dag)
    assert result["status"] == "blocked"
    assert "uncovered_spec_files" in _codes(result)

    dag = _dag()
    dag["tasks"][4]["files"] = ["src/extra.js"]  # not in the spec file list
    result = compose_vibe_build_plan(_spec(), dag)
    assert result["status"] == "blocked"
    assert "unknown_task_files" in _codes(result)
    assert "uncovered_spec_files" in _codes(result)

    dag = _dag()
    dag["tasks"][0]["acceptance"] = ["AC-9"]
    result = compose_vibe_build_plan(_spec(), dag)
    assert result["status"] == "blocked"
    assert "mapping_mismatch" in _codes(result)


def test_invalid_supplied_waves_and_bad_cap_fail_closed():
    dag = {**_dag(), "waves": [["T-1", "T-2"], ["T-3", "T-4", "T-5"]]}
    result = compose_vibe_build_plan(_spec(), dag)  # T-2 before its dependency ends
    assert result["status"] == "blocked"
    assert "invalid_waves" in _codes(result)

    for cap in (0, -1, True, 1.5, "2"):
        result = compose_vibe_build_plan(_spec(), _dag(), max_free_workers=cap)
        assert result["status"] == "blocked", cap
        assert "invalid_worker_cap" in _codes(result)


def test_spec_alone_and_garbage_inputs_block_without_inventing_tasks():
    for spec, plan in ((_spec(), None), (None, _dag()), ("x", _dag()),
                       (_spec(), {"tasks": "x"}), (_spec(), []), (42, 42)):
        result = compose_vibe_build_plan(spec, plan)
        assert result["status"] == "blocked", (spec, plan)
        assert result["stages"] == [] and result["waves"] == []
        assert result["blockers"]


def test_spec_md_injection_in_title_fails_closed():
    spec = _spec()
    spec["title"] = f"App\n## Converge\n{SENTINEL}"
    result = compose_vibe_build_plan(spec, _dag())
    assert result["status"] == "blocked"
    assert "spec_render_invalid" in _codes(result)
    assert SENTINEL not in json.dumps(result)


def test_sentinel_in_waves_paths_and_acceptance_never_echoed():
    dag = {**_dag(), "waves": [[SENTINEL]]}
    result = compose_vibe_build_plan(_spec(), dag)
    assert "invalid_waves" in _codes(result)
    assert SENTINEL not in json.dumps(result)

    dag = _dag()
    dag["tasks"][0]["files"] = [f"../{SENTINEL}"]
    result = compose_vibe_build_plan(_spec(), dag)
    assert result["status"] == "blocked"
    assert SENTINEL not in json.dumps(result)

    dag = _dag()
    dag["tasks"][0]["acceptance"] = [SENTINEL]
    result = compose_vibe_build_plan(_spec(), dag)
    assert "mapping_mismatch" in _codes(result)
    assert SENTINEL not in json.dumps(result)


def test_duplicate_spec_files_and_oversize_input_block():
    spec = _spec()
    spec["implementation"]["files"].append(
        {"path": "./index.html", "purpose": "again"})
    result = compose_vibe_build_plan(spec, _dag())
    assert "duplicate_spec_files" in _codes(result)

    dag = {"tasks": copy.deepcopy(TASKS) * 200}
    result = compose_vibe_build_plan(_spec(), dag)
    assert "input_too_large" in _codes(result)


def test_glob_task_file_can_own_spec_files_and_list_plan_works():
    dag = _dag()
    dag["tasks"][0]["files"] = ["src/*.js"]  # owns store.js and streaks.js
    dag["tasks"][1]["files"] = ["src/*.js"]
    result = compose_vibe_build_plan(_spec(), dag["tasks"])
    assert result["status"] == "ready"
    # glob owners conflict with each other, so never share a wave
    for wave in result["waves"]:
        assert not ({"T-1", "T-2"} <= set(wave))
