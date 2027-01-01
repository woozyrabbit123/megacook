"""Offline tests for the continuous-batching planner (hash/size only)."""
import hashlib
import json
import subprocess
import sys

import pytest

from megacook.stream_batching_flow import (
    BatchingError,
    main,
    plan_batches,
)


def job(jid, model="llama-local", tokens=100, waited=0.0, **kw):
    d = {
        "id": jid,
        "model": model,
        "prompt": kw.pop("prompt", f"secret prompt for {jid}"),
        "prompt_tokens": tokens,
        "waited_seconds": waited,
    }
    d.update(kw)
    return d


def ids(plan):
    return [b["job_ids"] for b in plan["batches"]]


def test_groups_by_model_and_respects_token_budget():
    plan = plan_batches(
        [job("a", tokens=600), job("b", tokens=600),
         job("c", model="qwen-local", tokens=600), job("d", tokens=100)],
        token_budget=1000, max_batch_size=8, max_wait_seconds=60)
    # a seeds (oldest tie -> id order), d fills a's batch; b next; c separate model.
    assert ids(plan) == [["a", "d"], ["b"], ["c"]]
    for b in plan["batches"]:
        assert b["total_tokens"] <= 1000
        assert len({j["model"] for j in b["jobs"]}) == 1
    assert plan["executes"] is False
    assert plan["totals"]["jobs"] == 4 and plan["totals"]["batches"] == 3


def test_max_batch_size_caps_batch():
    plan = plan_batches([job(str(i), tokens=1) for i in range(5)],
                        token_budget=10_000, max_batch_size=2,
                        max_wait_seconds=60)
    assert [len(b["job_ids"]) for b in plan["batches"]] == [2, 2, 1]


def test_output_tokens_count_against_budget():
    plan = plan_batches(
        [job("a", tokens=400, max_output_tokens=400),
         job("b", tokens=400, max_output_tokens=400)],
        token_budget=1000, max_wait_seconds=60)
    assert ids(plan) == [["a"], ["b"]]
    assert plan["batches"][0]["total_tokens"] == 800


def test_oversized_job_isolated_not_dropped():
    plan = plan_batches(
        [job("big", tokens=5000, waited=1), job("s1", tokens=10, waited=2),
         job("s2", tokens=10, waited=0)],
        token_budget=1000, max_wait_seconds=60)
    assert ["big"] in ids(plan)
    big = next(b for b in plan["batches"] if b["job_ids"] == ["big"])
    assert big["oversized"] is True and big["dispatch_reason"] == "oversized"
    assert sorted(sum(ids(plan), [])) == ["big", "s1", "s2"]
    assert plan["totals"]["oversized_jobs"] == 1


def test_oldest_job_seeds_first_no_starvation():
    # A large-but-fitting old job must not be skipped forever by small young
    # jobs that pack better: it seeds the first batch.
    jobs = [job("old", tokens=900, waited=50)]
    jobs += [job(f"young{i}", tokens=100, waited=0) for i in range(9)]
    plan = plan_batches(jobs, token_budget=1000, max_batch_size=32,
                        max_wait_seconds=60)
    assert plan["batches"][0]["job_ids"][0] == "old"
    assert sorted(sum(ids(plan), [])) == sorted(j["id"] for j in jobs)


def test_max_wait_bound_marks_urgent_and_dispatches_now():
    plan = plan_batches([job("stale", tokens=10, waited=30),
                         job("fresh", tokens=10, waited=0)],
                        token_budget=1000, max_wait_seconds=5)
    first = plan["batches"][0]
    assert first["job_ids"][0] == "stale"
    assert first["dispatch_reason"] == "max_wait"
    assert first["dispatch_after_seconds"] == 0
    assert first["overdue_jobs"] == 1
    assert plan["totals"]["overdue_jobs"] == 1
    assert plan["max_wait_seconds"] == 5


def test_underfull_fresh_batch_waits_at_most_max_wait_to_coalesce():
    plan = plan_batches([job("a", tokens=10, waited=1)],
                        token_budget=1000, max_wait_seconds=5)
    b = plan["batches"][0]
    assert b["dispatch_reason"] == "coalesce"
    assert b["dispatch_after_seconds"] == pytest.approx(4.0)
    # Wait bound: waited + dispatch_after never exceeds max_wait.
    assert 1 + b["dispatch_after_seconds"] <= 5


def test_full_batch_dispatches_immediately():
    plan = plan_batches([job("a", tokens=500), job("b", tokens=500)],
                        token_budget=1000, max_wait_seconds=60)
    assert plan["batches"][0]["dispatch_reason"] == "full"
    assert plan["batches"][0]["dispatch_after_seconds"] == 0


def test_private_never_batched_with_remote_bound_or_public():
    plan = plan_batches(
        [job("priv", tokens=10, private=True),
         job("pub-local", tokens=10),
         job("pub-remote", tokens=10, destination="remote")],
        token_budget=1000, max_wait_seconds=60)
    assert sorted(ids(plan)) == [["priv"], ["pub-local"], ["pub-remote"]]
    lanes = {b["job_ids"][0]: b["lane"] for b in plan["batches"]}
    assert lanes == {"priv": "private-local", "pub-local": "public-local",
                     "pub-remote": "public-remote"}


def test_private_jobs_batch_together():
    plan = plan_batches([job("p1", tokens=10, private=True),
                         job("p2", tokens=10, private=True)],
                        token_budget=1000, max_wait_seconds=60)
    assert ids(plan) == [["p1", "p2"]]


def test_private_remote_bound_rejected_fail_closed():
    with pytest.raises(BatchingError):
        plan_batches([job("x", private=True, destination="remote")])
    with pytest.raises(BatchingError):
        plan_batches([job("x", private=True, remote_bound=True)])


def test_hash_and_size_only_no_prompt_text_anywhere():
    secret = "TOP-SECRET-PROMPT-TEXT-12345"
    plan = plan_batches([job("a", prompt=secret)], max_wait_seconds=60)
    blob = json.dumps(plan)
    assert secret not in blob and "secret prompt" not in blob
    ref = plan["batches"][0]["jobs"][0]
    assert ref["prompt_sha256"] == hashlib.sha256(secret.encode()).hexdigest()
    assert ref["prompt_bytes"] == len(secret.encode())
    assert "prompt" not in ref


def test_prehashed_job_without_prompt_text():
    digest = hashlib.sha256(b"whatever").hexdigest()
    plan = plan_batches([{"id": "a", "model": "m", "prompt_sha256": digest,
                          "prompt_bytes": 8, "prompt_tokens": 2}],
                        max_wait_seconds=60)
    ref = plan["batches"][0]["jobs"][0]
    assert ref["prompt_sha256"] == digest and ref["prompt_bytes"] == 8


def test_hash_mismatch_with_prompt_rejected_without_echo():
    with pytest.raises(BatchingError) as exc:
        plan_batches([job("a", prompt="hunter2-secret",
                          prompt_sha256="0" * 64)])
    assert "hunter2" not in str(exc.value)


def test_token_estimate_from_bytes_when_tokens_omitted():
    plan = plan_batches([{"id": "a", "model": "m", "prompt": "x" * 41}],
                        max_wait_seconds=60)
    assert plan["batches"][0]["jobs"][0]["prompt_tokens"] == 11  # ceil(41/4)


def test_enqueued_at_with_now_and_future_rejected():
    plan = plan_batches(
        [{"id": "a", "model": "m", "prompt": "hi", "enqueued_at": 100.0}],
        now=130.0, max_wait_seconds=60)
    assert plan["batches"][0]["oldest_wait_seconds"] == pytest.approx(30.0)
    with pytest.raises(BatchingError):
        plan_batches([{"id": "a", "model": "m", "prompt": "hi",
                       "enqueued_at": 200.0}], now=130.0)


def test_estimated_start_flags_deadline_at_risk():
    jobs = [job("a", tokens=1000, waited=0), job("b", tokens=1000, waited=0)]
    plan = plan_batches(jobs, token_budget=1000, max_wait_seconds=5,
                        tokens_per_second=100)
    second = plan["batches"][1]
    assert second["estimated_start_after_seconds"] == pytest.approx(10.0)
    assert second["deadline_at_risk"] is True
    assert plan["totals"]["deadline_at_risk_jobs"] >= 1


def test_empty_queue_plans_nothing():
    plan = plan_batches([])
    assert plan["batches"] == [] and plan["totals"]["jobs"] == 0


def test_deterministic_regardless_of_input_order():
    jobs = [job("b", tokens=300, waited=1), job("a", tokens=300, waited=1),
            job("c", tokens=300, waited=2)]
    assert plan_batches(jobs, token_budget=1000) == \
        plan_batches(list(reversed(jobs)), token_budget=1000)


@pytest.mark.parametrize("bad", [
    [{"id": "a", "model": "m"}],                                   # no prompt/hash
    [{"id": "a", "model": "m", "prompt": "x", "prompt_tokens": 0}],
    [{"id": "a", "model": "m", "prompt": "x", "prompt_tokens": True}],
    [{"id": "a", "model": "m", "prompt": "x", "prompt_tokens": 1.5}],
    [{"id": "a", "model": "m", "prompt": "x", "waited_seconds": -1}],
    [{"id": "a", "model": "m", "prompt": "x", "waited_seconds": float("inf")}],
    [{"id": "", "model": "m", "prompt": "x"}],
    [{"id": "a", "model": "m\n", "prompt": "x"}],
    [{"id": "a", "model": "m", "prompt": "x", "private": "yes"}],
    [{"id": "a", "model": "m", "prompt": "x", "destination": "moon"}],
    [{"id": "a", "model": "m", "prompt": "x", "surprise": 1}],
    [{"id": "a", "model": "m", "prompt_sha256": "zz", "prompt_bytes": 1}],
    [{"id": "a", "model": "m", "prompt_sha256": "a" * 64}],        # no size
    [job("dup"), job("dup")],
    ["not-a-dict"],
])
def test_invalid_jobs_fail_closed(bad):
    with pytest.raises(BatchingError):
        plan_batches(bad)


@pytest.mark.parametrize("kw", [
    {"token_budget": 0}, {"token_budget": True}, {"max_batch_size": 0},
    {"max_wait_seconds": 0}, {"max_wait_seconds": float("nan")},
    {"tokens_per_second": -1},
])
def test_invalid_config_fail_closed(kw):
    with pytest.raises(BatchingError):
        plan_batches([job("a")], **kw)


def test_random_queue_invariants():
    import random
    rng = random.Random(20270101)
    jobs = []
    for i in range(400):
        private = rng.random() < 0.3
        jobs.append(job(
            f"j{i}", model=rng.choice(["m1", "m2", "m3"]),
            tokens=rng.choice([10, 100, 700, 1500]),
            waited=rng.uniform(0, 20), private=private,
            destination="local" if private else rng.choice(
                ["local", "remote"])))
    plan = plan_batches(jobs, token_budget=1000, max_batch_size=16,
                        max_wait_seconds=5, tokens_per_second=500)
    seen = [jid for b in plan["batches"] for jid in b["job_ids"]]
    assert sorted(seen) == sorted(j["id"] for j in jobs)
    assert len(seen) == len(set(seen))
    by_id = {j["id"]: j for j in jobs}
    for b in plan["batches"]:
        assert len({by_id[i]["model"] for i in b["job_ids"]}) == 1
        lanes = {r["lane"] for r in b["jobs"]}
        assert len(lanes) == 1
        if "private-local" in lanes:
            assert all(by_id[i]["private"] for i in b["job_ids"])
        if b["oversized"]:
            assert len(b["job_ids"]) == 1
        else:
            assert b["total_tokens"] <= 1000
        assert len(b["job_ids"]) <= 16
    # First batch is seeded by the longest-waiting job overall.
    oldest = max(jobs, key=lambda j: j["waited_seconds"])
    assert plan["batches"][0]["job_ids"][0] == oldest["id"]


def test_cli_json_round_trip(tmp_path, capsys):
    src = tmp_path / "queue.json"
    src.write_text(json.dumps({"jobs": [job("a", tokens=10),
                                        job("b", tokens=10)]}))
    assert main(["--json", "--token-budget", "1000",
                 "--max-wait-seconds", "60", str(src)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["batches"][0]["job_ids"] == ["a", "b"]
    assert "secret prompt" not in json.dumps(plan)


def test_cli_stdin_and_human_summary(monkeypatch, capsys):
    import io
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps([job("a")])))
    assert main(["--max-wait-seconds", "60"]) == 0
    out = capsys.readouterr().out
    assert "batch 0" in out and "secret prompt" not in out


def test_cli_invalid_input_exit_2_no_prompt_echo(tmp_path, capsys):
    src = tmp_path / "bad.json"
    src.write_text('{"jobs": [{"id": "a", "model": "m",'
                   ' "prompt": "leak-me-not", "prompt_tokens": -3}]}')
    assert main(["--json", str(src)]) == 2
    captured = capsys.readouterr()
    assert "leak-me-not" not in captured.out + captured.err


def test_cli_rejects_duplicate_keys_and_nan(tmp_path, capsys):
    src = tmp_path / "dup.json"
    src.write_text('[{"id": "a", "id": "b", "model": "m", "prompt": "x"}]')
    assert main(["--json", str(src)]) == 2
    src.write_text('[{"id": "a", "model": "m", "prompt": "x",'
                   ' "waited_seconds": NaN}]')
    assert main(["--json", str(src)]) == 2
    capsys.readouterr()


def test_module_executes_nothing_no_network_or_subprocess_imports():
    import ast

    import megacook.stream_batching_flow as mod
    tree = ast.parse(open(mod.__file__).read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"urllib", "socket", "subprocess", "requests",
                           "http", "os"}


def test_cli_module_entrypoint(tmp_path):
    src = tmp_path / "q.json"
    src.write_text(json.dumps([job("a", tokens=5)]))
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.stream_batching_flow", "--json",
         "--max-wait-seconds", "60", str(src)],
        capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["totals"]["jobs"] == 1
