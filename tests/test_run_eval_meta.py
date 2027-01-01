"""Builder-meta sidecar must not leak host files into results rows.

The builder is the untrusted side and knows EVAL_META_FILE. On main the
runner followed a symlink at that path, read it unbounded, and embedded the
whole dict verbatim as ``builder_meta`` -- so a symlink to a host JSON
credential file was copied into results.jsonl, a huge file was read whole,
and inf/negative token figures crashed or poisoned the measurements.
"""
import importlib.util
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
SENTINEL = "SENTINEL-HOST-CREDENTIAL-VALUE"


def _load_run_eval():
    spec = importlib.util.spec_from_file_location(
        "eval_run_eval_meta_under_test", REPO / "eval" / "run_eval.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _measure(tmp_path, builder_cmd):
    _measure.counter = getattr(_measure, "counter", iter(range(1000)))
    mod = _load_run_eval()
    task = {
        "id": "t01-meta",
        "kind": "app",
        "prompt": "do the thing",
        "grader": {"type": "bogus"},  # grading outcome is not under test here
    }
    args = SimpleNamespace(
        label="meta-test",
        builder=builder_cmd,
        builder_cmd=builder_cmd,
        builder_label="meta-test-builder",
        mutant_id=None,
        ref=None,
        router_url=None,
        timeout=30,
        grade_timeout=30,
        keep=False,
    )
    workroot = tmp_path / f"work-{next(_measure.counter)}"
    workroot.mkdir()
    return mod.measure_task(task, args, "sha", workroot, tmp_path / "artifacts", 1)


def _write_meta_builder(payload: str) -> str:
    return f"printf %s {shlex.quote(payload)} > \"$EVAL_META_FILE\""


def test_meta_symlink_to_host_json_is_refused_and_not_recorded(tmp_path):
    host = tmp_path / "auth.json"
    host.write_text(json.dumps({"api_key": SENTINEL, "tokens": 7}), encoding="utf-8")
    row = _measure(tmp_path, f"ln -s {shlex.quote(str(host))} \"$EVAL_META_FILE\"")
    assert SENTINEL not in json.dumps(row)
    assert row["builder_meta"] is None
    assert row["tokens"] is None
    assert row.get("builder_meta_error")


def test_meta_huge_file_is_refused_without_recording(tmp_path):
    gen = (
        "import json,os;"
        "open(os.environ['EVAL_META_FILE'],'w').write("
        "json.dumps({'model':'m','pad':'x'*(512*1024)}))"
    )
    row = _measure(tmp_path, f"python3 -c {shlex.quote(gen)}")
    assert row["builder_meta"] is None
    assert row.get("builder_meta_error")
    assert "x" * 1000 not in json.dumps(row)


def test_meta_nonfinite_and_negative_figures_become_null_not_crash(tmp_path):
    for payload in (
        '{"tokens": {"total": 1e999}}',  # inf: OverflowError on main
        '{"tokens": {"total": -5}, "retries": -1, "conflicts": true}',
        '{"tokens": true}',
        '{"tokens": {"by_provider": {"p": {"prompt_tokens": 1e999}}}}',
    ):
        row = _measure(tmp_path, _write_meta_builder(payload))
        assert row["tokens"] is None, payload
        assert row["retries"] is None, payload
        assert row["conflicts"] is None, payload
        assert row.get("builder_meta_error"), payload


def test_meta_malformed_nonobject_and_nonregular_are_refused(tmp_path):
    for cmd in (
        _write_meta_builder("{not json"),
        _write_meta_builder('["not", "an", "object"]'),
        _write_meta_builder('{"model": "' + "y" * 5000 + '"}'),
        'mkdir "$EVAL_META_FILE"',
        'mkfifo "$EVAL_META_FILE"',
    ):
        row = _measure(tmp_path, cmd)
        assert row.get("builder_meta_error"), cmd
        assert SENTINEL not in json.dumps(row)
        if "yyyy" in cmd or "y" * 100 in cmd:
            assert "y" * 1000 not in json.dumps(row)


def test_meta_unknown_keys_dropped_legit_crew_meta_kept(tmp_path):
    meta = {
        "engine": "opencode",
        "model": "some-model",
        "provider": "openrouter",
        "task_id": "t01-meta",
        "run_id": "opencode-t01-meta-20270101T000000Z",
        "rc": 0,
        "timed_out": False,
        "seconds": 12.5,
        "sandbox": {
            "mechanism": "bubblewrap",
            "allowed": ["api.example.test"],
            "run_dir": "/tmp/run",
            "log": "/tmp/run.log",
            "session": "crew-opencode-t01-meta",
            "secret": SENTINEL,
        },
        "tokens": {
            "by_provider": {
                "openrouter": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            },
            "total": 15,
        },
        "retries": 2,
        "conflicts": 1,
        "api_key": SENTINEL,
        "nested": {"deep": SENTINEL},
    }
    row = _measure(tmp_path, _write_meta_builder(json.dumps(meta)))
    assert row["tokens"] == {
        "total": 15,
        "by_provider": {
            "openrouter": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "requests": 0,
            }
        },
    }
    assert row["retries"] == 2
    assert row["conflicts"] == 1
    assert row["builder_meta"]["engine"] == "opencode"
    assert row["builder_meta"]["model"] == "some-model"
    assert row["builder_meta"]["sandbox"]["session"] == "crew-opencode-t01-meta"
    assert SENTINEL not in json.dumps(row)
    assert "api_key" not in row["builder_meta"]
    assert "nested" not in row["builder_meta"]


def test_normalise_meta_invalid_figures_null_with_error():
    mod = _load_run_eval()
    for meta in (
        {"tokens": float("inf")},
        {"tokens": float("nan")},
        {"tokens": -1},
        {"tokens": True},
        {"tokens": {"total": 1.5}},
        {"retries": float("inf")},
        {"conflicts": -2},
        {"tokens": {"by_provider": {"p" * 500: {"total_tokens": 1}}}},
        {"tokens": {"by_provider": {f"p{i}": {"total_tokens": 1} for i in range(500)}}},
        {"seconds": 10**4000},  # huge int: math.isfinite would OverflowError
        {"seconds": float("nan")},
    ):
        out = mod.normalise_meta(meta)
        assert out["tokens"] is None or meta.get("retries") is not None or "conflicts" in meta, meta
        if "tokens" in meta:
            assert out["tokens"] is None, meta
        assert out["retries"] is None and out["conflicts"] is None, meta
        assert out.get("errors"), meta
        assert SENTINEL not in json.dumps(out)
