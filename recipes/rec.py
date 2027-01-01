#!/usr/bin/python3
"""Big Z shared GUI recipe library — runner, checks, index, timing, heal protocol.

A recipe is recipes/<name>.py exposing:
    VERSION = int
    DESCRIPTION = str
    INPUTS = dict (name -> default / doc)
    def run(**inputs) -> dict      # must call chk(cond, msg) at every step
Checks: chk(False, "...") raises CheckFailed -> runner logs NEEDS_MODEL and exits 2.
When a check fails the model takes over, finishes the job, then repairs the recipe
and bumps VERSION; the next run must pass.
"""
import importlib.util
import json
import os
import sys
import time
import traceback

HOME = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HOME, 'index.json')
RUNS = os.path.join(HOME, 'runs.jsonl')
RECIPES = os.path.join(HOME, 'recipes')


class CheckFailed(Exception):
    pass


def chk(cond, msg=''):
    if not cond:
        raise CheckFailed(msg)


def load_mod(name):
    path = os.path.join(RECIPES, name + '.py')
    spec = importlib.util.spec_from_file_location('recipe_' + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_index():
    try:
        return json.load(open(INDEX))
    except Exception:
        return {}


def save_index(idx):
    json.dump(idx, open(INDEX, 'w'), indent=1, sort_keys=True)


def record(name, ok, secs, err=None, version=None, desc=None):
    idx = load_index()
    ent = idx.get(name, {'name': name, 'runs': 0, 'ok': 0})
    ent['runs'] = ent.get('runs', 0) + 1
    if ok:
        ent['ok'] = ent.get('ok', 0) + 1
        ent['last_success'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        ent.pop('last_error', None)
        ent['time_saved_s'] = round(ent.get('time_saved_s', 0) + (ent.get('manual_seconds', 60) - secs), 1)
    ent['last_run'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    ent['last_seconds'] = round(secs, 3)
    ent['success_rate'] = round(ent['ok'] / ent['runs'], 3)
    if version is not None:
        ent['version'] = version
    if desc:
        ent['what'] = desc
    if err:
        ent['last_error'] = err[:200]
    idx[name] = ent
    save_index(idx)
    with open(RUNS, 'a') as f:
        f.write(json.dumps({'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                            'name': name, 'ok': ok, 'seconds': round(secs, 3),
                            'version': version, 'error': (err or '')[:200]}) + '\n')
    return ent


def run(name, **inputs):
    mod = load_mod(name)
    t0 = time.time()
    try:
        out = mod.run(**inputs) or {}
        secs = time.time() - t0
        ent = record(name, True, secs, version=getattr(mod, 'VERSION', None),
                     desc=getattr(mod, 'DESCRIPTION', None))
        print(f'OK {name} v{getattr(mod, "VERSION", "?")} {secs:.2f}s {json.dumps(out)[:300]}')
        return 0
    except CheckFailed as e:
        secs = time.time() - t0
        record(name, False, secs, err=str(e), version=getattr(mod, 'VERSION', None),
               desc=getattr(mod, 'DESCRIPTION', None))
        print(f'CHECKFAIL {name} v{getattr(mod, "VERSION", "?")} {secs:.2f}s :: {e}')
        print('NEEDS_MODEL — a check failed: take over, finish the job, then repair the recipe and bump VERSION.')
        return 2
    except Exception:
        secs = time.time() - t0
        tb = traceback.format_exc()
        record(name, False, secs, err=tb.splitlines()[-1], version=getattr(mod, 'VERSION', None),
               desc=getattr(mod, 'DESCRIPTION', None))
        print('ERROR', name, tb[-500:])
        return 1


def _recipe_meta(path):
    """VERSION/DESCRIPTION from a recipe file via ast -- never imports/runs it.

    Recipe modules import GUI helpers at top level, so load_mod() to list
    them would execute arbitrary setup; ast.literal_eval on plain
    assignments is enough for an inventory.
    """
    import ast
    meta = {"version": None, "description": None}
    try:
        # Bounded read: a stray huge .py in the recipes dir must not OOM
        # a read-only inventory command.
        with open(path, "rb") as fh:
            raw = fh.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            return meta
        tree = ast.parse(raw.decode("utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return meta
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id not in ("VERSION", "DESCRIPTION"):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            continue
        if target.id == "VERSION" and isinstance(value, int) and not isinstance(value, bool):
            meta["version"] = value
        elif target.id == "DESCRIPTION" and isinstance(value, str):
            meta["description"] = value[:200]
    return meta


def stats(index=None, recipes_dir=None):
    """Aggregate recipe health: totals, never-run/stale, worst success rate.

    `list` only shows index entries, so a recipe file that has never run is
    invisible and there is no roll-up. Read-only: imports/runs no recipe,
    writes no index/runs rows.
    """
    from pathlib import Path as _Path
    idx = load_index() if index is None else (index if isinstance(index, dict) else {})
    root = _Path(recipes_dir or RECIPES)
    on_disk = {}
    try:
        files = sorted(root.glob("*.py")) if root.is_dir() else []
    except OSError:
        files = []
    for f in files:
        if f.name.startswith("_"):
            continue
        on_disk[f.stem] = _recipe_meta(f)
    rows = []
    for name in sorted(set(idx) | set(on_disk)):
        ent = idx.get(name) if isinstance(idx.get(name), dict) else {}
        runs = ent.get("runs") if isinstance(ent.get("runs"), int) and not isinstance(ent.get("runs"), bool) else 0
        ok = ent.get("ok") if isinstance(ent.get("ok"), int) and not isinstance(ent.get("ok"), bool) else 0
        # A corrupt index must not yield negative runs or success_rate > 1.
        runs = max(0, runs)
        ok = min(max(0, ok), runs)
        disk_version = on_disk.get(name, {}).get("version")
        rows.append({
            "name": name, "on_disk": name in on_disk, "in_index": name in idx,
            # .get("version", fallback) never falls back when the file has
            # no VERSION (key present, value None); check explicitly.
            "version": disk_version if disk_version is not None else ent.get("version"),
            "description": on_disk.get(name, {}).get("description") or ent.get("what"),
            "runs": runs, "ok": ok,
            "success_rate": round(ok / runs, 3) if runs else None,
            "last_run": ent.get("last_run"), "last_success": ent.get("last_success"),
            "time_saved_s": ent.get("time_saved_s") if isinstance(
                ent.get("time_saved_s"), (int, float))
                and not isinstance(ent.get("time_saved_s"), bool)
                and ent.get("time_saved_s") == ent.get("time_saved_s")
                and abs(ent.get("time_saved_s")) != float("inf") else 0,
            "never_run": runs == 0,
        })
    total_runs = sum(r["runs"] for r in rows)
    total_ok = sum(r["ok"] for r in rows)
    ranked = sorted((r for r in rows if r["runs"]), key=lambda r: (r["success_rate"], r["name"]))
    return {
        "recipes": rows, "recipe_count": len(rows),
        "on_disk_count": len(on_disk),
        "never_run": [r["name"] for r in rows if r["never_run"]],
        "missing_from_disk": [r["name"] for r in rows if r["in_index"] and not r["on_disk"]],
        "total_runs": total_runs, "total_ok": total_ok,
        "overall_success_rate": round(total_ok / total_runs, 3) if total_runs else None,
        "total_time_saved_s": round(sum(r["time_saved_s"] for r in rows), 1),
        "worst": ranked[0]["name"] if ranked else None,
        "runs_nothing": True, "writes_nothing": True,
    }


if __name__ == '__main__':
    # Recipes do `from rec import chk`: make that resolve to this same module
    # object so a CheckFailed raised in a recipe is the class caught in run().
    sys.modules.setdefault('rec', sys.modules[__name__])
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help', 'help'):
        print('usage: rec.py run <name> [k=v ...] | list | show <name> | stats [--json]')
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == 'list':
        for k, v in sorted(load_index().items()):
            print(f"{k:22s} v{v.get('version','?')} {v.get('ok',0)}/{v.get('runs',0)} "
                  f"rate={v.get('success_rate',0)} last={v.get('last_run','-')} {v.get('what','')[:60]}")
        sys.exit(0)
    if cmd == 'show':
        if len(sys.argv) < 3:
            print('usage: rec.py show <name>')
            sys.exit(1)
        print(json.dumps(load_index().get(sys.argv[2], {}), indent=1))
        sys.exit(0)
    if cmd == 'stats':
        out = stats()
        if '--json' in sys.argv[2:]:
            print(json.dumps(out, indent=1))
        else:
            print(f"{out['recipe_count']} recipes ({out['on_disk_count']} on disk), "
                  f"{out['total_ok']}/{out['total_runs']} runs ok "
                  f"rate={out['overall_success_rate']} saved={out['total_time_saved_s']}s")
            print('never run: ' + (', '.join(out['never_run']) or 'none'))
            print('worst: ' + str(out['worst']))
        sys.exit(0)
    if cmd == 'run':
        if len(sys.argv) < 3:
            print('usage: rec.py run <name> [k=v ...]')
            sys.exit(1)
        name = sys.argv[2]
        kw = {}
        for a in sys.argv[3:]:
            k, _, v = a.partition('=')
            kw[k] = v
        sys.exit(run(name, **kw))
    print('unknown command')
    sys.exit(0)
