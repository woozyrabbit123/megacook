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


if __name__ == '__main__':
    # Recipes do `from rec import chk`: make that resolve to this same module
    # object so a CheckFailed raised in a recipe is the class caught in run().
    sys.modules.setdefault('rec', sys.modules[__name__])
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help', 'help'):
        print('usage: rec.py run <name> [k=v ...] | list | show <name>')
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
