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

Fail-closed rules (the index is the only run history, and a recipe name is
effectively a code path):
- recipe names are bare identifiers; ``run ../evil`` never executes a file
  outside recipes/, and a symlinked recipe file is refused;
- a corrupt, oversized, non-UTF-8 or planted index.json (duplicate keys,
  NaN, wrong-typed counters/metadata) is refused and left byte-identical
  instead of being silently reset and overwritten;
- symlinked index.json / runs.jsonl are never followed, and the index is
  saved atomically (temp file + fsync + rename) so a crash mid-write
  cannot truncate the history;
- recipe metadata and CLI inputs are validated before the recipe runs, so
  a malformed recipe/input is a runner error (exit 1, nothing recorded),
  not a fake recipe failure in the history;
- result/error rendering can never crash the runner or double-record a
  run: non-serialisable results and lone-surrogate messages are rendered
  safely, and a recording failure is reported once, not retried as a
  second (failed) run.
"""
import importlib.util
import json
import math
import os
import re
import stat
import sys
import tempfile
import time
import traceback

HOME = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HOME, 'index.json')
RUNS = os.path.join(HOME, 'runs.jsonl')
RECIPES = os.path.join(HOME, 'recipes')

_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]*$')
_INPUT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_MAX_INDEX_BYTES = 4 * 1024 * 1024
_MAX_RECIPE_BYTES = 1024 * 1024


class CheckFailed(Exception):
    pass


class RecipeError(ValueError):
    """Runner/state error: exit 1, nothing executed or recorded."""


def chk(cond, msg=''):
    if not cond:
        raise CheckFailed(msg)


def _print(text=''):
    # Recipe-controlled text may contain lone surrogates; printing it to a
    # strict UTF-8 pipe must not crash the runner after the run is recorded.
    sys.stdout.write(str(text).encode('utf-8', 'backslashreplace')
                     .decode('utf-8') + '\n')


def _valid_name(name):
    return isinstance(name, str) and bool(_NAME_RE.match(name))


def _require_name(name):
    if not _valid_name(name):
        raise RecipeError(f'invalid recipe name: {name!r}')
    return name


def _read_regular(path, label, max_bytes):
    flags = os.O_RDONLY
    if hasattr(os, 'O_NOFOLLOW'):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise RecipeError(f'no such {label}: {path}') from None
    except OSError as e:
        raise RecipeError(f'cannot open {label}: {e}') from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RecipeError(f'{label} is not a regular file; refusing')
        if st.st_size > max_bytes:
            raise RecipeError(f'{label} is too large ({st.st_size} bytes)')
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise RecipeError(f'{label} is too large')
            chunks.append(chunk)
        return b''.join(chunks)
    finally:
        os.close(fd)


def load_mod(name):
    _require_name(name)
    path = os.path.join(RECIPES, name + '.py')
    # Read through O_NOFOLLOW and compile the bytes we checked, so a
    # symlinked recipe (or a swap after lstat) is never executed.
    source = _read_regular(path, f'recipe {name}', _MAX_RECIPE_BYTES)
    spec = importlib.util.spec_from_file_location('recipe_' + name, path)
    if spec is None or spec.loader is None:
        raise RecipeError(f'cannot load recipe: {name}')
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = path
    try:
        exec(compile(source, path, 'exec'), mod.__dict__)
    except Exception as e:
        raise RecipeError(
            f'recipe {name} failed to load: {type(e).__name__}: {e}') from None
    version = getattr(mod, 'VERSION', None)
    if version is not None and (isinstance(version, bool)
                                 or not isinstance(version, int)
                                 or version < 0):
        raise RecipeError(f'recipe {name}: VERSION must be an int >= 0')
    desc = getattr(mod, 'DESCRIPTION', None)
    if desc is not None and not isinstance(desc, str):
        raise RecipeError(f'recipe {name}: DESCRIPTION must be a string')
    inputs = getattr(mod, 'INPUTS', None)
    if inputs is not None and (not isinstance(inputs, dict)
                               or not all(isinstance(k, str)
                                          for k in inputs)):
        raise RecipeError(f'recipe {name}: INPUTS must be a dict of str keys')
    if not callable(getattr(mod, 'run', None)):
        raise RecipeError(f'recipe {name}: no callable run()')
    return mod


def _no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'duplicate key {key!r}')
        obj[key] = value
    return obj


def _reject_constant(value):
    raise ValueError(f'non-finite constant {value}')


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool) and math.isfinite(value))


def _validate_index(idx):
    if not isinstance(idx, dict):
        raise RecipeError('index.json: top level is not an object')
    for name, ent in idx.items():
        if not _valid_name(name):
            raise RecipeError(f'index.json: invalid recipe name {name!r}')
        if not isinstance(ent, dict):
            raise RecipeError(f'index.json: entry {name!r} is not an object')
        runs, ok = ent.get('runs', 0), ent.get('ok', 0)
        if not _is_int(runs) or runs < 0 or not _is_int(ok) or ok < 0:
            raise RecipeError(f'index.json: entry {name!r} has bad counters')
        if ok > runs:
            raise RecipeError(f'index.json: entry {name!r} has ok > runs')
        for field in ('success_rate', 'last_seconds', 'manual_seconds'):
            if field in ent and (not _is_number(ent[field])
                                 or ent[field] < 0):
                raise RecipeError(
                    f'index.json: entry {name!r} has bad {field}')
        if 'success_rate' in ent and ent['success_rate'] > 1:
            raise RecipeError(f'index.json: entry {name!r} has bad success_rate')
        if 'time_saved_s' in ent and not _is_number(ent['time_saved_s']):
            raise RecipeError(f'index.json: entry {name!r} has bad time_saved_s')
        if 'version' in ent and (not _is_int(ent['version'])
                                 or ent['version'] < 0):
            raise RecipeError(f'index.json: entry {name!r} has bad version')
        for field in ('name', 'what', 'last_run', 'last_success',
                      'last_error'):
            if field in ent and not isinstance(ent[field], str):
                raise RecipeError(
                    f'index.json: entry {name!r} has bad {field}')
        if ent.get('name', name) != name:
            raise RecipeError(f'index.json: entry {name!r} name mismatch')
    return idx


def _check_state_file(path, label):
    """Refuse a symlinked / non-regular state file; missing is fine."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise RecipeError(f'cannot stat {label}: {e}') from None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RecipeError(f'{label} is not a regular file; refusing')
    return st


def load_index():
    if _check_state_file(INDEX, 'index.json') is None:
        return {}
    raw = _read_regular(INDEX, 'index.json', _MAX_INDEX_BYTES)
    try:
        idx = json.loads(raw.decode('utf-8'),
                         object_pairs_hook=_no_duplicates,
                         parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as e:
        raise RecipeError(f'index.json is corrupt ({e}); refusing to '
                          'overwrite run history') from None
    return _validate_index(idx)


def save_index(idx):
    _validate_index(idx)
    _check_state_file(INDEX, 'index.json')
    text = json.dumps(idx, indent=1, sort_keys=True, allow_nan=False)
    directory = os.path.dirname(os.path.abspath(INDEX))
    fd, tmp = tempfile.mkstemp(dir=directory, prefix='.index.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, INDEX)
        tmp = None
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _append_run(line):
    _check_state_file(RUNS, 'runs.jsonl')
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, 'O_NOFOLLOW'):
        flags |= os.O_NOFOLLOW
    fd = os.open(RUNS, flags, 0o600)
    try:
        data = line.encode('utf-8')
        while data:
            data = data[os.write(fd, data):]
        os.fsync(fd)
    finally:
        os.close(fd)


def record(name, ok, secs, err=None, version=None, desc=None):
    _require_name(name)
    if not isinstance(ok, bool):
        raise TypeError('ok must be a bool')
    if not _is_number(secs) or secs < 0:
        raise ValueError('secs must be a finite number >= 0')
    if err is not None and not isinstance(err, str):
        raise TypeError('err must be a string or None')
    if desc is not None and not isinstance(desc, str):
        raise TypeError('desc must be a string or None')
    if version is not None and (not _is_int(version) or version < 0):
        raise ValueError('version must be an int >= 0 or None')
    # Validate state before mutating anything: a planted index or a
    # symlinked runs file must leave both files untouched.
    idx = load_index()
    _check_state_file(RUNS, 'runs.jsonl')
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
    # runs.jsonl first: it is the append-only log the summary index can be
    # rebuilt from, so a crash between the two never counts a run in the
    # index that the log does not have.
    _append_run(json.dumps(
        {'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
         'name': name, 'ok': ok, 'seconds': round(secs, 3),
         'version': version, 'error': (err or '')[:200]},
        allow_nan=False) + '\n')
    save_index(idx)
    return ent


def _render_result(out):
    def safe_repr(value):
        try:
            return repr(value)[:200]
        except Exception:
            return f'<{type(value).__name__}>'
    if isinstance(out, dict):
        parts, size = [], 2
        for key, value in out.items():
            try:
                piece = json.dumps({key: value}, default=safe_repr,
                                   allow_nan=False)[1:-1]
            except (TypeError, ValueError):
                piece = f'{safe_repr(key)}: {safe_repr(value)}'
            if size + len(piece) > 300:
                parts.append('...')
                break
            parts.append(piece)
            size += len(piece) + 2
        return '{' + ', '.join(parts) + '}'
    return safe_repr(out)[:300]


def run(name, **inputs):
    try:
        _require_name(name)
        # Preflight state and recipe before executing anything: corrupt
        # history or a malformed recipe must not run the recipe and then
        # lose/forge its record.
        load_index()
        _check_state_file(RUNS, 'runs.jsonl')
        mod = load_mod(name)
    except RecipeError as e:
        _print(f'ERROR {e}')
        return 1
    version = getattr(mod, 'VERSION', None)
    desc = getattr(mod, 'DESCRIPTION', None)
    t0 = time.time()
    try:
        out = mod.run(**inputs) or {}
    except CheckFailed as e:
        secs = time.time() - t0
        try:
            record(name, False, secs, err=str(e), version=version, desc=desc)
        except Exception as rec_e:
            _print(f'ERROR {name} check failed and recording failed: {rec_e}')
            return 1
        _print(f'CHECKFAIL {name} v{version if version is not None else "?"} {secs:.2f}s :: {e}')
        _print('NEEDS_MODEL — a check failed: take over, finish the job, then repair the recipe and bump VERSION.')
        return 2
    except Exception:
        secs = time.time() - t0
        tb = traceback.format_exc()
        try:
            record(name, False, secs, err=tb.splitlines()[-1],
                   version=version, desc=desc)
        except Exception as rec_e:
            _print(f'ERROR {name} failed and recording failed: {rec_e}')
            return 1
        _print(f'ERROR {name} {tb[-500:]}')
        return 1
    secs = time.time() - t0
    try:
        record(name, True, secs, version=version, desc=desc)
    except Exception as e:
        _print(f'ERROR {name} ran but recording failed: {e}')
        return 1
    _print(f'OK {name} v{version if version is not None else "?"} {secs:.2f}s {_render_result(out)}')
    return 0


def _recipe_meta(path):
    """VERSION/DESCRIPTION from a recipe file via ast -- never imports it.

    Recipe modules import GUI helpers at top level, so load_mod() to list
    them would execute arbitrary setup; literal_eval on plain assignments
    is enough for an inventory. Reads go through _read_regular, so a
    symlinked/oversized/non-regular recipe file yields no metadata
    instead of being followed, matching load_mod's refusal.
    """
    import ast
    meta = {'version': None, 'description': None}
    try:
        raw = _read_regular(path, 'recipe', _MAX_RECIPE_BYTES)
        tree = ast.parse(raw.decode('utf-8', errors='replace'))
    except (RecipeError, SyntaxError, ValueError, RecursionError):
        return meta
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if not isinstance(target, ast.Name) \
                or target.id not in ('VERSION', 'DESCRIPTION'):
            continue
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError, RecursionError):
            continue
        if target.id == 'VERSION' and _is_int(parsed) and parsed >= 0:
            meta['version'] = parsed
        elif target.id == 'DESCRIPTION' and isinstance(parsed, str):
            meta['description'] = parsed[:200]
    return meta


def _finite_number(value):
    try:
        return _is_number(value) and abs(value) <= 10 ** 12
    except OverflowError:  # huge int: math.isfinite() overflows
        return False


def stats(index=None, recipes_dir=None):
    """Aggregate recipe health: totals, never-run/missing, worst rate.

    `list` only shows index entries, so a recipe file that has never run
    is invisible and there is no roll-up. Read-only: imports/runs no
    recipe and writes nothing. With index=None the real index is loaded
    fail-closed (a corrupt index raises RecipeError, as for run/list);
    an explicitly passed index is treated as untrusted and every field
    is coerced/clamped so the result is always JSON-serialisable.
    """
    idx = load_index() if index is None else index
    if not isinstance(idx, dict):
        idx = {}
    idx = {k: v for k, v in idx.items() if isinstance(k, str)}
    root = recipes_dir or RECIPES
    on_disk = {}
    try:
        names = sorted(os.listdir(root)) if os.path.isdir(root) else []
    except OSError:
        names = []
    for filename in names:
        if not filename.endswith('.py') or filename.startswith('_'):
            continue
        path = os.path.join(root, filename)
        try:
            mode = os.lstat(path).st_mode
        except OSError:
            continue
        if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
            continue
        on_disk[filename[:-3]] = _recipe_meta(path)
    rows = []
    for name in sorted(set(idx) | set(on_disk)):
        ent = idx.get(name) if isinstance(idx.get(name), dict) else {}
        runs = ent.get('runs') if _is_int(ent.get('runs')) else 0
        ok = ent.get('ok') if _is_int(ent.get('ok')) else 0
        # A corrupt index must not yield negative runs or rate > 1.
        runs = max(0, runs)
        ok = min(max(0, ok), runs)
        disk = on_disk.get(name, {})
        # disk.get('version', fallback) never falls back when the file
        # has no VERSION (key present, value None); check explicitly.
        version = disk.get('version')
        if version is None and _is_int(ent.get('version')) \
                and ent['version'] >= 0:
            version = ent['version']
        description = disk.get('description') or ent.get('what')
        rows.append({
            'name': name, 'on_disk': name in on_disk,
            'in_index': name in idx, 'valid_name': _valid_name(name),
            'version': version,
            'description': description[:200]
                if isinstance(description, str) else None,
            'runs': runs, 'ok': ok,
            'success_rate': round(ok / runs, 3) if runs else None,
            'last_run': ent.get('last_run')
                if isinstance(ent.get('last_run'), str) else None,
            'last_success': ent.get('last_success')
                if isinstance(ent.get('last_success'), str) else None,
            'time_saved_s': ent['time_saved_s']
                if _finite_number(ent.get('time_saved_s')) else 0,
            'never_run': runs == 0,
        })
    total_runs = sum(r['runs'] for r in rows)
    total_ok = sum(r['ok'] for r in rows)
    ranked = sorted((r for r in rows if r['runs']),
                    key=lambda r: (r['success_rate'], r['name']))
    return {
        'recipes': rows, 'recipe_count': len(rows),
        'on_disk_count': len(on_disk),
        'never_run': [r['name'] for r in rows if r['never_run']],
        'missing_from_disk': [r['name'] for r in rows
                              if r['in_index'] and not r['on_disk']],
        'total_runs': total_runs, 'total_ok': total_ok,
        'overall_success_rate': round(total_ok / total_runs, 3)
            if total_runs else None,
        'total_time_saved_s': round(
            sum(r['time_saved_s'] for r in rows), 1),
        'worst': ranked[0]['name'] if ranked else None,
        'runs_nothing': True, 'writes_nothing': True,
    }


def _parse_inputs(args):
    kw = {}
    for arg in args:
        key, sep, value = arg.partition('=')
        if not sep or not _INPUT_RE.match(key):
            raise RecipeError(f'invalid input {arg!r} (want name=value)')
        if key in kw:
            raise RecipeError(f'duplicate input {key!r}')
        kw[key] = value
    return kw


_USAGE = ('usage: rec.py run <name> [k=v ...] | list | show <name> '
          '| stats [--json]')


def main(argv):
    if len(argv) < 2 or argv[1] in ('-h', '--help', 'help'):
        _print(_USAGE)
        return 0
    cmd = argv[1]
    try:
        if cmd == 'list':
            for k, v in sorted(load_index().items()):
                _print(f"{k:22s} v{v.get('version','?')} {v.get('ok',0)}/{v.get('runs',0)} "
                       f"rate={v.get('success_rate',0)} last={v.get('last_run','-')} {v.get('what','')[:60]}")
            return 0
        if cmd == 'show':
            if len(argv) < 3:
                _print('usage: rec.py show <name>')
                return 1
            _require_name(argv[2])
            _print(json.dumps(load_index().get(argv[2], {}), indent=1))
            return 0
        if cmd == 'stats':
            if argv[2:] not in ([], ['--json']):
                _print('usage: rec.py stats [--json]')
                return 1
            out = stats()
            if argv[2:] == ['--json']:
                _print(json.dumps(out, indent=1, allow_nan=False))
            else:
                # Recipe names come from filenames: strip control
                # characters so a hostile name cannot forge log lines.
                def clean(name):
                    return ''.join(c if c.isprintable() else '?'
                                   for c in str(name))
                _print(f"{out['recipe_count']} recipes "
                       f"({out['on_disk_count']} on disk), "
                       f"{out['total_ok']}/{out['total_runs']} runs ok "
                       f"rate={out['overall_success_rate']} "
                       f"saved={out['total_time_saved_s']}s")
                _print('never run: ' + (', '.join(
                    clean(n) for n in out['never_run']) or 'none'))
                _print('worst: ' + clean(out['worst']))
            return 0
        if cmd == 'run':
            if len(argv) < 3:
                _print('usage: rec.py run <name> [k=v ...]')
                return 1
            return run(argv[2], **_parse_inputs(argv[3:]))
    except RecipeError as e:
        _print(f'ERROR {e}')
        return 1
    _print('unknown command')
    _print(_USAGE)
    return 1


if __name__ == '__main__':
    # Recipes do `from rec import chk`: make that resolve to this same module
    # object so a CheckFailed raised in a recipe is the class caught in run().
    sys.modules.setdefault('rec', sys.modules[__name__])
    sys.exit(main(sys.argv))
