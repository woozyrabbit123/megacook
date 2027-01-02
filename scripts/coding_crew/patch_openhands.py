#!/usr/bin/env python3
"""Local post-install patch for the OpenHands CLI venv.

openhands 1.21 pins a conversation id as `prompt_cache_key` and sends it on
every chat-completions request.  The local megacook router rejects requests with
unknown top-level fields ("unsupported request fields: prompt_cache_key") so
every turn fails with LLMBadRequestError.  The field is an OpenAI-only caching
hint and is meaningless for our router, so drop it when building the request.

Re-run after `uv pip install --python venvs/openhands/bin/python openhands`.
Exits non-zero when a target file is missing or an anchor was not found, so
setup.sh cannot report success for a venv that was not patched.

Patching is all-or-nothing: all three target files are preflighted first
(regular file, not a symlink, bounded size, readable UTF-8, exact anchor
counts, patched result compiles) and every new content is computed in memory
before anything is written.  A marker comment alone is never proof of
patching -- the exact patched code shape must be present at every expected
site.  Writes go through a temp file in the same directory plus os.replace,
preserving the file mode; if a write fails part-way, files already written
are rolled back to their original contents.  A genuinely patched venv is a
no-write success on re-run.
"""
import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple, Optional

BASE = Path(__file__).resolve().parent / "venvs/openhands/lib/python3.12/site-packages/openhands/sdk/llm/options"

PATCHES = {
    "chat_options.py": (
        '    if llm._prompt_cache_key:\n        out["prompt_cache_key"] = llm._prompt_cache_key\n',
        '    # [openhands-crew patch] local megacook router rejects prompt_cache_key\n'
        '    if llm._prompt_cache_key and False:\n        out["prompt_cache_key"] = llm._prompt_cache_key\n',
    ),
    "responses_options.py": (
        '    if llm._prompt_cache_key:\n        out["prompt_cache_key"] = llm._prompt_cache_key\n',
        '    # [openhands-crew patch] local megacook router rejects prompt_cache_key\n'
        '    if llm._prompt_cache_key and False:\n        out["prompt_cache_key"] = llm._prompt_cache_key\n',
    ),
}


LLM_PY = Path(__file__).resolve().parent / "venvs/openhands/lib/python3.12/site-packages/openhands/sdk/llm/llm.py"
# openhands' LLM model declares `extra_headers` but never passes it to litellm,
# so an OpenAI-compatible relay that needs an affinity header (OpenCode Go wants
# x-opencode-session on every request) cannot be configured by env. Inject the
# headers from OPENHANDS_EXTRA_HEADERS (JSON) at both litellm_completion sites.
LLM_OLD = "drop_params=self.drop_params,"
LLM_NEW = (
    'drop_params=self.drop_params,\n'
    '                    # [openhands-crew patch] extra request headers from env\n'
    '                    extra_headers=(json.loads(os.environ.get("OPENHANDS_EXTRA_HEADERS") or "{}") or None),'
)

# llm.py has exactly two litellm_completion sites; anything else is version
# drift and must fail closed rather than patch a subset and report success.
EXPECTED_LLM_SITES = 2
# Venv modules are far smaller than this; the bound only stops a planted or
# corrupted huge file being read/rewritten wholesale.
MAX_TARGET_BYTES = 8 * 1024 * 1024
MAX_EXTRA_HEADERS_BYTES = 16 * 1024


class _PatchError(Exception):
    """A preflight/write failure that must fail closed with no partial state."""


class _Plan(NamedTuple):
    name: str
    path: Path
    original: str
    patched: Optional[str]  # None when already genuinely patched
    mode: int
    identity: tuple  # (st_ino, st_size, st_mtime_ns) at preflight time


def _validate_extra_headers_env() -> Optional[str]:
    """Return an error string when OPENHANDS_EXTRA_HEADERS is set but unusable.

    The generated code parses this JSON at request time, so an invalid value
    would crash every request instead of failing at setup time.  Validate the
    shape here (JSON object of header-name -> string value, no control
    characters) and fail closed.  Unset/empty is fine: no extra headers.
    """
    raw = os.environ.get("OPENHANDS_EXTRA_HEADERS")
    if raw is None or raw == "":
        return None
    if len(raw.encode("utf-8", "surrogatepass")) > MAX_EXTRA_HEADERS_BYTES:
        return "OPENHANDS_EXTRA_HEADERS is implausibly large"
    try:
        parsed = json.loads(raw)
    except ValueError:
        return "OPENHANDS_EXTRA_HEADERS is not valid JSON"
    if not isinstance(parsed, dict):
        return "OPENHANDS_EXTRA_HEADERS must be a JSON object of header name to value"
    for key, value in parsed.items():
        if not isinstance(key, str) or not key or any(
                ord(c) <= 0x20 or ord(c) == 0x7F or c == ":"
                or 0xD800 <= ord(c) <= 0xDFFF for c in key):
            return "OPENHANDS_EXTRA_HEADERS has an invalid header name"
        if not isinstance(value, str) or any(
                ord(c) < 0x20 or ord(c) == 0x7F
                or 0xD800 <= ord(c) <= 0xDFFF for c in value):
            return "OPENHANDS_EXTRA_HEADERS values must be strings without control characters"
    return None


def _check_parent(name: str, path: Path) -> None:
    # BASE/LLM_PY are built from the resolved script path, so a symlinked
    # parent component means the venv tree was redirected after install;
    # writing through it would patch files outside the venv.
    parent = path.parent
    if parent.resolve() != Path(os.path.normpath(os.path.abspath(parent))):
        raise _PatchError(f"{name}: refusing to patch through a symlinked directory")


def _read_target(name: str, path: Path):
    """Read one target without following symlinks; return (text, mode, identity)."""
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        raise _PatchError(f"{name}: not found (openhands venv missing?)")
    except OSError as exc:
        raise _PatchError(f"{name}: cannot stat target: {exc.strerror or exc}")
    if stat.S_ISLNK(lst.st_mode):
        raise _PatchError(f"{name}: refusing to patch through a symlink")
    if not stat.S_ISREG(lst.st_mode):
        raise _PatchError(f"{name}: not a regular file")
    if lst.st_size > MAX_TARGET_BYTES:
        raise _PatchError(f"{name}: implausibly large ({lst.st_size} bytes)")
    _check_parent(name, path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise _PatchError(f"{name}: cannot open target: {exc.strerror or exc}")
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or fst.st_ino != lst.st_ino:
            raise _PatchError(f"{name}: target changed while opening")
        chunks = []
        remaining = MAX_TARGET_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    except OSError as exc:
        raise _PatchError(f"{name}: cannot read target: {exc.strerror or exc}")
    finally:
        os.close(fd)
    if len(data) > MAX_TARGET_BYTES:
        raise _PatchError(f"{name}: implausibly large (over {MAX_TARGET_BYTES} bytes)")
    if len(data) != fst.st_size:
        raise _PatchError(f"{name}: target changed while reading")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise _PatchError(f"{name}: not valid UTF-8")
    identity = (fst.st_ino, fst.st_size, fst.st_mtime_ns)
    return text, stat.S_IMODE(fst.st_mode), identity


def _plan_llm(name: str, text: str) -> Optional[str]:
    # LLM_NEW starts with LLM_OLD, so bare sites = total anchors - patched.
    patched = text.count(LLM_NEW)
    bare = text.count(LLM_OLD) - patched
    if patched == EXPECTED_LLM_SITES and bare == 0:
        return None
    if patched == 0 and bare == EXPECTED_LLM_SITES:
        return text.replace(LLM_OLD, LLM_NEW)
    raise _PatchError(
        f"{name}: anchor drift: {bare} unpatched + {patched} patched site(s), "
        f"expected exactly {EXPECTED_LLM_SITES} of one kind "
        "(a marker comment alone is not a patch)")


def _plan_options(name: str, text: str, old: str, new: str) -> Optional[str]:
    old_count = text.count(old)
    new_count = text.count(new)
    if old_count == 1 and new_count == 0:
        return text.replace(old, new, 1)
    if old_count == 0 and new_count == 1:
        return None
    raise _PatchError(
        f"{name}: anchor drift: {old_count} unpatched + {new_count} patched "
        "site(s), expected exactly 1 of one kind "
        "(a marker comment alone is not a patch)")


def _preflight(name: str, path: Path, planner) -> _Plan:
    text, mode, identity = _read_target(name, path)
    patched = planner(name, text)
    # Compile the exact bytes that would be on disk afterwards (the new
    # content, or the existing content when already patched) so a syntax
    # error -- including a duplicate extra_headers kwarg left by a tampered
    # earlier patch -- fails here, before any file is written.
    try:
        compile(patched if patched is not None else text, str(path), "exec")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise _PatchError(f"{name}: patched content does not compile: {exc}")
    return _Plan(name, path, text, patched, mode, identity)


def _atomic_write(path: Path, text: str, mode: int) -> None:
    """Replace path with text via a same-directory temp file + os.replace."""
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, mode)
        data = text.encode("utf-8")
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short write to temp file")
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp, path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    # Make the rename itself durable; the file content is already in place.
    dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _check_unchanged(plan: _Plan) -> None:
    try:
        lst = os.lstat(plan.path)
    except OSError as exc:
        raise _PatchError(
            f"{plan.name}: target vanished before writing: {exc.strerror or exc}")
    if (stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode)
            or (lst.st_ino, lst.st_size, lst.st_mtime_ns) != plan.identity):
        raise _PatchError(f"{plan.name}: target changed since preflight; refusing")
    _check_parent(plan.name, plan.path)


def main() -> int:
    failures: list[str] = []
    env_error = _validate_extra_headers_env()
    if env_error is not None:
        print(f"ERROR {env_error}")
        failures.append("OPENHANDS_EXTRA_HEADERS")

    targets = [("llm.py", LLM_PY, _plan_llm)]
    for name, (old, new) in PATCHES.items():
        targets.append(
            (name, BASE / name,
             lambda n, t, old=old, new=new: _plan_options(n, t, old, new)))

    plans: list[_Plan] = []
    for name, path, planner in targets:
        try:
            plans.append(_preflight(name, path, planner))
        except _PatchError as exc:
            print(f"ERROR {exc}")
            failures.append(name)
    if failures:
        # Preflight failed: nothing has been written.
        print(f"patch_openhands: FAILED {len(failures)} check(s) failed: "
              f"{', '.join(failures)} (nothing written)")
        return 1

    changed = [plan for plan in plans if plan.patched is not None]
    for plan in plans:
        if plan.patched is None:
            print(f"already patched {plan.name}")
    written: list[_Plan] = []
    try:
        for plan in changed:
            _check_unchanged(plan)
            # Record before writing: if the rename lands but a later step
            # (e.g. directory fsync) fails, rollback must still restore it.
            written.append(plan)
            _atomic_write(plan.path, plan.patched, plan.mode)
            print(f"patched {plan.name}")
    except (OSError, _PatchError) as exc:
        print(f"ERROR write failed: {exc}")
        rollback_failures = []
        for plan in reversed(written):
            try:
                _atomic_write(plan.path, plan.original, plan.mode)
            except OSError as rb_exc:
                rollback_failures.append(f"{plan.name}: {rb_exc}")
        if rollback_failures:
            print("ERROR rollback incomplete: " + "; ".join(rollback_failures))
        print("patch_openhands: FAILED write error (rolled back "
              f"{len(written) - len(rollback_failures)}/{len(written)} file(s))")
        return 1
    print(f"patch_openhands: ok ({len(changed)} file(s) patched)")
    return 0


def patch_llm_py() -> bool:
    """Back-compat wrapper: patching is all-or-nothing across all three files."""
    return main() == 0


if __name__ == "__main__":
    sys.exit(main())
