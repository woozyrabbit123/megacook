"""Free-model catalogue watch: diff the free catalogues against the allowlist.

Run daily (``python3 -m megacook.freewatch --propose``).  It reads the four
catalogues megacook routes from, extracts the ids each one shows as free,
diffs them against megacook's free allowlist (the ``config.toml`` template,
``config.FREE_IDS``, ``opencode_workers.DEFAULT_MODEL_PRIORITY`` and an
optional deployed config) and writes a JSON + text report.

How "free" is decided per source (the catalogue must say so — a name is not
proof; Nous's ``:free`` ids billed a paid balance):

- ``openrouter``  id ends ``:free`` AND every pricing field is zero;
- ``nvidia``      the build.nvidia.com developer endpoint is the free trial
  tier (rate-limited only; its catalogue carries no pricing);
- ``gemini``      the catalogue carries no pricing: ``generateContent`` models
  outside non-chat families are reported *unverified*;
- ``zen``         ``type == "chat"`` AND text input/output price == 0.

An empty catalogue (zero extracted ids) is refused: it keeps the previous
snapshot instead of treating every allowlisted id as gone.

Malformed catalogues fail closed per source, never crash the run and never
pass as free: a non-list ``data``/``models``/``supportedGenerationMethods``
(or any unexpected extractor error) marks only that source unavailable and
keeps its previous snapshot; price evidence must be a finite, non-bool
number (openrouter's finite string forms like ``"0"`` still count); ids with
whitespace or control characters are refused for every source; the fetch
body is size-bounded and the timeout must be finite and positive.  When in
doubt, not free.

The persisted ``state.json`` baseline is held to the same standard: it is
read bounded, without following planted links, and parsed as strict JSON
(no duplicate keys, no NaN/Infinity, no deep-nesting crash) and validated
against the schema this code writes.  Corrupt state fails loud with
``WatchError`` and is left untouched -- never silently reset, which would
suppress or fabricate "appeared" proposals -- while a missing file is
still simply the first run.

A proposal is a **text artifact only** (``proposal.md`` plus the proposed file
contents under ``files/``), written into the state dir.  It is built only for
ids that appeared in a catalogue since the previous snapshot (the first run
records a baseline) and are not allowlisted already.  It never runs git or gh,
never mutates the repo, never pushes a branch or opens a PR: a human reviews
the artifact and applies it by hand.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import stat
import sys
import tempfile
import time
import tomllib
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

from . import config as _config
from . import opencode_workers

SCHEMA = "megacook.freewatch/1"

USER_AGENT = "megacook-freewatch/1 (catalogue diff)"

# Hard cap on one catalogue body.  Real catalogues are well under this; the
# bound stops a hostile/broken endpoint streaming unbounded bytes into
# memory (the socket timeout bounds time, not total bytes).  fetch_source
# reads at most cap + 1 byte and refuses anything beyond the cap.
MAX_CATALOGUE_BYTES = 8 * 1024 * 1024

# Hard caps on the persisted baseline.  Real state is four sorted id lists
# (kilobytes); the byte cap matches one catalogue body and the count/length
# caps are orders of magnitude beyond any real free catalogue, so only a
# planted or corrupt file can trip them.
MAX_STATE_BYTES = 8 * 1024 * 1024
MAX_STATE_IDS_PER_SOURCE = 100_000
MAX_STATE_ID_CHARS = 1024

# openrouter ids the router accepts (same shape as config.check_free).
OR_ID = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+:free")

# Gemini families that are not chat completions (images, speech, music, video,
# search, embeddings, robots, decisions).  Kept narrow: anything that passes is
# reported as an unverified candidate, never allowlisted automatically.
NON_CHAT_GEMINI = re.compile(
    r"(tts|image|transcribe|audio|live|lyria|nano-banana|robotics|antigravity|"
    r"deep-research|computer-use|embedding|decision)",
    re.IGNORECASE,
)

SOURCES = {
    "openrouter": {
        "provider": "openrouter",
        "url": "https://openrouter.ai/api/v1/models",
        "key_env": None,
        "auth": None,
        "free": "price_zero",
    },
    "nvidia": {
        "provider": "nvidia",
        "url": "https://integrate.api.nvidia.com/v1/models",
        "key_env": "NVIDIA_API_KEY",
        "auth": "bearer",
        "free": "provider_policy",
    },
    "gemini": {
        "provider": "gemini",
        "url": "https://generativelanguage.googleapis.com/v1beta/models",
        "key_env": "GEMINI_API_KEY",
        "auth": "x-goog-api-key",
        "free": "unverified",
    },
    "zen": {
        "provider": "zen",
        "url": "https://opencode.ai/zen/v1/models",
        "key_env": None,
        "auth": None,
        "free": "price_zero",
    },
}

# Provider name used by the config allowlist -> catalogue source name.
PROVIDER_SOURCE = {"openrouter": "openrouter", "nvidia": "nvidia",
                   "gemini": "gemini", "zen": "zen"}

class WatchError(RuntimeError):
    """A catalogue could not be read; that source fails closed for the run."""


# ------------------------------------------------------------------ fetching


def _headers(source, env):
    h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    key_env = source.get("key_env")
    if key_env:
        key = str((env or {}).get(key_env) or "").strip()
        if not key:
            raise WatchError(f"{key_env} is not set")
        if source.get("auth") == "x-goog-api-key":
            h["x-goog-api-key"] = key
        else:
            h["Authorization"] = "Bearer " + key
    return h


def _validate_timeout(timeout, name=None):
    """Refuse a timeout urlopen cannot honour, before any fetch.

    ``nan``/``inf`` (which argparse's ``float`` happily accepts), bools,
    non-numbers and non-positive values never reach the network.
    """
    try:
        usable = (not isinstance(timeout, bool)
                  and isinstance(timeout, (int, float))
                  and math.isfinite(timeout) and timeout > 0)
    except OverflowError:  # a huge int timeout overflows float conversion
        usable = False
    if not usable:
        prefix = f"{name}: " if name else ""
        raise WatchError(f"{prefix}timeout must be finite and positive")


def _valid_id(mid):
    """True for a catalogue id safe to report/propose.

    Whitespace and control/format/surrogate characters are refused for every
    source: such ids would otherwise flow into the report and the
    human-reviewed proposal markdown table (and a lone surrogate cannot even
    be written back out as UTF-8).
    """
    return (isinstance(mid, str) and bool(mid) and not any(
        ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf", "Cs")
        for ch in mid))


def _entries(payload, key, source):
    """The catalogue's entry list, or WatchError if the shape is malformed.

    A non-list ``data``/``models`` (``123``, ``"x"``, a dict, ``None``,
    missing) fails that source closed instead of crashing the run on
    iteration or being substring/keys-iterated into phantom entries.
    """
    if not isinstance(payload, dict):
        raise WatchError(f"{source}: catalogue is not a JSON object")
    entries = payload.get(key)
    if not isinstance(entries, list):
        raise WatchError(f"{source}: catalogue {key!r} is not a list")
    return entries


def fetch_source(name, env=None, timeout=25.0):
    """GET one catalogue and return the parsed JSON body.

    Error messages never contain the URL query or the key.  The body is
    bounded by MAX_CATALOGUE_BYTES (read cap + 1, refuse beyond it) and the
    timeout is validated before any network use.
    """
    _validate_timeout(timeout, name)
    source = SOURCES[name]
    try:
        req = urllib.request.Request(str(source["url"]), headers=_headers(source, env))
    except WatchError as exc:
        raise WatchError(f"{name}: {exc}") from exc
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            try:
                raw = resp.read(MAX_CATALOGUE_BYTES + 1)
            except TypeError:
                # Some response objects only offer a no-arg read(); the
                # length check below still refuses an oversized body.
                raw = resp.read()
    except (urllib.error.URLError, OSError, ValueError,
            http.client.HTTPException) as exc:
        raise WatchError(f"{name}: catalogue fetch failed ({type(exc).__name__})") from exc
    if not isinstance(raw, (bytes, str)):
        raise WatchError(f"{name}: catalogue is not JSON")
    if len(raw) > MAX_CATALOGUE_BYTES:
        raise WatchError(
            f"{name}: catalogue exceeds {MAX_CATALOGUE_BYTES} bytes (refused)")
    try:
        return json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise WatchError(f"{name}: catalogue is not JSON") from exc


# ---------------------------------------------------------------- extraction


def _is_zero_price(value, *, allow_string):
    """True only for finite, non-bool zero price evidence.

    ``False`` is not a price, ``nan``/``inf`` are not zero, and a huge JSON
    integer (``10**400``) must not crash ``float()`` with OverflowError.
    OpenRouter's finite string forms (``"0"``) count when ``allow_string``;
    zen prices were only ever numeric, so strings stay not-free there.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        if not allow_string:
            return False
    elif not isinstance(value, (int, float)):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(number) and number == 0


def _zero(pricing):
    """True when every price field present is zero and prompt/completion exist."""
    if not isinstance(pricing, dict) or "prompt" not in pricing or "completion" not in pricing:
        return False
    return all(_is_zero_price(value, allow_string=True)
               for value in pricing.values())


def _extract_openrouter(payload):
    ids, skipped = [], {}
    for m in _entries(payload, "data", "openrouter"):
        mid = m.get("id") if isinstance(m, dict) else None
        if not isinstance(mid, str) or not mid.endswith(":free"):
            continue
        if not _valid_id(mid):
            continue  # never let a whitespace/control id into the report
        if not OR_ID.fullmatch(mid):
            skipped[mid] = "not a valid openrouter allowlist id (owner/name:free)"
        elif not _zero(m.get("pricing")):
            skipped[mid] = "pricing is not zero"
        else:
            ids.append(mid)
    return ids, skipped


def _extract_nvidia(payload):
    ids = []
    for m in _entries(payload, "data", "nvidia"):
        mid = m.get("id") if isinstance(m, dict) else None
        if _valid_id(mid):
            ids.append(mid)
    return ids, {}


def _extract_gemini(payload):
    ids, skipped = [], {}
    for m in _entries(payload, "models", "gemini"):
        if not isinstance(m, dict):
            continue
        if "supportedGenerationMethods" in m and not isinstance(
                m["supportedGenerationMethods"], list):
            # A string would make the membership test below a substring
            # test and mint an unverified candidate; a non-list shape is a
            # malformed catalogue, so the whole source fails closed.
            raise WatchError(
                "gemini: supportedGenerationMethods is not a list")
        name = m.get("name") or ""
        if not isinstance(name, str) or not name:
            continue
        mid = name[len("models/"):] if name.startswith("models/") else name
        if not _valid_id(mid):
            continue
        methods = m.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        if NON_CHAT_GEMINI.search(mid):
            skipped[mid] = "non-chat family"
            continue
        ids.append(mid)
    return ids, skipped


def _extract_zen(payload):
    ids, skipped = [], {}
    for m in _entries(payload, "data", "zen"):
        if not isinstance(m, dict):
            continue
        mid = m.get("id")
        if not _valid_id(mid):
            continue
        cost = m.get("cost")
        if not isinstance(cost, dict):
            cost = {}
        text = cost.get("text")
        if not isinstance(text, dict):
            text = {}
        ti = text.get("input")
        if not isinstance(ti, dict):
            ti = {}
        to = text.get("output")
        if not isinstance(to, dict):
            to = {}
        inp = ti.get("price")
        out = to.get("price")
        if not (_is_zero_price(inp, allow_string=False)
                and _is_zero_price(out, allow_string=False)):
            continue  # metered (or price unknown/not numeric): not free
        if m.get("type") != "chat":
            kind = m.get("type")
            shown = kind if _valid_id(kind) else type(kind).__name__
            skipped[mid] = f"not a chat model (type={shown})"
            continue
        ids.append(mid)
    return ids, skipped


EXTRACTORS = {
    "openrouter": _extract_openrouter,
    "nvidia": _extract_nvidia,
    "gemini": _extract_gemini,
    "zen": _extract_zen,
}


# ----------------------------------------------------------------- allowlist


def allowlist(repo_root=None, live_config=None):
    """provider -> set of allowlisted ids.

    Reads the repo allowlist (config.toml template models, config.FREE_IDS, the
    opencode Zen priority order) and, when given, a deployed config.toml.
    """
    root = Path(repo_root).expanduser() if repo_root else Path(__file__).resolve().parent.parent
    out = {"openrouter": set(), "nvidia": set(), "gemini": set(), "zen": set()}
    with (root / "megacook" / "config.toml").open("rb") as fh:
        cfg = tomllib.load(fh)
    for name in ("openrouter", "nvidia", "gemini"):
        for m in (cfg.get("providers", {}).get(name, {}).get("models") or []):
            if isinstance(m, dict) and isinstance(m.get("id"), str):
                out[name].add(m["id"])
    for mid in _config.FREE_IDS.get("nvidia", ()):
        out["nvidia"].add(mid)
    out["zen"].update(opencode_workers.DEFAULT_MODEL_PRIORITY)
    if live_config:
        with Path(live_config).expanduser().open("rb") as fh:
            live = tomllib.load(fh)
        for name in ("openrouter", "nvidia", "gemini"):
            for m in (live.get("providers", {}).get(name, {}).get("models") or []):
                if isinstance(m, dict) and isinstance(m.get("id"), str):
                    out[name].add(m["id"])
    return out


# ------------------------------------------------------------ state + report


def _reject_constant(name):
    raise ValueError(f"non-finite JSON constant {name}")


def _reject_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def load_state(path):
    """Load state.json.  Missing file = first run; corrupt/unreadable fails loud.

    The baseline decides which ids count as newly appeared, so anything
    this code could not have written is refused rather than trusted or
    silently reset: planted symlink/hardlink/FIFO/non-regular files are
    never followed or blocked on (``O_NOFOLLOW`` + ``O_NONBLOCK`` +
    fstat), the read is bounded by MAX_STATE_BYTES, the JSON is strict
    (UTF-8, no duplicate keys -- a second ``seen`` must not reset the
    baseline -- no NaN/Infinity, deep nesting is WatchError not a
    RecursionError crash), and the shape is validated (schema, known
    sources only, bounded lists of unique ids that pass the same
    ``_valid_id`` bar as catalogue ids).
    """
    p = Path(path)
    try:
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return {"schema": SCHEMA, "seen": {}}
    except OSError as exc:
        raise WatchError(
            f"state file {p} could not be read ({type(exc).__name__})") from exc
    try:
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            raise WatchError(
                f"state file {p} could not be read (IsADirectoryError)")
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise WatchError(
                f"state file {p} is corrupt: not a private regular file")
        if info.st_size > MAX_STATE_BYTES:
            raise WatchError(
                f"state file {p} is corrupt: over the "
                f"{MAX_STATE_BYTES}-byte cap")
        chunks, total = [], 0
        while total <= MAX_STATE_BYTES:
            chunk = os.read(fd, min(65536, MAX_STATE_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except WatchError:
        raise
    except OSError as exc:
        raise WatchError(
            f"state file {p} could not be read ({type(exc).__name__})") from exc
    finally:
        os.close(fd)
    if total > MAX_STATE_BYTES:
        raise WatchError(
            f"state file {p} is corrupt: over the {MAX_STATE_BYTES}-byte cap")
    try:
        data = json.loads(b"".join(chunks).decode("utf-8"),
                          object_pairs_hook=_reject_duplicates,
                          parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise WatchError(f"state file {p} is corrupt: invalid JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("seen"), dict):
        raise WatchError(f"state file {p} is corrupt: missing 'seen' object")
    for name, ids in data["seen"].items():
        if name not in SOURCES:
            raise WatchError(
                f"state file {p} is corrupt: unknown source {name!r}")
        if not isinstance(ids, list) or len(ids) > MAX_STATE_IDS_PER_SOURCE:
            raise WatchError(
                f"state file {p} is corrupt: seen[{name!r}] is not a "
                "bounded list of ids")
        if not all(_valid_id(mid) and len(mid) <= MAX_STATE_ID_CHARS
                   for mid in ids) or len(set(ids)) != len(ids):
            raise WatchError(
                f"state file {p} is corrupt: seen[{name!r}] is not a "
                "list of ids this watcher could have written")
    if data.get("schema") != SCHEMA:
        raise WatchError(f"state file {p} is corrupt: unexpected schema")
    if set(data) - {"schema", "run", "seen"}:
        raise WatchError(f"state file {p} is corrupt: unknown top-level keys")
    if "run" in data and not isinstance(data["run"], str):
        raise WatchError(f"state file {p} is corrupt: 'run' is not a string")
    return data


def _atomic_write(path, text, mode=0o600):
    """Write ``text`` atomically (same-dir temp file, mode, fsync, replace)."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp",
                               dir=str(path.parent))
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = None
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def run(state_dir, *, env=None, live_config=None, repo_root=None, timeout=25.0, fetch=None,
        include_backlog=False):
    """Fetch every catalogue, diff against the allowlist, save state + report.

    Fail-closed: a source that cannot be fetched keeps its previous snapshot
    (never treated as an empty catalogue).  Proposals default to ids that
    *appeared* since the previous snapshot; ``include_backlog=True`` proposes
    the whole current diff instead (every free id not yet allowlisted).
    """
    _validate_timeout(timeout)
    fetch = fetch or fetch_source
    env = _config.env_with_file(env)
    sd = Path(state_dir).expanduser()
    sd.mkdir(parents=True, exist_ok=True)
    prev = load_state(sd / "state.json")
    prev_seen = prev.get("seen") or {}
    allowed = allowlist(repo_root=repo_root, live_config=live_config)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report = {"schema": SCHEMA, "run": now, "first_run": not bool(prev_seen),
              "mode": "backlog" if include_backlog else "appeared",
              "sources": {}, "propose": {}}
    seen = {}
    for name, ids in prev_seen.items():
        if isinstance(ids, list):
            seen[name] = ids
    for name, source in SOURCES.items():
        try:
            payload = fetch(name, env, timeout)
            if not isinstance(payload, dict):
                raise WatchError(f"{name}: catalogue is not a JSON object")
            ids, skipped = EXTRACTORS[name](payload)
        except WatchError as exc:
            report["sources"][name] = {"ok": False, "error": str(exc)}
            continue
        except Exception as exc:
            # Fail-closed contract: no malformed catalogue shape may crash
            # the run before state/report are written or stop the other
            # sources.  Only the error type is reported (the message could
            # carry catalogue text); the previous snapshot is kept.  Errors
            # outside this per-source block (state, allowlist) stay loud.
            report["sources"][name] = {
                "ok": False,
                "error": f"{name}: catalogue could not be processed "
                         f"({type(exc).__name__})",
            }
            continue
        ids = sorted(set(ids))
        if not ids:
            report["sources"][name] = {
                "ok": False,
                "error": f"{name}: catalogue returned no free ids (refused; "
                         "previous snapshot kept)",
            }
            continue
        allowed_ids = allowed[source["provider"]]
        new = sorted(set(ids) - allowed_ids)
        gone = sorted(allowed_ids - set(ids))
        before = prev_seen.get(name)
        appeared = [] if not isinstance(before, list) else sorted(set(ids) - set(before))
        report["sources"][name] = {
            "ok": True, "verification": source["free"], "catalogue": len(ids),
            "allowlisted": len(allowed_ids), "new": new, "gone": gone,
            "skipped": skipped, "appeared": appeared,
        }
        seen[name] = ids
        fresh = new if include_backlog else sorted(set(appeared) & set(new))
        if fresh:
            report["propose"][name] = fresh
    state = {"schema": SCHEMA, "run": now, "seen": seen}
    _atomic_write(sd / "state.json", json.dumps(state, indent=1, sort_keys=True) + "\n")
    _atomic_write(sd / "last-report.json", json.dumps(report, indent=1, sort_keys=True) + "\n")
    _atomic_write(sd / "last-report.txt", render_report(report) + "\n")
    return report


def _short(ids, limit=8):
    ids = list(ids)
    if len(ids) <= limit:
        return ", ".join(ids)
    return ", ".join(ids[:limit]) + f", ... (+{len(ids) - limit} more)"


def render_report(report):
    lines = [f"free-model catalogue diff  run={report['run']}  mode={report.get('mode', 'appeared')}"
             + ("  (first run: baseline recorded)" if report.get("first_run") else "")]
    for name in SOURCES:
        row = report["sources"].get(name) or {}
        if not row.get("ok"):
            lines.append(f"{name:<11} UNAVAILABLE  {row.get('error', 'no data')}")
            continue
        lines.append(
            f"{name:<11} ok  verification={row['verification']:<16} "
            f"catalogue={row['catalogue']:<3} allowlisted={row['allowlisted']:<3} "
            f"new={len(row['new']):<3} gone={len(row['gone']):<3} "
            f"skipped={len(row['skipped'])}")
        if row["new"]:
            lines.append(f"  new ({len(row['new'])}): {_short(row['new'], 40)}")
        if row["gone"]:
            lines.append(f"  gone ({len(row['gone'])}): {_short(row['gone'], 40)}")
        if row["skipped"]:
            lines.append("  skipped: " + "; ".join(
                f"{mid} ({why})" for mid, why in sorted(row["skipped"].items())))
        if row["appeared"]:
            lines.append(f"  appeared since last run ({len(row['appeared'])}): "
                         + _short(row["appeared"], 40))
    if report.get("propose"):
        lines.append("proposal: " + "; ".join(
            f"{name}: {_short(ids, 40)}" for name, ids in sorted(report["propose"].items())))
    else:
        lines.append("proposal: none (no newly appeared, not-allowlisted free id)")
    return "\n".join(lines)


# ----------------------------------------------------------- proposal edits


def _last_block(text, marker):
    pos = text.find(marker)
    if pos < 0:
        raise WatchError(f"template has no {marker} block")
    while True:
        nxt = text.find(marker, pos + 1)
        if nxt < 0:
            break
        pos = nxt
    blank = text.find("\n\n", pos)
    if blank < 0:
        raise WatchError(f"{marker} block is not terminated by a blank line")
    return text[pos:blank], blank


def _add_model_blocks(text, provider, ids):
    """Append one [[providers.<provider>.models]] block per id, copying the
    last block's limits (rpm/daily/min_output_tokens) from the template.

    The new entries are written ``enabled = false``: the proposal lists the
    model on the allowlist (free = true) without activating it, so the
    template's routing tests keep their pinned behaviour.  A reviewer flips
    ``enabled = true`` after confirming the free plan / live probe
    (PROVIDERS.md).
    """
    marker = f"[[providers.{provider}.models]]"
    block, at = _last_block(text, marker)
    add = []
    for mid in ids:
        # Catalogue ids are untrusted remote text: quote them as a JSON/TOML
        # basic string (and use a replacement function so backslashes in the
        # id are not re-interpreted) instead of interpolating them raw, or a
        # crafted id could inject extra config lines / Python source.
        new_block, n = re.subn(r'(?m)^id = "(.*)"$',
                               lambda _m, mid=mid: f"id = {json.dumps(mid)}\n"
                                                   "enabled = false",
                               block, count=1)
        if n != 1:
            raise WatchError(f"{provider} block has no id line")
        add.append(new_block)
    return text[:at] + "\n\n" + "\n\n".join(add) + text[at:]


def _add_free_ids(text, provider, ids):
    """Add ids to a multi-line config.FREE_IDS frozenset literal."""
    anchor = f'    "{provider}": frozenset({{'
    pos = text.find(anchor)
    if pos < 0:
        raise WatchError(f"config.py has no FREE_IDS literal for {provider}")
    close = text.find("    }),", pos)
    if close < 0:
        raise WatchError(f"unexpected FREE_IDS literal for {provider}")
    add = "".join(f"        {json.dumps(mid)},\n" for mid in ids)
    return text[:close] + add + text[close:]


def _add_tuple_items(text, anchor, ids):
    """Add one quoted line per id to a multi-line tuple literal (``anchor``
    is the opening line including its newline)."""
    pos = text.find(anchor)
    if pos < 0:
        raise WatchError(f"no tuple literal starting with {anchor.strip()!r}")
    close = text.find("\n)", pos)
    if close < 0:
        raise WatchError(f"tuple literal {anchor.strip()!r} is not closed")
    add = "".join(f"    {json.dumps(mid)},\n" for mid in ids)
    return text[:close + 1] + add + text[close + 1:]


def render_proposal(repo_root, proposals):
    """Return {relative_path: new_text} for an allowlist proposal.

    ``proposals`` maps source name -> ids.  Touches the template config.toml
    for openrouter/nvidia/gemini, config.FREE_IDS + the pinned test tuple for
    nvidia, and the opencode Zen priority order for zen.
    """
    root = Path(repo_root)
    out = {}
    for provider in ("openrouter", "nvidia", "gemini"):
        ids = list(proposals.get(provider) or [])
        if ids:
            rel = "megacook/config.toml"
            text = out.get(rel) or (root / rel).read_text(encoding="utf-8")
            out[rel] = _add_model_blocks(text, provider, ids)
    nv_ids = list(proposals.get("nvidia") or [])
    if nv_ids:
        rel = "megacook/config.py"
        out[rel] = _add_free_ids((root / rel).read_text(encoding="utf-8"), "nvidia", nv_ids)
        rel = "tests/test_nvidia_provider.py"
        out[rel] = _add_tuple_items((root / rel).read_text(encoding="utf-8"),
                                    "NV_MODELS = (\n", nv_ids)
    zen_ids = list(proposals.get("zen") or [])
    if zen_ids:
        rel = "megacook/opencode_workers.py"
        out[rel] = _add_tuple_items((root / rel).read_text(encoding="utf-8"),
                                    "DEFAULT_MODEL_PRIORITY = (\n", zen_ids)
    return out


def proposal_body(proposals, report):
    lines = [
        "Proposal from the free-model catalogue watcher "
        "(`python3 -m megacook.freewatch --propose`).",
        "",
        f"Run: `{report.get('run', '')}` — new free ids seen since the previous snapshot.",
        "",
        "## Proposed allowlist additions",
        "",
        "| provider | id | free evidence |",
        "|---|---|---|",
    ]
    src_by_provider = {v: k for k, v in PROVIDER_SOURCE.items()}
    for provider in ("openrouter", "nvidia", "gemini", "zen"):
        for mid in proposals.get(provider) or []:
            name = src_by_provider.get(provider, provider)
            row = (report.get("sources") or {}).get(name) or {}
            lines.append(f"| {provider} | `{mid}` | {row.get('verification', 'n/a')} |")
    lines += [
        "",
        "## Review notes (text proposal only — nothing is committed, pushed or merged)",
        "",
        "- This is a text artifact: the watcher never runs git/gh, never mutates the repo "
        "and opens no PR. A human reviews and applies it by hand.",
        "- New model blocks are written `enabled = false`: the id is on the allowlist "
        "(`free = true`) but not routable until a reviewer flips `enabled = true`, so "
        "the template's routing tests keep their pinned behaviour.",
        "- `openrouter` and `zen` ids were zero-priced in the catalogue.",
        "- `nvidia` ids are on the free-trial developer endpoint "
        "(build.nvidia.com: rate-limited only).",
        "- `gemini` ids are unverified: the Gemini catalogue carries no pricing. "
        "Confirm the model is on the AI Studio free plan (PROVIDERS.md) before merge.",
        "- Look at `megacook/config.toml` for the copied rpm/daily limits; adjust "
        "them if the new model's limits differ.",
    ]
    return "\n".join(lines) + "\n"


def write_proposal(out_dir, proposals, report, *, repo_root=None):
    """Write the allowlist proposal as text artifacts only.

    Never spawns git/gh, never mutates the repo, never pushes or opens a PR.
    Writes ``proposal.md`` and the full proposed text of each touched file under
    ``files/<relative path>`` in ``out_dir``.  Returns (proposal_md_path, paths).
    """
    root = Path(repo_root or Path(__file__).resolve().parent.parent).expanduser()
    out = Path(out_dir).expanduser()
    files_dir = out / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    edits = render_proposal(root, proposals)
    written = []
    for rel, text in sorted(edits.items()):
        dest = files_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(dest, text, mode=0o644)
        written.append(str(dest))
    md = out / "proposal.md"
    _atomic_write(md, proposal_body(proposals, report), mode=0o644)
    return str(md), [str(md)] + written


# ----------------------------------------------------------------------- CLI


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python3 -m megacook.freewatch",
        description="Diff the free-model catalogues against the megacook allowlist.")
    ap.add_argument("--state-dir", default="~/.local/state/megacook/freewatch",
                    help="directory for state.json, last-report.json, last-report.txt")
    ap.add_argument("--live-config", default=None,
                    help="deployed config.toml to include in the allowlist")
    ap.add_argument("--repo", default=None,
                    help="repo checkout holding the allowlist template (default: this tree)")
    ap.add_argument("--timeout", type=float, default=25.0)
    ap.add_argument("--json", action="store_true", help="print the JSON report")
    ap.add_argument("--propose", action="store_true",
                    help="write a text allowlist proposal artifact (no git push, no PR) "
                         "for newly appeared free ids")
    ap.add_argument("--backlog", action="store_true",
                    help="with --propose, propose every free id not yet allowlisted "
                         "(the whole current diff) instead of only newly appeared ones")
    ap.add_argument("--proposal-dir", default=None,
                    help="directory for the text proposal artifact "
                         "(default: <state-dir>/proposals/<UTC date>)")
    args = ap.parse_args(argv)

    try:
        report = run(args.state_dir, live_config=args.live_config, repo_root=args.repo,
                     timeout=args.timeout, include_backlog=args.backlog)
    except WatchError as exc:
        print(f"freewatch: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        print(render_report(report))
    if args.propose and report.get("propose"):
        repo = args.repo or str(Path(__file__).resolve().parent.parent)
        out_dir = (Path(args.proposal_dir) if args.proposal_dir else
                   Path(args.state_dir).expanduser() / "proposals"
                   / time.strftime("%Y%m%d", time.gmtime()))
        try:
            md, written = write_proposal(out_dir, report["propose"], report, repo_root=repo)
        except WatchError as exc:
            print(f"freewatch: proposal not written: {exc}", file=sys.stderr)
            return 1
        print("PROPOSAL_WRITTEN " + md)
        print("PROPOSAL_FILES " + " ".join(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
