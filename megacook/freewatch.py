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
body is size-bounded, the timeout must be finite and positive, redirects
are refused and proxy env vars ignored so a key-bearing fetch (nvidia,
gemini) can only reach its fixed catalogue endpoint.  When in doubt, not
free.

Every run also appends one record to ``history.jsonl`` in the state dir
(0600, append-only).  ``--history`` reports the trend over the most recent
runs from that file alone -- catalogue size first/last/min/max, ids that
appeared, disappeared or flap in and out, and per-source failure counts --
without fetching anything or writing state.  A failed source is recorded as
failed, never as an empty catalogue, so an outage cannot masquerade as every
free id vanishing.

A proposal is a **text artifact only** (``proposal.md`` plus the proposed file
contents under ``files/``), written into the state dir.  It is built only for
ids that appeared in a catalogue since the previous snapshot (the first run
records a baseline) and are not allowlisted already.  It never runs git or gh,
never mutates the repo, never pushes a branch or opens a PR: a human reviews
the artifact and applies it by hand.

``--apply-proposal SNIPPET.toml`` is the next step, and it still applies
nothing: it writes the proposed models as a standalone, reviewable config
snippet (``free = true``, ``enabled = false`` only) plus a text summary of
what pasting it into the live config would change.  It refuses to overwrite
anything, to follow a symlink, or to write a file named ``config.toml`` /
the live config itself, and it refuses any id that is not free-shaped for
its provider.  A human reviews the snippet and merges it by hand.
"""
from __future__ import annotations

import argparse
import collections
import http.client
import json
import math
import os
import stat as _stat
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

HISTORY_SCHEMA = "megacook.freewatch.history/1"
HISTORY_FILE = "history.jsonl"
# One history line holds one run's ids; real lines are far below this (the
# catalogue body itself is capped at MAX_CATALOGUE_BYTES).  Longer lines are
# corrupt/crafted and are skipped, never parsed into a trend.
MAX_HISTORY_LINE_BYTES = 16 * 1024 * 1024
MAX_HISTORY_LIMIT = 10000
# History is append-only and never pruned, so the trend reads at most this
# tail window; older bytes are reported as truncated, not scanned forever.
MAX_HISTORY_SCAN_BYTES = 64 * 1024 * 1024
MAX_HISTORY_IDS = 20000  # per source per record; real catalogues are ~10^2

USER_AGENT = "megacook-freewatch/1 (catalogue diff)"

# Hard cap on one catalogue body.  Real catalogues are well under this; the
# bound stops a hostile/broken endpoint streaming unbounded bytes into
# memory (the socket timeout bounds time, not total bytes).  fetch_source
# reads at most cap + 1 byte and refuses anything beyond the cap.
MAX_CATALOGUE_BYTES = 8 * 1024 * 1024
MAX_CATALOGUE_DEPTH = 64


def _json_depth(raw) -> int:
    """Bounded scan of bracket nesting outside JSON strings; O(len(raw)).

    ``raw`` must already be decoded strictly as UTF-8 by the caller:
    scanning bytes decoded with replacement while ``json.loads(bytes)``
    auto-detects UTF-16/32 let a UTF-16 body hide its real nesting from
    this scan (a code unit containing byte 0x22 flipped the scanner into
    in-string state), bypassing the depth cap on Python 3.14.
    """
    text = raw if isinstance(raw, str) else str(raw)
    depth = 0
    peak = 0
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
            if depth > peak:
                peak = depth
                if peak > MAX_CATALOGUE_DEPTH:
                    return peak  # already over cap; no need to scan on
        elif ch in "]}":
            depth -= 1
            if depth < 0:
                return peak  # malformed; json.loads will reject it
    return peak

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



class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: catalogue URLs are fixed official https endpoints.

    Returning None makes urllib raise HTTPError for the 30x instead of
    following it.  Following would copy the Authorization / x-goog-api-key
    header to the redirect target (urllib strips only content headers), so
    a compromised or downgrading endpoint could harvest the nvidia/gemini
    key and substitute the catalogue diffed against the £0 allowlist.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open_catalogue(req, timeout):
    """Open a catalogue request with no redirects and no ambient proxy.

    ``ProxyHandler({})`` ignores http_proxy/https_proxy env vars, matching
    every other key-bearing client in the codebase: the operator chose the
    fixed catalogue endpoint, not whatever proxy the environment names.
    """
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirect())
    return opener.open(req, timeout=timeout)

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
        with _open_catalogue(req, timeout=timeout) as resp:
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
    # Decode once, strictly as UTF-8, and scan/parse that same text.
    # json.loads(bytes) auto-detects UTF-16/32 via BOM, which the depth
    # scan cannot see; no charset handling exists in freewatch, so a
    # non-UTF-8 catalogue fails this source closed.
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WatchError(f"{name}: catalogue is not JSON") from exc
    if _json_depth(raw) > MAX_CATALOGUE_DEPTH:
        # A deeply nested body (well under the byte cap) is a malformed
        # catalogue for this source, not a reason to crash the whole run.
        # Python 3.14's C json decoder tolerates 10k-deep nesting without
        # RecursionError, so an explicit depth cap is required to fail closed.
        raise WatchError(f"{name}: catalogue is not JSON")
    try:
        return json.loads(raw)
    except (ValueError, TypeError, RecursionError) as exc:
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


def load_state(path):
    """Load state.json.  Missing file = first run; corrupt/unreadable fails loud."""
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"schema": SCHEMA, "seen": {}}
    except OSError as exc:
        raise WatchError(f"state file {p} could not be read ({type(exc).__name__})") from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise WatchError(f"state file {p} is corrupt: invalid JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("seen"), dict):
        raise WatchError(f"state file {p} is corrupt: missing 'seen' object")
    for name, ids in data["seen"].items():
        if not isinstance(ids, list) or not all(isinstance(mid, str) for mid in ids):
            raise WatchError(f"state file {p} is corrupt: seen[{name!r}] is not a list of ids")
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
    _append_history(sd, report, seen)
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


# ---------------------------------------------------------- history + trend


def _append_history(state_dir, report, seen):
    """Append one record for this run to history.jsonl (0600, fsync'd).

    Only sources that succeeded carry ids (their fresh snapshot); a failed
    source is recorded as failed with no ids, so the trend can never read an
    outage -- or the previous snapshot kept in ``seen`` -- as a catalogue.
    A write failure is loud: a silently missing record would corrupt every
    later trend.
    """
    sources = {}
    for name in SOURCES:
        row = (report.get("sources") or {}).get(name) or {}
        if row.get("ok"):
            sources[name] = {
                "ok": True, "ids": sorted(seen.get(name) or []),
                "new": len(row.get("new") or []),
                "gone": len(row.get("gone") or []),
                "appeared": len(row.get("appeared") or []),
                "skipped": len(row.get("skipped") or {}),
            }
        else:
            sources[name] = {"ok": False, "error": "".join(
                c if c.isprintable() else "?"
                for c in str(row.get("error") or ""))[:300]}
    record = {"schema": HISTORY_SCHEMA, "run": report.get("run", ""),
              "first_run": bool(report.get("first_run")),
              "mode": report.get("mode", "appeared"), "sources": sources}
    line = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
    path = Path(state_dir) / HISTORY_FILE
    # O_NOFOLLOW: a planted symlink must not redirect the append (and the
    # fchmod below) onto some other file; refuse loudly instead.
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY
                 | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        info = os.fstat(fd)
        if not _stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise WatchError(
                f"history file {path} is not a private regular file; "
                "refusing to append")
        try:
            os.fchmod(fd, 0o600)  # tighten a pre-existing wider-mode file
        except OSError:
            pass
        view = memoryview(line)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)


_RUN_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


def _load_history(state_dir, limit):
    """(records, corrupt_lines, truncated): most recent ``limit`` valid records.

    Missing file = no runs yet.  Blank, truncated (crash mid-append),
    wrong-schema or malformed lines are counted corrupt and skipped -- they
    never crash the report and never count as a run.  Records are sanitised
    on the way in (known sources only, valid deduped ids, well-formed run
    stamp), so a crafted history file cannot inject lines into the report or
    phantom ids into the trend.  The read is bounded: O_NOFOLLOW regular
    file only (a FIFO/symlink cannot hang or redirect it), at most
    MAX_HISTORY_SCAN_BYTES of tail scanned, each line read with a cap so a
    single huge line cannot balloon memory before being counted corrupt.
    """
    path = Path(state_dir).expanduser() / HISTORY_FILE
    records = collections.deque(maxlen=limit)
    corrupt = 0
    truncated = False
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK
                     | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return [], 0, False
    except OSError as exc:
        raise WatchError(
            f"history file {path} could not be read ({type(exc).__name__})") from exc
    try:
        info = os.fstat(fd)
        if not _stat.S_ISREG(info.st_mode):
            raise WatchError(f"history file {path} is not a regular file")
        fh = os.fdopen(fd, "rb")
        fd = None
        with fh:
            if info.st_size > MAX_HISTORY_SCAN_BYTES:
                truncated = True
                fh.seek(info.st_size - MAX_HISTORY_SCAN_BYTES)
                fh.readline(MAX_HISTORY_LINE_BYTES + 2)  # partial first line
            while True:
                raw = fh.readline(MAX_HISTORY_LINE_BYTES + 2)
                if not raw:
                    break
                if len(raw) > MAX_HISTORY_LINE_BYTES and not raw.endswith(b"\n"):
                    corrupt += 1
                    while raw and not raw.endswith(b"\n"):  # discard rest
                        raw = fh.readline(MAX_HISTORY_LINE_BYTES + 2)
                    continue
                line = raw.decode("utf-8", "replace")
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except ValueError:
                    corrupt += 1
                    continue
                if (not isinstance(data, dict)
                        or data.get("schema") != HISTORY_SCHEMA
                        or not isinstance(data.get("sources"), dict)):
                    corrupt += 1
                    continue
                stamp = data.get("run")
                sources = {}
                oversized = False
                for name in SOURCES:
                    row = data["sources"].get(name)
                    if not isinstance(row, dict):
                        continue  # absent source: neither ok nor failed
                    ids = row.get("ids")
                    if isinstance(ids, list) and len(ids) > MAX_HISTORY_IDS:
                        oversized = True
                        break
                    clean = (sorted({mid for mid in ids
                                     if _valid_id(mid) and len(mid) <= 512})
                             if isinstance(ids, list) else [])
                    # ok with no usable ids is not a real snapshot (empty
                    # catalogues are refused at run time): count it failed,
                    # never as "everything disappeared".
                    sources[name] = {"ok": row.get("ok") is True and bool(clean),
                                     "ids": clean}
                if oversized:
                    corrupt += 1
                    continue
                records.append({
                    "run": stamp if isinstance(stamp, str)
                           and _RUN_STAMP.fullmatch(stamp) else None,
                    "sources": sources,
                })
    finally:
        if fd is not None:
            os.close(fd)
    return list(records), corrupt, truncated

def history_report(state_dir, limit=30):
    """Trend over the most recent ``limit`` recorded runs.  Read-only."""
    if (isinstance(limit, bool) or not isinstance(limit, int)
            or not 1 <= limit <= MAX_HISTORY_LIMIT):
        raise WatchError(
            f"history limit must be an integer in 1..{MAX_HISTORY_LIMIT}")
    records, corrupt, truncated = _load_history(state_dir, limit)
    sources = {}
    for name in SOURCES:
        snapshots, failed = [], 0
        for record in records:
            row = record["sources"].get(name)
            if row is None:
                continue
            if row["ok"]:
                snapshots.append(set(row["ids"]))
            else:
                failed += 1
        sizes = [len(s) for s in snapshots]
        # Flapping = present, absent from a later snapshot, present again.
        # Linear in total ids: an id seen before but not in the previous
        # snapshot has flapped.  (Scanning the whole universe per snapshot
        # is quadratic on a crafted history.)
        flapped, last_seen = set(), {}
        for index, snap in enumerate(snapshots):
            for mid in snap:
                if last_seen.get(mid, index) < index - 1:
                    flapped.add(mid)
                last_seen[mid] = index
        flapping = sorted(flapped)
        delta = sizes[-1] - sizes[0] if sizes else None
        sources[name] = {
            "runs_ok": len(snapshots), "runs_failed": failed,
            "catalogue_first": sizes[0] if sizes else None,
            "catalogue_last": sizes[-1] if sizes else None,
            "catalogue_delta": delta,
            "catalogue_min": min(sizes) if sizes else None,
            "catalogue_max": max(sizes) if sizes else None,
            "direction": ("insufficient-data" if len(sizes) < 2 else
                          "growing" if delta > 0 else
                          "shrinking" if delta < 0 else "stable"),
            "appeared": (sorted(set().union(*snapshots[1:]) - snapshots[0])
                         if len(snapshots) > 1 else []),
            "disappeared": (sorted(snapshots[0] - snapshots[-1])
                            if snapshots else []),
            "flapping": flapping,
        }
    return {"schema": HISTORY_SCHEMA, "runs": len(records),
            "corrupt_lines": corrupt, "history_truncated": truncated,
            "first_run": records[0]["run"] if records else None,
            "last_run": records[-1]["run"] if records else None,
            "sources": sources}


def render_history(report):
    if not report.get("runs"):
        return ("freewatch history: no history recorded yet "
                "(run without --history first)")
    lines = [f"free-model catalogue history  runs={report['runs']}  "
             f"first={report.get('first_run') or '?'}  "
             f"last={report.get('last_run') or '?'}"]
    if report.get("corrupt_lines"):
        lines.append(f"warning: {report['corrupt_lines']} corrupt history "
                     "line(s) skipped")
    if report.get("history_truncated"):
        lines.append("warning: history file larger than scan window; "
                     "oldest runs not scanned")
    for name in SOURCES:
        row = report["sources"][name]
        if row["catalogue_first"] is None:
            lines.append(f"{name:<11} no successful run in window  "
                         f"failed={row['runs_failed']}")
            continue
        lines.append(
            f"{name:<11} {row['direction']:<17} "
            f"catalogue {row['catalogue_first']} -> {row['catalogue_last']} "
            f"({row['catalogue_delta']:+d}, min={row['catalogue_min']} "
            f"max={row['catalogue_max']})  ok={row['runs_ok']} "
            f"failed={row['runs_failed']}")
        for label in ("appeared", "disappeared", "flapping"):
            if row[label]:
                lines.append(f"  {label} ({len(row[label])}): "
                             + _short(row[label], 40))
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


# ------------------------------------------------------- apply-proposal
#
# The bridge from "proposal written" to "ready to merge by hand": render the
# proposed models as one standalone TOML snippet a human can review and
# paste under the matching [providers.<name>] table.  It never writes the
# live config, never enables a model and never marks anything but
# free = true; zen ids are comment-only (zen is an opencode_workers lane,
# not a config provider).

# Providers that exist as [providers.<name>] in config.toml.
_SNIPPET_PROVIDERS = ("openrouter", "nvidia", "gemini")
# Id shapes accepted per source.  Anything else (paid-looking, whitespace,
# quotes, injection) refuses the whole snippet: when in doubt, not free.
_SNIPPET_ID = {
    "openrouter": OR_ID,
    "nvidia": re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"),
    "gemini": re.compile(r"[A-Za-z0-9_.-]+"),
    "zen": re.compile(r"[A-Za-z0-9_.-]+"),
}
# Template limit keys copied into the snippet (positive ints only).  Every
# other template key is dropped, so a template edit can never smuggle
# free = false, enabled = true or a credential into the snippet.
_SNIPPET_LIMIT_KEYS = ("rpm", "daily", "min_output_tokens",
                       "max_output_tokens", "max_request_bytes")
# Bounds: a hostile template/report must not smuggle absurd limits (a huge
# rpm copied into a pasted stanza would defeat rate limiting once enabled),
# an unbounded id list, or free text into the snippet header/summary.
_SNIPPET_LIMIT_MAX = 10_000_000
_SNIPPET_MAX_IDS = 1000
_SNIPPET_MAX_ID_LEN = 200
_SNIPPET_EVIDENCE = ("price_zero", "provider_policy", "unverified")
_SNIPPET_RUN = re.compile(r"[A-Za-z0-9T:._+-]{1,64}")


def _validated_proposals(proposals):
    """Normalise {source: [ids]} or raise WatchError (nothing is written)."""
    if not isinstance(proposals, dict):
        raise WatchError("apply-proposal: proposals must be a mapping of source to ids")
    out = {}
    total = 0
    for name, ids in proposals.items():
        if name not in _SNIPPET_ID:
            raise WatchError(
                f"apply-proposal: {name!r} is not a freewatch source (refused)")
        if not isinstance(ids, (list, tuple)):
            raise WatchError(f"apply-proposal: {name} ids must be a list")
        total += len(ids)
        if total > _SNIPPET_MAX_IDS:
            raise WatchError(
                f"apply-proposal: more than {_SNIPPET_MAX_IDS} proposed ids "
                "(refused; nothing written)")
        clean = []
        for mid in ids:
            if (not _valid_id(mid) or len(mid) > _SNIPPET_MAX_ID_LEN
                    or not _SNIPPET_ID[name].fullmatch(mid)):
                raise WatchError(
                    f"apply-proposal: {name} id {mid!r} is not a free-shaped "
                    "id for that provider (refused; nothing written)")
            clean.append(mid)
        if clean:
            out[name] = sorted(set(clean))
    if not out:
        raise WatchError("apply-proposal: nothing to apply (no proposed ids)")
    return out


def _template_limits(repo_root, provider):
    """Limit values copied from the template's last model for ``provider``."""
    root = Path(repo_root or Path(__file__).resolve().parent.parent).expanduser()
    # Bounded, no-follow read: a planted symlink/FIFO at the template path
    # must fail closed, never redirect or hang the run.
    try:
        fd = os.open(root / "megacook" / "config.toml",
                     os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise WatchError(
                    "apply-proposal: template config.toml is not a regular "
                    "file (refused)")
            raw = os.read(fd, 1024 * 1024 + 1)
        finally:
            os.close(fd)
        if len(raw) > 1024 * 1024:
            raise WatchError(
                "apply-proposal: template config.toml is oversized (refused)")
        cfg = tomllib.loads(raw.decode("utf-8"))
    except WatchError:
        raise
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise WatchError(
            f"apply-proposal: template config.toml unreadable ({type(exc).__name__})"
        ) from exc
    providers = cfg.get("providers")
    table = providers.get(provider) if isinstance(providers, dict) else None
    models = table.get("models") if isinstance(table, dict) else None
    if (not isinstance(models, list) or not models
            or not isinstance(models[-1], dict)):
        raise WatchError(f"apply-proposal: template has no {provider} model to copy limits from")
    limits = {}
    for key in _SNIPPET_LIMIT_KEYS:
        if key in models[-1]:
            value = models[-1][key]
            if (isinstance(value, bool) or not isinstance(value, int)
                    or value <= 0 or value > _SNIPPET_LIMIT_MAX):
                raise WatchError(
                    f"apply-proposal: template {provider} {key} is not a "
                    f"positive integer <= {_SNIPPET_LIMIT_MAX} (refused)")
            limits[key] = value
    if "rpm" not in limits or "daily" not in limits:
        raise WatchError(f"apply-proposal: template {provider} model has no rpm/daily limits")
    if limits.get("min_output_tokens", 0) > limits.get(
            "max_output_tokens", _SNIPPET_LIMIT_MAX):
        raise WatchError(
            f"apply-proposal: template {provider} min_output_tokens exceeds "
            "max_output_tokens (refused)")
    return limits


def render_apply_snippet(proposals, report=None, *, repo_root=None):
    """Return (snippet_text, summary_text) for validated proposals.

    The snippet parses as TOML, contains only [[providers.<name>.models]]
    blocks, and every model in it is ``free = true`` / ``enabled = false``;
    that is re-checked by parsing the rendered text before returning.
    """
    clean = _validated_proposals(proposals)
    # Report fields are not trusted text: only a timestamp-shaped run id and
    # a known evidence word may reach the snippet header or the summary, so
    # a forged report cannot inject TOML stanzas or terminal escapes.
    report = report if isinstance(report, dict) else {}
    sources = report.get("sources")
    sources = sources if isinstance(sources, dict) else {}
    run_id = report.get("run")
    if not isinstance(run_id, str) or not _SNIPPET_RUN.fullmatch(run_id):
        run_id = "(unknown)"
    header = [
        "# megacook freewatch apply-proposal snippet -- REVIEW BEFORE MERGING.",
        f"# Generated from freewatch run {run_id}; "
        "nothing has been applied.",
        "# This file is NOT the live config and must never replace it: paste each",
        "# block under the matching [providers.<name>] table in your config.toml",
        "# by hand, review the copied rpm/daily limits, and only then flip",
        "# enabled = false to true for a model you have confirmed is free.",
        "# Every block below is free = true and enabled = false; no paid or",
        "# non-free model can be enabled by pasting this snippet as-is.",
    ]
    if "gemini" in clean:
        header.append(
            "# WARNING gemini: unverified -- the Gemini catalogue carries no "
            "pricing; confirm the AI Studio free plan before enabling.")
    if "nvidia" in clean:
        header.append(
            "# NOTE nvidia: also add each id to config.FREE_IDS (code allowlist); "
            "until then the £0 wall refuses it even with free = true.")
    blocks = []
    summary = ["apply-proposal summary (what pasting the snippet would change):"]
    for provider in _SNIPPET_PROVIDERS:
        ids = clean.get(provider) or []
        if not ids:
            continue
        limits = _template_limits(repo_root, provider)
        row = sources.get(provider)
        evidence = row.get("verification") if isinstance(row, dict) else None
        if evidence not in _SNIPPET_EVIDENCE:
            evidence = SOURCES[provider]["free"]
        for mid in ids:
            lines = [f"[[providers.{provider}.models]]",
                     f"id = {json.dumps(mid)}",
                     "free = true",
                     "enabled = false"]
            lines += [f"{key} = {limits[key]}" for key in _SNIPPET_LIMIT_KEYS
                      if key in limits]
            blocks.append("\n".join(lines))
            summary.append(
                f"  + {provider}/{mid}: would add a disabled free = true model "
                f"(evidence: {evidence}; limits copied from the template: "
                + ", ".join(f"{k}={limits[k]}" for k in _SNIPPET_LIMIT_KEYS
                            if k in limits) + ")")
    if clean.get("zen"):
        zen_lines = ["# zen (comment-only: zen is an opencode_workers lane, not a",
                     "# config provider; add these ids to DEFAULT_MODEL_PRIORITY in",
                     "# megacook/opencode_workers.py by hand instead):"]
        zen_lines += [f"#   {mid}" for mid in clean["zen"]]
        blocks.append("\n".join(zen_lines))
        for mid in clean["zen"]:
            summary.append(
                f"  + zen/{mid}: comment-only in the snippet (no config stanza); "
                "would need a DEFAULT_MODEL_PRIORITY edit, so pasting changes "
                "nothing for zen")
    text = "\n".join(header) + "\n\n" + "\n\n".join(blocks) + "\n"
    # Re-parse and prove the £0 shape before anything reaches disk.
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise WatchError(f"apply-proposal: rendered snippet is not valid TOML ({exc})") from exc
    if set(parsed) - {"providers"}:
        raise WatchError("apply-proposal: rendered snippet has non-provider tables (refused)")
    for provider, table in (parsed.get("providers") or {}).items():
        if provider not in _SNIPPET_PROVIDERS or set(table) != {"models"}:
            raise WatchError("apply-proposal: rendered snippet has an unexpected table (refused)")
        for model in table["models"]:
            if model.get("free") is not True or model.get("enabled") is not False:
                raise WatchError(
                    "apply-proposal: rendered snippet is not free = true / "
                    "enabled = false only (refused)")
            # Prove the whole stanza, not just the flags: no extra keys, a
            # free-shaped id for that provider, bounded positive limits.
            if set(model) - {"id", "free", "enabled", *_SNIPPET_LIMIT_KEYS}:
                raise WatchError(
                    "apply-proposal: rendered snippet has unexpected model "
                    "keys (refused)")
            mid = model.get("id")
            if (not isinstance(mid, str)
                    or not _SNIPPET_ID[provider].fullmatch(mid)):
                raise WatchError(
                    "apply-proposal: rendered snippet id is not free-shaped "
                    "for its provider (refused)")
            for key in _SNIPPET_LIMIT_KEYS:
                if key in model and (isinstance(model[key], bool)
                                     or not isinstance(model[key], int)
                                     or not 0 < model[key] <= _SNIPPET_LIMIT_MAX):
                    raise WatchError(
                        "apply-proposal: rendered snippet limit is out of "
                        "bounds (refused)")
    summary.append(
        "  nothing in the live config has changed: review the snippet, paste "
        "it by hand, then flip enabled = true per model once confirmed free.")
    return text, "\n".join(summary)


def apply_proposal(out_path, proposals, report=None, *, repo_root=None,
                   live_config=None):
    """Write the reviewable snippet to ``out_path``; return (path, summary).

    Fail closed: refuses an existing destination (never overwrites), any
    symlink at the destination or in its parent chain, a destination named
    ``config.toml`` or equal to ``live_config`` (never the live config), a
    non-.toml name, and a missing parent directory.  The file is created
    with O_EXCL|O_NOFOLLOW at mode 0600, so a race cannot redirect it.
    """
    dest = Path(out_path).expanduser()
    if dest.suffix != ".toml":
        raise WatchError(
            f"apply-proposal: snippet path must end in .toml (got {dest.name!r})")
    if dest.name == "config.toml":
        raise WatchError(
            "apply-proposal: refusing to write config.toml -- the snippet is "
            "never the live config; choose e.g. freewatch-snippet.toml")
    if live_config:
        live = Path(live_config).expanduser()
        try:
            same = os.path.abspath(dest) == os.path.abspath(live)
        except (OSError, ValueError):
            same = False
        if same:
            raise WatchError(
                "apply-proposal: refusing to write the live config; choose a "
                "separate snippet path")
    parent = dest.parent
    if not parent.is_dir():
        raise WatchError(
            f"apply-proposal: parent directory {parent} does not exist (refused)")
    for ancestor in (dest, *parent.parents):
        if ancestor.is_symlink():
            raise WatchError(
                f"apply-proposal: refusing to follow symlink {ancestor}")
    if parent.is_symlink():
        raise WatchError(f"apply-proposal: refusing to follow symlink {parent}")
    if os.path.lexists(dest):
        raise WatchError(
            f"apply-proposal: {dest} already exists (refusing to overwrite)")
    text, summary = render_apply_snippet(proposals, report, repo_root=repo_root)
    # Anchor the parent directory by walking it component by component with
    # O_NOFOLLOW, then create the file relative to that fd: swapping a
    # parent component for a symlink after the checks above cannot redirect
    # the write (the pre-checks only give the friendly error messages).
    parent_abs = Path(os.path.abspath(parent))
    dir_fd = None
    try:
        dir_fd = os.open("/", os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        for part in parent_abs.parts[1:]:
            nxt = os.open(part, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                          | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = nxt
    except OSError as exc:
        if dir_fd is not None:
            os.close(dir_fd)
        raise WatchError(
            f"apply-proposal: refusing to follow symlink or unreadable "
            f"parent directory {parent} ({type(exc).__name__})") from exc
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        try:
            fd = os.open(dest.name, flags, 0o600, dir_fd=dir_fd)
        except FileExistsError as exc:
            raise WatchError(
                f"apply-proposal: {dest} already exists (refusing to overwrite)") from exc
        except OSError as exc:
            raise WatchError(
                f"apply-proposal: could not create {dest} ({type(exc).__name__})") from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            try:
                os.unlink(dest.name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
    finally:
        os.close(dir_fd)
    return str(dest), summary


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
    ap.add_argument("--apply-proposal", default=None, metavar="SNIPPET.toml",
                    help="write the proposed models as a reviewable config "
                         "snippet at SNIPPET.toml (free = true, enabled = false "
                         "only; never the live config, never overwrites, never "
                         "follows a symlink) and print what pasting it would "
                         "change; combine with --backlog for the whole diff")
    ap.add_argument("--history", action="store_true",
                    help="print the trend over recorded runs from history.jsonl "
                         "and exit (offline: fetches nothing, writes nothing)")
    ap.add_argument("--history-limit", type=int, default=30,
                    help="with --history, window of most recent runs (default 30)")
    args = ap.parse_args(argv)

    if args.history:
        if args.propose or args.backlog or args.apply_proposal:
            ap.error("--history is read-only and cannot combine with "
                     "--propose/--backlog/--apply-proposal")
        try:
            trend = history_report(args.state_dir, limit=args.history_limit)
        except WatchError as exc:
            print(f"freewatch: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(trend, indent=1, sort_keys=True) if args.json
              else render_history(trend))
        return 0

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
    if args.apply_proposal:
        if not report.get("propose"):
            print("apply-proposal: nothing to apply "
                  "(no newly appeared, not-allowlisted free id; no file written)")
        else:
            repo = args.repo or str(Path(__file__).resolve().parent.parent)
            try:
                path, summary = apply_proposal(
                    args.apply_proposal, report["propose"], report,
                    repo_root=repo, live_config=args.live_config)
            except WatchError as exc:
                print(f"freewatch: {exc}", file=sys.stderr)
                return 1
            print(summary)
            print("APPLY_SNIPPET_WRITTEN " + path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
