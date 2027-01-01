"""Deterministic offline reference engine for the megacook benchmark.

This is the default runner: no network, no API keys, no model calls, zero
tokens. It exists so the benchmark instrument can be calibrated (every task
passes) and so ``--runner`` has a working example of the runner contract.

Contract: ``solve(task, workdir) -> dict`` writes the task's artifacts into
``workdir`` and returns an optional usage record with ``free_tokens`` and
``paid_tokens`` (always 0 here).
"""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import unicodedata
from pathlib import Path

ZERO_USAGE = {"free_tokens": 0, "paid_tokens": 0}


def slugify(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    norm = norm.lower()
    norm = re.sub(r"[\s_]+", "-", norm)
    norm = re.sub(r"[^a-z0-9-]", "", norm)
    norm = re.sub(r"-+", "-", norm)
    return norm.strip("-")


def _write_json(work: Path, name: str, obj) -> None:
    (work / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _solve_s01(data, work: Path) -> None:
    _write_json(work, "output.json", [slugify(t) for t in data["titles"]])


def _solve_s02(data, work: Path) -> None:
    paid_total = 0
    by_customer: dict[str, list[str]] = {}
    for order in data["orders"]:
        if order.get("status") != "paid":
            continue
        paid_total += order["amount"]
        by_customer.setdefault(order["customer"], []).append(order["id"])
    for ids in by_customer.values():
        ids.sort()
    _write_json(work, "output.json", {"paid_total": paid_total, "by_customer": by_customer})


def _solve_s03(data, work: Path) -> None:
    groups: dict[str, dict] = {}
    reader = csv.DictReader(io.StringIO(data["csv"]))
    for row in reader:
        dept = row["dept"]
        salary = int(row["salary"])
        g = groups.setdefault(dept, {"count": 0, "total": 0})
        g["count"] += 1
        g["total"] += salary
    for g in groups.values():
        g["avg"] = round(g["total"] / g["count"], 2)
    _write_json(work, "output.json", groups)


def _solve_s04(data, work: Path) -> None:
    manifest = []
    used: dict[str, int] = {}
    for entry in data["files"]:
        source = entry["name"]
        stem = Path(source.strip()).stem
        base = slugify(stem)
        n = used.get(base, 0) + 1
        used[base] = n
        target = f"{base}.md" if n == 1 else f"{base}-{n}.md"
        content = entry["content"]
        (work / target).write_text(content, encoding="utf-8")
        manifest.append({
            "source": source,
            "target": target,
            "lines": len(content.splitlines()),
        })
    manifest.sort(key=lambda item: item["target"])
    _write_json(work, "manifest.json", {"files": manifest})


def _solve_s05(data, work: Path) -> None:
    kept = []
    seen = set()
    for line in data["log"].splitlines():
        line = line.strip()
        if not line or line in seen:
            continue
        parts = line.split(None, 2)
        if len(parts) < 2 or parts[1] != "ERROR":
            continue
        seen.add(line)
        kept.append((parts[0], line))
    kept.sort(key=lambda item: item[0])
    text = "".join(line + "\n" for _, line in kept)
    (work / "output.txt").write_text(text, encoding="utf-8")


HANDLERS = {
    "s01-slugify-titles": _solve_s01,
    "s02-json-aggregate": _solve_s02,
    "s03-csv-summary": _solve_s03,
    "s04-file-transform": _solve_s04,
    "s05-log-filter": _solve_s05,
}


def solve(task: dict, workdir: str) -> dict:
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    kind = task.get("kind")
    if kind == "demo":
        reference = Path(task["reference"])
        if not reference.is_file():
            raise FileNotFoundError(f"reference artifact missing: {reference}")
        shutil.copyfile(reference, work / "index.html")
    elif kind == "standard":
        handler = HANDLERS.get(task["id"])
        if handler is None:
            raise KeyError(f"offline engine has no handler for standard task {task['id']!r}")
        handler(task["input"], work)
    else:
        raise ValueError(f"unknown task kind: {kind!r}")
    return {"engine": "offline", "usage": dict(ZERO_USAGE)}
