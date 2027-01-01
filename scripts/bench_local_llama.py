#!/usr/bin/env python3
"""Side-port throughput bench for a local llama-server config.

Starts a private llama-server on a side port (never the live one), runs a fixed
workload, records the server's own `timings` plus wall clock, then stops it.

Workload per rep: warm-up calls -> short prompt (decode-heavy, 256 tok) ->
long prompt (prefill-heavy, 64 tok) -> 4 concurrent short requests (128 tok
each, continuous-batching probe).

Prompts are generated deterministically (seed 20261230) so configs are always
compared on identical input; use --prompts to supply a saved JSON instead.

Example (the winning config from docs/local-qwen-throughput-2026-12-30.md):
  python3 scripts/bench_local_llama.py --name tuned --port 8761 \
      --set ubatch-size=2048 --set ctx-size=98304 --set parallel=4 \
      --add "--spec-type draft-mtp"
"""
import argparse
import datetime
import json
import os
import pathlib
import random
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HOME = os.path.expanduser("~")
HERE = pathlib.Path(__file__).resolve().parent

# Defaults match bigz-local's dormant [bigz-local-qwen] preset plus the router's
# global --parallel 1. Override --bin/--model/--mmproj for another rig.
BIN = f"{HOME}/.local/share/llama.cpp/current/llama-server"
LIBDIR = f"{HOME}/.local/share/llama.cpp/current"
MODEL = f"{HOME}/.local/share/llm-models/qwen3.6-35b-a3b-heretic-Q4_K_M-mtp.gguf"
MMPROJ = f"{HOME}/.local/share/llm-models/qwen3.6-35b-a3b-mmproj-BF16.gguf"

# (flag, value) pairs; value None means a bare flag. Keys are the long names.
BASE_FLAGS = [
    ("--no-mmproj-offload", None),
    ("--image-min-tokens", "1024"),
    ("--n-gpu-layers", "99"),
    ("--flash-attn", "on"),
    ("--jinja", None),
    ("--offline", None),
    ("--n-cpu-moe", "30"),
    ("--ubatch-size", "1024"),
    ("--batch-size", "2048"),
    ("--ctx-size", "131072"),
    ("--cache-type-k", "q8_0"),
    ("--cache-type-v", "q8_0"),
    ("--parallel", "1"),
    ("--reasoning", "on"),
    ("--reasoning-budget", "2048"),
    ("--reasoning-budget-message", "Okay, time to act."),
    ("--host", "127.0.0.1"),
    ("--no-webui", None),
]


def make_prompts():
    """Deterministic prompt set: a short note x4 and a 189-line log excerpt."""
    note = (
        "You are sorting notes for a personal assistant. Read the note and list, in one line each, "
        "every concrete commitment, deadline and named person it mentions. Be terse.\n\n"
        "Note: On Tuesday I promised Mira I would bring the tax folder to the Thursday lunch, and "
        "I still owe Jonah the reference for the barn roof job before the end of the month. "
        "The car service is booked for 14 January at 09:30 and the dentist is the day after. "
        "I told the plumber to come back once the boiler pressure gauge sits still, and Sam asked "
        "whether I would run the Saturday food bank shift again this winter. "
        "Remember to pay the water bill before the 28th and to email Priya the draft budget. "
    )
    short = note * 4
    rng = random.Random(20261230)
    names = ["Mira", "Jonah", "Priya", "Sam", "Tessa", "Owen", "Lena", "Hugo", "Nadia", "Felix"]
    places = ["the barn", "the garden wall", "the kiln", "the studio", "the side gate", "the shed",
              "the kitchen", "the pond", "the workshop", "the car"]
    verbs = ["painted", "measured", "repaired", "ordered", "photographed", "cleared", "catalogued",
             "patched", "labelled", "packed"]
    things = ["three crates of tiles", "the old ladder", "two bags of sand", "the copper pipe",
              "six rolls of membrane", "the broken hinge", "a stack of invoices", "the spare pump",
              "four litres of paint", "the fuse box"]
    lines = [
        f"Entry {i}: {rng.choice(names)} {rng.choice(verbs)} {rng.choice(things)} "
        f"near {rng.choice(places)} on day {i % 29 + 1}."
        for i in range(1, 190)
    ]
    long_prompt = (
        "Below is an excerpt from a maintenance log. Summarise it in five short bullet points, "
        "then state the single most urgent item.\n\n" + "\n".join(lines)
    )
    return {"short": short, "long": long_prompt,
            "max_tokens": {"short": 256, "long": 64, "conc": 128}}


def build_argv(port, bin_path, model, mmproj, sets, add):
    opts = [["--model", model], ["--mmproj", mmproj]] + [list(p) for p in BASE_FLAGS]
    names = {o[0].lstrip("-"): i for i, o in enumerate(opts)}
    for k, v in sets.items():
        name = k.lstrip("-")
        key = "--" + name
        if name in names:
            opts[names[name]] = [key, v]
        else:
            names[name] = len(opts)
            opts.append([key, v])
    if add:
        extra = shlex.split(add)
        i = 0
        while i < len(extra):
            tok = extra[i]
            if tok.startswith("-"):
                val = nxt = None
                if i + 1 < len(extra) and not extra[i + 1].startswith("-"):
                    val = extra[i + 1]
                name = tok.lstrip("-")
                if name in names:
                    opts[names[name]] = [tok, val]
                else:
                    names[name] = len(opts)
                    opts.append([tok, val])
                i += 2 if val is not None else 1
            else:
                i += 1
    argv = [bin_path]
    for flag, val in opts:
        argv.append(flag)
        if val is not None:
            argv.append(val)
    argv += ["--port", str(port)]
    return argv


def http(url, body, timeout=900):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


OOM_MARKERS = (
    "cuda out of memory",
    "out of memory",
    "cudamalloc failed",
    "failed to allocate",
    "alloc_buffer: insufficient memory",
    "ggml_backend_cuda_buffer_type_alloc_buffer: allocating",
)


def log_tail(logpath, max_bytes=65536):
    """Last max_bytes of a server log (text); empty string if unreadable."""
    if not logpath:
        return ""
    try:
        with open(logpath, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def oom_detected(log_text):
    t = (log_text or "").lower()
    return any(m in t for m in OOM_MARKERS)


def classify_start_failure(returncode, log_text):
    """Distinguish a CUDA OOM from any other early exit."""
    if oom_detected(log_text):
        return ("oom: CUDA out of memory while loading the model "
                f"(rc={returncode}); lower --ctx-size / --parallel / --ubatch-size")
    return f"process exited rc={returncode}"


def port_status(port, host="127.0.0.1"):
    """Return None if host:port is free, otherwise a short reason string."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        if s.connect_ex((host, port)) == 0:
            return f"something is already listening on {host}:{port}"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError as e:
            return f"cannot bind {host}:{port}: {e}"
    return None


def wait_health(port, proc, deadline=420, logpath=None):
    t0 = time.monotonic()
    while time.monotonic() - t0 < deadline:
        if proc.poll() is not None:
            err = classify_start_failure(proc.returncode, log_tail(logpath))
            return False, time.monotonic() - t0, err
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True, time.monotonic() - t0, None
        except Exception:
            pass
        time.sleep(0.5)
    return False, time.monotonic() - t0, "timeout waiting for /health"


class GpuUnavailable(RuntimeError):
    """Raised when nvidia-smi is missing or reports no usable GPU."""


def nvidia(query="gpu=memory.used"):
    """Query nvidia-smi; raise GpuUnavailable instead of returning an 'err:' string."""
    try:
        p = subprocess.run(
            ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
    except Exception as e:  # no GPU box / no driver / timeout
        raise GpuUnavailable(f"nvidia-smi could not be run: {e}") from e
    if p.returncode != 0:
        lines = (p.stderr or p.stdout or "").strip().splitlines()
        tail = lines[-1] if lines else "no output"
        raise GpuUnavailable(f"nvidia-smi exited rc={p.returncode}: {tail}")
    out = p.stdout.strip()
    if not out or out.lower() in {"n/a", "[n/a]", "[not supported]"}:
        raise GpuUnavailable(f"nvidia-smi reported no usable GPU ({out!r})")
    return out


def chat(port, content, max_tokens, seed=42, timeout=900):
    body = {"messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
            "min_p": 0.0, "seed": seed, "ignore_eos": True, "cache_prompt": False,
            "stream": False}
    t0 = time.monotonic()
    try:
        r = http(f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout=timeout)
        return {"wall_s": round(time.monotonic() - t0, 3), "timings": r.get("timings"),
                "usage": r.get("usage")}
    except Exception as e:
        return {"error": repr(e)[:400], "wall_s": round(time.monotonic() - t0, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="label for this config in the output row")
    ap.add_argument("--port", type=int, default=8761)
    ap.add_argument("--bin", default=BIN)
    ap.add_argument("--libdir", default=LIBDIR)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--mmproj", default=MMPROJ)
    ap.add_argument("--set", action="append", default=[], help="flag=value override, e.g. parallel=4")
    ap.add_argument("--add", default="", help="extra flags, shlex-split")
    ap.add_argument("--prompts", help="path to a prompts JSON (default: built-in deterministic set)")
    ap.add_argument("--out", default=str(HERE.parent / "bench_local_llama_results.jsonl"))
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()

    sets = {}
    for s in args.set:
        k, sep, v = s.partition("=")
        sets[k] = v if sep and v != "" else None
    argv = build_argv(args.port, args.bin, args.model, args.mmproj, sets, args.add)
    prompts = json.loads(pathlib.Path(args.prompts).read_text()) if args.prompts else make_prompts()

    # Fail fast: a missing GPU is a hard error, not a row with "err:...".
    try:
        nvidia()
    except GpuUnavailable as e:
        print(f"ERROR: no usable NVIDIA GPU: {e}", file=sys.stderr, flush=True)
        return 2
    busy = port_status(args.port)
    if busy:
        print(f"ERROR: --port {args.port} is not free ({busy}); pick another --port",
              file=sys.stderr, flush=True)
        return 2

    logdir = pathlib.Path(args.out).parent / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    logpath = logdir / f"{args.name}.log"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = args.libdir

    row = {"config": args.name,
           "ts": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "argv": argv, "loadavg": open("/proc/loadavg").read().strip(), "rows": []}
    failed = False

    for rep in range(args.reps):
        busy = port_status(args.port)
        if busy:
            err = f"port not free before launch: {busy}"
            row["rows"].append({"rep": rep, "error": err})
            print(json.dumps({"config": args.name, "rep": rep, "error": err}), flush=True)
            failed = True
            break
        with open(logpath, "ab") as vlog:
            proc = subprocess.Popen(argv, stdout=vlog, stderr=subprocess.STDOUT, env=env,
                                    start_new_session=True)
        try:
            ok, load_s, err = wait_health(args.port, proc, logpath=logpath)
            rep_row = {"rep": rep, "load_s": round(load_s, 2),
                       "vram_load_mib": nvidia()}
            if not ok:
                rep_row["error"] = err
                row["rows"].append(rep_row)
                print(json.dumps({"config": args.name, "rep": rep, "error": err}), flush=True)
                failed = True
                break
            # warm-ups: big prefill (captures ubatch CUDA graphs) then a decode call
            rep_row["warm1"] = chat(args.port, prompts["long"], 8)
            rep_row["warm2"] = chat(args.port, prompts["short"], 64)
            rep_row["short"] = chat(args.port, prompts["short"], prompts["max_tokens"]["short"])
            rep_row["long"] = chat(args.port, prompts["long"], prompts["max_tokens"]["long"])

            n = 4
            res = [None] * n
            barrier = threading.Barrier(n)

            def worker(i):
                barrier.wait()
                res[i] = chat(args.port, prompts["short"], prompts["max_tokens"]["conc"], seed=100 + i)

            t0 = time.monotonic()
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = time.monotonic() - t0
            tok = sum(((r or {}).get("usage") or {}).get("completion_tokens") or 0 for r in res)
            rep_row["conc4"] = {"wall_s": round(wall, 3),
                                "agg_pred_tok_s": round(tok / wall, 2) if wall else None,
                                "reqs": res}
            rep_row["vram_after_mib"] = nvidia()
            err_keys = [k for k in ("warm1", "warm2", "short", "long") if "error" in rep_row[k]]
            if any("error" in (r or {}) for r in res):
                err_keys.append("conc4")
            if err_keys:
                failed = True
                if oom_detected(log_tail(logpath)):
                    rep_row["error"] = (f"oom: CUDA out of memory during requests "
                                        f"({','.join(err_keys)})")
                else:
                    rep_row["error"] = f"request error(s) in {','.join(err_keys)}"
            row["rows"].append(rep_row)

            def tm(k):
                return (rep_row[k].get("timings") or {})

            print(json.dumps({"config": args.name, "rep": rep, "load_s": rep_row["load_s"],
                              "short_pp": tm("short").get("prompt_per_second"),
                              "short_dp": tm("short").get("predicted_per_second"),
                              "long_pp": tm("long").get("prompt_per_second"),
                              "long_dp": tm("long").get("predicted_per_second"),
                              "conc4_agg": rep_row["conc4"]["agg_pred_tok_s"],
                              "draft": [tm("short").get("draft_n_accepted"), tm("short").get("draft_n")]}),
                  flush=True)
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), 15)
            except Exception:
                pass
            try:
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), 9)
                except Exception:
                    pass
            time.sleep(1.0)

    with open(args.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("APPENDED", args.name, "->", args.out, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
