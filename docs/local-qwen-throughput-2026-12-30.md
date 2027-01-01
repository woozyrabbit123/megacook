# Local Qwen throughput: llama.cpp tuning on a 12 GB RTX 3060 (2026-12-30)

Measured by the kanban worker for `t_10f148a5` (Zenith Bot mail item 7: local Qwen throughput).
Rig: RTX 3060 12 GB, i5-11600KF (6c/12t), 62 GiB RAM, llama.cpp build 12626 (`b05204927`).
Model: `qwen3.6-35b-a3b-heretic-Q4_K_M-mtp.gguf` (21.8 GB) + `qwen3.6-35b-a3b-mmproj-BF16.gguf`
on CPU (`--no-mmproj-offload`, `--image-min-tokens 1024`). Harness:
`scripts/bench_local_llama.py`; the raw per-config rows behind every number below
are committed as `docs/local-qwen-throughput-2026-12-30.results.jsonl` (recorded
08:25–08:53Z by an earlier draft of the same harness: it includes all ablation
rows, the two A/B pairs and the two OOM load failures).

## Result

Same prompts, same window, interleaved A,B,A,B:

- **before** = the preset as it was: `--n-cpu-moe 30 --ubatch-size 1024 --ctx-size 131072
  --cache-type-k q8_0 --cache-type-v q8_0 --parallel 1`, no speculative decoding
- **after** = same + `--spec-type draft-mtp`, `--ubatch-size 2048`, `--parallel 4`,
  `--ctx-size 98304`

| metric | before | after | change |
|---|---|---|---|
| short prompt (606 tok) prefill | 402 tok/s | 454 tok/s | +13 % |
| short prompt decode | 39.5 tok/s | 60.4 tok/s | **+53 %** |
| long prompt (4083 tok) prefill | 718 tok/s | 1111 tok/s | **+55 %** |
| long prompt decode | 41.4 tok/s | 55.0 tok/s | +33 % |
| 4 concurrent × 128 tok, aggregate | 29.7 tok/s | 51.0 tok/s | **+72 %** |
| GPU memory used while loaded | 9 877 MiB | 11 555 MiB | +1.7 GB |

Values are means of two runs per arm (`A-baseline-1`/`-2` and `B-tuned-1`/`-2` in the
committed JSONL); the other rows are single runs. Before/after pairs differed by
10–15 % run to run because the box was busy with other agents (load average 4–11),
so only paired or >15 % effects are claimed. Raw server logs (`logs/<name>.log`) are
not committed — `logs/` is gitignored; the JSONL carries the server `timings` they
reported.

## What each knob did (single runs, directional)

| change | effect |
|---|---|
| `--spec-type draft-mtp` | short decode +43 % (42.8→61.3), long decode +30 % (42.9→55.8); this is the single-run ablation pair (baseline row `baseline` vs `mtp`), whose baseline 42.8/42.9 differs from the table's two-run means 39.5/41.4; acceptance 184/210 = 87.6 %, prefill unchanged, +1.31 GB VRAM |
| `--spec-draft-n-max 5` | worse (45.3 tok/s, acceptance 69 %) → keep default 3 |
| `--ubatch-size 2048` | long prefill +52 % (742→1128 tok/s), decode unchanged, +370 MiB |
| `--batch-size 8192` | no gain → keep 2048 |
| `--parallel 4` (c 131072 → 4×32768) | 4-way aggregate 30.5→42.1 (+38 %); single-stream decode ~10–15 % slower when idle slots exist |
| `--parallel 4` + draft-mtp | 4-way aggregate 48.8; single stream 59.2 short / 67.1 long; 11 629 MiB |
| `--n-cpu-moe 29` | no gain (41.0/40.9 tok/s), +430 MiB → keep 30 |
| `--threads 12` | pathological in one run (4.6–8.8 tok/s) → keep default (6) |
| KV cache `q4_0` (3 runs) | saves 640 MiB, no speed gain (short decode below baseline in all 3) → not adopted |

VRAM fit: `draft-mtp + ubatch 2048` does **not** load at `c 131072` (CUDA OOM while
allocating compute buffers: 432 MiB short with parallel 4, 672 MiB short with parallel 1).
It fits at `c 98304` (11 555 MiB with parallel 4; 11 235 MiB with parallel 1). With
`parallel 4`, context per slot is `c / 4` (24 576 at c 98304, 32 768 at c 131072).

## Recommended preset (for a 12 GB card, Qwen3.6-35B-A3B heretic + mmproj on CPU)

```ini
[bigz-local-qwen]
model = ~/.local/share/llm-models/qwen3.6-35b-a3b-heretic-Q4_K_M-mtp.gguf
mmproj = ~/.local/share/llm-models/qwen3.6-35b-a3b-mmproj-BF16.gguf
no-mmproj-offload = true
image-min-tokens = 1024
n-cpu-moe = 30
ubatch-size = 2048
c = 98304
parallel = 4
ctk = q8_0
ctv = q8_0
reasoning = on
reasoning-budget = 2048
reasoning-budget-message = Okay, time to act.
spec-type = draft-mtp
temp = 0.6
top-p = 0.95
top-k = 20
min-p = 0.0
```

If the full 131 072 context must be kept, use `ubatch-size 1024` and only add
`spec-type = draft-mtp` (single-run short decode +43 % / long +30 %, prefill unchanged,
11 189 MiB). For a single-caller workload (concurrency 1) `parallel 4` buys nothing and
costs 10–15 % decode; it is for several callers at once.

Caveats: the llama-server router front door here was launched with `--parallel 1`, so
whether a preset `parallel = 4` overrides it for the child was not tested. Vision
throughput and textual equivalence under speculative sampling were not measured.

## Running the harness

```bash
# stop whatever serves the side port first; never point this at the live port
python3 scripts/bench_local_llama.py --name baseline --port 8761
python3 scripts/bench_local_llama.py --name tuned --port 8761 \
    --set ubatch-size=2048 --set ctx-size=98304 --set parallel=4 \
    --add "--spec-type draft-mtp"
```

`--help` lists `--bin/--model/--mmproj/--libdir` for other installs. The harness
fails before starting anything if `nvidia-smi` is missing/no GPU is reported or if
`--port` is already listening or cannot be bound (exit 2), and reports a CUDA OOM
during load or requests as an explicit `oom: ...` diagnosis (exit 1, not a bare `rc=`).
One JSON row per config is appended to `--out` (default:
`bench_local_llama_results.jsonl` in the repo root — untracked; pass `--out` to keep
it elsewhere), and server logs go to `logs/<name>.log` next to that file (gitignored).
