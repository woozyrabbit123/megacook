# Fixed nightly eval set

`nightly-v1.jsonl` is the immutable task set the nightly self-improvement loop
scores candidate builds against. One JSON object per line, one task per line.

Each task has:

| field | meaning |
|---|---|
| `id` | unique slug (lowercase, digits, hyphens) |
| `prompt` | the task text presented to the candidate |
| `category` | `shell`, `file_edit`, `code_fix`, `json_transform`, `planning`, or `refusal` |
| `difficulty` | `easy`, `medium`, or `hard` |
| `oracle` | deterministic pass/fail check (no model judge, no network, no API key) |
| `notes` | optional free text |

Oracle types are validated and executed by `megacook/evalset.py`:

- `regex` — `re.search` on candidate output, with optional `flags` and `forbidden` patterns
- `equals` — stripped exact match on candidate output
- `contains` — every string in `all` must appear in output
- `file_equals` — exact content of a candidate-written relative file
- `file_json` — a candidate-written relative file parsed as JSON equals `expected`
- `command` — trusted oracle `files` overlay candidate `files` in a temp dir, then
  `argv` (an exec list, no shell, allowlisted binary `python3`/`node`) must exit
  with `expect_exit` (default 0) within `timeout_s`

Results files are JSONL rows `{"id", "output", "files"}`; `megacook.evalset`
computes pass/fail itself and reports pass rate overall and per category.

## Versioning — immutable

`nightly-v1` is frozen. No task may be added, removed, edited, or reordered in
place; scores are only comparable across candidates that ran the same set.
Any change — new task, wording fix, oracle change — goes into a new file
`nightly-v2.jsonl` (and a new tag in the loader path) so v1 remains valid
evidence for builds already scored against it.

```bash
python3 -m megacook.evalset validate eval/sets/nightly-v1.jsonl
python3 -m megacook.evalset score eval/sets/nightly-v1.jsonl results.jsonl
```
