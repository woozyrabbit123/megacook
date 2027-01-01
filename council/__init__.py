"""Council scoreboard for megacook: SOLO vs COUNCIL arms graded on evidence.

See council/README.md. Entry points:

    council/run_council.py   run the arms for a task and append a scoreboard row
    council/rollup.py        weekly roll-up from scoreboard.jsonl
    council/selftest.py      offline controls (no network)
"""
__all__ = ["common", "verify", "model_client", "run_council", "rollup"]
