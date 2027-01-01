"""Self-build service: megacook builds itself from a plain request.

One plain request in (``submit`` / ``run``), and the service:

1. creates a git worktree on branch ``selfbuild/<id>`` from the base ref,
2. runs a sandboxed code worker (``opencode run`` on Zen free models by
   default) in that worktree, with the failing test output fed back on retry,
3. runs the test command; repeats up to ``max_rounds``; parks the job when the
   same failure signature repeats (``stuck_after``) instead of looping forever,
4. runs the pre-PR gates (tests, gitleaks, the gpt-oss security gate) and parks
   the job if any refuses the change,
5. commits on the self-build branch, pushes it to the fork, opens a **draft**
   pull request and records the URL — never merges, never pushes ``main``,
6. writes every stage to the job checkpoint (``<state>/jobs/<id>.json``)
   before the next stage starts, so the persistent service (systemd,
   ``Restart=always``) resumes after a reboot or restart without repeating the
   build or opening a second PR.

The checkpoint is the source of truth: ``megacook selfbuild status`` reads it
directly.  ``megacook selfbuild serve`` is the persistent loop.

Public API::

    BuildConfig, run_job, prepare_worktree, run_gates, open_pr
    JobStore, new_job, job_id_for, CheckpointError
    OpencodeCodeWorker, CommandWorker, WorkerResult, WorkerError
    SelfbuildService, sd_notify, read_status
    bwrap_argv, run_sandboxed, probe, SandboxError
"""
from .checkpoint import (
    CheckpointError,
    JobStore,
    job_id_for,
    job_title,
    new_job,
    normalise_request,
)
from .runner import (
    BuildConfig,
    GitError,
    build_prompt,
    changed_files,
    commit_job,
    failure_signature,
    open_pr,
    park,
    prepare_worktree,
    push_job,
    run_gates,
    run_job,
    run_rounds,
    run_tests,
)
from .sandbox import SandboxError, bwrap_argv, probe, run_sandboxed, sandbox_available
from .service import SelfbuildService, Watchdog, read_status, sd_notify
from .worker import (
    DEFAULT_MODELS,
    CommandWorker,
    OpencodeCodeWorker,
    WorkerError,
    WorkerResult,
)

__all__ = [
    "BuildConfig", "CheckpointError", "CommandWorker", "DEFAULT_MODELS", "GitError",
    "JobStore", "OpencodeCodeWorker", "SandboxError", "SelfbuildService", "Watchdog",
    "WorkerError", "WorkerResult", "bwrap_argv", "build_prompt", "changed_files",
    "commit_job", "failure_signature", "job_id_for", "job_title", "new_job",
    "normalise_request", "open_pr", "park", "prepare_worktree", "probe", "push_job",
    "read_status", "run_gates", "run_job", "run_rounds", "run_sandboxed",
    "run_tests", "sandbox_available", "sd_notify",
]
