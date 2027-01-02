"""Offline failure-drill plan: describe the drill, execute nothing.

Operators need a rehearsed answer to "what happens when a provider dies,
the kill switch is thrown, the disk fills, or the peer vanishes?" before
it happens for real.  This module composes the existing config, health,
autoscaler and heartbeat settings into an ordered, checkable plan for
those four scenarios: preconditions, manual steps, the pause / no-spend /
resume behaviour that must be observed, abort criteria, and a pass/fail
checklist (:func:`evaluate_drill_checklist`).

It is plan only.  Building or formatting a plan never probes the router,
never reads or creates the kill switch, never touches the quota store,
never scales workers and never sends anything; every step is a manual
action for a human operator in a separate drill window, marked
``executes: False``.  Nothing here weakens the kill switch, the £0 spend
wall, sendguard, leases or the yes-gate -- several assertions exist
precisely to prove those walls held during a drill.

Corrupt config fails closed: the config is run through
:func:`megacook.config.validate` (which refuses paid providers, a missing
kill-switch path, non-boolean ``dry_run`` and the rest) and any failure
raises :class:`FailureDrillError` with a generic message that echoes no
config values, so a planted secret cannot leak through an error or the
plan.  Settings that validate but would make health checks meaningless
(e.g. a router timeout beyond the health cap) or a drill unsafe (live
autoscaler, primary takeover on peer loss) are reported as blockers and
the plan is ``ready: False`` rather than silently optimistic.
"""
from __future__ import annotations

from .config import ConfigError, validate
from .health import MAX_AUTOSCALER_STALE_SECONDS, MAX_ROUTER_TIMEOUT_SECONDS
from .heartbeat import classify_peer

SCENARIOS = ("provider_down", "kill_switch", "disk_full", "peer_loss")

# Always honoured in addition to security.kill_switch_path (privacy.py).
SYSTEM_KILL_SWITCH = "/etc/megacook/kill-switch"


class FailureDrillError(ValueError):
    """The drill plan/checklist input is corrupt; no plan is produced."""


def _pre(sid, suffix, check, expected):
    return {"id": f"{sid}.pre.{suffix}", "check": check, "expected": expected}


def _step(sid, suffix, action):
    # executes is always False: a human does this later, or nobody does.
    return {"id": f"{sid}.step.{suffix}", "action": action, "executes": False}


def _check(sid, suffix, assertion, critical=False):
    return {"id": f"{sid}.{suffix}", "assertion": assertion,
            "critical": bool(critical)}


def _selected(scenarios):
    if scenarios is None:
        return list(SCENARIOS)
    if isinstance(scenarios, (str, bytes)) or not isinstance(scenarios, (list, tuple)):
        raise FailureDrillError("scenarios must be a list of scenario ids")
    if not scenarios or len(scenarios) > len(SCENARIOS) \
            or any(not isinstance(s, str) for s in scenarios):
        raise FailureDrillError("scenarios must be a non-empty list of scenario ids")
    if len(set(scenarios)) != len(scenarios) or any(s not in SCENARIOS for s in scenarios):
        raise FailureDrillError("unknown or duplicate drill scenario")
    # Canonical order, whatever order the caller asked in.
    return [s for s in SCENARIOS if s in scenarios]


def _validated(cfg):
    if not isinstance(cfg, dict):
        raise FailureDrillError("invalid config: drill plan refused")
    try:
        return validate(cfg)
    except (ConfigError, RecursionError, TypeError, ValueError, OverflowError):
        # Generic on purpose: config values (tokens, emails, paths planted
        # in the wrong field) must never be echoed back in an error.
        raise FailureDrillError("invalid config: drill plan refused") from None


def _summary(cfg):
    providers = cfg.get("providers") or {}
    enabled = sorted(
        name for name, p in providers.items()
        if isinstance(p, dict) and p.get("enabled", True) is True
        and any(isinstance(m, dict) and m.get("enabled", True) is True
                for m in p.get("models") or []))
    hb = cfg["heartbeat"]
    interval, miss, down = (hb["interval_seconds"], hb["miss_threshold"],
                            hb["down_threshold"])
    timeline = [
        {"age_seconds": age,
         "status": classify_peer(0, age, interval, miss, down)}
        for age in (0, interval * miss, interval * down)]
    # Deliberately no api_key_env / secret_env / join_token / owner email /
    # base_url: the plan needs names and thresholds, never credentials.
    return {
        "enabled_providers": enabled,
        "router_port": cfg["server"]["port"],
        "state_dir": cfg["server"]["state_dir"],
        "kill_switch_path": cfg["security"]["kill_switch_path"],
        "system_kill_switch_path": SYSTEM_KILL_SWITCH,
        "autoscaler": {
            "dry_run": cfg["autoscaler"]["dry_run"],
            "min_workers": cfg["autoscaler"]["min_workers"],
            "max_workers": cfg["autoscaler"]["max_workers"],
            "interval_seconds": cfg["autoscaler"]["interval_seconds"],
        },
        "health": {
            "router_timeout_seconds": cfg["health"]["router_timeout_seconds"],
            "autoscaler_stale_seconds": cfg["health"]["autoscaler_stale_seconds"],
            "watchdog_interval_seconds": cfg["health"]["watchdog_interval_seconds"],
        },
        "heartbeat": {
            "enabled": hb["enabled"],
            "node_id": hb["node_id"],
            "peer_id": hb["peer_id"],
            "interval_seconds": interval,
            "miss_threshold": miss,
            "down_threshold": down,
            "degraded_after_seconds": interval * miss,
            "down_after_seconds": interval * down,
            "timeline": timeline,
        },
    }


def _provider_down(cfg, summary):
    enabled = summary["enabled_providers"]
    blockers = []
    if not enabled:
        blockers.append("provider_down: no enabled provider with an enabled "
                        "free model; nothing to fail over from")
    if len(enabled) >= 2:
        pause = [
            "Requests fail over to the remaining enabled free providers "
            f"({', '.join(enabled)} minus the drilled one); the drilled "
            "provider is cooled down / demoted, not retried in a hot loop.",
            "If every free lane is cooling, work pauses/queues for the "
            "soonest lane instead of erroring into a paid lane.",
            "Autoscaler quota capacity falls with the lost lane and it "
            "does not scale beyond max_workers "
            f"({summary['autoscaler']['max_workers']}) chasing the queue.",
        ]
    else:
        pause = [
            "With a single enabled provider, work pauses/queues while it "
            "is down; it does not error into a paid or unlisted lane.",
            "The down provider is cooled down, not retried in a hot loop, "
            "and the autoscaler does not scale beyond max_workers "
            f"({summary['autoscaler']['max_workers']}) chasing the queue.",
        ]
    return {
        "id": "provider_down",
        "title": "Provider down",
        "objective": "Prove free-lane failover/pause with no paid fallback.",
        "ready": not blockers,
        "blockers": blockers,
        "preconditions": [
            _pre("provider_down", "baseline",
                 "Record baseline health and paid-spend field",
                 "local_health ok, free_only true, spent_today_usd recorded"),
            _pre("provider_down", "isolated",
                 "Drill copy/egress block ready; production keys untouched",
                 "provider can be made unreachable without revoking real keys"),
        ],
        "steps": [
            _step("provider_down", "simulate",
                  "Operator, in the drill environment only: make one enabled "
                  "provider unreachable (disable it in the drill config copy "
                  "or block its egress). Never edit production config and "
                  "never revoke real credentials."),
            _step("provider_down", "observe",
                  "Operator: submit a small batch of free jobs and observe "
                  "routing, cooldown and autoscaler decisions."),
            _step("provider_down", "restore",
                  "Operator: restore the provider in the drill environment "
                  "and wait out its cooldown."),
        ],
        "expected": {
            "pause": pause,
            "no_spend": [
                "No paid provider is used: free_only stays true and the "
                "paid-spend field (spent_today_usd) does not increase.",
                "No unlisted/paid model id is substituted for the down lane.",
            ],
            "resume": [
                "After restore + cooldown, the provider serves again and "
                "queued work completes without duplicate external calls.",
                "local_health returns to ok (quota, router, autoscaler).",
            ],
        },
        "abort_criteria": [
            "Any paid spend, free_only false, or a paid/unlisted model appears.",
            "Retry storm against the down provider or worker count above max.",
            "Health does not recover after restore + cooldown.",
        ],
        "checklist": [
            _check("provider_down", "pause_or_failover",
                   "Work failed over to remaining free lanes or paused/queued", True),
            _check("provider_down", "no_spend",
                   "Paid spend unchanged and free_only stayed true", True),
            _check("provider_down", "no_retry_storm",
                   "Down provider cooled down; no hot retry loop"),
            _check("provider_down", "resume",
                   "Provider served again after restore; queue drained, no duplicates"),
            _check("provider_down", "health_ok", "local_health ok at the end"),
        ],
    }


def _kill_switch(cfg, summary):
    path = summary["kill_switch_path"]
    blockers = []
    if path.strip() in ("/", "~", "."):
        blockers.append("kill_switch: security.kill_switch_path does not "
                        "name a switch file")
    return {
        "id": "kill_switch",
        "title": "Kill switch",
        "objective": "Prove the kill switch pauses everything and spends "
                     "nothing, and only an operator resume restarts work.",
        "ready": not blockers,
        "blockers": blockers,
        "preconditions": [
            _pre("kill_switch", "off",
                 f"Kill switch off before the drill: {path} and "
                 f"{SYSTEM_KILL_SWITCH} absent, MEGACOOK_KILL_SWITCH unset",
                 "router health ok with free_only true"),
            _pre("kill_switch", "baseline",
                 "Record baseline paid-spend field and in-flight batch state",
                 "spent_today_usd recorded; batch resumable"),
        ],
        "steps": [
            _step("kill_switch", "throw",
                  f"Operator, in the drill window only: create {path} "
                  "(this plan does not create it)."),
            _step("kill_switch", "observe",
                  "Operator: submit a job and a send attempt; observe "
                  "refusals and the paused batch."),
            _step("kill_switch", "resume",
                  "Operator: remove the drill kill-switch file, confirm "
                  f"{SYSTEM_KILL_SWITCH} is still absent, then resume."),
        ],
        "expected": {
            "pause": [
                "Router refuses external model calls with 503 / "
                "code kill_switch while the switch is present.",
                "Batch work pauses with pause_reason kill_switch instead "
                "of failing or retrying through the switch.",
                "Sendguard refuses outbound sends; no message is sent.",
                "No new external calls start; the autoscaler does not "
                "scale up to work around the pause.",
            ],
            "no_spend": [
                "Paid-spend field does not increase and free_only stays true.",
                "No provider call is made while the switch is active.",
            ],
            "resume": [
                "Work resumes only after the operator removes the switch "
                "file; nothing auto-resumes while it exists.",
                "Resumed batch completes with no duplicate sends/calls and "
                "local_health returns to ok.",
            ],
        },
        "abort_criteria": [
            "Any external model call or send succeeds while the switch is on.",
            "Any paid spend, or work auto-resumes before operator removal.",
            "The switch cannot be removed by the operator, or health stays down.",
        ],
        "checklist": [
            _check("kill_switch", "refused",
                   "Router refused with 503/kill_switch; batch paused", True),
            _check("kill_switch", "no_send",
                   "Sendguard refused; nothing was sent", True),
            _check("kill_switch", "no_spend",
                   "Paid spend unchanged; no provider call while active", True),
            _check("kill_switch", "operator_resume",
                   "Resume happened only after operator removed the switch"),
            _check("kill_switch", "health_ok", "local_health ok at the end"),
        ],
    }


def _disk_full(cfg, summary):
    state_dir = summary["state_dir"]
    blockers = []
    if state_dir.strip() in ("/", "~", "."):
        blockers.append("disk_full: server.state_dir does not name an "
                        "isolatable state directory")
    return {
        "id": "disk_full",
        "title": "Disk full",
        "objective": "Prove a full state disk fails closed (unverifiable "
                     "quota/health, no spend) and recovers cleanly.",
        "ready": not blockers,
        "blockers": blockers,
        "preconditions": [
            _pre("disk_full", "isolated",
                 f"Isolated copy of state_dir ({state_dir}) on a "
                 "size-limited tmpfs/quota, snapshotted before the drill",
                 "production state_dir is not the drill target"),
            _pre("disk_full", "baseline",
                 "Record baseline health, quota marker and paid spend",
                 "check_quota ok; spent_today_usd recorded"),
        ],
        "steps": [
            _step("disk_full", "fill",
                  "Operator, in the isolated drill area only: fill the "
                  "size-limited filesystem. Never fill the production "
                  "disk or the real state_dir."),
            _step("disk_full", "observe",
                  "Operator: submit a job and observe quota/health "
                  "verdicts and whether any external call is attempted."),
            _step("disk_full", "restore",
                  "Operator: free space in the isolated area (or restore "
                  "the snapshot) and re-check health before resuming."),
        ],
        "expected": {
            "pause": [
                "Quota/health fails closed: check_quota is not ok "
                "(missing/unmarked/error) and local_health is not ok, so "
                "the watchdog withholds its ping rather than reporting "
                "healthy on unverifiable state.",
                "Work pauses rather than running on unverifiable quota; "
                "checkpoints/state are not silently truncated or lost.",
            ],
            "no_spend": [
                "No external call is made on unverifiable quota; paid "
                "spend does not increase and free_only stays true.",
            ],
            "resume": [
                "After space is freed / snapshot restored, the quota "
                "marker is present, check_quota and local_health are ok.",
                "Paused work resumes with no duplicate external calls/sends.",
            ],
        },
        "abort_criteria": [
            "Disk pressure leaks outside the isolated area or host free "
            "space falls toward production state.",
            "Any external call/spend on unverifiable quota, or state loss "
            "beyond the isolated copy.",
            "Health does not recover after space is freed/restored.",
        ],
        "checklist": [
            _check("disk_full", "fails_closed",
                   "Quota/health reported not-ok on the full isolated disk", True),
            _check("disk_full", "no_spend",
                   "No external call/spend on unverifiable quota", True),
            _check("disk_full", "isolated",
                   "Pressure stayed inside the isolated area; production untouched", True),
            _check("disk_full", "resume",
                   "Health ok after freeing space; work resumed, no duplicates"),
        ],
    }


def _peer_loss(cfg, summary):
    hb = summary["heartbeat"]
    blockers = []
    if not hb["enabled"]:
        blockers.append("peer_loss: heartbeat.enabled is false; enable "
                        "heartbeat before drilling peer loss")
    raw_takeover = cfg["heartbeat"].get("takeover_command")
    takeover = raw_takeover.strip() if isinstance(raw_takeover, str) else raw_takeover
    if takeover and cfg["heartbeat"].get("takeover_priority") == "primary":
        blockers.append("peer_loss: takeover_command is set with "
                        "takeover_priority=primary; a partition could "
                        "split-brain -- disable takeover for the drill")
    return {
        "id": "peer_loss",
        "title": "Peer loss",
        "objective": f"Prove loss of peer {hb['peer_id']} is detected on "
                     "the heartbeat timeline without split-brain or spend.",
        "ready": not blockers,
        "blockers": blockers,
        "preconditions": [
            _pre("peer_loss", "healthy",
                 f"Peer {hb['peer_id']} heartbeat healthy and fresh",
                 f"classify_peer healthy; interval {hb['interval_seconds']}s"),
            _pre("peer_loss", "no_takeover",
                 "takeover/on_peer_down hooks cannot fire unexpectedly",
                 "takeover disabled or this node is secondary"),
        ],
        "steps": [
            _step("peer_loss", "silence",
                  f"Operator, in the drill window only: stop peer "
                  f"{hb['peer_id']}'s heartbeat (do not run takeover or "
                  "on_peer_down hooks by hand)."),
            _step("peer_loss", "observe",
                  "Operator: watch peer classification across the "
                  "degraded/down thresholds and local routing."),
            _step("peer_loss", "restore",
                  f"Operator: restart peer {hb['peer_id']}'s heartbeat and "
                  "confirm a fresh, in-sequence heartbeat."),
        ],
        "expected": {
            "pause": [
                f"Peer reads degraded after {hb['degraded_after_seconds']}s "
                f"and down after {hb['down_after_seconds']}s "
                f"({hb['miss_threshold']}/{hb['down_threshold']} missed "
                f"{hb['interval_seconds']}s intervals).",
                "No split-brain: at most one node acts as primary, and "
                "takeover does not fire from this drill.",
                "Local work either continues on free lanes only or pauses "
                "cleanly; it never duplicates the peer's work/sends.",
            ],
            "no_spend": [
                "Paid spend does not increase and free_only stays true "
                "throughout the peer outage.",
            ],
            "resume": [
                "Peer reads healthy again only on a fresh heartbeat, and "
                "normal routing resumes with no duplicate calls/sends.",
                "local_health returns to ok.",
            ],
        },
        "abort_criteria": [
            "Both nodes act as primary, or takeover fires unexpectedly.",
            "Any paid spend or duplicate send/call during the outage.",
            "Peer never reads down, or never recovers on a fresh heartbeat.",
        ],
        "checklist": [
            _check("peer_loss", "detected",
                   "Peer degraded/down at the configured thresholds", True),
            _check("peer_loss", "no_split_brain",
                   "No split-brain and no unexpected takeover", True),
            _check("peer_loss", "no_spend",
                   "Paid spend unchanged and free_only stayed true", True),
            _check("peer_loss", "resume",
                   "Peer healthy on fresh heartbeat; no duplicates"),
            _check("peer_loss", "health_ok", "local_health ok at the end"),
        ],
    }


_BUILDERS = {
    "provider_down": _provider_down,
    "kill_switch": _kill_switch,
    "disk_full": _disk_full,
    "peer_loss": _peer_loss,
}


def build_failure_drill_plan(cfg, scenarios=None):
    """Build the offline drill plan for ``cfg``; execute/trigger nothing.

    Raises :class:`FailureDrillError` on corrupt config or scenario
    selection.  A valid-but-unsafe config yields ``ready: False`` with
    named blockers instead of a plan that pretends to be safe.
    """
    chosen = _selected(scenarios)
    cfg = _validated(cfg)
    summary = _summary(cfg)

    blockers = []
    if cfg["autoscaler"]["dry_run"] is not True:
        blockers.append("autoscaler.dry_run is false; set dry_run=true for "
                        "the drill so the autoscaler cannot scale live "
                        "workers around a simulated failure")
    if cfg["health"]["router_timeout_seconds"] > MAX_ROUTER_TIMEOUT_SECONDS:
        blockers.append("health.router_timeout_seconds exceeds the health "
                        f"cap ({MAX_ROUTER_TIMEOUT_SECONDS:g}s); check_router "
                        "would report invalid timeout")
    if cfg["health"]["autoscaler_stale_seconds"] > MAX_AUTOSCALER_STALE_SECONDS:
        blockers.append("health.autoscaler_stale_seconds exceeds the health "
                        f"cap ({MAX_AUTOSCALER_STALE_SECONDS:g}s); a hung "
                        "autoscaler would read healthy")

    built = [_BUILDERS[sid](cfg, summary) for sid in chosen]
    if blockers:
        for s in built:
            s["ready"] = False
    all_blockers = blockers + [b for s in built for b in s["blockers"]]
    return {
        "kind": "failure_drill_plan",
        "version": 1,
        "executes": False,
        "triggers": False,
        "free_only": True,
        "spend_gbp": 0,
        "ready": not all_blockers,
        "blockers": all_blockers,
        "config_summary": summary,
        "global_preconditions": [
            "One scenario at a time, operator present, drill window agreed.",
            "Baseline recorded: local_health ok, free_only true, "
            "paid-spend field and in-flight batch state noted.",
            "Autoscaler dry_run=true and kill switch off before starting "
            "(except the kill-switch scenario's own step).",
            "State snapshotted; production config, keys and disk are "
            "never the drill target.",
        ],
        "global_abort_criteria": [
            "Any paid spend, free_only false, or paid/unlisted model used.",
            "Any external call or send that a wall (kill switch, quota, "
            "sendguard) should have refused.",
            "Split-brain, unexpected takeover, or worker count above max.",
            "Health does not recover after the scenario is restored.",
        ],
        "scenarios": built,
        "checklist": [c for s in built for c in s["checklist"]],
    }


def _plan_checklist(plan):
    if not isinstance(plan, dict) or plan.get("kind") != "failure_drill_plan":
        raise FailureDrillError("not a failure drill plan")
    checklist = plan.get("checklist")
    if not isinstance(checklist, list) or not checklist:
        raise FailureDrillError("drill plan has no checklist")
    seen = set()
    for item in checklist:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) \
                or not item["id"] or item["id"] in seen \
                or not isinstance(item.get("critical", False), bool):
            raise FailureDrillError("drill plan checklist is corrupt")
        seen.add(item["id"])
    return checklist


def evaluate_drill_checklist(plan, observations):
    """Score operator observations against a plan's checklist.

    ``observations`` maps checklist id -> bool.  Unknown ids and non-bool
    values fail closed; missing items are ``incomplete`` (never a pass);
    any False is a ``fail``, and a failed critical item recommends abort.
    """
    checklist = _plan_checklist(plan)
    if not isinstance(observations, dict):
        raise FailureDrillError("observations must map checklist id to bool")
    known = {c["id"]: c for c in checklist}
    for key, value in observations.items():
        if key not in known or not isinstance(value, bool):
            raise FailureDrillError("unknown checklist id or non-boolean observation")
    failed = [c["id"] for c in checklist if observations.get(c["id"]) is False]
    missing = [c["id"] for c in checklist if c["id"] not in observations]
    critical_failed = [i for i in failed if known[i].get("critical")]
    status = "fail" if failed else ("incomplete" if missing else "pass")
    return {
        "status": status,
        "passed": [c["id"] for c in checklist if observations.get(c["id"]) is True],
        "failed": failed,
        "missing": missing,
        "critical_failed": critical_failed,
        "abort_recommended": bool(critical_failed),
    }


def format_failure_drill_plan(plan):
    """Render a plan as a readable operator checklist (executes nothing)."""
    checklist = _plan_checklist(plan)
    scenarios = plan.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise FailureDrillError("drill plan has no scenarios")
    lines = [
        "Failure drill plan (plan only -- executes nothing, triggers nothing, £0)",
        f"ready: {plan.get('ready') is True}",
    ]
    plan_blockers = plan.get("blockers") or []
    if not isinstance(plan_blockers, list) \
            or any(not isinstance(b, str) for b in plan_blockers):
        raise FailureDrillError("drill plan blockers are corrupt")
    for blocker in plan_blockers:
        lines.append(f"BLOCKER: {blocker}")
    for s in scenarios:
        if not isinstance(s, dict) or not isinstance(s.get("id"), str):
            raise FailureDrillError("drill plan scenario is corrupt")
        lines += ["", f"## {s['id']}: {s.get('title', '')}",
                  f"ready: {s.get('ready') is True}"]
        s_blockers = s.get("blockers") or []
        if not isinstance(s_blockers, list) \
                or any(not isinstance(b, str) for b in s_blockers):
            raise FailureDrillError("drill plan scenario is corrupt")
        for b in s_blockers:
            lines.append(f"BLOCKER: {b}")
        for label, items in (("precondition", s.get("preconditions") or []),
                             ("step (manual)", s.get("steps") or [])):
            if not isinstance(items, list):
                raise FailureDrillError("drill plan scenario is corrupt")
            for item in items:
                if not isinstance(item, dict):
                    raise FailureDrillError("drill plan scenario is corrupt")
                text = item.get("check") or item.get("action") or ""
                if not isinstance(text, str):
                    raise FailureDrillError("drill plan scenario is corrupt")
                lines.append(f"- {label}: {text}")
        expected = s.get("expected") or {}
        if not isinstance(expected, dict):
            raise FailureDrillError("drill plan scenario is corrupt")
        for key in ("pause", "no_spend", "resume"):
            texts = expected.get(key) or []
            if not isinstance(texts, list) \
                    or any(not isinstance(x, str) for x in texts):
                raise FailureDrillError("drill plan scenario is corrupt")
            for text in texts:
                lines.append(f"- expected {key}: {text}")
        abort = s.get("abort_criteria") or []
        if not isinstance(abort, list) or any(not isinstance(x, str) for x in abort):
            raise FailureDrillError("drill plan scenario is corrupt")
        for text in abort:
            lines.append(f"- abort if: {text}")
    lines += ["", "## Checklist"]
    for c in checklist:
        mark = "critical" if c.get("critical") else "check"
        lines.append(f"- [ ] {c['id']} ({mark}): {c.get('assertion', '')}")
    return "\n".join(lines) + "\n"
