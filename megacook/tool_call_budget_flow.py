"""Tool-call budget planning for one agent task (offline, pure).

Why: an agent loop that discovers its step/quota/latency limits by hitting
them wastes free quota on half-finished work and can crowd out the
verification pass that proves the result.  This planner decides *before* the
first call which of a task's planned tool steps fit, in what order, and what
is held back for verification and escalation.

Planner only: plain dicts in, a JSON-serialisable plan out.  It never calls a
tool or provider, touches disk/network, or spends anything.  Executing a plan
still goes through the existing kill switch, sendguard, leases and spend
wall; the caller passes ``kill_switch_active`` from that machinery.

Model:

* Every step declares its tool's proven-free status (``free``/``paid``),
  ``local`` flag, per-attempt ``cost_units`` / ``quota_units`` /
  ``latency_ms``, ``risk`` in [0, 1], ``value``, ``required``, ``phase``
  (``work`` / ``verification`` / ``escalation``), ``depends_on`` and
  ``max_attempts``.  Budget consumption is worst-case: per-attempt figures
  times ``max_attempts`` (retries are budgeted, not hoped away).
* Required steps (plus their transitive dependencies, which become
  effectively required) are allocated first.  If any required step is
  ineligible or does not fit, the plan is infeasible, no optional work is
  planned (quota is not wasted on a task that cannot complete), and the
  decision is ``escalate`` -- conditional escalation steps may still be
  allocated, since they are how the escalation happens.
* Optional work/verification steps are then taken greedily by value density
  (value per normalised step+quota+latency+cost consumption), considering a
  step together with its not-yet-selected optional dependencies as one
  bundle, so a cheap step hiding an expensive prerequisite is priced
  honestly.  Ties break deterministically by step id.
* Reserves are hard: work may not consume the verification or escalation
  reserve, verification may not consume the escalation reserve, and
  conditional escalation steps may use only what remains after committed
  work.  Optional steps additionally may not push any resource past
  ``stop_at_fraction`` of its hard cap; required steps may use the full cap
  but then the decision is ``escalate_before_start``.
* ``warn_at_fraction`` / ``escalate_at_fraction`` / ``stop_at_fraction``
  (strictly increasing) are reported as absolute per-resource thresholds for
  the runtime loop, and drive the plan ``decision``.

Safety rules, all fail-closed:

* A tool is selected only when *proven* free: ``free is True`` and
  ``paid is False``.  Paid tools are never selected (£0 wall); unmarked
  tools are excluded as ``not_proven_free``, never assumed free.
* Unknown cost/quota/latency (missing or ``None``) is never assumed zero:
  the step is bounded by its declared ``worst_case_*`` figure when present
  (and flagged ``bounded_unknown_*``), otherwise excluded.  Unknown ``risk``
  likewise excludes the step.  A worst-case figure below a known figure is
  malformed input, not a discount.
* Private tasks (``private is True`` or ``trust == "private"``) may use only
  ``local is True`` tools.
* A step whose ``risk`` exceeds ``max_risk``, or that would push cumulative
  failure probability ``1 - prod((1 - risk) ** attempts)`` past
  ``max_cumulative_risk``, is pruned (or makes the plan infeasible when
  required).
* Malformed input raises :class:`ToolCallBudgetError`: unknown keys,
  duplicate ids, dependency cycles/unknown/self dependencies, booleans where
  numbers belong, NaN/Infinity, out-of-range or oversized input.  Nothing is
  coerced from strings.
* ``kill_switch_active=True`` plans nothing (every step deferred); the
  planner can never override the kill switch.
"""
from __future__ import annotations

import math

MAX_STEPS = 1000
MAX_DEPS_PER_STEP = 100
MAX_ATTEMPTS = 100
MAX_TEXT = 256
MAX_VALUE = 1e12
MAX_RESOURCE = 1e15
MAX_LATENCY_MS = 1e12

PHASES = ("work", "verification", "escalation")
TRUSTS = ("public", "private")
RESOURCES = ("steps", "quota_units", "latency_ms", "cost_units")

_TASK_KEYS = frozenset({"id", "private", "trust"})
_BUDGET_KEYS = frozenset({
    "max_steps", "max_quota_units", "max_latency_ms", "max_cost_units",
    "verification_reserve", "escalation_reserve", "max_risk",
    "max_cumulative_risk", "min_value_density", "warn_at_fraction",
    "escalate_at_fraction", "stop_at_fraction",
})
_RESERVE_KEYS = frozenset(RESOURCES)
_STEP_KEYS = frozenset({
    "id", "tool", "phase", "required", "value", "depends_on", "max_attempts",
    "free", "paid", "local", "risk",
    "cost_units", "worst_case_cost_units",
    "quota_units", "worst_case_quota_units",
    "latency_ms", "worst_case_latency_ms",
})
# (known field, worst-case field, resource, cap) for the bounded resources.
_BOUNDED = (
    ("cost_units", "worst_case_cost_units", "cost_units", MAX_RESOURCE),
    ("quota_units", "worst_case_quota_units", "quota_units", MAX_RESOURCE),
    ("latency_ms", "worst_case_latency_ms", "latency_ms", MAX_LATENCY_MS),
)


class ToolCallBudgetError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise ToolCallBudgetError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _text(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT \
            or value != value.strip():
        _fail(f"{field} must be a non-empty string of <= {MAX_TEXT} chars")
    return value


def _number(value, field, *, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    try:
        value = float(value)
    except OverflowError:
        _fail(f"{field} must be finite")
    if not math.isfinite(value):
        _fail(f"{field} must be finite")
    if not minimum <= value <= maximum:
        _fail(f"{field} is out of range")
    return value


def _count(value, field, maximum, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not minimum <= value <= maximum:
        _fail(f"{field} must be an integer in [{minimum}, {maximum}]")
    return value


def _bool(row, key, what, default=False):
    value = row.get(key, default)
    if not isinstance(value, bool):
        _fail(f"{what}: {key} must be a boolean")
    return value


def _parse_task(task):
    _check_keys(task, _TASK_KEYS, "task")
    tid = _text(task.get("id"), "task id")
    trust = task.get("trust", "public")
    if trust not in TRUSTS:
        _fail(f"task {tid}: unknown trust {trust!r}")
    private = _bool(task, "private", f"task {tid}")
    if private and trust == "public" and "trust" in task:
        _fail(f"task {tid}: conflicting private/trust")
    return {"id": tid, "private": private or trust == "private"}


def _parse_reserve(row, what):
    if row is None:
        return {r: 0.0 for r in RESOURCES}
    _check_keys(row, _RESERVE_KEYS, what)
    reserve = {}
    for resource in RESOURCES:
        if resource == "steps":
            reserve[resource] = float(_count(
                row.get("steps", 0), f"{what} steps", MAX_STEPS * MAX_ATTEMPTS))
        else:
            reserve[resource] = _number(
                row.get(resource, 0.0), f"{what} {resource}",
                minimum=0.0, maximum=MAX_RESOURCE)
    return reserve


def _parse_budget(budget):
    _check_keys(budget, _BUDGET_KEYS, "budget")
    for key in ("max_steps", "max_quota_units", "max_latency_ms"):
        if key not in budget:
            _fail(f"budget: {key} is required (no default cap is assumed)")
    caps = {
        "steps": float(_count(budget["max_steps"], "budget max_steps",
                              MAX_STEPS * MAX_ATTEMPTS)),
        "quota_units": _number(budget["max_quota_units"],
                               "budget max_quota_units",
                               minimum=0.0, maximum=MAX_RESOURCE),
        "latency_ms": _number(budget["max_latency_ms"],
                              "budget max_latency_ms",
                              minimum=0.0, maximum=MAX_LATENCY_MS),
        # £0 by default: a positive cost budget must be stated explicitly.
        "cost_units": _number(budget.get("max_cost_units", 0.0),
                              "budget max_cost_units",
                              minimum=0.0, maximum=MAX_RESOURCE),
    }
    reserves = {
        "verification": _parse_reserve(budget.get("verification_reserve"),
                                       "verification_reserve"),
        "escalation": _parse_reserve(budget.get("escalation_reserve"),
                                     "escalation_reserve"),
    }
    for resource in RESOURCES:
        held = reserves["verification"][resource] \
            + reserves["escalation"][resource]
        if held > caps[resource]:
            _fail(f"budget: reserves exceed the {resource} cap")
    parsed = {
        "caps": caps,
        "reserves": reserves,
        "max_risk": _number(budget.get("max_risk", 1.0), "budget max_risk",
                            minimum=0.0, maximum=1.0),
        "max_cumulative_risk": _number(
            budget.get("max_cumulative_risk", 1.0),
            "budget max_cumulative_risk", minimum=0.0, maximum=1.0),
        "min_value_density": _number(
            budget.get("min_value_density", 0.0),
            "budget min_value_density", minimum=0.0, maximum=MAX_VALUE),
        "warn_at_fraction": _number(
            budget.get("warn_at_fraction", 0.7), "budget warn_at_fraction",
            minimum=0.0, maximum=1.0),
        "escalate_at_fraction": _number(
            budget.get("escalate_at_fraction", 0.85),
            "budget escalate_at_fraction", minimum=0.0, maximum=1.0),
        "stop_at_fraction": _number(
            budget.get("stop_at_fraction", 0.95), "budget stop_at_fraction",
            minimum=0.0, maximum=1.0),
    }
    if not 0.0 < parsed["warn_at_fraction"] \
            < parsed["escalate_at_fraction"] \
            < parsed["stop_at_fraction"] <= 1.0:
        _fail("budget: require 0 < warn < escalate < stop <= 1 fractions")
    return parsed


def _parse_steps(rows, task, budget):
    if not isinstance(rows, (list, tuple)) or len(rows) > MAX_STEPS:
        _fail(f"steps must be a list of at most {MAX_STEPS} rows")
    steps, seen = {}, {}
    for index, row in enumerate(rows):
        _check_keys(row, _STEP_KEYS, "step")
        sid = _text(row.get("id"), "step id")
        if sid in seen:
            _fail(f"duplicate step {sid!r}")
        seen[sid] = index
        phase = row.get("phase", "work")
        if phase not in PHASES:
            _fail(f"step {sid}: unknown phase {phase!r}")
        required = _bool(row, "required", f"step {sid}")
        if not required and "value" not in row:
            _fail(f"step {sid}: optional steps must declare value")
        deps = row.get("depends_on", [])
        if not isinstance(deps, (list, tuple)) \
                or len(deps) > MAX_DEPS_PER_STEP:
            _fail(f"step {sid}: depends_on must be a list of at most "
                  f"{MAX_DEPS_PER_STEP} step ids")
        deps = [_text(d, f"step {sid} dependency") for d in deps]
        if len(set(deps)) != len(deps):
            _fail(f"step {sid}: duplicate dependencies")
        if sid in deps:
            _fail(f"step {sid}: depends on itself")
        for flag in ("free", "paid", "local"):
            if flag in row and not isinstance(row[flag], bool):
                _fail(f"step {sid}: {flag} must be a boolean")
        attempts = _count(row.get("max_attempts", 1),
                          f"step {sid} max_attempts", MAX_ATTEMPTS, minimum=1)
        # Bounded resources: known figure, else worst-case bound, else the
        # step is excluded later -- never silently treated as zero.
        usage, bounded_unknown, unknown = {"steps": float(attempts)}, [], []
        for known_key, worst_key, resource, cap in _BOUNDED:
            known = row.get(known_key)
            worst = row.get(worst_key)
            if known is not None:
                known = _number(known, f"step {sid} {known_key}",
                                minimum=0.0, maximum=cap)
            if worst is not None:
                worst = _number(worst, f"step {sid} {worst_key}",
                                minimum=0.0, maximum=cap)
            if known is not None and worst is not None and worst < known:
                _fail(f"step {sid}: {worst_key} is below {known_key}")
            if known is not None:
                usage[resource] = known * attempts
            elif worst is not None:
                usage[resource] = worst * attempts
                bounded_unknown.append(resource)
            else:
                usage[resource] = None
                unknown.append(resource)
        risk = row.get("risk")
        if risk is not None:
            risk = _number(risk, f"step {sid} risk",
                           minimum=0.0, maximum=1.0)
        steps[sid] = {
            "id": sid,
            "tool": _text(row.get("tool"), f"step {sid} tool"),
            "phase": phase,
            "required": required,
            "value": _number(row.get("value", 0.0), f"step {sid} value",
                             minimum=0.0, maximum=MAX_VALUE),
            "depends_on": deps,
            "index": index,
            "attempts": attempts,
            "free": row.get("free"),
            "paid": row.get("paid"),
            "local": row.get("local", False),
            "risk": risk,
            "usage": usage,
            "bounded_unknown": bounded_unknown,
            "unknown": unknown,
        }
    for step in steps.values():
        for dep in step["depends_on"]:
            if dep not in steps:
                _fail(f"step {step['id']}: unknown dependency {dep!r}")
    _check_acyclic(steps)
    for step in steps.values():
        step["exclusion"] = _exclusion(step, task, budget)
        caps = budget["caps"]
        step["load"] = None if step["unknown"] else sum(
            step["usage"][r] / caps[r] for r in RESOURCES if caps[r] > 0)
    return steps


def _check_acyclic(steps):
    # Iterative DFS: deep dependency chains must not hit the recursion limit.
    state = {}  # sid -> 1 visiting, 2 done
    for root in steps:
        if state.get(root) == 2:
            continue
        stack = [(root, iter(steps[root]["depends_on"]))]
        state[root] = 1
        while stack:
            sid, deps = stack[-1]
            advanced = False
            for dep in deps:
                if state.get(dep) == 1:
                    _fail(f"dependency cycle involving step {dep!r}")
                if state.get(dep) is None:
                    state[dep] = 1
                    stack.append((dep, iter(steps[dep]["depends_on"])))
                    advanced = True
                    break
            if not advanced:
                state[sid] = 2
                stack.pop()


def _exclusion(step, task, budget):
    """Reason a step may never be selected, or None.  Order: money first."""
    if step["paid"] is True:
        return "paid_tool"
    if step["free"] is not True or step["paid"] is not False:
        return "not_proven_free"
    if task["private"] and step["local"] is not True:
        return "private_requires_local_tool"
    if step["unknown"]:
        return f"unknown_{step['unknown'][0]}"
    if step["risk"] is None:
        return "unknown_risk"
    if step["risk"] > budget["max_risk"]:
        return "risk_above_max"
    return None


def _closure(steps, roots):
    """Roots plus transitive dependencies (iterative, bounded by MAX_STEPS)."""
    out, stack = set(), list(roots)
    while stack:
        sid = stack.pop()
        if sid not in out:
            out.add(sid)
            stack.extend(steps[sid]["depends_on"])
    return out


def _totals(steps, sids):
    return {r: sum(steps[s]["usage"][r] for s in sids) for r in RESOURCES}


def _fits(totals, limits):
    return all(totals[r] <= limits[r] for r in RESOURCES)


def _density(steps, sids, caps):
    """Value per unit of normalised consumption; steps always consume."""
    value = sum(steps[s]["value"] for s in sids)
    load = sum(steps[s]["load"] for s in sids)
    return value / load if load > 0 else 0.0


def _cumulative_risk(steps, sids):
    survival = 1.0
    for sid in sids:
        step = steps[sid]
        survival *= (1.0 - step["risk"]) ** step["attempts"]
    return 1.0 - survival


def _execution_order(steps, sids):
    """Topological order; work before verification before escalation where
    dependencies allow, then input order.  Deterministic."""
    rank = {phase: i for i, phase in enumerate(PHASES)}
    remaining = set(sids)
    order = []
    while remaining:
        ready = [s for s in remaining
                 if not (set(steps[s]["depends_on"]) & remaining)]
        # Acyclicity was proven at parse time, so ready is never empty.
        ready.sort(key=lambda s: (rank[steps[s]["phase"]],
                                  steps[s]["index"], s))
        chosen = ready[0]
        order.append(chosen)
        remaining.discard(chosen)
    return order


def plan_tool_call_budget(task, steps, budget, *, kill_switch_active=False):
    """Plan tool-call budgets for one task.  Pure: inputs never mutated.

    ``task``/``steps``/``budget`` are dicts/lists as described in the module
    docstring.  Returns the plan dict: ``selected`` (committed, in execution
    order), ``conditional_escalation``, ``deferred`` with reasons, totals,
    reserves, thresholds, ``feasible`` and ``decision``.
    """
    if not isinstance(kill_switch_active, bool):
        _fail("kill_switch_active must be a boolean")
    task = _parse_task(task)
    budget = _parse_budget(budget)
    steps = _parse_steps(steps, task, budget)
    caps, reserves = budget["caps"], budget["reserves"]
    stop_caps = {r: caps[r] * budget["stop_at_fraction"] for r in RESOURCES}
    # Pool limits: work keeps both reserves, work+verification keeps the
    # escalation reserve, everything together keeps the hard caps.
    work_limits = {r: caps[r] - reserves["verification"][r]
                   - reserves["escalation"][r] for r in RESOURCES}
    committed_limits = {r: caps[r] - reserves["escalation"][r]
                        for r in RESOURCES}

    deferred = {}

    def defer(sid, reason):
        deferred.setdefault(sid, reason)

    selected, conditional = set(), set()
    feasible = True

    if kill_switch_active:
        feasible = False
        for sid in steps:
            defer(sid, "kill_switch_active")
    else:
        required_roots = [s for s in steps.values() if s["required"]]
        required = _closure(steps, [s["id"] for s in required_roots])
        for sid in required:
            steps[sid]["effective_required"] = True
        req_committed = {s for s in required
                         if steps[s]["phase"] != "escalation"}
        req_escalation = required - req_committed
        # A required step may depend on an escalation step only if it is
        # itself escalation: committed work cannot wait on a conditional.
        bad_dep = any(steps[d]["phase"] == "escalation"
                      for s in req_committed
                      for d in steps[s]["depends_on"])
        ineligible = sorted(s for s in required if steps[s]["exclusion"])
        req_work = {s for s in req_committed if steps[s]["phase"] == "work"}
        req_totals = _totals(steps, req_committed) if not ineligible else None
        if ineligible or bad_dep:
            feasible = False
            for sid in ineligible:
                defer(sid, steps[sid]["exclusion"])
            if bad_dep:
                for sid in sorted(req_committed):
                    if any(steps[d]["phase"] == "escalation"
                           for d in steps[sid]["depends_on"]):
                        defer(sid, "depends_on_conditional_escalation")
        elif not _fits(_totals(steps, req_work), work_limits) \
                or not _fits(req_totals, committed_limits) \
                or _cumulative_risk(steps, req_committed) \
                > budget["max_cumulative_risk"]:
            feasible = False
            for sid in sorted(req_committed):
                defer(sid, "required_exceeds_budget")
        else:
            selected |= req_committed
            if req_escalation:
                esc_totals = _totals(steps, req_escalation)
                combined = {r: req_totals[r] + esc_totals[r]
                            for r in RESOURCES}
                if all(not steps[s]["exclusion"] for s in req_escalation) \
                        and _fits(combined, caps):
                    conditional |= req_escalation
                else:
                    feasible = False
                    for sid in sorted(req_escalation):
                        defer(sid, steps[sid]["exclusion"]
                              or "required_exceeds_budget")
                    selected = set()
                    for sid in sorted(req_committed):
                        defer(sid, "blocked_by_required_failure")

        if feasible:
            _select_optional(steps, budget, caps, work_limits,
                             committed_limits, stop_caps, selected, deferred)
            _select_escalation(steps, budget, caps, selected, conditional,
                               deferred)
        else:
            # No quota wasted on optional work for a task that cannot
            # complete; escalation steps are still allocated if they fit,
            # because they are the way out.
            for sid, step in steps.items():
                if sid not in deferred and sid not in conditional:
                    if step["phase"] == "escalation" and not step["exclusion"]:
                        continue
                    defer(sid, step["exclusion"]
                          or "blocked_by_required_failure")
            _select_escalation(steps, budget, caps, set(), conditional,
                               deferred)
            for sid, step in steps.items():
                if sid not in deferred and sid not in conditional \
                        and sid not in selected:
                    defer(sid, step["exclusion"]
                          or "blocked_by_required_failure")

    committed_totals = _totals(steps, selected)
    conditional_totals = _totals(steps, conditional)
    utilisation = {
        r: (committed_totals[r] / caps[r] if caps[r] > 0 else 0.0)
        for r in RESOURCES
    }
    peak = max(utilisation.values(), default=0.0)
    if kill_switch_active:
        decision = "stop"
    elif not feasible:
        decision = "escalate"
    elif peak > budget["stop_at_fraction"]:
        decision = "escalate_before_start"
    elif peak >= budget["escalate_at_fraction"]:
        decision = "proceed_and_escalate"
    elif peak >= budget["warn_at_fraction"]:
        decision = "proceed_with_caution"
    else:
        decision = "proceed"

    def rows(sids, conditional_flag):
        out = []
        for order, sid in enumerate(_execution_order(steps, sids)):
            step = steps[sid]
            out.append({
                "step_id": sid,
                "tool": step["tool"],
                "phase": step["phase"],
                "required": step["required"],
                "effective_required": bool(step.get("effective_required")),
                "conditional": conditional_flag,
                "order": order,
                "value": step["value"],
                "value_density": _density(steps, [sid], caps),
                "max_attempts": step["attempts"],
                "risk": step["risk"],
                "bounded_unknown": sorted(step["bounded_unknown"]),
                "allocation": {r: step["usage"][r] for r in RESOURCES},
            })
        return out

    return {
        "task_id": task["id"],
        "private": task["private"],
        "feasible": feasible,
        "decision": decision,
        "kill_switch_active": kill_switch_active,
        "selected": rows(selected, False),
        "conditional_escalation": rows(conditional, True),
        "deferred": [
            {"step_id": sid, "phase": steps[sid]["phase"],
             "required": steps[sid]["required"], "reason": deferred[sid]}
            for sid in sorted(deferred, key=lambda s: steps[s]["index"])
        ],
        "caps": dict(caps),
        "reserves": {name: dict(res) for name, res in reserves.items()},
        "totals": {
            "committed": committed_totals,
            "conditional_escalation": conditional_totals,
            "remaining_after_committed": {
                r: caps[r] - committed_totals[r] for r in RESOURCES},
            "remaining_after_conditional": {
                r: caps[r] - committed_totals[r] - conditional_totals[r]
                for r in RESOURCES},
            "utilisation": utilisation,
            "selected_value": sum(steps[s]["value"] for s in selected),
            "expected_failures": sum(
                steps[s]["risk"] * steps[s]["attempts"] for s in selected),
            "cumulative_risk": _cumulative_risk(steps, selected)
            if selected else 0.0,
        },
        "thresholds": {
            name: {
                "fraction": budget[f"{name}_at_fraction"],
                "absolute": {r: caps[r] * budget[f"{name}_at_fraction"]
                             for r in RESOURCES},
            }
            for name in ("warn", "escalate", "stop")
        },
    }


def _select_optional(steps, budget, caps, work_limits, committed_limits,
                     stop_caps, selected, deferred):
    """Greedy value-density selection of optional work/verification steps."""
    candidates = [s for s in steps.values()
                  if s["phase"] != "escalation" and s["id"] not in selected]
    for step in candidates:
        if step["exclusion"]:
            deferred.setdefault(step["id"], step["exclusion"])
    pending = {s["id"] for s in candidates if not s["exclusion"]}
    closures = {sid: _closure(steps, [sid]) for sid in pending}
    # Optional steps may not cross the stop fraction; required steps already
    # selected may have, in which case nothing optional is added.
    optional_work_limits = {r: min(work_limits[r], stop_caps[r])
                            for r in RESOURCES}
    optional_committed_limits = {r: min(committed_limits[r], stop_caps[r])
                                 for r in RESOURCES}
    while pending:
        best = None  # (density, sid, bundle)
        for sid in pending:
            bundle = closures[sid] - selected
            if any(steps[s]["exclusion"] or steps[s]["phase"] == "escalation"
                   for s in bundle):
                continue
            density = _density(steps, bundle, caps)
            if best is None or density > best[0] \
                    or (density == best[0] and sid < best[1]):
                best = (density, sid, bundle)
        if best is None:
            for sid in sorted(pending):
                deferred.setdefault(sid, "dependency_not_selected")
            return
        density, sid, bundle = best
        pending.discard(sid)
        if density <= 0 or density < budget["min_value_density"]:
            deferred.setdefault(sid, "below_min_value_density")
            continue
        trial = selected | bundle
        work = {s for s in trial if steps[s]["phase"] == "work"}
        if not _fits(_totals(steps, work), optional_work_limits) \
                or not _fits(_totals(steps, trial),
                             optional_committed_limits):
            deferred.setdefault(sid, "exceeds_budget_or_reserve")
            continue
        if _cumulative_risk(steps, trial) > budget["max_cumulative_risk"]:
            deferred.setdefault(sid, "cumulative_risk_above_max")
            continue
        selected |= bundle
        pending -= bundle
        for sid in bundle:
            deferred.pop(sid, None)


def _select_escalation(steps, budget, caps, selected, conditional, deferred):
    """Allocate conditional escalation steps from what remains after
    committed work (the escalation reserve guarantees a floor)."""
    committed = _totals(steps, selected)
    candidates = [s for s in steps.values()
                  if s["phase"] == "escalation" and s["id"] not in conditional]
    for step in candidates:
        if step["exclusion"]:
            deferred.setdefault(step["id"], step["exclusion"])
    pending = {s["id"] for s in candidates
               if not s["exclusion"] and s["id"] not in deferred}
    closures = {sid: _closure(steps, [sid]) for sid in pending}
    while pending:
        best = None
        for sid in pending:
            bundle = closures[sid] - conditional - selected
            # Dependencies must be committed, conditional, or in the bundle;
            # an escalation step cannot depend on pruned optional work.
            if any(steps[s]["exclusion"] for s in bundle) or any(
                    steps[d]["phase"] != "escalation"
                    and d not in selected
                    for s in bundle for d in steps[s]["depends_on"]):
                continue
            density = _density(steps, bundle, caps)
            if best is None or density > best[0] \
                    or (density == best[0] and sid < best[1]):
                best = (density, sid, bundle)
        if best is None:
            for sid in sorted(pending):
                deferred.setdefault(sid, "dependency_not_selected")
            return
        density, sid, bundle = best
        pending.discard(sid)
        if not steps[sid].get("effective_required") and (
                density <= 0 or density < budget["min_value_density"]):
            deferred.setdefault(sid, "below_min_value_density")
            continue
        trial = conditional | bundle
        totals = _totals(steps, trial)
        combined = {r: committed[r] + totals[r] for r in RESOURCES}
        if not _fits(combined, caps):
            deferred.setdefault(sid, "exceeds_budget_or_reserve")
            continue
        conditional |= bundle
        pending -= bundle
        for sid in bundle:
            deferred.pop(sid, None)
