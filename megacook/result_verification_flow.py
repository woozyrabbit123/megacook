"""Result verification flow: accept / verify / retry / escalate, offline.

A finished completion is not trusted just because a model returned it. This
module plans how a result is checked before it is accepted, combining the
checks megacook already has instead of inventing new gates:

- deterministic: ``structured.validate_completion`` against the request
  (``response_format`` / declared tools) and ``structured.validate_schema``
  against an explicit schema when the caller supplies one;
- measured quality: a ``quality`` summary (dict or ``QualityStore``) for the
  producing model/category -- a prior, never proof about this result;
- independent verification: optionally a second model, routed as the
  ``second_opinion`` / ``review`` task class, but only a model *proven* free
  in cfg (``config.check_free`` against the cfg entry -- a candidate merely
  claiming ``free``/``local`` proves nothing), never the producer itself.

Decision rules (fail closed throughout):

- Malformed inputs (body, completion, risk, attempts, thresholds, quota,
  verdict -- NaN/inf/bool included) escalate; nothing is accepted.
- Structured/schema failure, truncation or an empty result retries while
  attempt budget remains, then escalates. No verifier quota is spent on a
  result already known to be bad.
- High/critical risk always needs an independent verifier verdict.
  Medium risk accepts on structured+good-quality, otherwise verifies.
  Low risk accepts on structured alone; with no deterministic check it
  verifies only when quota is abundant relative to the risk.
- Verifier quota is spent against risk: the cost may be at most a
  risk-dependent fraction of the remaining quota (low 10%, medium 50%,
  high/critical 100% -- critical work may spend the last unit). Unknown
  quota never justifies an *optional* (low-risk) verification.
- Private work (``privacy.tagged_private`` or ``privacy.local_only_private``)
  is local-only: only a cfg ``local_models`` verifier is eligible, and the
  plan never echoes result content or structured-error values.
- Unverifiable is never accepted silently: when verification is required
  but no eligible verifier/quota exists the plan escalates. The single
  exception is low risk with the caller explicitly passing
  ``allow_unverified=True``, which accepts flagged ``verified=False`` /
  ``unverified_explicit=True`` so the gap stays visible.

Pure and offline: no I/O, no sends, no spend. The returned
``verifier_request`` is a request body for the caller to send through the
existing router gates (kill switch, sendguard, leases, quota) unchanged.
"""
from __future__ import annotations

import copy
import json
import math

from . import privacy, quality, routing, structured
from .config import check_free

RISK_BANDS = ("low", "medium", "high", "critical")
_RISK_SCORE = {"low": 0.2, "medium": 0.5, "high": 0.8, "critical": 1.0}
# Largest share of remaining verifier quota a risk band may spend.
_MAX_QUOTA_FRACTION = {"low": 0.1, "medium": 0.5, "high": 1.0, "critical": 1.0}
# Minimum verifier confidence for a "pass" to accept, per risk band.
_MIN_CONFIDENCE = {"low": 0.6, "medium": 0.7, "high": 0.8, "critical": 0.9}
_MAX_CONTENT_CHARS = 8000
_UNPARSED = object()

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail", "uncertain"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["verdict", "confidence"],
    "additionalProperties": False,
}


def _finite_number(value):
    """float(value) for a real finite non-bool number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except (OverflowError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _risk_band(risk):
    if isinstance(risk, str) and risk.strip().lower() in _RISK_SCORE:
        return risk.strip().lower()
    score = _finite_number(risk)
    if score is None or not 0.0 <= score <= 1.0:
        return None
    if score < 0.35:
        return "low"
    if score < 0.65:
        return "medium"
    if score < 0.9:
        return "high"
    return "critical"


def _producer_pair(producer):
    if isinstance(producer, (tuple, list)) and len(producer) == 2:
        provider, model = producer
    elif isinstance(producer, dict):
        provider, model = producer.get("provider"), producer.get("model") or producer.get("id")
    elif isinstance(producer, str) and "/" in producer:
        provider, model = producer.split("/", 1)
    elif producer is None:
        return None
    else:
        return ("", "")  # malformed: matches nothing, flagged by caller
    if isinstance(provider, str) and isinstance(model, str) and provider and model:
        return (provider, model)
    return ("", "")


def _content_text(completion):
    try:
        message = completion["choices"][0]["message"]
    except (KeyError, IndexError, TypeError, AttributeError):
        return None, []
    if not isinstance(message, dict):
        return None, []
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(p["text"] for p in content
                          if isinstance(p, dict) and isinstance(p.get("text"), str))
    calls = message.get("tool_calls")
    calls = calls if isinstance(calls, list) else []
    if isinstance(message.get("function_call"), dict):
        calls = calls or [message["function_call"]]
    return (content if isinstance(content, str) else None), calls


def _strict_json(text):
    def no_dupes(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("duplicate key")
            out[key] = value
        return out

    def reject(name):
        raise ValueError(f"non-JSON constant {name}")

    return json.loads(text, object_pairs_hook=no_dupes, parse_constant=reject)


def _error_paths(errors):
    """Paths only: error strings can embed result values, plans get logged."""
    paths = []
    for err in errors[:12]:
        head = str(err).split(":", 1)[0].strip()
        paths.append(head[:80] if head else "error")
    return paths


def _schema_sane(schema, _depth=0, _budget=None):
    """Reject schemas validate_schema would silently weaken (NaN bounds...)."""
    if _budget is None:
        _budget = [1000]
    _budget[0] -= 1
    if _budget[0] < 0 or _depth > 32 or not isinstance(schema, dict):
        return False
    for key, value in schema.items():
        if not isinstance(key, str):
            return False
        if isinstance(value, float) and not math.isfinite(value):
            return False
        if isinstance(value, dict) and not _schema_sane(value, _depth + 1, _budget):
            return False
        if isinstance(value, list):
            for item in value:
                if isinstance(item, float) and not math.isfinite(item):
                    return False
                if isinstance(item, dict) and not _schema_sane(item, _depth + 1, _budget):
                    return False
    return True


def _quality_state(summary, min_quality):
    """(state, detail) -- state in good/low/catastrophic/unknown."""
    detail = {"state": "unknown", "quality": None, "sufficient": False,
              "samples": None, "catastrophic": 0}
    if summary is None:
        return detail
    if not isinstance(summary, dict):
        detail["malformed"] = True
        return detail
    score = _finite_number(summary.get("quality"))
    sufficient = summary.get("sufficient")
    catastrophic = summary.get("catastrophic", 0)
    samples = summary.get("samples")
    if (score is None or not 0.0 <= score <= 1.0
            or not isinstance(sufficient, bool)
            or isinstance(catastrophic, bool)
            or not isinstance(catastrophic, int) or catastrophic < 0
            or (samples is not None and (isinstance(samples, bool)
                                         or not isinstance(samples, int)
                                         or samples < 0))):
        detail["malformed"] = True
        return detail
    detail.update(quality=score, sufficient=sufficient, samples=samples,
                  catastrophic=catastrophic)
    if catastrophic > 0:
        detail["state"] = "catastrophic"
    elif not sufficient:
        detail["state"] = "unknown"
    elif score >= min_quality:
        detail["state"] = "good"
    else:
        detail["state"] = "low"
    return detail


def _cfg_candidates(cfg):
    out = []
    providers = cfg.get("providers") if isinstance(cfg, dict) else None
    if not isinstance(providers, dict):
        return out
    for provider, spec in providers.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("models"), list):
            continue
        for model in spec["models"]:
            if isinstance(model, dict) and isinstance(model.get("id"), str):
                out.append({"provider": provider, "model": model["id"]})
    return out


def _eligible_verifiers(cfg, candidates, *, task, private, producer,
                        quota_remaining, quota_cost, risk):
    """Proven-free, routing-allowed, independent verifiers, best first.

    Proof comes only from cfg: the provider/model must exist there, pass
    ``check_free``, be enabled, not train on request data (unless local),
    allow the verifier task class, and -- for private work -- be a cfg
    ``local_models`` provider. Candidate claims about free/local are ignored.
    Returns (ranked, quota_blocked) where ranked entries carry quota maths.
    """
    ranked, quota_blocked = [], False
    if not isinstance(cfg, dict):
        return ranked, quota_blocked
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        return ranked, quota_blocked
    extra = cfg.get("extra_providers")
    extra = tuple(extra) if isinstance(extra, dict) else ()
    seen = set()
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        provider = cand.get("provider")
        model_id = cand.get("model") or cand.get("id")
        if not (isinstance(provider, str) and isinstance(model_id, str)
                and provider and model_id):
            continue
        if (provider, model_id) in seen or (provider, model_id) == producer:
            continue
        seen.add((provider, model_id))
        spec = providers.get(provider)
        if not isinstance(spec, dict) or spec.get("enabled", True) is not True:
            continue
        models = spec.get("models")
        model = next((m for m in models if isinstance(m, dict)
                      and m.get("id") == model_id), None) \
            if isinstance(models, list) else None
        if model is None or model.get("enabled", True) is not True:
            continue
        local = spec.get("local_models") is True
        if private and not local:
            continue
        if model.get("training") is True and not local:
            continue
        try:
            check_free(provider, model, extra)
            if not routing.provider_allows(cfg, provider, task):
                continue
        except Exception:
            continue
        # Quota maths: candidate values override the caller's global ones;
        # malformed numbers make the candidate ineligible, never a crash.
        cost = _finite_number(cand.get("quota_cost", quota_cost))
        remaining_raw = cand.get("quota_remaining", quota_remaining)
        remaining = None if remaining_raw is None else _finite_number(remaining_raw)
        if cost is None or cost <= 0 or (remaining_raw is not None
                                         and (remaining is None or remaining < 0)):
            continue
        cand_quality = cand.get("quality")
        if cand_quality is not None:
            cand_quality = _finite_number(cand_quality)
            if cand_quality is None or not 0.0 <= cand_quality <= 1.0:
                continue
        max_fraction = _MAX_QUOTA_FRACTION[risk]
        if remaining is None:
            # Unknown quota cannot justify optional low-risk spend; for
            # required verification the router's own quota gates still apply
            # when the caller sends, so the plan may proceed flagged.
            worth = risk != "low"
            fraction = None
        else:
            fraction = cost / remaining if remaining > 0 else math.inf
            worth = remaining >= cost and fraction <= max_fraction
        if not worth:
            quota_blocked = True
            continue
        ranked.append({
            "provider": provider, "model": model_id, "task": task,
            "local": local, "proven_free": True,
            "independence": "same_provider" if producer
                            and producer[0] == provider else "independent",
            "quota": {"cost": cost, "remaining": remaining,
                      "cost_fraction": None if fraction is None
                                        else round(fraction, 6),
                      "max_fraction": max_fraction, "worth_it": True,
                      "quota_unknown": remaining is None},
            "_quality": quality.PRIOR_QUALITY if cand_quality is None
                        else cand_quality,
            "_remaining": -1.0 if remaining is None else remaining,
        })
    ranked.sort(key=lambda v: (v["independence"] != "independent",
                               -v["_quality"], -v["_remaining"],
                               v["provider"], v["model"]))
    for entry in ranked:
        del entry["_quality"], entry["_remaining"]
    return ranked, quota_blocked


def build_verifier_request(body, completion, *, task="second_opinion",
                           private=False):
    """Request body asking a verifier for a structured pass/fail verdict.

    Carries the original ask and the result under review (bounded), no
    tools, temperature 0, and a strict verdict schema. The caller must
    send it only to the plan's chosen verifier through the existing gates;
    for private work that verifier is local-only by construction.
    """
    if task not in ("second_opinion", "review"):
        task = "second_opinion"
    ask = ""
    if isinstance(body, dict) and isinstance(body.get("messages"), list):
        ask = "\n".join(privacy.message_texts(body["messages"]))
    content, calls = _content_text(completion if isinstance(completion, dict) else {})
    result = content or ""
    if calls:
        try:
            rendered = json.dumps(calls, default=str)[:2000]
        except (ValueError, RecursionError):
            rendered = "[unrenderable tool calls]"
        result = (result + "\n[tool calls: " + rendered + "]").strip()
    prompt = (
        "You are verifying another model's result. Judge only whether the "
        "result correctly and completely satisfies the original request. "
        "Reply with only the JSON verdict object.\n\n"
        f"Original request:\n{ask[:_MAX_CONTENT_CHARS]}\n\n"
        f"Result under review:\n{result[:_MAX_CONTENT_CHARS]}"
    )
    metadata = {"task": task}
    if private:
        metadata["private"] = True
    return {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "metadata": metadata,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "verification_verdict",
                            "schema": copy.deepcopy(VERDICT_SCHEMA)},
        },
    }


def plan_verification(body, completion, cfg=None, headers=None, *,
                      risk="medium", attempt=1, max_attempts=3, producer=None,
                      candidates=None, quality_summary=None, quality_store=None,
                      category=None, schema=None, quota_remaining=None,
                      quota_cost=1, min_quality=0.6, allow_unverified=False):
    """Plan verification of one completion. See module docstring.

    Returns a JSON-serialisable dict; ``action`` is one of ``accept``,
    ``verify`` (send ``verifier_request`` to ``verifier``, then call
    :func:`decide_verification` with the verdict), ``retry`` or
    ``escalate``. Never raises on malformed input.
    """
    band = _risk_band(risk)
    plan = {
        "action": "escalate", "verified": False, "verification_level": "none",
        "reasons": [], "risk": band, "risk_score": _RISK_SCORE.get(band),
        "private": False, "local_only": False,
        "structured": {"applicable": False, "ok": False, "error_count": 0,
                       "error_paths": []},
        "quality": _quality_state(None, 0.6),
        "verifier": None,
        "attempt": attempt if isinstance(attempt, int) and not isinstance(attempt, bool) else None,
        "max_attempts": max_attempts if isinstance(max_attempts, int) and not isinstance(max_attempts, bool) else None,
        "unverified_explicit": False,
    }

    def escalate(reason):
        plan["action"] = "escalate"
        plan["reasons"].append(reason)
        return plan

    # --- malformed parameters: fail closed, retrying cannot fix these ---
    min_q = _finite_number(min_quality)
    cost = _finite_number(quota_cost)
    if (band is None or min_q is None or not 0.0 <= min_q <= 1.0
            or cost is None or cost <= 0
            or isinstance(attempt, bool) or not isinstance(attempt, int)
            or isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or attempt < 1 or max_attempts < attempt
            or not isinstance(body, dict) or not isinstance(completion, dict)
            or (schema is not None and not (isinstance(schema, dict) and schema and _schema_sane(schema)))
            or (candidates is not None and not isinstance(candidates, list))
            or (quota_remaining is not None
                and (_finite_number(quota_remaining) is None
                     or _finite_number(quota_remaining) < 0))):
        return escalate("malformed_input")
    producer_pair = _producer_pair(producer)
    if producer_pair == ("", ""):
        return escalate("malformed_producer")

    # --- privacy: tagged or local-only content stays on local verifiers ---
    try:
        private = bool(privacy.tagged_private(body, headers)
                       or privacy.local_only_private(body, cfg or {}))
    except Exception:
        private = True  # privacy check itself failed: assume private
        plan["reasons"].append("privacy_check_failed_assumed_private")
    plan["private"] = plan["local_only"] = private

    # --- deterministic structured/schema checks ---
    fmt = body.get("response_format")
    fmt_type = fmt.get("type") if isinstance(fmt, dict) else None
    content, calls = _content_text(completion)
    # Declared tools alone prove nothing: the structured check only bites
    # when the answer actually carries (validated) tool calls.
    applicable = bool(schema is not None
                      or fmt_type in ("json_object", "json_schema") or calls)
    # A NaN bound inside the request's own schema would be silently ignored
    # by validate_schema; treat such a request as malformed, not verified.
    fmt_schema = None
    if fmt_type == "json_schema" and isinstance(fmt.get("json_schema"), dict):
        fmt_schema = fmt["json_schema"].get("schema")
    if fmt_schema is not None and not _schema_sane(fmt_schema):
        return escalate("malformed_request_schema")
    errors, _normalised = structured.validate_completion(completion, body)
    errors = list(errors)
    if schema is not None and not errors:
        text = (content or "").strip()
        parsed = _UNPARSED
        for candidate in (text, structured.strip_single_fence(content or "")):
            if candidate is None:
                continue
            try:
                parsed = _strict_json(candidate)
                break
            except (ValueError, RecursionError):
                continue
        if parsed is _UNPARSED:
            errors.append("content: not valid JSON")
        else:
            errors.extend(structured.validate_schema(parsed, schema, "content"))
    finish = None
    try:
        finish = completion["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        pass
    if finish == "length":
        errors.append("finish_reason: truncated")
    if not errors and not calls and not (content or "").strip():
        errors.append("content: empty result")
    plan["structured"] = {"applicable": applicable, "ok": not errors,
                          "error_count": len(errors),
                          "error_paths": _error_paths(errors)}
    if errors:
        plan["reasons"].append("structured_check_failed")
        plan["action"] = "retry" if attempt < max_attempts else "escalate"
        if plan["action"] == "escalate":
            plan["reasons"].append("retry_budget_exhausted")
        return plan

    # --- measured quality of the producer (a prior, not proof) ---
    summary = quality_summary
    if summary is None and quality_store is not None and producer_pair:
        cat = quality.normalize_category(category) if category else ""
        if not cat:
            try:
                cat = quality.normalize_category(
                    routing.classify_task(body, headers, cfg or {}))
            except Exception:
                cat = ""
        try:
            summary = quality_store.summary(producer_pair[1], cat) if cat else None
        except Exception:
            summary = {"malformed": True}
    qdetail = _quality_state(summary, min_q)
    plan["quality"] = qdetail
    if qdetail.get("malformed"):
        plan["reasons"].append("quality_malformed_treated_unknown")

    # --- is an independent verifier required, optional, or unnecessary? ---
    quality_state = qdetail["state"]
    forced = quality_state in ("low", "catastrophic") or bool(qdetail.get("malformed"))
    if band in ("high", "critical"):
        need, why = True, f"{band}_risk_requires_verifier"
    elif forced:
        need, why = True, f"quality_{quality_state}_requires_verifier"
    elif band == "medium":
        if applicable and quality_state == "good":
            plan.update(action="accept", verified=True,
                        verification_level="structured+quality")
            plan["reasons"].append("structured_ok_and_quality_good")
            return plan
        need, why = True, "medium_risk_without_structured_quality_evidence"
    else:  # low
        if applicable:
            plan.update(action="accept", verified=True,
                        verification_level="structured")
            plan["reasons"].append("structured_ok_low_risk")
            return plan
        need, why = True, "low_risk_no_deterministic_check"
    plan["reasons"].append(why)

    task = "review" if band in ("high", "critical") \
        or quality_state == "catastrophic" else "second_opinion"
    pool = candidates if candidates is not None else _cfg_candidates(cfg)
    ranked, quota_blocked = _eligible_verifiers(
        cfg, pool, task=task, private=private, producer=producer_pair,
        quota_remaining=quota_remaining, quota_cost=cost, risk=band)
    if not ranked:
        if band == "low" and allow_unverified is True and not private:
            plan.update(action="accept", verified=False,
                        verification_level="unverified_explicit",
                        unverified_explicit=True)
            plan["reasons"].append("unverifiable_accepted_by_explicit_opt_in")
            return plan
        plan["reasons"].append(
            "unverifiable_quota_policy" if quota_blocked
            else "unverifiable_no_eligible_verifier")
        if private:
            plan["reasons"].append("private_local_only")
        return escalate("unverifiable_never_accepted_silently")

    plan["action"] = "verify"
    plan["verifier"] = ranked[0]
    plan["verifier_request"] = build_verifier_request(
        body, completion, task=task, private=private)
    return plan


def decide_verification(body, completion, cfg=None, headers=None, *,
                        verifier_verdict=None, **kwargs):
    """Final accept/retry/escalate, applying a verifier verdict if needed.

    A verdict can never override a structured failure or a malformed plan,
    and a missing/malformed/low-confidence verdict never accepts.
    """
    plan = plan_verification(body, completion, cfg, headers, **kwargs)
    if plan["action"] != "verify":
        return plan
    plan.pop("verifier_request", None)
    verdict = verifier_verdict
    confidence = _finite_number(verdict.get("confidence")) \
        if isinstance(verdict, dict) else None
    name = verdict.get("verdict") if isinstance(verdict, dict) else None
    if (name not in ("pass", "fail", "uncertain") or confidence is None
            or not 0.0 <= confidence <= 1.0):
        plan["action"] = "escalate"
        plan["reasons"].append("verifier_verdict_missing_or_malformed")
        return plan
    plan["verdict"] = {"verdict": name, "confidence": confidence}
    threshold = _MIN_CONFIDENCE[plan["risk"]]
    if plan["quality"]["state"] in ("low", "catastrophic"):
        threshold = min(0.95, threshold + 0.05)
    plan["verdict"]["min_confidence"] = threshold
    if name == "pass" and confidence >= threshold:
        plan.update(action="accept", verified=True,
                    verification_level="independent_verifier")
        plan["reasons"].append("verifier_passed")
    elif name == "pass":
        plan["action"] = "escalate"
        plan["reasons"].append("verifier_pass_below_confidence_threshold")
    elif name == "fail":
        plan["action"] = "retry" if plan["attempt"] < plan["max_attempts"] \
            else "escalate"
        plan["reasons"].append("verifier_failed_result")
    else:  # uncertain
        if plan["risk"] in ("low", "medium") \
                and plan["attempt"] < plan["max_attempts"]:
            plan["action"] = "retry"
        else:
            plan["action"] = "escalate"
        plan["reasons"].append("verifier_uncertain")
    return plan


__all__ = ["plan_verification", "decide_verification",
           "build_verifier_request", "VERDICT_SCHEMA", "RISK_BANDS"]
