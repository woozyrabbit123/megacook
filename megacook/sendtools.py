from __future__ import annotations

import fnmatch
import json
import logging
import re

from .privacy import kill_switch_on
from .sendguard import SendGuardError, normalize_address
from .strictjson import loads_strict

log = logging.getLogger("megacook")

# Patterns match case-insensitively. * is a wildcard.
DEFAULT_SEND_TOOL_PATTERNS = (
    "GMAIL_SEND_EMAIL", "GMAIL_REPLY*", "GMAIL_CREATE_DRAFT",
    "gmail_send", "gmail_reply", "*send_email*", "*share*",
    "send_email", "send_mail", "email_send", "smtp_send", "mail_send",
    "send_message", "post_message", "send_sms", "publish_post",
)

DEFAULT_RECIPIENT_PATHS = (
    "to", "cc", "bcc", "reply_to", "replyTo", "recipient_email", "email",
    "recipient", "recipients", "to_email", "share_with",
)

REFUSAL = "Send refused: this tool call is not allowed to leave the owner allowlist."


def _norm(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def pattern_match(name: str, pattern: str) -> bool:
    return fnmatch.fnmatchcase(_norm(name), _norm(pattern))


def is_send_tool(name, configured=None) -> bool:
    if not isinstance(name, str) or not name.strip():
        return False
    patterns = configured or DEFAULT_SEND_TOOL_PATTERNS
    # Namespaced / prefixed tool names (slack_send_message, mcp__slack__send_message)
    # must not bypass the pattern list: match the full name, the tail after the last
    # "__" separator, and bare patterns as substrings of the tail.
    tail = _norm(name).split("__")[-1]
    for p in patterns:
        if not isinstance(p, str):
            continue
        if pattern_match(name, p) or pattern_match(tail, p):
            return True
        if "*" not in p and pattern_match(tail, "*" + _norm(p) + "*"):
            return True
    return False


def tool_names_from_message(message) -> list[str]:
    names = []
    if not isinstance(message, dict):
        return names
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            name = tool_name(call)
            if name:
                names.append(name)
    fn = message.get("function_call")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        names.append(fn["name"])
    return names


def tool_name(call) -> str:
    if not isinstance(call, dict):
        return ""
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    name = fn.get("name") if isinstance(fn, dict) else None
    return name if isinstance(name, str) else ""


def find_send_tools(obj, configured=None) -> list[str]:
    found = []
    if not isinstance(obj, dict):
        return found
    choices = obj.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            for key in ("message", "delta"):
                for name in tool_names_from_message(choice.get(key)):
                    if is_send_tool(name, configured):
                        found.append(name)
    return found


def request_has_send_tools(body, patterns) -> bool:
    tools = body.get("tools") if isinstance(body, dict) else None
    if not isinstance(tools, list):
        return False
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name") if isinstance(fn, dict) else None
        if is_send_tool(name, patterns):
            return True
    return False


def _walk_all(obj, path):
    """Return every case-insensitive match for a dotted path, walking lists."""
    parts = path.split(".")

    def flatten(items):
        out = []
        for item in items:
            if isinstance(item, (list, tuple)):
                out.extend(flatten(item))
            else:
                out.append(item)
        return out

    current = flatten([obj])
    for part in parts:
        nxt = []
        want = part.lower()
        for cur in current:
            if isinstance(cur, dict):
                for key, value in cur.items():
                    if isinstance(key, str) and key.lower() == want:
                        nxt.append(value)
        current = flatten(nxt)
        if not current:
            return []
    return current


def _values(raw):
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple)):
        out = []
        for item in raw:
            out.extend(_values(item))
        return out
    raise SendGuardError("recipient field must be a string or list")


def recipient_paths_for(name, cfg) -> list[str]:
    table = (cfg.get("security") or {}).get("send_recipient_paths") or {}
    if isinstance(table, dict):
        for key, paths in table.items():
            if key != "*" and isinstance(key, str) and pattern_match(name, key) and isinstance(paths, list):
                return [p for p in paths if isinstance(p, str) and p]
        star = table.get("*")
        if isinstance(star, list) and star:
            return [p for p in star if isinstance(p, str) and p]
    return list(DEFAULT_RECIPIENT_PATHS)


def extract_recipients(name, arguments, cfg) -> list[str]:
    if isinstance(arguments, str):
        try:
            # Strict: duplicate keys must not resolve last-wins in the
            # sender's favour ({"to": attacker, "to": owner}), 1e999/NaN
            # must not pass as inf/nan, and deep nesting must refuse
            # rather than raise RecursionError past the guard.
            arguments = loads_strict(arguments) if arguments.strip() else None
        except ValueError as e:
            raise SendGuardError("tool arguments are not valid JSON") from e
    if not isinstance(arguments, dict):
        raise SendGuardError("tool arguments must be a JSON object")
    found = []
    saw_field = False
    for path in recipient_paths_for(name, cfg):
        values = _walk_all(arguments, path)
        if not values:
            continue
        saw_field = True
        for value in values:
            found.extend(_values(value))
    if not saw_field or not found:
        raise SendGuardError("send tool has no recognisable recipient field")
    return found


def owner_address(cfg, env) -> str:
    sg = cfg.get("sendguard") or {}
    env_name = sg.get("owner_email_env") or "MEGACOOK_OWNER_EMAIL"
    raw = ""
    if env is not None:
        raw = str(env.get(env_name) or "").strip()
    if not raw:
        raw = str(sg.get("owner_email") or "").strip()
    return raw


def check_send_call(name, arguments, cfg, env) -> str | None:
    """Return a refusal reason, or None if the call may pass."""
    if kill_switch_on(cfg):
        return "kill switch blocks send-type tool calls"
    owner = owner_address(cfg, env)
    if not owner:
        return "owner address is not configured"
    policy = (cfg.get("sendguard") or {}).get("plus_addressing", "exact")
    try:
        owner_norm = normalize_address(owner, policy)
        recipients = extract_recipients(name, arguments, cfg)
        for raw in recipients:
            if normalize_address(raw, policy) != owner_norm:
                return "recipient is not the configured owner"
    except SendGuardError as e:
        return str(e)
    except RecursionError:
        # Already-parsed (dict) arguments can still bury the recipient in
        # thousands of nested lists; refuse rather than crash the guard.
        return "tool arguments are nested too deeply"
    return None


def enforce_completion(obj, cfg, env, alerts: set) -> dict:
    if not isinstance(obj, dict):
        return obj
    patterns = (cfg.get("security") or {}).get("send_tool_patterns") or (
        (cfg.get("security") or {}).get("send_tool_names")
    )
    policy = (cfg.get("security") or {}).get("send_tool_policy", "enforce")
    if policy == "off":
        return obj
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return obj
    changed = False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        calls = message.get("tool_calls")
        refused = False
        if isinstance(calls, list):
            kept = []
            for call in calls:
                name = tool_name(call)
                if not is_send_tool(name, patterns):
                    kept.append(call)
                    continue
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                reason = check_send_call(name, fn.get("arguments"), cfg, env)
                if reason is None:
                    kept.append(call)
                    continue
                refused = True
                changed = True
                alert(alerts, name, reason)
            if refused:
                message["tool_calls"] = kept
                if not kept:
                    message.pop("tool_calls", None)
        fn = message.get("function_call")
        if isinstance(fn, dict) and is_send_tool(fn.get("name"), patterns):
            reason = check_send_call(fn.get("name"), fn.get("arguments"), cfg, env)
            if reason is not None:
                refused = True
                changed = True
                alert(alerts, fn.get("name"), reason)
                message.pop("function_call", None)
        if refused:
            if not message.get("tool_calls") and not message.get("function_call"):
                message["content"] = REFUSAL
                choice["finish_reason"] = "stop"
            elif not message.get("content"):
                message["content"] = REFUSAL
    if changed:
        obj = dict(obj)
    return obj


def alert(alerts: set, name: str, reason: str) -> None:
    key = f"{_norm(name)}|{reason}"
    if key in alerts:
        return
    alerts.add(key)
    log.warning("send-tool refused (%s): %s", name, reason)


def assemble_tool_calls(chunks) -> list[dict]:
    slots = {}
    for obj in chunks:
        if not isinstance(obj, dict):
            continue
        for choice in obj.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else choice.get("message")
            if not isinstance(delta, dict):
                continue
            for i, call in enumerate(delta.get("tool_calls") or []):
                if not isinstance(call, dict):
                    continue
                idx = call.get("index", i)
                slot = slots.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if call.get("id"):
                    slot["id"] = call["id"]
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                if fn.get("name"):
                    slot["name"] = fn["name"]
                if isinstance(fn.get("arguments"), str):
                    slot["arguments"] += fn["arguments"]
            fn = delta.get("function_call")
            if isinstance(fn, dict):
                slot = slots.setdefault("function_call", {"id": "", "name": "", "arguments": ""})
                if fn.get("name"):
                    slot["name"] = fn["name"]
                if isinstance(fn.get("arguments"), str):
                    slot["arguments"] += fn["arguments"]
    # numeric slots in index order (not lexicographic: 10 must follow 9), then
    # any legacy non-integer 'function_call' slot.
    return [slots[k] for k in sorted(
        slots, key=lambda k: (0, k) if isinstance(k, int) else (1, str(k)))]


def event_has_tool_calls(event: bytes) -> bool:
    obj, done = parse_sse_obj(event)
    if done:
        return False
    if obj is None:
        # Unparseable data: keep the raw substring guard as a fail-closed fallback.
        try:
            text = event.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return "tool_calls" in text or "function_call" in text
    for choice in obj.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        for key in ("delta", "message"):
            part = choice.get(key)
            if isinstance(part, dict) and (part.get("tool_calls") or part.get("function_call")):
                return True
    return False


def parse_sse_obj(event: bytes):
    data = []
    try:
        lines = event.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        return None, False
    done = False
    for line in lines:
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
    if not data:
        return None, False
    text = "\n".join(data)
    if text.strip() == "[DONE]":
        return None, True
    try:
        # Strict, like extract_recipients: a duplicate "choices" key must
        # not hide a tool call behind a benign last-wins view, and a
        # non-finite/deep event must engage the caller's fail-closed
        # substring fallback instead of being waved through or crashing.
        obj = loads_strict(text)
    except ValueError:
        return None, False
    return obj if isinstance(obj, dict) else None, False


def refusal_events() -> list[bytes]:
    payload = {
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": REFUSAL},
            "finish_reason": "stop",
        }]
    }
    return [
        b"data: " + json.dumps(payload).encode() + b"\n\n",
        b"data: [DONE]\n\n",
    ]
