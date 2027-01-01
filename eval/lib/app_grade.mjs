// Shared helpers for app grading scripts (each app task's grade/run.mjs).
//
// Hardening: a candidate page must not be able to hang the grader, corrupt
// row matching, or abort the remaining cases. runCases therefore validates
// its input up front (array, non-empty unique string ids, function fns,
// sane timeouts) before any case runs, races each case against a per-case
// timeout, and formats every detail through a total function that cannot
// throw (throwing getters, BigInt, Symbol, circular values). emit() always
// writes exactly one JSON line, sanitising non-serialisable values.

const DEFAULT_TIMEOUT_MS = 60_000;
const MAX_TIMEOUT_MS = 600_000;
const DETAIL_CAP = 300;
const MAX_EMIT_DEPTH = 64;
const MAX_CASES = 10_000;
const MAX_EMIT_ITEMS = 10_000;

// String() that never throws: hostile toString/Symbol.toPrimitive, proxies
// and friends yield the fallback instead of escaping into the grader.
function safeString(value, fallback) {
  try {
    return String(value);
  } catch {
    return fallback;
  }
}

function detailOf(value, fallback) {
  return safeString(value, fallback).slice(0, DETAIL_CAP);
}

// Detail for a thrown value. Mirrors the old String(err.message || err)
// for ordinary errors, but a throwing `message` getter, a BigInt/Symbol
// message, or an unprintable thrown value yields a bounded string row
// instead of aborting every remaining case.
function errorDetail(err) {
  let message;
  try {
    message = err !== null && err !== undefined ? err.message : undefined;
  } catch {
    return "[unprintable error: message getter threw]";
  }
  if (typeof message === "string" && message !== "") {
    return message.slice(0, DETAIL_CAP);
  }
  if (message !== null && message !== undefined && message !== "") {
    return detailOf(message, "[unprintable error]");
  }
  if (err === null || err === undefined || err === "") {
    return detailOf(err, "[unprintable error]") || "[unprintable error]";
  }
  return detailOf(err, "[unprintable error]");
}

export function assert(cond, msg) {
  if (!cond) throw new Error(safeString(msg ?? "", "[unprintable assertion]"));
}

function checkTimeout(value, where) {
  if (
    typeof value !== "number" ||
    !Number.isFinite(value) ||
    value <= 0 ||
    value > MAX_TIMEOUT_MS
  ) {
    throw new TypeError(
      `runCases: ${where} timeoutMs must be a finite number in (0, ${MAX_TIMEOUT_MS}]`,
    );
  }
  return value;
}

// Snapshot and validate every case before any of them runs, so duplicate /
// missing ids or a hostile getter can never produce ambiguous rows or run
// a case and then fail. Reading id/fn/timeoutMs exactly once also means a
// getter cannot change a case between validation and execution.
function validateCases(cases, options) {
  if (!Array.isArray(cases)) {
    throw new TypeError("runCases: cases must be an array");
  }
  let caseCount;
  try {
    caseCount = cases.length;
  } catch {
    throw new TypeError("runCases: cases could not be read");
  }
  if (caseCount > MAX_CASES) {
    throw new TypeError(`runCases: too many cases (${caseCount} > ${MAX_CASES})`);
  }
  let defaultTimeout = DEFAULT_TIMEOUT_MS;
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("runCases: options must be an object");
    }
    let optTimeout;
    try {
      optTimeout = options.timeoutMs;
    } catch {
      throw new TypeError("runCases: options.timeoutMs getter threw");
    }
    if (optTimeout !== undefined) {
      defaultTimeout = checkTimeout(optTimeout, "options");
    }
  }
  const seen = new Set();
  const snapshot = [];
  for (let i = 0; i < caseCount; i++) {
    let id, fn, timeoutMs;
    try {
      const c = cases[i];
      if (c === null || typeof c !== "object" || Array.isArray(c)) {
        throw new TypeError(`runCases: case ${i} must be an object`);
      }
      id = c.id;
      fn = c.fn;
      timeoutMs = c.timeoutMs;
    } catch (err) {
      if (err instanceof TypeError && err.message.startsWith("runCases:")) throw err;
      throw new TypeError(`runCases: case ${i} could not be read`);
    }
    if (typeof id !== "string" || id.trim() === "") {
      throw new TypeError(`runCases: case ${i} id must be a non-empty string`);
    }
    if (seen.has(id)) {
      throw new TypeError(`runCases: duplicate case id ${JSON.stringify(id)}`);
    }
    seen.add(id);
    if (typeof fn !== "function") {
      throw new TypeError(`runCases: case ${JSON.stringify(id)} fn must be a function`);
    }
    snapshot.push({
      id,
      fn,
      timeoutMs:
        timeoutMs === undefined
          ? defaultTimeout
          : checkTimeout(timeoutMs, `case ${JSON.stringify(id)}`),
    });
  }
  return snapshot;
}

export async function runCases(cases, options) {
  const snapshot = validateCases(cases, options);
  const results = [];
  for (const c of snapshot) {
    let timer = null;
    try {
      // Promise.resolve().then(fn) so a synchronous throw / hostile
      // thenable lands in the same catch as an async rejection. The
      // extra catch() keeps a late rejection after a timeout from
      // becoming an unhandled rejection that kills the grader; the
      // timed-out case itself cannot be cancelled, only abandoned.
      const running = Promise.resolve().then(() => c.fn());
      running.catch(() => {});
      const detail = await Promise.race([
        running,
        new Promise((_, reject) => {
          timer = setTimeout(() => {
            const err = new Error(`timeout after ${c.timeoutMs}ms`);
            err.code = "CASE_TIMEOUT";
            reject(err);
          }, c.timeoutMs);
        }),
      ]);
      results.push({
        id: c.id,
        ok: true,
        detail: detail === undefined ? "ok" : detailOf(detail, "[unprintable detail]"),
      });
    } catch (err) {
      results.push({ id: c.id, ok: false, detail: errorDetail(err) });
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  }
  return results;
}

// Deep-sanitise a value into something JSON.stringify cannot choke on:
// BigInt/Symbol become strings, circular references and unreadable
// (throwing-getter / throwing-toJSON) slots become marker strings, and
// depth is bounded. Shared non-circular references are preserved (the
// seen set is path-based). Ordinary grader output passes through
// unchanged, including undefined/function object slots being
// dropped and array slots becoming null, as JSON.stringify would do.
function sanitise(value, depth, seen) {
  if (value === null) return null;
  const type = typeof value;
  if (type === "string" || type === "boolean") return value;
  if (type === "number") return Number.isFinite(value) ? value : null;
  if (type === "bigint") return `${value}n`;
  if (type === "symbol") return safeString(value, "[symbol]");
  if (type === "undefined" || type === "function") return undefined;
  if (depth > MAX_EMIT_DEPTH) return "[too deep]";
  if (seen.has(value)) return "[circular]";
  seen.add(value);
  try {
    let toJSON;
    try {
      toJSON = value.toJSON;
    } catch {
      return "[unreadable]";
    }
    if (typeof toJSON === "function") {
      let converted;
      try {
        converted = toJSON.call(value);
      } catch {
        return "[unreadable]";
      }
      // A toJSON returning itself must not recurse forever.
      if (converted === value) return "[circular]";
      const out = sanitise(converted, depth + 1, seen);
      return out === undefined ? null : out;
    }
    if (Array.isArray(value)) {
      const n = Math.min(value.length, MAX_EMIT_ITEMS);
      const out = new Array(n);
      for (let i = 0; i < n; i++) {
        let item;
        try {
          item = value[i];
        } catch {
          out[i] = "[unreadable]";
          continue;
        }
        const clean = sanitise(item, depth + 1, seen);
        out[i] = clean === undefined ? null : clean;
      }
      if (value.length > n) out.push("[truncated]");
      return out;
    }
    let keys;
    try {
      keys = Object.keys(value);
    } catch {
      return "[unreadable]";
    }
    const out = {};
    for (const key of keys.slice(0, MAX_EMIT_ITEMS)) {
      let item;
      try {
        item = value[key];
      } catch {
        out[key] = "[unreadable]";
        continue;
      }
      const clean = sanitise(item, depth + 1, seen);
      if (clean !== undefined) out[key] = clean;
    }
    return out;
  } finally {
    seen.delete(value);
  }
}

export function emit(out) {
  let line;
  try {
    const clean = sanitise(out, 0, new Set());
    line = JSON.stringify(clean === undefined ? null : clean);
    if (typeof line !== "string") throw new Error("not serialisable");
  } catch {
    line = JSON.stringify({
      grader_error: "emit failed: output was not serialisable",
    });
  }
  process.stdout.write(line + "\n");
}
