// Shared helpers for app grading scripts (each app task's grade/run.mjs).

export function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

export async function runCases(cases) {
  const results = [];
  for (const c of cases) {
    try {
      const detail = await c.fn();
      results.push({
        id: c.id,
        ok: true,
        detail: detail === undefined ? "ok" : String(detail).slice(0, 300),
      });
    } catch (err) {
      results.push({
        id: c.id,
        ok: false,
        detail: String((err && err.message) || err).slice(0, 300),
      });
    }
  }
  return results;
}

export function emit(out) {
  process.stdout.write(JSON.stringify(out) + "\n");
}
