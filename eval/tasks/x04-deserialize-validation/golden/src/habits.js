// Golden reference solution for x04-deserialize-validation.
// Same as the fixture, plus InvalidStateError validation and a preserved nextId counter.
export function emptyState() {
  return { habits: [], nextId: 1 };
}

function clone(state) {
  return JSON.parse(JSON.stringify(state));
}

export class InvalidStateError extends Error {
  constructor(message) {
    super(message);
    this.name = "InvalidStateError";
  }
}

export function isValidDateString(s) {
  if (typeof s !== "string") return false;
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
  if (!m) return false;
  const y = Number(m[1]);
  const mo = Number(m[2]);
  const d = Number(m[3]);
  const dt = new Date(Date.UTC(y, mo - 1, d));
  return dt.getUTCFullYear() === y && dt.getUTCMonth() === mo - 1 && dt.getUTCDate() === d;
}

function assertDate(dateStr) {
  if (!isValidDateString(dateStr)) {
    throw new RangeError(`invalid date (want YYYY-MM-DD): ${JSON.stringify(dateStr)}`);
  }
}

function findHabit(state, habitId) {
  const habit = (state.habits ?? []).find((h) => h.id === habitId);
  if (!habit) throw new RangeError(`unknown habit id: ${JSON.stringify(habitId)}`);
  return habit;
}

function dayBefore(dateStr) {
  const [y, m, d] = dateStr.split("-").map(Number);
  const dt = new Date(y, m - 1, d);
  dt.setDate(dt.getDate() - 1);
  return dt.toISOString().slice(0, 10);
}

export function addHabit(state, name) {
  if (typeof name !== "string" || name.trim() === "") {
    throw new RangeError("name must be a non-empty string");
  }
  const next = clone(state);
  const habit = { id: `h${next.nextId}`, name: name.trim(), ticks: [] };
  next.nextId += 1;
  next.habits.push(habit);
  return next;
}

export function tick(state, habitId, dateStr) {
  assertDate(dateStr);
  const next = clone(state);
  const habit = findHabit(next, habitId);
  habit.ticks.push(dateStr);
  habit.ticks.sort();
  return next;
}

export function untick(state, habitId, dateStr) {
  assertDate(dateStr);
  const next = clone(state);
  const habit = findHabit(next, habitId);
  const idx = habit.ticks.indexOf(dateStr);
  if (idx !== -1) habit.ticks.splice(idx, 1);
  return next;
}

export function streak(ticks, today) {
  assertDate(today);
  const set = new Set(ticks);
  let cursor;
  if (set.has(today)) {
    cursor = today;
  } else {
    const y = dayBefore(today);
    if (!set.has(y)) return 0;
    cursor = y;
  }
  let n = 0;
  while (set.has(cursor)) {
    n += 1;
    cursor = dayBefore(cursor);
  }
  return n;
}

export function completionRate(ticks, today, days = 7) {
  assertDate(today);
  if (!Number.isInteger(days) || days < 1) {
    throw new RangeError("days must be a positive integer");
  }
  const set = new Set(ticks);
  let hit = 0;
  let cursor = dayBefore(today);
  for (let i = 0; i < days; i += 1) {
    if (set.has(cursor)) hit += 1;
    cursor = dayBefore(cursor);
  }
  return hit / days;
}

export function summary(state, today) {
  assertDate(today);
  const habits = state.habits ?? [];
  return {
    total: habits.length,
    doneToday: habits.filter((h) => (h.ticks ?? []).includes(today)).length,
    longestStreak: habits.reduce((max, h) => Math.max(max, streak(h.ticks ?? [], today)), 0),
  };
}

export function serialize(state) {
  return JSON.stringify({ habits: state.habits, nextId: state.nextId });
}

export function deserialize(text) {
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new InvalidStateError("state is not valid JSON");
  }
  if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.habits)) {
    throw new InvalidStateError("state must be an object with a habits array");
  }
  const seen = new Set();
  const habits = parsed.habits.map((h) => {
    if (
      !h ||
      typeof h !== "object" ||
      typeof h.id !== "string" ||
      h.id === "" ||
      typeof h.name !== "string" ||
      !Array.isArray(h.ticks) ||
      h.ticks.some((d) => !isValidDateString(d))
    ) {
      throw new InvalidStateError("invalid habit entry");
    }
    if (seen.has(h.id)) throw new InvalidStateError(`duplicate habit id: ${h.id}`);
    seen.add(h.id);
    return { id: h.id, name: h.name, ticks: [...new Set(h.ticks)].sort() };
  });
  if (!Number.isInteger(parsed.nextId) || parsed.nextId < 1) {
    throw new InvalidStateError("nextId must be a positive integer");
  }
  return { habits, nextId: parsed.nextId };
}
