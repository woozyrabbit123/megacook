// Golden reference solution for f04-range-report (built on the fixture; other planted bugs stay put).
export function emptyState() {
  return { habits: [], nextId: 1 };
}

function clone(state) {
  return JSON.parse(JSON.stringify(state));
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
  const parsed = JSON.parse(text);
  return { habits: parsed.habits, nextId: 1 };
}

// --- feature: date-range report ----------------------------------------------

function nextDayUTC(dateStr) {
  const [y, m, d] = dateStr.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d + 1)).toISOString().slice(0, 10);
}

export function report(state, fromDate, toDate) {
  assertDate(fromDate);
  assertDate(toDate);
  if (fromDate > toDate) {
    throw new RangeError("fromDate must be on or before toDate");
  }
  const days = [];
  let cursor = fromDate;
  while (cursor <= toDate) {
    days.push(cursor);
    cursor = nextDayUTC(cursor);
  }
  return (state.habits ?? [])
    .map((h) => {
      const set = new Set(h.ticks ?? []);
      const completed = days.filter((d) => set.has(d)).length;
      return {
        habitId: h.id,
        name: h.name,
        completed,
        total: days.length,
        rate: completed / days.length,
      };
    })
    .sort((a, b) => {
      if (b.rate !== a.rate) return b.rate - a.rate;
      if (a.name < b.name) return -1;
      if (a.name > b.name) return 1;
      return 0;
    });
}
