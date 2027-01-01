// Baseline suite for habit-lib. It must stay green at all times.
import test from "node:test";
import assert from "node:assert/strict";
import {
  emptyState,
  addHabit,
  tick,
  untick,
  streak,
  completionRate,
  summary,
  serialize,
  deserialize,
} from "../src/habits.js";

test("base: addHabit adds a habit with a unique id and trims the name", () => {
  let s = emptyState();
  s = addHabit(s, "  Read  ");
  s = addHabit(s, "Walk");
  assert.equal(s.habits.length, 2);
  assert.equal(s.habits[0].name, "Read");
  assert.equal(s.habits[1].name, "Walk");
  assert.notEqual(s.habits[0].id, s.habits[1].id);
});

test("base: addHabit rejects a blank name", () => {
  assert.throws(() => addHabit(emptyState(), "   "), RangeError);
});

test("base: tick and untick on different dates", () => {
  let s = addHabit(emptyState(), "Read");
  const id = s.habits[0].id;
  s = tick(s, id, "2026-03-02");
  s = tick(s, id, "2026-03-03");
  assert.deepEqual(s.habits[0].ticks, ["2026-03-02", "2026-03-03"]);
  s = untick(s, id, "2026-03-02");
  assert.deepEqual(s.habits[0].ticks, ["2026-03-03"]);
});

test("base: tick rejects an impossible date", () => {
  const s = addHabit(emptyState(), "Read");
  assert.throws(() => tick(s, s.habits[0].id, "2026-02-30"), RangeError);
});

// These two baseline cases are deliberately timezone-agnostic: they must stay green
// in any host TZ so that the planted timezone bug is only exposed by a fix task's grade tests.
test("base: streak is 1 for a single tick today and 0 when nothing is ticked", () => {
  let s = addHabit(emptyState(), "Read");
  const id = s.habits[0].id;
  assert.equal(streak(s.habits[0].ticks, "2026-12-30"), 0);
  s = tick(s, id, "2026-12-30");
  assert.equal(streak(s.habits[0].ticks, "2026-12-30"), 1);
});

test("base: completionRate is a fraction between 0 and 1 and 1.0 when every day is ticked", () => {
  const days = [];
  for (let day = 1; day <= 31; day += 1) days.push(`2026-01-${String(day).padStart(2, "0")}`);
  const rate = completionRate(days, "2026-01-25", 7);
  assert.ok(rate >= 0 && rate <= 1);
  assert.equal(rate, 1);
});

test("base: summary counts habits and ticks for today", () => {
  let s = emptyState();
  s = addHabit(s, "Read");
  s = addHabit(s, "Walk");
  s = tick(s, s.habits[0].id, "2026-12-30");
  const out = summary(s, "2026-12-30");
  assert.equal(out.total, 2);
  assert.equal(out.doneToday, 1);
});

test("base: serialize/deserialize round-trips the habit list", () => {
  let s = addHabit(emptyState(), "Read");
  s = tick(s, s.habits[0].id, "2026-12-30");
  const copy = deserialize(serialize(s));
  assert.deepEqual(copy.habits, s.habits);
});
