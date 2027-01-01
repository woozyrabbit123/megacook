// Grade tests for f01-weekly-schedule.
import test from "node:test";
import assert from "node:assert/strict";
import { loadLib } from "../../../lib/load_candidate.mjs";

const lib = await loadLib();

function twoHabits() {
  let s = lib.addHabit(lib.emptyState(), "Gym");
  s = lib.addHabit(s, "Read");
  return s;
}

test("f01: setSchedule stores a deduped sorted weekday list without mutating the input", () => {
  const s = twoHabits();
  const [gym] = s.habits;
  const next = lib.setSchedule(s, gym.id, [3, 1, 3, 5]);
  assert.deepEqual(next.habits[0].schedule, [1, 3, 5]);
  assert.equal(s.habits[0].schedule, undefined);
});

test("f01: setSchedule rejects invalid weekdays", () => {
  const s = twoHabits();
  const id = s.habits[0].id;
  assert.throws(() => lib.setSchedule(s, id, [7]), RangeError);
  assert.throws(() => lib.setSchedule(s, id, [-1]), RangeError);
  assert.throws(() => lib.setSchedule(s, id, [1.5]), RangeError);
  assert.throws(() => lib.setSchedule(s, id, "mon"), RangeError);
  assert.throws(() => lib.setSchedule(s, "nope", [1]), RangeError);
});

test("f01: dueOn returns ids of habits scheduled for that weekday", () => {
  let s = twoHabits();
  const [gym, read] = s.habits;
  s = lib.setSchedule(s, gym.id, [1, 3]); // Monday, Wednesday
  s = lib.setSchedule(s, read.id, [0]); // Sunday only
  assert.deepEqual(lib.dueOn(s, "2026-03-02"), [gym.id]); // Monday
  assert.deepEqual(lib.dueOn(s, "2026-03-01"), [read.id]); // Sunday
  assert.deepEqual(lib.dueOn(s, "2026-03-04"), [gym.id]); // Wednesday
  assert.deepEqual(lib.dueOn(s, "2026-03-05"), []); // Thursday: neither is scheduled
});

test("f01: dueOn includes habits with no schedule every day", () => {
  let s = twoHabits();
  const [gym] = s.habits;
  s = lib.setSchedule(s, gym.id, [1]);
  const due = lib.dueOn(s, "2026-03-07"); // Saturday
  assert.deepEqual(due, [s.habits[1].id]);
});

test("f01: dueOn rejects an invalid date", () => {
  assert.throws(() => lib.dueOn(twoHabits(), "2026-02-30"), RangeError);
});
