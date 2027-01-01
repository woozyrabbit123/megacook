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

test("f01: dueOn returns multiple due habits in state order, not id order", () => {
  let s = lib.addHabit(lib.emptyState(), "Gym");
  s = lib.addHabit(s, "Read");
  s = lib.addHabit(s, "Swim");
  s = lib.addHabit(s, "Yoga");
  const [gym, read, swim, yoga] = s.habits;
  s = lib.setSchedule(s, gym.id, [1]); // Monday
  s = lib.setSchedule(s, read.id, [1]); // Monday
  s = lib.setSchedule(s, swim.id, [1]); // Monday
  s = lib.setSchedule(s, yoga.id, [2]); // Tuesday only: filtered out below
  // State order (the habits array order, e.g. after a deserialize) is
  // read, yoga, swim, gym — neither ascending nor descending id order,
  // so a candidate that sorts or reverses the due ids fails here.
  const byId = new Map(s.habits.map((h) => [h.id, h]));
  const reordered = {
    ...s,
    habits: [read, yoga, swim, gym].map((h) => byId.get(h.id)),
  };
  assert.deepEqual(lib.dueOn(reordered, "2026-03-02"), [read.id, swim.id, gym.id]); // Monday
  assert.deepEqual(lib.dueOn(reordered, "2026-03-03"), [yoga.id]); // Tuesday
});

test("f01: an empty schedule is scheduled on no days, unlike no schedule", () => {
  let s = lib.addHabit(lib.emptyState(), "Gym");
  s = lib.addHabit(s, "Read");
  s = lib.addHabit(s, "Swim");
  const [gym, read, swim] = s.habits;
  s = lib.setSchedule(s, swim.id, [1]); // Monday only
  // Read stays unscheduled (due every day); Gym gets an explicit empty
  // schedule (due no day). Clearing a previously set schedule to []
  // must behave the same.
  const cleared = lib.setSchedule(lib.setSchedule(s, gym.id, [1]), gym.id, []);
  assert.deepEqual(cleared.habits[0].schedule, []);
  assert.equal(s.habits[0].schedule, undefined); // input not mutated
  // 2026-03-01 is a Sunday; walk the whole week Sun..Sat.
  const week = [
    "2026-03-01",
    "2026-03-02",
    "2026-03-03",
    "2026-03-04",
    "2026-03-05",
    "2026-03-06",
    "2026-03-07",
  ];
  for (const date of week) {
    const expected = date === "2026-03-02" ? [read.id, swim.id] : [read.id];
    assert.deepEqual(lib.dueOn(cleared, date), expected, `dueOn(${date})`);
  }
});

test("f01: dueOn rejects an invalid date", () => {
  const s = twoHabits();
  assert.throws(() => lib.dueOn(s, "2026-02-30"), RangeError);
  assert.throws(() => lib.dueOn(s, "2026-3-2"), RangeError);
  assert.throws(() => lib.dueOn(s, ""), RangeError);
  assert.throws(() => lib.dueOn(s, null), RangeError);
  assert.throws(() => lib.dueOn(s, undefined), RangeError);
  assert.throws(() => lib.dueOn(s, 20260302), RangeError);
  assert.throws(() => lib.dueOn(s, {}), RangeError);
});
