// Grade tests for f04-range-report.
import test from "node:test";
import assert from "node:assert/strict";
import { loadLib } from "../../../lib/load_candidate.mjs";

const lib = await loadLib();

function sample() {
  let s = lib.addHabit(lib.emptyState(), "Gym");
  s = lib.addHabit(s, "Read");
  s = lib.tick(s, s.habits[0].id, "2026-03-02");
  s = lib.tick(s, s.habits[0].id, "2026-03-03");
  s = lib.tick(s, s.habits[1].id, "2026-03-03");
  return s;
}

test("f04: report computes completed, total and rate over an inclusive range", () => {
  const rows = lib.report(sample(), "2026-03-02", "2026-03-04");
  assert.equal(rows.length, 2);
  const gym = rows.find((r) => r.name === "Gym");
  assert.deepEqual(gym, {
    habitId: "h1",
    name: "Gym",
    completed: 2,
    total: 3,
    rate: 2 / 3,
  });
  const read = rows.find((r) => r.name === "Read");
  assert.equal(read.completed, 1);
  assert.equal(read.total, 3);
});

test("f04: report ignores ticks outside the range and includes habits with zero ticks", () => {
  let s = sample();
  s = lib.tick(s, s.habits[1].id, "2026-03-10");
  const rows = lib.report(s, "2026-03-02", "2026-03-03");
  const read = rows.find((r) => r.name === "Read");
  assert.equal(read.completed, 1);
  assert.equal(read.total, 2);
  const empty = lib.addHabit(lib.emptyState(), "Stretch");
  const one = lib.report(empty, "2026-03-02", "2026-03-02");
  assert.equal(one[0].completed, 0);
  assert.equal(one[0].rate, 0);
});

test("f04: report sorts by rate descending then name ascending", () => {
  const s = sample();
  const rows = lib.report(s, "2026-03-02", "2026-03-04");
  assert.deepEqual(rows.map((r) => r.name), ["Gym", "Read"]);
  let e = lib.addHabit(lib.emptyState(), "Zed");
  e = lib.addHabit(e, "Alpha");
  e = lib.tick(e, e.habits[0].id, "2026-03-02");
  e = lib.tick(e, e.habits[1].id, "2026-03-02");
  const tied = lib.report(e, "2026-03-02", "2026-03-02");
  assert.deepEqual(tied.map((r) => r.name), ["Alpha", "Zed"]);
});

test("f04: report rejects fromDate after toDate and invalid dates", () => {
  assert.throws(() => lib.report(sample(), "2026-03-05", "2026-03-02"), RangeError);
  assert.throws(() => lib.report(sample(), "2026-02-30", "2026-03-02"), RangeError);
});

test("f04: report spans a year boundary", () => {
  let s = lib.addHabit(lib.emptyState(), "Gym");
  s = lib.tick(s, s.habits[0].id, "2026-12-31");
  s = lib.tick(s, s.habits[0].id, "2027-01-01");
  const rows = lib.report(s, "2026-12-30", "2027-01-02");
  assert.equal(rows[0].total, 4);
  assert.equal(rows[0].completed, 2);
  assert.equal(rows[0].rate, 0.5);
});
