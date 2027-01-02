// Grade tests for f03-archive-restore.
import test from "node:test";
import assert from "node:assert/strict";
import { loadLib } from "../../../lib/load_candidate.mjs";

const lib = await loadLib();

function twoHabits() {
  let s = lib.addHabit(lib.emptyState(), "Gym");
  s = lib.addHabit(s, "Read");
  return s;
}

test("f03: archiveHabit marks the habit archived and activeHabits excludes it", () => {
  let s = twoHabits();
  const [gym, read] = s.habits;
  s = lib.archiveHabit(s, gym.id);
  assert.equal(s.habits[0].archived, true);
  assert.deepEqual(lib.activeHabits(s), [read.id]);
});

test("f03: restoreHabit brings an archived habit back", () => {
  let s = twoHabits();
  const [gym, read] = s.habits;
  s = lib.archiveHabit(s, gym.id);
  s = lib.restoreHabit(s, gym.id);
  assert.equal(s.habits[0].archived, false);
  assert.deepEqual(lib.activeHabits(s), [gym.id, read.id]);
});

test("f03: summary excludes archived habits from total, doneToday and longestStreak", () => {
  let s = twoHabits();
  const [gym, read] = s.habits;
  // Gym's streak (3) must beat Read's (1): if longestStreak counted
  // archived habits it would be 3, so expecting 1 discriminates.
  s = lib.tick(s, gym.id, "2026-03-08");
  s = lib.tick(s, gym.id, "2026-03-09");
  s = lib.tick(s, gym.id, "2026-03-10");
  s = lib.tick(s, read.id, "2026-03-10");
  s = lib.archiveHabit(s, gym.id);
  const out = lib.summary(s, "2026-03-10");
  assert.equal(out.total, 1);
  assert.equal(out.doneToday, 1);
  assert.equal(out.longestStreak, 1);
});

test("f03: tick on an archived habit throws", () => {
  let s = twoHabits();
  const [gym] = s.habits;
  s = lib.archiveHabit(s, gym.id);
  assert.throws(() => lib.tick(s, gym.id, "2026-03-10"), Error);
});

test("f03: archiving one habit leaves the others tickable and active", () => {
  let s = twoHabits();
  const [gym, read] = s.habits;
  s = lib.archiveHabit(s, gym.id);
  s = lib.tick(s, read.id, "2026-03-10");
  assert.deepEqual(s.habits[1].ticks, ["2026-03-10"]);
  assert.deepEqual(lib.activeHabits(s), [read.id]);
});

test("f03: archiveHabit throws RangeError on an unknown habit id", () => {
  const s = twoHabits();
  assert.throws(() => lib.archiveHabit(s, "nope"), RangeError);
});

test("f03: restoreHabit throws RangeError on an unknown habit id", () => {
  let s = twoHabits();
  const [gym] = s.habits;
  s = lib.archiveHabit(s, gym.id);
  assert.throws(() => lib.restoreHabit(s, "nope"), RangeError);
});
