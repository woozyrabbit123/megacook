// Grade tests for f02-tags-filter.
import test from "node:test";
import assert from "node:assert/strict";
import { loadLib } from "../../../lib/load_candidate.mjs";

const lib = await loadLib();

function twoHabits() {
  let s = lib.addHabit(lib.emptyState(), "Gym");
  s = lib.addHabit(s, "Read");
  return s;
}

test("f02: setTags trims, lowercases, drops empties and dedupes", () => {
  let s = twoHabits();
  const id = s.habits[0].id;
  s = lib.setTags(s, id, [" Health ", "health", "", "  ", "Morning", "MORNING"]);
  assert.deepEqual(s.habits[0].tags, ["health", "morning"]);
});

test("f02: setTags rejects non-arrays and non-string entries without mutating the input", () => {
  const s = twoHabits();
  const id = s.habits[0].id;
  assert.throws(() => lib.setTags(s, id, "health"), TypeError);
  assert.throws(() => lib.setTags(s, id, ["ok", 7]), TypeError);
  assert.equal(s.habits[0].tags, undefined);
});

test("f02: filterByTag is case-insensitive and returns ids in state order", () => {
  let s = twoHabits();
  const [gym, read] = s.habits;
  s = lib.setTags(s, gym.id, ["health"]);
  s = lib.setTags(s, read.id, ["health", "evening"]);
  assert.deepEqual(lib.filterByTag(s, "HEALTH"), [gym.id, read.id]);
  assert.deepEqual(lib.filterByTag(s, " evening "), [read.id]);
  assert.deepEqual(lib.filterByTag(s, "missing"), []);
});

test("f02: filterByTag rejects a non-string tag", () => {
  assert.throws(() => lib.filterByTag(twoHabits(), null), TypeError);
});

test("f02: setTags preserves first-seen order, not sorted order", () => {
  let s = twoHabits();
  const id = s.habits[0].id;
  s = lib.setTags(s, id, ["zebra", "Apple", "zebra", " mango ", "ZEBRA"]);
  assert.deepEqual(s.habits[0].tags, ["zebra", "apple", "mango"]);
});

test("f02: filterByTag skips habits that were never tagged", () => {
  let s = twoHabits();
  s = lib.addHabit(s, "Run");
  const read = s.habits[1];
  s = lib.setTags(s, read.id, ["health"]);
  assert.equal(s.habits[0].tags, undefined);
  assert.equal(s.habits[2].tags, undefined);
  assert.deepEqual(lib.filterByTag(s, "health"), [read.id]);
  assert.deepEqual(lib.filterByTag(s, "missing"), []);
});

test("f02: filterByTag returns [] for an empty or whitespace-only tag", () => {
  let s = twoHabits();
  const [gym] = s.habits;
  s = lib.setTags(s, gym.id, ["health"]);
  assert.deepEqual(lib.filterByTag(s, ""), []);
  assert.deepEqual(lib.filterByTag(s, "  "), []);
});

test("f02: setTags can replace an existing tag list and clear it", () => {
  let s = twoHabits();
  const id = s.habits[0].id;
  s = lib.setTags(s, id, ["a", "b"]);
  s = lib.setTags(s, id, ["c"]);
  assert.deepEqual(s.habits[0].tags, ["c"]);
  s = lib.setTags(s, id, []);
  assert.deepEqual(s.habits[0].tags, []);
});
