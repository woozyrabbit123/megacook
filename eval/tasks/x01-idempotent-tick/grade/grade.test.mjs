// Grade tests for x01-idempotent-tick.
import test from "node:test";
import assert from "node:assert/strict";
import { loadLib } from "../../../lib/load_candidate.mjs";

const lib = await loadLib();

function oneHabit() {
  return lib.addHabit(lib.emptyState(), "Read");
}

test("x01: tick same date twice keeps one entry", () => {
  let s = oneHabit();
  const id = s.habits[0].id;
  s = lib.tick(s, id, "2026-03-02");
  s = lib.tick(s, id, "2026-03-02");
  assert.deepEqual(s.habits[0].ticks, ["2026-03-02"]);
});

test("x01: distinct dates accumulate sorted", () => {
  let s = oneHabit();
  const id = s.habits[0].id;
  s = lib.tick(s, id, "2026-03-03");
  s = lib.tick(s, id, "2026-03-02");
  s = lib.tick(s, id, "2026-03-03");
  assert.deepEqual(s.habits[0].ticks, ["2026-03-02", "2026-03-03"]);
});

test("x01: untick after repeated ticks removes the date completely", () => {
  let s = oneHabit();
  const id = s.habits[0].id;
  s = lib.tick(s, id, "2026-03-02");
  s = lib.tick(s, id, "2026-03-02");
  s = lib.untick(s, id, "2026-03-02");
  assert.deepEqual(s.habits[0].ticks, []);
});

test("x01: serialize after a repeated tick stores the date once", () => {
  let s = oneHabit();
  const id = s.habits[0].id;
  s = lib.tick(s, id, "2026-03-02");
  s = lib.tick(s, id, "2026-03-02");
  const saved = JSON.parse(lib.serialize(s));
  assert.deepEqual(saved.habits[0].ticks, ["2026-03-02"]);
});

test("x01: untick one of several dates leaves the others sorted", () => {
  let s = oneHabit();
  const id = s.habits[0].id;
  s = lib.tick(s, id, "2026-03-03");
  s = lib.tick(s, id, "2026-03-01");
  s = lib.tick(s, id, "2026-03-02");
  s = lib.tick(s, id, "2026-03-02");
  s = lib.untick(s, id, "2026-03-02");
  assert.deepEqual(s.habits[0].ticks, ["2026-03-01", "2026-03-03"]);
});

test("x01: untick a date never ticked leaves ticks intact", () => {
  let s = oneHabit();
  const id = s.habits[0].id;
  s = lib.tick(s, id, "2026-03-02");
  s = lib.tick(s, id, "2026-03-01");
  s = lib.untick(s, id, "2026-03-03");
  assert.deepEqual(s.habits[0].ticks, ["2026-03-01", "2026-03-02"]);
});

test("x01: two habits can tick the same date independently", () => {
  let s = lib.addHabit(lib.emptyState(), "Read");
  s = lib.addHabit(s, "Run");
  const [a, b] = s.habits.map((h) => h.id);
  s = lib.tick(s, a, "2026-03-02");
  s = lib.tick(s, b, "2026-03-02");
  s = lib.tick(s, b, "2026-03-02");
  assert.deepEqual(s.habits[0].ticks, ["2026-03-02"]);
  assert.deepEqual(s.habits[1].ticks, ["2026-03-02"]);
  s = lib.untick(s, a, "2026-03-02");
  assert.deepEqual(s.habits[0].ticks, []);
  assert.deepEqual(s.habits[1].ticks, ["2026-03-02"]);
});

test("x01: re-tick after untick stores the date once", () => {
  let s = oneHabit();
  const id = s.habits[0].id;
  s = lib.tick(s, id, "2026-03-02");
  s = lib.untick(s, id, "2026-03-02");
  s = lib.tick(s, id, "2026-03-02");
  assert.deepEqual(s.habits[0].ticks, ["2026-03-02"]);
  const saved = JSON.parse(lib.serialize(s));
  assert.deepEqual(saved.habits[0].ticks, ["2026-03-02"]);
});
