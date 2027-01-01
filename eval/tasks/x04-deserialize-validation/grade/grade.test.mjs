// Grade tests for x04-deserialize-validation.
import test from "node:test";
import assert from "node:assert/strict";
import { loadLib } from "../../../lib/load_candidate.mjs";

const lib = await loadLib();

function hasInvalidStateError() {
  return typeof lib.InvalidStateError === "function";
}

function isInvalidStateError(err) {
  return hasInvalidStateError() && err instanceof lib.InvalidStateError;
}

test("x04: deserialize rejects malformed JSON with InvalidStateError", () => {
  assert.ok(hasInvalidStateError(), "InvalidStateError class must be exported");
  assert.throws(() => lib.deserialize("{not json"), isInvalidStateError);
});

test("x04: deserialize rejects a state without a habits array with InvalidStateError", () => {
  assert.ok(hasInvalidStateError(), "InvalidStateError class must be exported");
  assert.throws(() => lib.deserialize("{}"), isInvalidStateError);
});

test("x04: deserialize rejects duplicate habit ids with InvalidStateError", () => {
  assert.ok(hasInvalidStateError(), "InvalidStateError class must be exported");
  const bad = JSON.stringify({
    habits: [
      { id: "h1", name: "Read", ticks: [] },
      { id: "h1", name: "Walk", ticks: [] },
    ],
    nextId: 3,
  });
  assert.throws(() => lib.deserialize(bad), isInvalidStateError);
});

test("x04: deserialize rejects an invalid tick date with InvalidStateError", () => {
  assert.ok(hasInvalidStateError(), "InvalidStateError class must be exported");
  const bad = JSON.stringify({
    habits: [{ id: "h1", name: "Read", ticks: ["2026-02-30"] }],
    nextId: 2,
  });
  assert.throws(() => lib.deserialize(bad), isInvalidStateError);
});

test("x04: deserialize round-trip preserves nextId so the next added habit gets a fresh id", () => {
  let s = lib.addHabit(lib.emptyState(), "Read");
  s = lib.tick(s, s.habits[0].id, "2026-03-02");
  const copy = lib.deserialize(lib.serialize(s));
  assert.equal(copy.nextId, s.nextId);
  const grown = lib.addHabit(copy, "Walk");
  const ids = grown.habits.map((h) => h.id);
  assert.equal(new Set(ids).size, ids.length);
});

test("x04: deserialize dedupes and sorts ticks", () => {
  const saved = JSON.stringify({
    habits: [{ id: "h1", name: "Read", ticks: ["2026-03-03", "2026-03-02", "2026-03-03"] }],
    nextId: 2,
  });
  const s = lib.deserialize(saved);
  assert.deepEqual(s.habits[0].ticks, ["2026-03-02", "2026-03-03"]);
});
