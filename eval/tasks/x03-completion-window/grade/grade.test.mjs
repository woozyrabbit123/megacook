// Grade tests for x03-completion-window.
import test from "node:test";
import assert from "node:assert/strict";
import { loadLib } from "../../../lib/load_candidate.mjs";

const lib = await loadLib();

test("x03: completionRate counts today in the window", () => {
  assert.equal(lib.completionRate(["2026-03-10"], "2026-03-10", 7), 1 / 7);
});

test("x03: completionRate excludes the day before the window", () => {
  const ticks = ["2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06", "2026-03-07", "2026-03-08", "2026-03-09"];
  assert.equal(lib.completionRate(ticks, "2026-03-10", 7), 6 / 7);
});

test("x03: completionRate for a fully ticked window including today is 1.0", () => {
  const ticks = ["2026-03-04", "2026-03-05", "2026-03-06", "2026-03-07", "2026-03-08", "2026-03-09", "2026-03-10"];
  assert.equal(lib.completionRate(ticks, "2026-03-10"), 1);
});

test("x03: completionRate with days=1 checks only today", () => {
  assert.equal(lib.completionRate(["2026-03-10"], "2026-03-10", 1), 1);
  assert.equal(lib.completionRate(["2026-03-09"], "2026-03-10", 1), 0);
});

test("x03: completionRate counts duplicate ticks on a day once", () => {
  assert.equal(
    lib.completionRate(["2026-03-10", "2026-03-10", "2026-03-10"], "2026-03-10", 7),
    1 / 7,
  );
  const window = ["2026-03-04", "2026-03-05", "2026-03-06", "2026-03-07", "2026-03-08", "2026-03-09", "2026-03-10"];
  const duplicated = window.flatMap((day) => [day, day]);
  assert.equal(lib.completionRate(duplicated, "2026-03-10", 7), 1);
});

test("x03: completionRate ignores future ticks", () => {
  assert.equal(lib.completionRate(["2026-03-11"], "2026-03-10", 7), 0);
  assert.equal(
    lib.completionRate(["2026-03-10", "2026-03-11", "2026-04-09"], "2026-03-10", 1),
    1,
  );
  // Window 2026-02-24..2026-03-02 spans a month boundary; 2026-03-03 is future.
  const ticks = ["2026-02-28", "2026-03-01", "2026-03-02", "2026-03-03"];
  assert.equal(lib.completionRate(ticks, "2026-03-02", 7), 3 / 7);
});
