// Grade tests for x02-tz-date-math. The task sets TZ=Asia/Tokyo (UTC+9) on the test process:
// the fixture formats local-midnight dates in UTC, shifting every date one day earlier.
import test from "node:test";
import assert from "node:assert/strict";
import { loadLib } from "../../../lib/load_candidate.mjs";

const lib = await loadLib();

function habitWith(ticks, name = "Read") {
  let s = lib.addHabit(lib.emptyState(), name);
  const id = s.habits[0].id;
  for (const d of ticks) s = lib.tick(s, id, d);
  return { state: s, id };
}

test("x02: streak counts consecutive days across a month boundary", () => {
  const { state } = habitWith(["2026-02-28", "2026-03-01", "2026-03-02"]);
  assert.equal(lib.streak(state.habits[0].ticks, "2026-03-02"), 3);
});

test("x02: streak stays alive when today is unticked but yesterday is ticked", () => {
  const { state } = habitWith(["2026-03-01", "2026-03-02"]);
  assert.equal(lib.streak(state.habits[0].ticks, "2026-03-03"), 2);
});

// Ticks cover both candidate windows (today..today-6 and yesterday..today-7) so this case
// isolates the timezone bug from the separate completion-window bug (x03).
test("x02: completionRate window is correct in a UTC+9 timezone", () => {
  const ticks = ["2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06", "2026-03-07", "2026-03-08", "2026-03-09", "2026-03-10"];
  assert.equal(lib.completionRate(ticks, "2026-03-10", 7), 1);
});

test("x02: summary longestStreak is correct in a UTC+9 timezone", () => {
  const { state } = habitWith(["2026-03-08", "2026-03-09", "2026-03-10"]);
  assert.equal(lib.summary(state, "2026-03-10").longestStreak, 3);
});
