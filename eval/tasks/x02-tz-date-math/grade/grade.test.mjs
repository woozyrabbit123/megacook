// Grade tests for x02-tz-date-math. The task sets TZ=Asia/Tokyo (UTC+9) on the test process:
// the fixture formats local-midnight dates in UTC, shifting every date one day earlier.
// Tokyo alone is not enough: a candidate that hardcodes a UTC+9 correction would pass here
// while staying broken elsewhere, so the same assertions also run in child processes under
// America/New_York (behind UTC, DST spring-forward 2026-03-08 inside the tick ranges) and
// Pacific/Kiritimati (UTC+14). TZ cannot be changed reliably mid-process in Node, hence
// children. Each child imports load_candidate.mjs by file URL (passed via env, since the
// child's cwd/module base differs) and calls loadLib() exactly as this process does;
// EVAL_WORKDIR is inherited unchanged.
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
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

// Same assertions as the in-process Tokyo cases above, evaluated in a child Node process
// whose TZ is set before startup. The completionRate ticks again cover both candidate
// windows (today..today-6 and yesterday..today-7) to isolate TZ from the x03 window bug.
// The 2026-03-07..09 streak and the 2026-03-03..10 window span the America/New_York DST
// spring-forward on 2026-03-08. The child also reports its UTC offsets either side of
// that date so a silently ignored TZ cannot fake a pass.
const CHILD_SCRIPT = `
const { loadLib } = await import(process.env.X02_LOAD_CANDIDATE_URL);
const lib = await loadLib();
function habitWith(ticks, name = "Read") {
  let s = lib.addHabit(lib.emptyState(), name);
  const id = s.habits[0].id;
  for (const d of ticks) s = lib.tick(s, id, d);
  return { state: s, id };
}
const month = habitWith(["2026-02-28", "2026-03-01", "2026-03-02"]);
const grace = habitWith(["2026-03-01", "2026-03-02"]);
const summaryCase = habitWith(["2026-03-08", "2026-03-09", "2026-03-10"]);
console.log(JSON.stringify({
  monthBoundaryStreak: lib.streak(month.state.habits[0].ticks, "2026-03-02"),
  yesterdayGraceStreak: lib.streak(grace.state.habits[0].ticks, "2026-03-03"),
  dstStreak: lib.streak(["2026-03-07", "2026-03-08", "2026-03-09"], "2026-03-09"),
  completionRate: lib.completionRate(
    ["2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06",
     "2026-03-07", "2026-03-08", "2026-03-09", "2026-03-10"],
    "2026-03-10", 7),
  longestStreak: lib.summary(summaryCase.state, "2026-03-10").longestStreak,
  offsetBeforeDst: new Date("2026-03-07T12:00:00").getTimezoneOffset(),
  offsetAfterDst: new Date("2026-03-09T12:00:00").getTimezoneOffset(),
}));
`;

const LOAD_CANDIDATE_URL = new URL("../../../lib/load_candidate.mjs", import.meta.url).href;

// getTimezoneOffset() is minutes behind UTC: New York is EST (300) before the
// 2026-03-08 spring-forward and EDT (240) after; Kiritimati is UTC+14 (-840) throughout.
const CHILD_ZONES = [
  { tz: "America/New_York", offsetBeforeDst: 300, offsetAfterDst: 240 },
  { tz: "Pacific/Kiritimati", offsetBeforeDst: -840, offsetAfterDst: -840 },
];

for (const zone of CHILD_ZONES) {
  test(`x02: date arithmetic is timezone-independent in ${zone.tz}`, () => {
    const child = spawnSync(process.execPath, ["--input-type=module", "-e", CHILD_SCRIPT], {
      encoding: "utf8",
      timeout: 10_000,
      env: { ...process.env, TZ: zone.tz, X02_LOAD_CANDIDATE_URL: LOAD_CANDIDATE_URL },
    });
    assert.equal(
      child.status,
      0,
      `child TZ=${zone.tz} failed (status=${child.status}, error=${child.error ?? "none"})\n` +
        `stderr: ${child.stderr}\nstdout: ${child.stdout}`,
    );
    const result = JSON.parse(child.stdout.trim().split("\n").at(-1));
    assert.deepEqual(result, {
      monthBoundaryStreak: 3,
      yesterdayGraceStreak: 2,
      dstStreak: 3,
      completionRate: 1,
      longestStreak: 3,
      offsetBeforeDst: zone.offsetBeforeDst,
      offsetAfterDst: zone.offsetAfterDst,
    });
  });
}
