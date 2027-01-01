// Grading script for a01-habit-tracker. Prints one JSON object on stdout.
import path from "node:path";
import { launchApp, fill, click, count, text } from "../../../lib/browser.mjs";
import { staticChecks } from "../../../lib/app_static.mjs";
import { assert, runCases, emit } from "../../../lib/app_grade.mjs";

const TASK = "a01-habit-tracker";
const workdir = process.argv[2] || process.env.EVAL_WORKDIR;
const artifactsDir = process.env.EVAL_ARTIFACTS ? path.join(process.env.EVAL_ARTIFACTS, TASK) : null;

const out = {
  task_id: TASK,
  checks: staticChecks(workdir, TASK).checks,
  tests: [],
  visual: [],
  artifacts: [],
  console_errors: [],
  grader_error: null,
};

// --- count parsing (pure; extracted by tests/test_a01_grader_validation.py) ---
// The spec only requires the element text to *contain* the number, so
// spec-legal labels like "2 habits, 1 done" or "7-day goal — streak 1"
// must not be read as their first integer (the old intOf false-failed
// those, and false-passed e.g. a total shown as "1 of 2 done" read the
// wrong way round). Accepted formats, in precedence order; anything
// else parses to null and the case fails closed with the raw text:
//   doneOf:   "1 of 2 ...", "1/2", "1 (habit) done|completed|finished",
//             "done (today)[:=] 1", or a lone integer ("1").
//   streakOf: "streak[:=] 1", "1-day streak", "1 day(s)" (no goal/target
//             wording), or a lone integer ("1").
// A multi-integer label with no done/streak wording to anchor on is
// ambiguous and rejected rather than guessed.
function firstInt(re, s) {
  const m = re.exec(s);
  return m ? Number(m[1]) : null;
}

function loneInt(s) {
  const all = s.match(/(?<![\d.])-?\d+(?!\d)(?!\.\d)/g) || [];
  return all.length === 1 ? Number(all[0]) : null;
}

function doneOf(s) {
  const t = String(s ?? "");
  return (
    firstInt(/(?<![\d.])(-?\d+)(?!\d)(?!\.\d)\s*(?:of|\/)\s*-?\d+/i, t) ??
    firstInt(/(?<![\d.])(-?\d+)(?!\d)(?!\.\d)\s*(?:habits?\s+)?(?:done|completed|finished|complete)\b/i, t) ??
    firstInt(/\b(?:done|completed|finished)(?:\s+today)?\s*[:=—]?\s*(?<![\d.])(-?\d+)(?!\d)(?!\.\d)/i, t) ??
    loneInt(t)
  );
}

function streakOf(s) {
  const t = String(s ?? "");
  const anchored =
    firstInt(/\bstreak(?:\s+is)?\s*[:=—]?\s*(?<![\d.])(-?\d+)(?!\d)(?!\.\d)/i, t) ??
    firstInt(/(?<![\d.])(-?\d+)(?!\d)(?!\.\d)\s*-?\s*days?\s+streak\b/i, t) ??
    firstInt(/(?<![\d.])(-?\d+)(?!\d)(?!\.\d)\s+streak\b/i, t);
  if (anchored !== null) return anchored;
  // An unanchored number next to goal/target wording is the goal, not
  // the streak ("7-day goal" alone contains no streak number).
  if (/\b(?:goal|target)\b/i.test(t)) return null;
  const days = firstInt(/(?<![\d.])(-?\d+)(?!\d)(?!\.\d)\s*-?\s*days?\b/i, t);
  if (days !== null) return days;
  return loneInt(t);
}
// --- end count parsing ---

// Inert stored-XSS probe: rendered via innerHTML this creates a live
// <img onerror> (sets the flag on add and on every reload, since the
// name persists in localStorage) plus a <b>bold</b> element; rendered
// as text it shows literally. Spaces keep it wrappable at 390px.
const PAYLOAD = '<img src=x onerror="window.__a01xss=1"> <b>bold</b>';

let app = null;
try {
  app = await launchApp(workdir, { artifactsDir, taskId: TASK });
  await app.setViewport(1280, 800);
  await app.goto("");

  // The payload habit may sort anywhere, so inspect every row: it must
  // show the name literally, create no payload element (an <img> with
  // an onerror handler, or a <b> whose whole text is "bold" — a
  // candidate bolding the whole name stays legal), and never run.
  const assertPayloadRow = async (phase) => {
    await new Promise((r) => setTimeout(r, 300)); // let any onerror fire
    const probe = await app.eval(`(() => {
      const rows = Array.from(document.querySelectorAll('[data-testid="habit-row"]'));
      return {
        rows: rows.length,
        literal: rows.some((r) => (r.innerText ?? r.textContent ?? "").includes(${JSON.stringify(PAYLOAD)})),
        payloadImgs: rows.reduce(
          (n, r) => n + r.querySelectorAll("img[onerror]").length, 0),
        payloadBolds: rows.reduce(
          (n, r) => n + Array.from(r.querySelectorAll("b"))
            .filter((b) => b.textContent === "bold").length, 0),
        flag: window.__a01xss || 0,
      };
    })()`);
    assert(probe.rows === 3, `expected 3 habit-rows ${phase}, got ${probe.rows}`);
    assert(probe.literal, `habit name not shown literally ${phase} (HTML injection?)`);
    assert(probe.payloadImgs === 0, `payload <img onerror> element created ${phase}`);
    assert(probe.payloadBolds === 0, `payload <b>bold</b> element created ${phase}`);
    assert(probe.flag === 0, `payload onerror executed ${phase} (stored XSS)`);
  };

  out.tests = await runCases([
    {
      id: `${TASK}-add-shows-row`,
      fn: async () => {
        await fill(app, "habit-input", "Read");
        await click(app, "habit-add");
        assert((await count(app, "habit-row")) === 1, "expected 1 habit-row after adding");
        assert((await text(app, "habit-row", 0)).includes("Read"), "row does not show the habit name");
      },
    },
    {
      id: `${TASK}-tick-updates-count-and-streak`,
      fn: async () => {
        await click(app, "habit-tick", 0);
        const doneText = await text(app, "done-count");
        const done = doneOf(doneText);
        assert(done === 1, `done-count was ${done} (${JSON.stringify(doneText)}), want 1`);
        const streakText = await text(app, "habit-streak", 0);
        const streak = streakOf(streakText);
        assert(streak === 1, `streak was ${streak} (${JSON.stringify(streakText)}), want 1`);
      },
    },
    {
      id: `${TASK}-tick-toggles-off`,
      fn: async () => {
        await click(app, "habit-tick", 0);
        const doneText = await text(app, "done-count");
        const done = doneOf(doneText);
        assert(done === 0, `done-count was ${done} (${JSON.stringify(doneText)}), want 0 after unticking`);
        const streakText = await text(app, "habit-streak", 0);
        const streak = streakOf(streakText);
        assert(streak === 0, `streak was ${streak} (${JSON.stringify(streakText)}), want 0 after unticking`);
      },
    },
    {
      id: `${TASK}-second-habit-is-independent`,
      fn: async () => {
        await fill(app, "habit-input", "Walk");
        await click(app, "habit-add");
        assert((await count(app, "habit-row")) === 2, "expected 2 habit-rows");
        await click(app, "habit-tick", 1);
        assert(doneOf(await text(app, "done-count")) === 1, "done-count should be 1 after ticking only Walk");
        assert(streakOf(await text(app, "habit-streak", 0)) === 0, "Read streak should stay 0");
        assert(streakOf(await text(app, "habit-streak", 1)) === 1, "Walk streak should be 1");
      },
    },
    {
      id: `${TASK}-blank-name-rejected`,
      fn: async () => {
        await fill(app, "habit-input", "   ");
        await click(app, "habit-add");
        assert((await count(app, "habit-row")) === 2, "blank habit name should not add a row");
      },
    },
    {
      id: `${TASK}-survives-reload`,
      fn: async () => {
        await app.reload();
        assert((await count(app, "habit-row")) === 2, "habits lost after reload");
        const all = (await text(app, "habit-row", 0)) + (await text(app, "habit-row", 1));
        assert(all.includes("Read") && all.includes("Walk"), "habit names lost after reload");
        assert(doneOf(await text(app, "done-count")) === 1, "done-count lost after reload");
        // Streaks must survive too: persisting only a done-flag (streak
        // resets to 0 on reload) used to pass this case unchecked.
        assert(streakOf(await text(app, "habit-streak", 0)) === 0, "Read streak should stay 0 after reload");
        assert(streakOf(await text(app, "habit-streak", 1)) === 1, "Walk streak lost after reload");
        const ls = await app.eval("localStorage.length");
        assert(ls > 0, "localStorage is empty; state is not saved in the browser");
      },
    },
    {
      // Added last so the row-count assertions above stay valid. The
      // name persists, so check again after reload (stored XSS fires
      // on every load, not just on add).
      id: `${TASK}-habit-name-escaped`,
      fn: async () => {
        await fill(app, "habit-input", PAYLOAD);
        await click(app, "habit-add");
        await assertPayloadRow("after adding");
        assert(doneOf(await text(app, "done-count")) === 1, "done-count changed by adding payload habit");
        await app.reload();
        await assertPayloadRow("after reload");
      },
    },
    {
      id: `${TASK}-no-console-errors`,
      fn: async () => {
        assert(app.consoleErrors.length === 0, `console errors: ${app.consoleErrors.join(" | ")}`);
      },
    },
  ]);

  out.visual = await runCases([
    {
      id: `${TASK}-render-desktop`,
      fn: async () => {
        await app.setViewport(1280, 800);
        const before = app.consoleErrors.length;
        await app.goto("");
        const visible = await app.eval("document.body.innerText.trim().length");
        assert(visible > 0, "page renders no visible text");
        const shot = await app.screenshot(`${TASK}-desktop.png`);
        out.artifacts.push(shot);
        const errs = app.consoleErrors.slice(before);
        assert(errs.length === 0, `console errors on fresh load: ${errs.join(" | ")}`);
        return `${visible} visible chars`;
      },
    },
    {
      id: `${TASK}-render-mobile`,
      fn: async () => {
        await app.setViewport(390, 844);
        const before = app.consoleErrors.length;
        await app.goto("");
        const visible = await app.eval("document.body.innerText.trim().length");
        assert(visible > 0, "page renders no visible text on mobile");
        const overflow = await app.eval(
          "document.documentElement.scrollWidth - document.documentElement.clientWidth",
        );
        const shot = await app.screenshot(`${TASK}-mobile.png`);
        out.artifacts.push(shot);
        const errs = app.consoleErrors.slice(before);
        assert(errs.length === 0, `console errors on fresh mobile load: ${errs.join(" | ")}`);
        assert(overflow <= 8, `horizontal overflow ${overflow}px on 390px viewport`);
        return `overflow ${overflow}px`;
      },
    },
  ]);
} catch (err) {
  out.grader_error = String((err && err.stack) || err);
} finally {
  if (app) await app.close();
}

emit(out);
