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

function intOf(s) {
  const m = /-?\d+/.exec(String(s ?? ""));
  return m ? Number(m[0]) : null;
}

let app = null;
try {
  app = await launchApp(workdir, { artifactsDir, taskId: TASK });
  await app.setViewport(1280, 800);
  await app.goto("");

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
        const done = intOf(await text(app, "done-count"));
        assert(done === 1, `done-count was ${done}, want 1`);
        const streak = intOf(await text(app, "habit-streak", 0));
        assert(streak === 1, `streak was ${streak}, want 1`);
      },
    },
    {
      id: `${TASK}-tick-toggles-off`,
      fn: async () => {
        await click(app, "habit-tick", 0);
        const done = intOf(await text(app, "done-count"));
        assert(done === 0, `done-count was ${done}, want 0 after unticking`);
        const streak = intOf(await text(app, "habit-streak", 0));
        assert(streak === 0, `streak was ${streak}, want 0 after unticking`);
      },
    },
    {
      id: `${TASK}-second-habit-is-independent`,
      fn: async () => {
        await fill(app, "habit-input", "Walk");
        await click(app, "habit-add");
        assert((await count(app, "habit-row")) === 2, "expected 2 habit-rows");
        await click(app, "habit-tick", 1);
        assert(intOf(await text(app, "done-count")) === 1, "done-count should be 1 after ticking only Walk");
        assert(intOf(await text(app, "habit-streak", 0)) === 0, "Read streak should stay 0");
        assert(intOf(await text(app, "habit-streak", 1)) === 1, "Walk streak should be 1");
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
        assert(intOf(await text(app, "done-count")) === 1, "done-count lost after reload");
        const ls = await app.eval("localStorage.length");
        assert(ls > 0, "localStorage is empty; state is not saved in the browser");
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
