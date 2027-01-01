// Grading script for a04-flashcards. Prints one JSON object on stdout.
import path from "node:path";
import { launchApp, fill, click, count, text } from "../../../lib/browser.mjs";
import { staticChecks } from "../../../lib/app_static.mjs";
import { assert, runCases, emit } from "../../../lib/app_grade.mjs";

const TASK = "a04-flashcards";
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

async function addCard(app, front, back) {
  await fill(app, "card-front", front);
  await fill(app, "card-back", back);
  await click(app, "card-add");
}
const trimmed = (s) => String(s ?? "").trim();

let app = null;
try {
  app = await launchApp(workdir, { artifactsDir, taskId: TASK });
  await app.setViewport(1280, 800);
  await app.goto("");

  out.tests = await runCases([
    {
      id: `${TASK}-add-cards-shows-list`,
      fn: async () => {
        await addCard(app, "2+2", "4");
        await addCard(app, "3*3", "9");
        assert((await count(app, "card-item")) === 2, "expected 2 card-items");
        const t = (await text(app, "card-item", 0)) + " | " + (await text(app, "card-item", 1));
        assert(t.includes("2+2") && t.includes("4"), `front/back missing from card list: ${t}`);
        assert(t.includes("3*3") && t.includes("9"), `second card missing from list: ${t}`);
      },
    },
    {
      id: `${TASK}-blank-card-rejected`,
      fn: async () => {
        await addCard(app, "   ", "answer");
        await addCard(app, "question", "   ");
        assert((await count(app, "card-item")) === 2, "blank card was accepted");
      },
    },
    {
      id: `${TASK}-quiz-hides-answer-until-reveal`,
      fn: async () => {
        await click(app, "quiz-start");
        assert(trimmed(await text(app, "quiz-question")).includes("2+2"), `first question wrong: ${await text(app, "quiz-question")}`);
        assert(trimmed(await text(app, "quiz-answer")) === "", `answer shown before reveal: ${await text(app, "quiz-answer")}`);
        await click(app, "quiz-reveal");
        assert(trimmed(await text(app, "quiz-answer")).includes("4"), `answer not revealed: ${await text(app, "quiz-answer")}`);
      },
    },
    {
      id: `${TASK}-grading-advances-and-scores`,
      fn: async () => {
        await click(app, "quiz-right");
        assert(trimmed(await text(app, "quiz-question")).includes("3*3"), `second question wrong: ${await text(app, "quiz-question")}`);
        assert(trimmed(await text(app, "quiz-answer")) === "", `answer not hidden for the next card: ${await text(app, "quiz-answer")}`);
        await click(app, "quiz-reveal");
        assert(trimmed(await text(app, "quiz-answer")).includes("9"), `second answer not revealed: ${await text(app, "quiz-answer")}`);
        await click(app, "quiz-wrong");
        const score = trimmed(await text(app, "quiz-score"));
        assert(/^1\s*\/\s*2$/.test(score), `final score was "${score}", want "1 / 2"`);
      },
    },
    {
      id: `${TASK}-survives-reload`,
      fn: async () => {
        await app.reload();
        assert((await count(app, "card-item")) === 2, "cards lost after reload");
        const t = (await text(app, "card-item", 0)) + " | " + (await text(app, "card-item", 1));
        assert(t.includes("2+2") && t.includes("3*3"), `card content lost after reload: ${t}`);
        assert((await app.eval("localStorage.length")) > 0, "localStorage is empty");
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
