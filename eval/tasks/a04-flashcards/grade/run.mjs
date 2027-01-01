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
// --- exact field matching ---
const trimmed = (s) => String(s ?? "").trim();
// Substring checks pass wrong content ("14" contains "4", "12+2"
// contains "2+2"), so quiz fields must match exactly once an optional
// label ("Answer: 4") is stripped, and card-list entries must contain
// the front/back as standalone tokens, not embedded in a larger one.
function escapeRegExp(s) {
  return String(s).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
function hasToken(text, value) {
  const re = new RegExp(`(?<![0-9A-Za-z])${escapeRegExp(value)}(?![0-9A-Za-z])`);
  return re.test(String(text ?? ""));
}
function fieldEquals(text, value) {
  const stripped = trimmed(text)
    .replace(/^(?:question|answer|front|back|q|a)\s*[:\-–—]\s*/i, "")
    .replace(/[.!?]+$/, "")
    .trim();
  return stripped === value;
}
// --- end exact field matching ---

let app = null;
try {
  app = await launchApp(workdir, { artifactsDir, taskId: TASK });
  await app.setViewport(1280, 800);
  await app.goto("");

  out.tests = await runCases([
    {
      id: `${TASK}-quiz-start-empty-deck`,
      fn: async () => {
        // Before any card exists, starting a quiz must not crash or
        // invent a question/score. The spec is silent on the score
        // here, so blank and "0 / 0" are both accepted.
        const before = app.consoleErrors.length;
        await click(app, "quiz-start");
        const errs = app.consoleErrors.slice(before);
        assert(errs.length === 0, `console errors on empty-deck quiz-start: ${errs.join(" | ")}`);
        const q = trimmed(await text(app, "quiz-question"));
        assert(q === "", `question shown for an empty deck: ${q}`);
        const a = trimmed(await text(app, "quiz-answer"));
        assert(a === "", `answer shown for an empty deck: ${a}`);
        const score = trimmed(await text(app, "quiz-score"));
        assert(score === "" || /^0\s*\/\s*0$/.test(score), `bogus empty-deck score: "${score}"`);
      },
    },
    {
      id: `${TASK}-add-cards-shows-list`,
      fn: async () => {
        await addCard(app, "2+2", "4");
        await addCard(app, "3*3", "9");
        assert((await count(app, "card-item")) === 2, "expected 2 card-items");
        // Per-item pairing: a swapped or duplicated card cannot
        // satisfy both asserts, and "14" does not count as back "4".
        const first = await text(app, "card-item", 0);
        const second = await text(app, "card-item", 1);
        assert(hasToken(first, "2+2") && hasToken(first, "4"), `first card wrong in list: ${first}`);
        assert(hasToken(second, "3*3") && hasToken(second, "9"), `second card wrong in list: ${second}`);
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
        assert(fieldEquals(await text(app, "quiz-question"), "2+2"), `first question wrong: ${await text(app, "quiz-question")}`);
        assert(trimmed(await text(app, "quiz-answer")) === "", `answer shown before reveal: ${await text(app, "quiz-answer")}`);
        await click(app, "quiz-reveal");
        assert(fieldEquals(await text(app, "quiz-answer"), "4"), `answer not revealed: ${await text(app, "quiz-answer")}`);
      },
    },
    {
      id: `${TASK}-grading-advances-and-scores`,
      fn: async () => {
        await click(app, "quiz-right");
        assert(fieldEquals(await text(app, "quiz-question"), "3*3"), `second question wrong: ${await text(app, "quiz-question")}`);
        assert(trimmed(await text(app, "quiz-answer")) === "", `answer not hidden for the next card: ${await text(app, "quiz-answer")}`);
        await click(app, "quiz-reveal");
        assert(fieldEquals(await text(app, "quiz-answer"), "9"), `second answer not revealed: ${await text(app, "quiz-answer")}`);
        await click(app, "quiz-wrong");
        const score = trimmed(await text(app, "quiz-score"));
        assert(/^1\s*\/\s*2$/.test(score), `final score was "${score}", want "1 / 2"`);
      },
    },
    {
      id: `${TASK}-grading-after-finish-is-ignored`,
      fn: async () => {
        // The quiz is finished; extra grade clicks must not move the
        // final score in either direction.
        await click(app, "quiz-right");
        let score = trimmed(await text(app, "quiz-score"));
        assert(/^1\s*\/\s*2$/.test(score), `score moved after finish + quiz-right: "${score}", want "1 / 2"`);
        await click(app, "quiz-wrong");
        score = trimmed(await text(app, "quiz-score"));
        assert(/^1\s*\/\s*2$/.test(score), `score moved after finish + quiz-wrong: "${score}", want "1 / 2"`);
      },
    },
    {
      id: `${TASK}-quiz-restart-resets-score`,
      fn: async () => {
        // A second quiz-start must reset index and score: first card
        // again, answer hidden, and grading both wrong ends at 0 / 2
        // (a stale score would carry the earlier point over).
        await click(app, "quiz-start");
        assert(fieldEquals(await text(app, "quiz-question"), "2+2"), `restart did not return to first card: ${await text(app, "quiz-question")}`);
        assert(trimmed(await text(app, "quiz-answer")) === "", `answer shown at restart: ${await text(app, "quiz-answer")}`);
        await click(app, "quiz-reveal");
        assert(fieldEquals(await text(app, "quiz-answer"), "4"), `restart answer not revealed: ${await text(app, "quiz-answer")}`);
        await click(app, "quiz-wrong");
        assert(fieldEquals(await text(app, "quiz-question"), "3*3"), `restart second question wrong: ${await text(app, "quiz-question")}`);
        assert(trimmed(await text(app, "quiz-answer")) === "", `answer not hidden on restart second card: ${await text(app, "quiz-answer")}`);
        await click(app, "quiz-reveal");
        assert(fieldEquals(await text(app, "quiz-answer"), "9"), `restart second answer not revealed: ${await text(app, "quiz-answer")}`);
        await click(app, "quiz-wrong");
        const score = trimmed(await text(app, "quiz-score"));
        assert(/^0\s*\/\s*2$/.test(score), `restart final score was "${score}", want "0 / 2"`);
      },
    },
    {
      id: `${TASK}-survives-reload`,
      fn: async () => {
        await app.reload();
        assert((await count(app, "card-item")) === 2, "cards lost after reload");
        const first = await text(app, "card-item", 0);
        const second = await text(app, "card-item", 1);
        assert(hasToken(first, "2+2") && hasToken(first, "4"), `first card content lost after reload: ${first}`);
        assert(hasToken(second, "3*3") && hasToken(second, "9"), `second card content lost after reload: ${second}`);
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
