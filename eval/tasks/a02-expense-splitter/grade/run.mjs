// Grading script for a02-expense-splitter. Prints one JSON object on stdout.
import path from "node:path";
import { launchApp, fill, click, count, text, value } from "../../../lib/browser.mjs";
import { staticChecks } from "../../../lib/app_static.mjs";
import { assert, runCases, emit } from "../../../lib/app_grade.mjs";

const TASK = "a02-expense-splitter";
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

async function addPerson(app, name) {
  await fill(app, "person-input", name);
  await click(app, "person-add");
}
async function addExpense(app, desc, amount, payer) {
  await fill(app, "expense-desc", desc);
  await fill(app, "expense-amount", String(amount));
  await app.eval(`(() => {
    const sel = document.querySelector('[data-testid="expense-payer"]');
    if (sel) { sel.value = ${JSON.stringify(payer)}; sel.dispatchEvent(new Event("change", { bubbles: true })); }
    return sel ? sel.value : null;
  })()`);
  await click(app, "expense-add");
}
async function balanceTexts(app) {
  const n = await count(app, "balance-row");
  const texts = [];
  for (let i = 0; i < n; i += 1) texts.push(await text(app, "balance-row", i));
  return texts;
}

let app = null;
try {
  app = await launchApp(workdir, { artifactsDir, taskId: TASK });
  await app.setViewport(1280, 800);
  await app.goto("");

  out.tests = await runCases([
    {
      id: `${TASK}-expense-needs-a-person`,
      fn: async () => {
        await fill(app, "expense-desc", "Ghost lunch");
        await fill(app, "expense-amount", "10");
        await click(app, "expense-add");
        assert((await count(app, "expense-row")) === 0, "expense accepted with no people in the group");
      },
    },
    {
      id: `${TASK}-add-people-populates-payer`,
      fn: async () => {
        await addPerson(app, "Ana");
        await addPerson(app, "Ben");
        await addPerson(app, "Cara");
        const opts = await app.eval(
          `Array.from(document.querySelectorAll('[data-testid="expense-payer"] option')).map(o => ({v: o.value, t: o.textContent.trim()}))`,
        );
        const names = opts.map((o) => o.t);
        assert(names.length === 3, `payer options: ${JSON.stringify(names)}`);
        assert(["Ana", "Ben", "Cara"].every((n) => names.includes(n)), `missing payer option: ${JSON.stringify(names)}`);
      },
    },
    {
      id: `${TASK}-rejects-blank-and-duplicate-people`,
      fn: async () => {
        await addPerson(app, "");
        await addPerson(app, "   ");
        await addPerson(app, "Ana");
        assert((await count(app, "person-row")) === 3, "blank or duplicate person was accepted");
        const opts = await app.eval(
          `Array.from(document.querySelectorAll('[data-testid="expense-payer"] option')).map(o => o.textContent.trim())`,
        );
        assert(opts.length === 3, `payer options after blank/duplicate attempts: ${JSON.stringify(opts)}`);
        assert(["Ana", "Ben", "Cara"].every((n) => opts.includes(n)), `payer options wrong: ${JSON.stringify(opts)}`);
      },
    },
    {
      id: `${TASK}-first-expense-splits-equally`,
      fn: async () => {
        await addExpense(app, "Dinner", 60, "Ana");
        assert((await count(app, "expense-row")) === 1, "expense-row not added");
        const rows = await balanceTexts(app);
        assert(rows.length === 3, `expected 3 balance rows, got ${JSON.stringify(rows)}`);
        const joined = rows.join(" | ");
        assert(/Ana is owed 40\.00/.test(joined), `Ana balance wrong: ${joined}`);
        assert(/Ben owes 20\.00/.test(joined), `Ben balance wrong: ${joined}`);
        assert(/Cara owes 20\.00/.test(joined), `Cara balance wrong: ${joined}`);
      },
    },
    {
      id: `${TASK}-second-expense-updates-balances`,
      fn: async () => {
        await addExpense(app, "Taxi", 30, "Ben");
        const rows = await balanceTexts(app);
        const joined = rows.join(" | ");
        assert(rows.length === 2, `expected 2 balance rows (Ben settled), got ${JSON.stringify(rows)}`);
        assert(/Ana is owed 30\.00/.test(joined), `Ana balance wrong: ${joined}`);
        assert(/Cara owes 30\.00/.test(joined), `Cara balance wrong: ${joined}`);
        assert(!/Ben/.test(joined), `settled person should be hidden: ${joined}`);
      },
    },
    {
      id: `${TASK}-uneven-expense-rounds-to-cents`,
      fn: async () => {
        await addExpense(app, "Coffee", "10.01", "Cara");
        assert((await count(app, "expense-row")) === 3, "uneven expense-row not added");
        const rows = await balanceTexts(app);
        const joined = rows.join(" | ");
        assert(rows.length === 3, `expected 3 balance rows, got ${JSON.stringify(rows)}`);
        assert(/Ana is owed 26\.66/.test(joined), `Ana balance wrong: ${joined}`);
        assert(/Ben owes 3\.34/.test(joined), `Ben balance wrong: ${joined}`);
        assert(/Cara owes 23\.33/.test(joined), `Cara balance wrong: ${joined}`);
      },
    },
    {
      id: `${TASK}-rejects-bad-expense-input`,
      fn: async () => {
        await addExpense(app, "", 10, "Ana");
        await addExpense(app, "Zero", 0, "Ana");
        await addExpense(app, "Negative", -5, "Ana");
        assert((await count(app, "expense-row")) === 3, "invalid expense was accepted");
      },
    },
    {
      id: `${TASK}-survives-reload`,
      fn: async () => {
        await app.reload();
        assert((await count(app, "expense-row")) === 3, "expenses lost after reload");
        assert((await count(app, "person-row")) === 3, "people lost after reload");
        const rows = await balanceTexts(app);
        const joined = rows.join(" | ");
        assert(rows.length === 3, `expected 3 balance rows after reload, got ${JSON.stringify(rows)}`);
        assert(/Ana is owed 26\.66/.test(joined), `Ana balance wrong after reload: ${joined}`);
        assert(/Ben owes 3\.34/.test(joined), `Ben balance wrong after reload: ${joined}`);
        assert(/Cara owes 23\.33/.test(joined), `Cara balance wrong after reload: ${joined}`);
        assert((await app.eval("localStorage.length")) > 0, "localStorage is empty");
      },
    },
    {
      id: `${TASK}-csv-export-lists-expenses`,
      fn: async () => {
        await click(app, "export-csv");
        const csv = await value(app, "csv-output");
        assert(typeof csv === "string" && csv.trim().length > 0, "csv-output is empty after Export CSV");
        const lines = csv.trim().split(/\r?\n/);
        assert(lines[0] === "description,amount,payer", `CSV header wrong: ${lines[0]}`);
        assert(lines.length === 4, `CSV rows: ${JSON.stringify(lines)}`);
        assert(/^Dinner,(60|60\.00),Ana$/.test(lines[1]), `CSV row 1 wrong: ${lines[1]}`);
        assert(/^Taxi,(30|30\.00),Ben$/.test(lines[2]), `CSV row 2 wrong: ${lines[2]}`);
        assert(/^Coffee,10\.01,Cara$/.test(lines[3]), `CSV row 3 wrong: ${lines[3]}`);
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
