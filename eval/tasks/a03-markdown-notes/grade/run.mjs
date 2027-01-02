// Grading script for a03-markdown-notes. Prints one JSON object on stdout.
import path from "node:path";
import { launchApp, fill, click, count, text, html, value } from "../../../lib/browser.mjs";
import { staticChecks } from "../../../lib/app_static.mjs";
import { assert, runCases, emit } from "../../../lib/app_grade.mjs";

const TASK = "a03-markdown-notes";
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

const BODY_ONE = "# Hello\n\nThis is **bold**\n\n- one\n- two";

// Spec: other non-blank lines as <p>, consecutive `- item` lines as
// <ul><li>, "with HTML escaped". The payload is inert (it only sets a
// window flag) but a candidate that injects the raw body via innerHTML
// would create live img/script/b elements and run the onerror handler.
const BODY_HOSTILE = [
  "Plain <b>raw</b> & simple",
  '<img src=x onerror="window.__a03Pwned=1">',
  "<script>window.__a03Pwned=2</script>",
  "- alpha",
  "- beta",
].join("\n");

let app = null;
try {
  app = await launchApp(workdir, { artifactsDir, taskId: TASK });
  await app.setViewport(1280, 800);
  await app.goto("");

  out.tests = await runCases([
    {
      id: `${TASK}-preview-renders-markdown-live`,
      fn: async () => {
        await fill(app, "note-body", BODY_ONE);
        const h = await html(app, "preview");
        assert(h !== null, "preview element missing");
        assert(/<h1[^>]*>.*Hello.*<\/h1>/is.test(h), `heading not rendered: ${h}`);
        assert(/<strong>bold<\/strong>/.test(h), `bold not rendered: ${h}`);
        assert((h.match(/<li>/gi) || []).length >= 2, `list items not rendered: ${h}`);
      },
    },
    {
      id: `${TASK}-preview-escapes-html-and-wraps-p-ul`,
      fn: async () => {
        try {
          await fill(app, "note-body", BODY_HOSTILE);
          const h = await html(app, "preview");
          assert(h !== null, "preview element missing");
          // User HTML is escaped, not stripped and not live.
          assert(h.includes("&lt;img"), `img tag not escaped in preview: ${h}`);
          assert(h.includes("&lt;b&gt;raw&lt;/b&gt;"), `raw <b> not escaped in preview: ${h}`);
          assert(h.includes("&lt;script&gt;"), `script tag not escaped in preview: ${h}`);
          assert(h.includes("&amp;"), `ampersand not escaped in preview: ${h}`);
          const live = await app.eval(`(() => {
            const p = document.querySelector('[data-testid="preview"]');
            if (!p) return null;
            return {
              img: p.querySelectorAll("img").length,
              script: p.querySelectorAll("script").length,
              b: p.querySelectorAll("b").length,
              pText: Array.from(p.querySelectorAll("p")).map((el) => el.textContent),
              ulItems: Array.from(p.querySelectorAll("ul > li")).map((el) => el.textContent.trim()),
            };
          })()`);
          assert(live !== null, "preview element missing");
          assert(
            live.img === 0 && live.script === 0 && live.b === 0,
            `live HTML injected into preview: ${JSON.stringify(live)}`,
          );
          assert(
            live.pText.some((t) => t.includes("Plain <b>raw</b> & simple")),
            `plain line not rendered as <p>: ${h}`,
          );
          assert(
            live.ulItems.length >= 2 && live.ulItems[0] === "alpha" && live.ulItems[1] === "beta",
            `list items not inside <ul>: ${h}`,
          );
          const pwned = await app.eval(
            "new Promise((r) => setTimeout(() => r(window.__a03Pwned || 0), 200))",
          );
          assert(pwned === 0, "injected onerror handler executed in preview");
        } finally {
          // Restore the editor state the save/select cases depend on, even
          // when this case fails, so a bad candidate fails only this case.
          await fill(app, "note-body", BODY_ONE).catch(() => {});
        }
      },
    },
    {
      id: `${TASK}-save-note-shows-item-with-tags`,
      fn: async () => {
        await fill(app, "note-title", "Groceries");
        await fill(app, "note-tags", "home, errands, HOME");
        await click(app, "note-save");
        assert((await count(app, "note-item")) === 1, "note-item not added");
        const t = await text(app, "note-item", 0);
        assert(t.includes("Groceries"), `title missing from note-item: ${t}`);
        assert((t.match(/#home\b/g) || []).length === 1, `tags not normalised/deduped: ${t}`);
        assert(t.includes("#errands"), `second tag missing: ${t}`);
      },
    },
    {
      id: `${TASK}-second-note-and-selecting-a-note`,
      fn: async () => {
        await fill(app, "note-title", "Ideas");
        await fill(app, "note-tags", "work");
        await fill(app, "note-body", "# Idea");
        await click(app, "note-save");
        assert((await count(app, "note-item")) === 2, "second note not added");
        // Clicking the first note loads it into the editor and preview.
        const clicked = await app.eval(`(() => {
          const items = Array.from(document.querySelectorAll('[data-testid="note-item"]'));
          const target = items.find(el => el.innerText.includes("Groceries")) || items[0];
          if (!target) return false;
          target.click();
          return true;
        })()`);
        assert(clicked, "could not click a note-item");
        assert((await value(app, "note-title")) === "Groceries", "note-title not loaded on select");
        assert((await value(app, "note-body")) === BODY_ONE, "note-body not loaded on select");
        const h = await html(app, "preview");
        assert(/<h1[^>]*>.*Hello.*<\/h1>/is.test(h), `preview not refreshed on select: ${h}`);
      },
    },
    {
      id: `${TASK}-search-filters-notes`,
      fn: async () => {
        await fill(app, "search", "idea");
        assert((await count(app, "note-item")) === 1, "title search should match 1 note");
        await fill(app, "search", "errands");
        assert((await count(app, "note-item")) === 1, "tag search should match 1 note");
        await fill(app, "search", "bold");
        assert((await count(app, "note-item")) === 1, "body search should match 1 note");
        await fill(app, "search", "zzzznotfound");
        assert((await count(app, "note-item")) === 0, "non-matching search should show 0 notes");
        await fill(app, "search", "");
        assert((await count(app, "note-item")) === 2, "clearing search should show all notes");
      },
    },
    {
      id: `${TASK}-blank-title-rejected`,
      fn: async () => {
        await fill(app, "note-title", "   ");
        await click(app, "note-save");
        assert((await count(app, "note-item")) === 2, "blank title should not add a note");
      },
    },
    {
      id: `${TASK}-survives-reload`,
      fn: async () => {
        await app.reload();
        assert((await count(app, "note-item")) === 2, "notes lost after reload");
        const all = (await text(app, "note-item", 0)) + " " + (await text(app, "note-item", 1));
        assert(all.includes("Groceries") && all.includes("Ideas"), `note titles lost after reload: ${all}`);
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
