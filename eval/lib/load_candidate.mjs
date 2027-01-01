// Shared loader for habit-lib grading tests.
// The candidate's library lives in $EVAL_WORKDIR/src/habits.js; never import it statically
// from a fixed relative path, because the workdir changes every run.
import path from "node:path";
import { pathToFileURL } from "node:url";

export async function loadLib() {
  const wd = process.env.EVAL_WORKDIR;
  if (!wd) throw new Error("EVAL_WORKDIR is not set");
  const url = pathToFileURL(path.join(wd, "src", "habits.js")).href;
  return import(url);
}
