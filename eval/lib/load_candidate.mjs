// Shared loader for habit-lib grading tests.
// The candidate's library lives in $EVAL_WORKDIR/src/habits.js; never import it statically
// from a fixed relative path, because the workdir changes every run.
//
// Fail closed on symlink escapes: a candidate whose src/habits.js (or src/
// itself) is a symlink to the golden solution or any other host JS file must
// be rejected before import, so code outside the workdir never executes in
// the grader. This does not sandbox candidate code itself -- importing the
// candidate is by design, and it can still import whatever it can read.
import { realpath, stat } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

// Golden solutions are ~5 KiB; 1 MiB is generous headroom for a candidate
// library while keeping a hostile/huge file out of the grader process.
const MAX_CANDIDATE_BYTES = 1024 * 1024;

export async function loadLib() {
  const wd = process.env.EVAL_WORKDIR;
  if (!wd) throw new Error("EVAL_WORKDIR is not set");
  if (!path.isAbsolute(wd)) {
    throw new Error(`EVAL_WORKDIR must be an absolute path, got: ${wd}`);
  }

  let workdir;
  try {
    workdir = await realpath(wd);
  } catch {
    throw new Error(`EVAL_WORKDIR does not exist or cannot be resolved: ${wd}`);
  }
  const workdirStat = await stat(workdir).catch(() => null);
  if (!workdirStat || !workdirStat.isDirectory()) {
    throw new Error(`EVAL_WORKDIR is not a directory: ${wd}`);
  }

  const candidate = path.join(workdir, "src", "habits.js");
  let resolved;
  try {
    resolved = await realpath(candidate);
  } catch {
    throw new Error(
      `candidate src/habits.js not found under EVAL_WORKDIR: ${wd}`,
    );
  }

  const rel = path.relative(workdir, resolved);
  if (rel === ".." || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel)) {
    throw new Error(
      `candidate src/habits.js escapes EVAL_WORKDIR via symlink: ${wd}`,
    );
  }

  const candidateStat = await stat(resolved).catch(() => null);
  if (!candidateStat || !candidateStat.isFile()) {
    throw new Error(
      `candidate src/habits.js is not a regular file under EVAL_WORKDIR: ${wd}`,
    );
  }
  if (candidateStat.size > MAX_CANDIDATE_BYTES) {
    throw new Error(
      `candidate src/habits.js is too large (${candidateStat.size} bytes, ` +
        `limit ${MAX_CANDIDATE_BYTES}) under EVAL_WORKDIR: ${wd}`,
    );
  }

  // Import the resolved path that was just checked, not the symlink path.
  return import(pathToFileURL(resolved).href);
}
