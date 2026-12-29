#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// The 904: ask a model every play, grade what it said, or prove the board itself.

import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { ask } from "./src/ask.ts";
import { runTests } from "./src/code.ts";
import { gradePlay } from "./src/grade.ts";
import type { Answer, Play, Verdict } from "./src/types.ts";

const USAGE = `node play904.ts check
node play904.ts run   --url http://localhost:8000/v1 --model <name> --out answers.jsonl
                      [--concurrency 4] [--timeout 900] [--key-env MY_KEY] [--facet math] [--limit 20]
                      [--body '{"temperature": 0, "max_tokens": 16384}']
node play904.ts grade answers.jsonl [--out verdicts.jsonl] [--misses]`;

const rowsOf = <T>(file: string | URL): T[] => readFileSync(file, "utf8").split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l) as T);
const plays = rowsOf<Play>(new URL("./plays.jsonl", import.meta.url));

const { values: opt, positionals: [verb, file] } = parseArgs({
  allowPositionals: true,
  options: {
    url: { type: "string" }, model: { type: "string" }, out: { type: "string" }, concurrency: { type: "string", default: "4" },
    timeout: { type: "string", default: "900" }, "key-env": { type: "string" }, facet: { type: "string" },
    limit: { type: "string" }, body: { type: "string", default: "{}" }, misses: { type: "boolean", default: false },
  },
});

const fail = (why: string): never => {
  console.error(why);
  process.exit(1);
};

/** the board proves itself: every reference passes its tests, every broken program handed out fails at least one */
function check(): void {
  const torn = plays.flatMap(({ id, grade }) => {
    if (grade.kind !== "code") return [];
    const passes = (code: string): boolean => {
      const run = runTests(code, grade.entry, grade.tests);
      return run.compiled && run.entryDefined && run.passed === run.total;
    };
    return [...(passes(grade.ref) ? [] : [`${id}: its reference fails`]), ...(grade.given && passes(grade.given) ? [`${id}: its broken code passes`] : [])];
  });
  const golds = plays.filter((p) => p.grade.kind !== "code").map((p) => gradePlay(p, { play_id: p.id, content: p.gold })).filter((v) => !v.pass);
  console.log([...torn, ...golds.map((v) => `${v.id}: its gold is refused (${v.detail})`)].join("\n") || `${plays.length} plays, every gold and reference holds`);
  if (torn.length || golds.length) process.exit(1);
}

async function run(): Promise<void> {
  const { url, model, out } = opt;
  if (!url || !model || !out) return fail(USAGE);
  if (opt["key-env"] && !process.env[opt["key-env"]]) return fail(`${opt["key-env"]} is not set`);
  const seat = { url, model, key: opt["key-env"] && process.env[opt["key-env"]], timeoutMs: Number(opt.timeout) * 1000, body: JSON.parse(opt.body) as Record<string, unknown> };
  const done = new Set(existsSync(out) ? rowsOf<Answer>(out).filter((a) => !a.error).map((a) => a.play_id) : []);
  const asked = plays.filter((p) => !opt.facet || p.facet === opt.facet).slice(0, opt.limit ? Number(opt.limit) : undefined);
  const queue = asked.filter((p) => !done.has(p.id));
  let left = queue.length;
  const lane = async (): Promise<void> => {
    for (let play = queue.shift(); play; play = queue.shift()) {
      const { id } = play;
      const answer = await ask(seat, play).catch((e: unknown): Answer => ({ play_id: id, content: "", error: String(e).slice(0, 300) }));
      appendFileSync(out, `${JSON.stringify(answer)}\n`);
      console.log(`${--left} left · ${id}${answer.error ? ` · ${answer.error}` : ""}`);
    }
  };
  await Promise.all(Array.from({ length: Number(opt.concurrency) }, lane));
}

function table(verdicts: readonly Verdict[]): string {
  const line = (name: string, of: readonly Verdict[]): string => `${name.padEnd(10)} ${String(of.filter((v) => v.pass).length).padStart(4)} / ${of.length}`;
  return [...[...new Set(verdicts.map((v) => v.facet))].map((f) => line(f, verdicts.filter((v) => v.facet === f))), line("all", verdicts)].join("\n");
}

function grade(answers: string): void {
  if (opt.out === answers) return fail("--out would write over the answers");
  // a play asked again after an error keeps its last answer
  const said = new Map(rowsOf<Answer>(answers).map((a) => [a.play_id, a]));
  const verdicts = plays.map((p) => gradePlay(p, said.get(p.id)));
  if (opt.out) writeFileSync(opt.out, verdicts.map((v) => `${JSON.stringify(v)}\n`).join(""));
  if (opt.misses) console.log(verdicts.filter((v) => !v.pass).map((v) => `${v.id} · ${v.detail}`).join("\n"), "\n");
  console.log(table(verdicts));
  const silent = verdicts.filter((v) => !v.answered).length;
  if (silent) console.log(`\n${silent} play(s) have no answer yet and count as misses`);
}

if (verb === "check") check();
else if (verb === "run") await run();
else if (verb === "grade" && file) grade(file);
else fail(USAGE);
