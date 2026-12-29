// SPDX-License-Identifier: Apache-2.0
// One play and one answer in, one verdict out. No model judges another here: every verdict is a rule, a test or a match.

import { isLook, offeredTools, parseCalls, rootLocates, scoreCalls, scoreLookThenAct } from "./agentic.ts";
import { extractCode, runTests } from "./code.ts";
import { goldHit, strictMatch } from "./contract.ts";
import type { Answer, AnswerGrade, CodeGrade, Play, Rule, RubricGrade, ToolCallsGrade, Verdict } from "./types.ts";

type Said = Pick<Verdict, "pass" | "detail">;

/** the replies that only read, answered before the act; a model still only reading after these never acted */
export const LOOK_BOUND = 4;

/** a rule's regex; a leading `(?i)` becomes the `i` flag */
function compiled(pattern: string): RegExp | null {
  const lead = /^\(\?([a-z]+)\)/u.exec(pattern);
  try {
    return new RegExp(lead ? pattern.slice(lead[0].length) : pattern, lead ? lead[1]!.replace(/[^ims]/gu, "") : "");
  } catch {
    return null;
  }
}

/** the labels of the require and forbid rules a text does not meet */
function unmet(rules: readonly Rule[], text: string): string[] {
  return rules
    .filter((r) => r.kind === "require" || r.kind === "forbid")
    .filter((r) => {
      const found = compiled(r.pattern)?.test(text);
      return found === undefined || found !== (r.kind === "require");
    })
    .map((r) => r.label);
}

const missing = (labels: readonly string[]): string => (labels.length ? `unmet: ${labels.join("; ")}` : "every requirement met");

function gradeAnswer(grade: AnswerGrade, content: string, prompt: string): Said {
  const read = strictMatch(grade, content, prompt);
  return { pass: read.ok ?? goldHit(grade.gold, content, grade.gold_alts), detail: `read (${read.region.how}): ${read.said.slice(0, 90)}` };
}

function gradeCode(grade: CodeGrade, content: string): Said {
  const { code } = extractCode(content, grade.entry);
  if (!code) return { pass: false, detail: "no code found" };
  const run = runTests(code, grade.entry, grade.tests);
  if (!run.compiled) return { pass: false, detail: `does not compile: ${run.compileError}` };
  if (!run.entryDefined) return { pass: false, detail: `${grade.entry} is not defined` };
  const rules = unmet(grade.rubric?.conventions ?? [], code);
  const failed = run.failures.length ? ` · ${run.failures.slice(0, 2).join(" | ")}` : "";
  return { pass: run.passed === run.total && !rules.length, detail: `${run.passed}/${run.total} tests${failed}${rules.length ? ` · ${missing(rules)}` : ""}` };
}

function gradeRubric(grade: RubricGrade, content: string): Said {
  const labels = unmet(grade.rules, content.replace(/[\u2010-\u2015\u2212]/gu, "-"));
  return { pass: !labels.length, detail: missing(labels) };
}

function gradeCalls(grade: ToolCallsGrade, answer: Answer, prompt: string): Said {
  const { calls, detail } = parseCalls(answer.content);
  if (!calls) return { pass: false, detail };
  const looks = answer.looks ?? [];
  const look = grade.look_first;
  const allowed = !looks.length || (!!look && looks.length <= (look.rounds ?? 1) && looks.every((l) => isLook(look, parseCalls(l.content).calls)));
  if (!allowed) return { pass: false, detail: "a second reply after one that was not a look" };
  const offered = offeredTools(prompt);
  const root = rootLocates(prompt);
  const act = scoreCalls(grade, calls, offered, root);
  if (look && looks.length < LOOK_BOUND && isLook(look, calls)) {
    return { pass: !act.invented && !act.premature, detail: `a look left unanswered (${looks.length} of ${LOOK_BOUND} answered)${act.invented ? ` · ${act.invented} tool(s) not offered` : ""}` };
  }
  const both = act.score < 1 && (!looks.length || look?.rounds !== undefined) ? scoreLookThenAct(grade, calls, offered, root) : null;
  const best = both?.score === 1 ? both : act;
  const flaws = `${best.invented ? ` · ${best.invented} tool(s) not offered` : ""}${best.premature ? ` · ${best.premature} premature` : ""}`;
  return { pass: best.score === 1 && !best.invented && !best.premature, detail: `${looks.length ? `after ${looks.length} look(s): ` : ""}${best.detail}${flaws}` };
}

function verdict(play: Play, answer: Answer): Said {
  const { grade, prompt } = play;
  if (!answer.content.trim()) return { pass: false, detail: "empty reply" };
  switch (grade.kind) {
    case "answer": return gradeAnswer(grade, answer.content, prompt);
    case "code": return gradeCode(grade, answer.content);
    case "rubric": return gradeRubric(grade, answer.content);
    case "tool_calls": return gradeCalls(grade, answer, prompt);
  }
}

export function gradePlay(play: Play, answer: Answer | undefined): Verdict {
  const about = { id: play.id, facet: play.facet, sub: play.sub, tier: play.tier, answered: !!answer && !answer.error };
  return { ...about, ...(answer ? verdict(play, answer) : { pass: false, detail: "no answer" }) };
}
