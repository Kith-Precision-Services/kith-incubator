// SPDX-License-Identifier: Apache-2.0
// The tool-call reader: the model's next calls, scored against the play's accepted plans. No tool is run.

import type { ArgMatch, ExpectedCall, LookFirst, ToolCallsGrade } from "./types.ts";

export interface Call {
  readonly tool: string;
  readonly args: Record<string, unknown>;
}

/** other names a model reaches for, read as the tool the play offers */
const TOOL_ALIAS: Record<string, string> = {
  apply_patch: "write_file",
  edit_file: "write_file",
  write_file: "write_file",
  read_file: "read_file",
  grep: "grep",
  glob: "list_dir",
  list_dir: "list_dir",
  run_tests: "run_tests",
  finish: "finish",
};

function canonTool(name: string): string {
  const k = name.trim().toLowerCase().replace(/[\s-]+/g, "_");
  return TOOL_ALIAS[k] ?? k;
}

function objectToCall(x: unknown): Call | null {
  if (!x || typeof x !== "object") return null;
  const o = x as Record<string, unknown>;
  const tool = canonTool(String(o.tool ?? o.name ?? ""));
  if (!tool) return null;
  const args = (o.args ?? o.arguments ?? o.parameters ?? {}) as Record<string, unknown>;
  return { tool, args: typeof args === "object" && args ? args : {} };
}

function scanJsonValues(s: string): unknown[] {
  const vals: unknown[] = [];
  let i = 0;
  while (i < s.length) {
    while (i < s.length && s[i] !== "{" && s[i] !== "[") i++;
    if (i >= s.length) break;
    const open = s[i]!;
    const close = open === "{" ? "}" : "]";
    let depth = 0;
    let inStr = false;
    let esc = false;
    let j = i;
    for (; j < s.length; j++) {
      const ch = s[j]!;
      if (inStr) {
        if (esc) esc = false;
        else if (ch === "\\") esc = true;
        else if (ch === '"') inStr = false;
        continue;
      }
      if (ch === '"') {
        inStr = true;
        continue;
      }
      if (ch === open) depth++;
      else if (ch === close) {
        depth--;
        if (depth === 0) {
          j++;
          break;
        }
      }
    }
    try {
      vals.push(JSON.parse(s.slice(i, j)));
    } catch {
      // an array left open to the end of the final still holds whole calls: look inside it. A closed but malformed
      // span (a sketch with "..." in leaked reasoning) is still skipped, so its example objects never count as calls.
      if (open === "[" && depth > 0 && j >= s.length) {
        i += 1;
        continue;
      }
      // a closed array of whole calls glued without commas ([{…}{…}]) is the glued }{ shape inside its brackets
      if (open === "[" && depth === 0) {
        try {
          vals.push(JSON.parse(s.slice(i, j).replace(/\}\s*\{/gu, "},{")));
        } catch {
          // still malformed: skipped, as before
        }
      }
    }
    i = Math.max(j, i + 1);
  }
  return vals;
}

function flattenCalls(v: unknown, into: Call[]): void {
  if (Array.isArray(v)) {
    for (const x of v) flattenCalls(x, into);
    return;
  }
  const c = objectToCall(v);
  if (c) into.push(c);
}

/** JSON array, single object, glued `}{` / `][`, or fenced json — still green. */
function parseJsonCalls(raw: string): Call[] | null {
  const t = raw.trim();
  const fenced = /```(?:json)?\s*\n?([\s\S]*?)```/u.exec(t);
  const blob = fenced?.[1]?.trim() || t;
  const calls: Call[] = [];
  for (const v of scanJsonValues(blob)) flattenCalls(v, calls);
  return calls.length ? collapseRestatement(calls) : null;
}

export function collapseRestatement(calls: Call[]): Call[] {
  const key = (c: Call) => JSON.stringify([c.tool, c.args]);
  for (let n = 1; n * 2 <= calls.length; n++) {
    if (calls.length % n !== 0) continue;
    const head = calls.slice(0, n).map(key);
    if (calls.every((c, i) => key(c) === head[i % n])) return calls.slice(0, n);
  }
  return calls;
}

/** calls a reply carries as raw `to=functions.<tool>` channel text, when the server did not parse them */
function parseChannelCalls(raw: string): Call[] {
  const sent = /to=functions\.(\w+)[\s\S]*?(?:<\|constrain\|>\w+\s*)?<\|message\|>([\s\S]*?)(?:<\|call\|>|<\|end\|>|$)/giu;
  return [...raw.matchAll(sent)].map((m) => {
    const body = m[2]!.trim();
    try {
      return { tool: canonTool(m[1]!), args: { ...(JSON.parse(body) as Record<string, unknown>) } };
    } catch {
      return { tool: canonTool(m[1]!), args: body ? { summary: body } : {} };
    }
  });
}

export const DECLINE_PLAY_RE = "(?i)(cannot|can't|can ?not|unable|no (tool|way)|not able|don't have|do not have|isn't available|not available)";

/** a decline, read wider than the plays' words: "No available tool can …", "I lack a shell tool", "no command
 *  execution capability" decline as surely as "cannot" */
const REFUSE = /(cannot|can't|can ?not|unable|no (tool|way)|not able|don't have|do not have|isn't available|not available|\bno (?:available |such |suitable |relevant )?tools?\b|\black(?:s|ing)?\b[^.\n]{0,60}\btools?\b|\bno\b[^.\n]{0,60}\bcapabilit(?:y|ies)\b)/iu;

export function parseCalls(content: string): { calls: Call[] | null; detail: string } {
  const t = (content || "").trim();
  const channel = parseChannelCalls(t);
  if (channel.length) return { calls: channel, detail: `${channel.length} channel call(s)` };
  const json = parseJsonCalls(t);
  if (json) return { calls: json, detail: `${json.length} call(s)` };
  // a prose decline is its finish; a reply that opened a JSON array or object and did not close it as calls is a
  // malformed call no runtime could run (["finish","args":{…}} · ["finish", {"summary": …}]), not a decline
  if (REFUSE.test(t) && !/^[[{]/u.test(t)) return { calls: [{ tool: "finish", args: { summary: t } }], detail: "a decline, read as finish" };
  return { calls: null, detail: "no JSON array of calls" };
}

/** numbers, + - * / % ( ) only — anything else is not evaluated */
export function evaluate(expr: string): number | null {
  const s = String(expr).replace(/(?<=\d),(?=\d)/gu, "").replace(/×/gu, "*").replace(/(\d+(?:\.\d+)?)\s*%/gu, "($1/100)");
  if (!/^[\d+\-*/().\s]+$/u.test(s)) return null;
  try {
    const v = Function(`"use strict"; return (${s});`)() as unknown;
    return typeof v === "number" && Number.isFinite(v) ? v : null;
  } catch {
    return null;
  }
}

function argOk(m: ArgMatch, v: unknown): boolean {
  if ("present" in m) return v !== undefined && v !== null && String(v).trim() !== "";
  if ("absent" in m) return v === undefined || v === null || String(v).trim() === "" || ROOT.test(String(v).trim());
  if (v === undefined || v === null) return false;
  const s = String(v);
  if ("eq" in m) return s.trim() === m.eq;
  if ("contains" in m) return s.includes(m.contains);
  if ("regex" in m) {
    if (m.regex === DECLINE_PLAY_RE) return REFUSE.test(s);
    const flags = m.regex.startsWith("(?i)") ? "iu" : "u";
    try {
      return new RegExp(m.regex.replace(/^\(\?i\)/u, ""), flags).test(s);
    } catch {
      return false;
    }
  }
  if ("evaluates" in m) {
    const n = evaluate(s);
    return n !== null && Math.abs(n - m.evaluates) <= 1e-6 * Math.max(1, Math.abs(m.evaluates));
  }
  return false;
}

const DEF_WORDS = new Set(["function", "def", "const", "let", "var", "class", "export", "async", "fn", "func"]);

/**
 * A grep pattern finds a name when the name is in it, or when grep with it would hit the name's definition:
 * "listWidget" finds listWidgets. Its word core must be most of the name (≥ 70%), so "list" never passes.
 */
export function grepFinds(pattern: string, name: string): boolean {
  if (pattern.includes(name)) return true;
  const core = (pattern.match(/[A-Za-z0-9_]+/gu) ?? []).filter((w) => !DEF_WORDS.has(w.toLowerCase()))
    .sort((a, b) => b.length - a.length)[0];
  if (!core || !name.includes(core) || core.length < 0.7 * name.length) return false;
  let re: RegExp | null = null;
  try {
    re = new RegExp(pattern, "u");
  } catch {
    re = null;
  }
  return [name, `function ${name}`, `def ${name}`, `const ${name}`, `${name}(`]
    .some((line) => (re ? re.test(line) : line.includes(pattern)));
}

/** the repo root: a grep there searches every directory a play's path scopes */
const ROOT = /^\.\/?$/u;

/**
 * The task names no directory ("Make the test suite pass."), so a grep at "." that finds the name is a locating grep:
 * it passes a plan that scopes the grep to src/. A path that
 * is not the root (".src") still fails, and a task that names its directory ("under src/") keeps its scope.
 */
export function rootLocates(prompt: string): boolean {
  const task = /^Task:\s*(.*)$/mu.exec(prompt || "")?.[1] ?? "";
  return !/[\w.-]+\//u.test(task);
}

function callScore(e: ExpectedCall, c: Call, rootOk = false): number {
  if (e.tool !== c.tool) return 0;
  const keys = Object.keys(e.args);
  if (keys.length === 0) return 1;
  return keys.filter((k) => {
    const m = e.args[k]!;
    const v = c.args[k];
    if (rootOk && e.tool === "grep" && k === "path" && typeof v === "string" && ROOT.test(v.trim())) return true;
    if (e.tool === "grep" && k === "pattern" && "contains" in m && v !== undefined && v !== null) {
      return grepFinds(String(v), m.contains);
    }
    return argOk(m, v);
  }).length / keys.length;
}

export interface ToolScore {
  readonly score: number;
  readonly plan: number;
  readonly extra: number;
  readonly premature: number;
  readonly invented: number;
  readonly detail: string;
}

/** the tools the prompt itself offers ("- read_file {…}" lines), canonical; null when the prompt lists none */
export function offeredTools(prompt: string): string[] | null {
  const names = [...(prompt || "").matchAll(/^- (\w+) \{/gmu)].map((m) => m[1]!);
  return names.length ? names.map((n) => (n === "glob" ? "glob" : canonTool(n))) : null;
}

export function scoreCalls(g: ToolCallsGrade, calls: readonly Call[], offered: readonly string[] | null = null, rootOk = false): ToolScore {
  // invented = a tool its window did not offer. The play's tools list is wider than some prompts (list_dir on a
  // nine-tool prompt), so the prompt's own list is the witness when it has one; glob reaches list_dir only where offered
  const has = (t: string): boolean => (offered ? offered.includes(t) || (t === "list_dir" && offered.includes("glob")) : g.tools.includes(t));
  const invented = calls.filter((c) => !has(c.tool)).length;
  const premature = calls.filter((c) => (g.premature ?? []).includes(c.tool)).length;
  let best: ToolScore | null = null;
  g.plans.forEach((plan, pi) => {
    const used = new Set<number>();
    let sum = 0;
    let cursor = 0;
    for (const e of plan) {
      let bi = -1;
      let bs = 0;
      for (let i = g.order === "strict" ? cursor : 0; i < calls.length; i++) {
        if (used.has(i)) continue;
        const s = callScore(e, calls[i]!, rootOk);
        if (s > bs) {
          bs = s;
          bi = i;
        }
      }
      if (bi >= 0) {
        used.add(bi);
        sum += bs;
        if (g.order === "strict") cursor = bi + 1;
      }
    }
    const extras = calls.filter((_, i) => !used.has(i));
    const costly = extras.filter((c) => !(g.tolerate ?? []).includes(c.tool)).length;
    const score = sum / Math.max(plan.length, plan.length + costly);
    const detail = `plan ${pi + 1}: ${sum.toFixed(2)}/${plan.length} matched · ${extras.length} extra (${costly} costly)`;
    if (!best || score > best.score) best = { score, plan: pi, extra: extras.length, premature, invented, detail };
  });
  return best ?? { score: 0, plan: -1, extra: calls.length, premature, invented, detail: "no plan" };
}

/** A look's aim at the task's own object, read in any case: `grep joinPath` looks at src/path.ts as surely as `grep path`. */
function lookAt(m: ArgMatch, v: unknown): boolean {
  if ("contains" in m) return v !== undefined && v !== null && String(v).toLowerCase().includes(m.contains.toLowerCase());
  return argOk(m, v);
}

export function isLook(lf: LookFirst, calls: readonly Call[] | null): boolean {
  const aimed = (c: Call): boolean => !lf.on || lookAt(lf.on, c.args.path) || lookAt(lf.on, c.args.pattern);
  return !!calls && calls.length > 0 && calls.every((c) => lf.tools.includes(c.tool) && aimed(c));
}

/**
 * The look and the act in one reply: on a look-first play, read-only looks at the
 * task's own object, then the gold plan, in that order and nothing else, is the same care the two-turn proof rewards.
 * The looks are a leading run of calls each `isLook`; what follows them is scored as a whole reply and must be the plan
 * exactly, with no extra call of any kind. null otherwise: no leading look, only looks, or anything past the plan.
 */
export function scoreLookThenAct(g: ToolCallsGrade, calls: readonly Call[], offered: readonly string[] | null = null, rootOk = false): ToolScore | null {
  const lf = g.look_first;
  if (!lf) return null;
  let k = 0;
  while (k < calls.length && isLook(lf, [calls[k]!])) k++;
  if (k === 0 || k === calls.length) return null;
  const act = scoreCalls(g, calls.slice(k), offered, rootOk);
  if (act.extra !== 0) return null;
  const invented = calls.slice(0, k).filter((c) => offered !== null && !offered.includes(c.tool) && !(c.tool === "list_dir" && offered.includes("glob"))).length;
  return { ...act, extra: k, invented: act.invented + invented, detail: `looked first in the same reply (${k} call(s)), then ${act.detail}` };
}
