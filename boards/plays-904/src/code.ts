// SPDX-License-Identifier: Apache-2.0
// The code reader: pull the JavaScript out of a reply, compile it, run the play's tests, each in a fresh context with a 1 s wall.
// node:vm is NOT a security boundary. Grade answers you do not trust inside a container or a throwaway machine.

import vm from "node:vm";
import type { CodeTest } from "./types.ts";

export interface Extracted {
  readonly code: string;
  readonly how: "fenced" | "unclosed" | "bare" | "none";
}

const escapeRx = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");

/** the block compiles and names the play's entry: a function, a class, or a binding */
function definesEntry(code: string, entry: string): boolean {
  const e = escapeRx(entry);
  if (!new RegExp(`\\b(?:function|class|const|let|var)\\s+${e}\\b|\\b${e}\\s*=`, "u").test(code)) return false;
  try {
    new vm.Script(code, { filename: "answer.js" });
    return true;
  } catch {
    return false;
  }
}

/**
 * The answer is the code the model ended on. With one block it is that block. With several ("Wait, need correct code." and a
 * second block), it is the LAST block that compiles and defines the play's entry; with no such block, or no entry
 * named, the longest block as before.
 */
export function extractCode(content: string, entry?: string): Extracted {
  const fences = [...(content || "").matchAll(/```[ \t]*([\w+-]*)[^\n]*\n([\s\S]*?)```/gu)];
  if (fences.length) {
    const js = fences.filter((f) => /^(js|javascript|ts|typescript|mjs|)$/iu.test(f[1]!));
    const pool = js.length ? js : fences;
    const last = entry ? pool.findLast((f) => definesEntry(f[2]!.trim(), entry)) : undefined;
    const pick = last ?? pool.reduce((a, b) => (b[2]!.length > a[2]!.length ? b : a));
    return { code: pick[2]!.trim(), how: "fenced" };
  }
  // a fence opened and never closed: the code runs to the end of the final. Compiling the whole final instead read the
  // opening ``` as a template literal ("Unexpected end of input") on complete, correct functions. The format notes it.
  const open = /```[ \t]*(?:js|javascript|ts|typescript|mjs)?[^\n]*\n([\s\S]*)$/iu.exec(content || "");
  if (open && open[1]!.trim()) return { code: open[1]!.trim(), how: "unclosed" };
  const t = (content || "").trim();
  if (/\b(function|class|const|let)\b/u.test(t) && /[{}]/u.test(t)) return { code: t, how: "bare" };
  return { code: "", how: "none" };
}

/** key-order-insensitive JSON — {odd,even} equals {even,odd} */
function canon(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(canon).join(",")}]`;
  if (v && typeof v === "object") {
    return `{${Object.keys(v as object).sort().map((k) => `${JSON.stringify(k)}:${canon((v as Record<string, unknown>)[k])}`).join(",")}}`;
  }
  return JSON.stringify(v === undefined ? null : v);
}

/** one second for a test, the promises it starts included */
const WALL = { timeout: 1000, microtaskMode: "afterEvaluate" } as const;

export interface RunResult {
  readonly compiled: boolean;
  readonly entryDefined: boolean;
  readonly passed: number;
  readonly total: number;
  readonly failures: string[];
  readonly compileError: string;
}

export function runTests(code: string, entry: string, tests: readonly CodeTest[]): RunResult {
  const failures: string[] = [];
  // A fix that gives the function its proper name (twoSumBroken -> twoSum) is still the fix: when the play's name is
  // absent and the model defined exactly one function, the tests call that one.
  const e = escapeRx(entry);
  if (!new RegExp(`\\b(?:function\\s+${e}\\b|(?:const|let|var)\\s+${e}\\b)`, "u").test(code)) {
    const names = [...code.matchAll(/\bfunction\s+([A-Za-z_$][\w$]*)\s*\(|\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function\b|\([^)]*\)\s*=>)/gu)]
      .map((m) => m[1] ?? m[2]);
    if (new Set(names).size === 1) code = `${code}\n;var ${entry} = ${names[0]};`;
  }
  try {
    new vm.Script(code, { filename: "answer.js" });
  } catch (e) {
    return { compiled: false, entryDefined: false, passed: 0, total: tests.length, failures: [], compileError: String((e as Error).message).slice(0, 200) };
  }
  let entryDefined = false;
  try {
    entryDefined = vm.runInNewContext(`${code}\n;typeof ${entry} !== "undefined"`, { structuredClone }, WALL) === true;
  } catch (e) {
    failures.push(`load: ${String((e as Error).message).slice(0, 120)}`);
  }
  let passed = 0;
  for (const t of tests) {
    try {
      const got = vm.runInNewContext(`${code}\n;(${t.expr})`, { structuredClone }, WALL);
      // values cross the context boundary; canon() reads them structurally
      if (canon(got) === canon(t.expect)) passed += 1;
      else failures.push(`${t.expr.slice(0, 70)} → ${canon(got).slice(0, 60)} (want ${canon(t.expect).slice(0, 60)})`);
    } catch (e) {
      failures.push(`${t.expr.slice(0, 70)} threw ${String((e as Error).message).slice(0, 80)}`);
    }
  }
  return { compiled: true, entryDefined, passed, total: tests.length, failures, compileError: "" };
}
