// SPDX-License-Identifier: Apache-2.0
// The answer reader: which answer a reply commits to, and whether it is the gold.
// A number the question gave, a step on the way, a check or an aside is not the answer; the one stated where the reply ends is.

import type { AnswerGrade } from "./types.ts";

export function normalizeGoldText(input: string): string {
  if (!input) return "";
  let s = input;
  s = s.replace(/ /gu, " ").replace(/\xa0/gu, " ").replace(/ /gu, " ");
  // LaTeX thousands separator: 2{,}187 is 2,187 (the model writes it in math mode; the number was right)
  s = s.split("{,}").join(",");
  s = s.split("\\,").join(" ").split("\\;").join(" ").split("\\ ").join(" ");
  s = s.split("**").join("").split("$").join("");
  // innermost first, so \boxed{\dfrac{1}{6}} unwraps to 1/6 (a wrapper whose body still held braces was left torn)
  for (let i = 0; i < 6; i++) {
    const nxt = s
      .replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/gu, "$1/$2")
      .replace(/\\(?:text|mathrm|boxed|displaystyle)\{([^{}]*)\}/gu, "$1");
    if (nxt === s) break;
    s = nxt;
  }
  s = s.split("\\(").join(" ").split("\\)").join(" ").split("\\[").join(" ").split("\\]").join(" ");
  s = s.replace(/\\[a-zA-Z]+/gu, " ");
  s = s.replace(/(?<=\d),(?=\d)/gu, "");
  s = s.split("×").join("x").split("−").join("-");
  // its typographic apostrophes and quotes are the plain ones: "doesn’t lay" is "doesn't lay"
  s = s.replace(/[\u2018\u2019\u02bc]/gu, "'").replace(/[\u201c\u201d]/gu, '"');
  s = s.normalize("NFKC");
  return s.replace(/\s+/gu, " ").trim().toLowerCase();
}

export function goldHit(gold: string | null | undefined, content: string, alts: readonly string[] = []): boolean {
  const c = normalizeGoldText(content || "");
  if (!c) return false;
  for (const g of [gold, ...alts]) {
    const ng = normalizeGoldText(g || "");
    if (!ng) continue;
    if (c.includes(ng)) return true;
    const compactG = ng.split(" ").join("");
    const compactC = c.split(" ").join("");
    if (compactG && compactC.includes(compactG)) return true;
  }
  return false;
}

// ── strict: what the final commits to ──────────────────────────────────────────────────────────────────────────────

export interface Region {
  readonly text: string;
  readonly how: "answer-line" | "correction" | "boxed" | "answer-heading" | "answer-statement" | "bold" | "last-number-line" | "last-line" | "none";
}

function lastBoxed(s: string): string | null {
  const at = s.lastIndexOf("\\boxed{");
  if (at < 0) return null;
  let depth = 0;
  for (let i = at + 6; i < s.length; i++) {
    if (s[i] === "{") depth += 1;
    else if (s[i] === "}") {
      depth -= 1;
      if (depth === 0) return s.slice(at + 7, i);
    }
  }
  return null;
}

/** bold in markdown (**16%**) or in math (\mathbf{16\%} · \textbf{} · \boldsymbol{}), one level of inner braces */
const BOLD = /\*\*([^*\n]+)\*\*|\\(?:mathbf|textbf|boldsymbol)\{((?:[^{}\n]|\{[^{}\n]*\})+)\}/gu;

/** a bold heading names the step that follows, it states no answer: "**Step 2:**", "**Step 2: Work backwards.**",
 *  "**Second discount (10% off):**", "**2. Second discount: 10% off**", "**Multiply both sides by 3:**" */
const BOLD_LABEL = /^\s*(?:step\s+\d+\b|\d+[.)]\s+\p{L}|.*:\s*$)/iu;

/** a bold equation with a letter on both sides restates the ask, it states no value: "**3x + 2 = 2x + 9**" after "**x = 7**"
 * . "x = 7", "2x = 14", "Total = $86" and "8/3 hours = 2 hours 40 minutes" state a value and stand. */
const BOLD_RESTATED = /^[^=]*(?<!\p{L})\p{L}(?!\p{L})[^=]*=[^=]*(?<!\p{L})\p{L}(?!\p{L})/u;

/** a bold that is only a variable or a variable plus or minus a number names a quantity, it states no value: "Let the pen's
 *  price be **p**. Then the notebook costs **p + 2**." */
const BOLD_VARIABLE = /^\s*\p{L}\s*(?:[+\-−×*/]\s*\d+(?:\.\d+)?)?\s*$/u;

/** the content words (four letters or more) of a line's label, the text before its first bold: "Amount = … **$1,157.63**"
 *  names "amount"; "Compound interest earned = **$157.63**" names another quantity */
function labelWords(line: string): Set<string> {
  // the head ends at the first bold, ** or TeX's \mathbf{}; TeX command names (\frac, \mathbf) are not words of a label
  const at = [line.indexOf("**"), line.indexOf("\\mathbf{")].filter((i) => i >= 0);
  const head = (at.length ? line.slice(0, Math.min(...at)) : line).replace(/\\[A-Za-z]+/gu, " ");
  const w = head.toLowerCase().match(/\p{L}{4,}/gu) ?? [];
  return new Set(w.map((x) => x.replace(/s$/u, "")));
}

/** the last bold span that holds a digit — a final that leads with "The remainder is **7**." commits there */
function lastBoldNumber(s: string): string | null {
  const spans = [...s.matchAll(BOLD)].map((m) => (m[1] ?? m[2])!).filter((t) => /\d/u.test(t) && !BOLD_LABEL.test(t) && !BOLD_RESTATED.test(t) && !BOLD_VARIABLE.test(t));
  return spans.length ? spans[spans.length - 1]! : null;
}

/**
 * What the final COMMITS to, strongest witness first: its ANSWER: line (and inside it, its bold number) · its last
 * \boxed{} · a line after its last bold span that says "answer is <number>" or "Total … <number>" (the bold was a draft or a part) ·
 * its last bold span with a number · its last line that holds a number.
 */
/** "Check: 20% off $100 = $80 … Total paid = **$86.40** ✓" re-derives the givens after the answer; it is not the answer */
const CHECK_HEAD = /^\W*(?:check|checking|verify|verification|sanity check|double[- ]check)\b/iu;

/** a check line re-derives: its head, a bullet, an equation or a tick. A plain sentence after it ("The original price
 *  was **$100**.", "**A is now 13 years old.**") restates the answer and stays. */
const CHECK_LINE = /^(?:[-*•]|\d+[.)])\s|[=✓✔]/u;

/** a display line that states a result: "$$\text{Time} = \frac{1}{3/8} = \frac{8}{3} \text{ hours}$$" */
const DISPLAY_RESULT = /^\$\$.*=.*\d.*\$\$$/u;

function beforeCheck(lines: string[]): string[] {
  const at = lines.findIndex((l, i) => i > 0 && CHECK_HEAD.test(l) && lines.slice(0, i).some((x) => lastBoldNumber(x) !== null || DISPLAY_RESULT.test(x)));
  if (at <= 0) return lines;
  // a \boxed{} after the check is where the model committed ("## Area … = \boxed{240}"), never a re-derivation
  return [...lines.slice(0, at), ...lines.slice(at).filter((l) => l.includes("\\boxed{") || (!CHECK_HEAD.test(l) && !CHECK_LINE.test(l)))];
}

/** an aside after the answer answers another question: "Note: two 12% discounts equal **22.56% off**", "If you also
 *  count tilted rectangles … **44**", "If squares are excluded, … \boxed{22}". It opens on Note / N.B. / If / Alternatively,
 *  or breaks the answer down ("This includes …", "These consist of …", "Of these, 14 are squares", "including the 14 squares"). */
const ASIDE_HEAD = /^\W*(?:note\b|(?:a |quick |handy ){0,2}(?:shortcut|tip)\b|indeed\b|n\.b\.|aside\b|alternatively\b|if\s|(?:this )?include?(?:s|ing)\b|these consist of\b|of (?:these|those|them|which)\b)/iu;

/** a trailing display line of tuples ("$$(1,9), (2,8), …, (9,1)$$") enumerates the answer stated on the line above */
const TUPLE_LIST = /^\$\$?\s*(?:\(\s*[^()=]+\s*\)(?:[,;]|\\[\s;,]|\s)+)*\(\s*[^()=]+\s*\)\s*\$\$?$/u;

/** a standalone factorial expansion identity ("$9! = 9 \times 8!$") restates why the preceding answer holds */
const FACTORIAL_ID = /^\$\$?\s*\d+!\s*=\s*\d+\s*(?:\\times|[×x*])\s*\d+!\s*\$\$?$/u;

/** "Since 9! = 9 × 8!" alone gives the reason for the answer above it; "Since 97 ≥ 24, the minimum is 24" states one */
function reasonAlone(line: string): boolean {
  if (!/^\W*(?:since|because)\b/iu.test(line)) return false;
  const flat = line.replace(/\$[^$]*\$|\\\(.*?\\\)/gu, "#");
  const main = /[,;:]\s*(.*)$|\.\s+(\S.*)$/u.exec(flat);
  // "Since order doesn't matter, we divide by 3! to avoid counting duplicates": the main clause gives no answer either
  return main === null || !/[\d#=]/u.test(main[0]) || !/=|#|\*\*[^*]*\d|\b(?:is|are|gives?|makes?|equals?|have|has|remains?|left|takes?|get|be)\b/iu.test(main[0]);
}

function beforeAsides(lines: string[], asked: ReadonlySet<string>): string[] {
  // "If we take the positive pair, the smaller integer is **12**" to "What is the smaller integer?" is the answer, not an aside
  const answers = (l: string): boolean => asked.size > 1 && lastBoldNumber(l) !== null && [...asked].every((w) => labelWords(l).has(w));
  const kept = lines.filter((l, i) => !(i > 0 && ((ASIDE_HEAD.test(l) && !answers(l)) || reasonAlone(l) || TUPLE_LIST.test(l) || FACTORIAL_ID.test(l)) && lines.slice(0, i).some((x) => /\d/u.test(x))));
  return kept.length ? kept : lines;
}

/** a heading that names the answer and states nothing itself */
const ANSWER_HEAD = /^\W*(?:#{1,6}\s*)?(?:\*\*)?\s*(?:final\s+)?answer\s*[:：]?\s*(?:\*\*)?\s*$/iu;

/** TeX fractions read as a/b: "$$\frac{14}{35} = \frac{2}{5}$$" -> "14/35 = 2/5" */
function texFrac(s: string): string {
  // \text{ hours } reads as its words; a mixed number "2\frac{2}{3}" keeps its whole part apart ("2 2/3", never "22/3")
  s = s.replace(/\\text\s*\{([^{}]*)\}/gu, " $1 ").replace(/(\d)\s*(\\[dt]?frac)/gu, "$1 $2");
  return s.replace(/\\[dt]?frac\s*\{\s*([^{}]+?)\s*\}\s*\{\s*([^{}]+?)\s*\}/gu, "$1/$2").replace(/\$+/gu, "").trim();
}

/** a list item: a bullet or a numbered step */
const ITEM = /^(?:[-*•]|\d+[.)])\s/u;

/** The model takes its own answer back and gives the right one: "My first statement was a mistake. The correct final price is
 *  **$84.65** (or $84.645 before rounding)." The corrected number is what was asked for and ends its sentence; "the correct
 *  intermediate is 102, then plus ten" corrects nothing, and a working that quietly ends on another number takes nothing back. */
const TAKEN_BACK = /\b(?:mistake|mistaken|incorrect|wrong|error|misstated|correction)\b/iu;
const CORRECTED = /\b(?:correct(?:ed)?|right|actual)\s+([^.\n\d]{0,60}?)(?:\bis\b|=|:)\s*([^.\p{L}\d]*\d[\d,]*(?:\.\d+)?)([^.\p{L}\d]*(?:\p{L}+[^.\p{L}\d,;]*){0,2}(?:\([^)]*\))?\W*)$/iu;

function correction(lines: readonly string[], prompt: string): { text: string; at: number } | null {
  const asked = askedWords(prompt);
  for (let i = lines.length - 1; i > 0; i--) {
    const m = TAKEN_BACK.test(lines[i]!) ? CORRECTED.exec(lines[i]!) : null;
    if (!m || !/^\W*$|\b(?:answer|result|value|total|sum|product|number)\b/iu.test(m[1]!) && ![...labelWords(m[1]!)].some((w) => asked.has(w))) continue;
    return { text: m[2]!.replace(/\*\*/gu, "").trim(), at: i };
  }
  return null;
}

/** the words of the question itself: "… is 15 percent off. Final price?" -> final, price */
function askedWords(prompt: string): Set<string> {
  const question = prompt.split(/(?<=[.!])\s+/u).findLast((q) => q.includes("?")) ?? "";
  return new Set([...question.toLowerCase().matchAll(/\p{L}{4,}/gu)].map((m) => m[0].replace(/s$/u, ""))
    .filter((w) => !/^(?:what|which|many|much|does|there|then|that|this|with|from|have|they|them)$/u.test(w)));
}

/** what the last "=" of a line comes to: "Distance = 45 × 2/3 = 30 miles" -> "30 miles"; null when it ends on no number */
function result(line: string): string | null {
  const at = line.lastIndexOf("=");
  if (at < 0) return null;
  const said = texFrac(line.slice(at + 1));
  return /\d/u.test(said) ? said : null;
}

/** a line that works something out: numbers joined by an operator, then "=". "1024 bytes = 1 KB" only says it another way */
const OPERATOR = /[+×÷*/−]|\s-\s|\\(?:times|div|cdot|frac|dfrac|tfrac)\b/u;
const works = (text: string): boolean => OPERATOR.test(text.replace(/\*\*/gu, ""));

/** the numbers a line works WITH: everything before its last "=" */
const operands = (line: string): number[] => numbersIn(line.slice(0, line.lastIndexOf("="))).map((n) => n.value);

/** the numbers as they are written, a fraction as its two: 48/132 gives 48 and 132, so its 4/11 is not a number it gave */
const written = (text: string): number[] => (normalizeGoldText(text).match(/\d+(?:\.\d+)?/gu) ?? []).map(Number);

const same = (a: number, b: number): boolean => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b));

/** a count the model is about to multiply: "**5 choices**", "$9-1=\mathbf{8}$ choices", "**8 parts**" */
const COUNTED = /^[^\p{L}]*\b(?:choices?|ways?|options?|parts?|possibilities)\b/iu;

/**
 * A bold that is a step on the way, never the answer: a number the question gave ("The book starts at **$40**", "The binary
 * number **1101** …", "**8 dimes**"), a count the model goes on to multiply ("**5 choices**"), an expression ("**6 × side²**"), or
 * a result worked on its own line that a later line works with ("12 − 3 = **9 litres per minute**" then "54 ÷ 9 = **6
 * minutes**"). A line that says "answer" is never a step, and an answer stated and then checked ("**72**", "72 ÷ 8 = 9") is
 * the answer.
 */
function isStep(line: string, said: string, after: readonly string[], given: readonly number[], asked: ReadonlySet<string>, last = false): boolean {
  if (/\banswer\b/iu.test(line)) return false;
  // "Final price: **$40**" to "Final price?" is the answer, though the question gave the 40
  if (asked.size > 1 && !/[×÷*^²³=]/u.test(said) && [...asked].every((w) => labelWords(line).has(w))) return false;
  const at = line.indexOf(said);
  const rest = line.slice(at + said.length).replace(/^[*}$\s]+/u, "");
  if (COUNTED.test(said.replace(/[\d.,\s]+/u, "")) || COUNTED.test(rest)) return true;
  if (/[×÷*^²³]|\\(?:times|cdot)\b/u.test(said) && !said.includes("=")) return true;
  const mine = numbersIn(said).map((n) => n.value);
  const worked = after.filter((l) => result(l) !== null && works(l.slice(0, l.lastIndexOf("="))));
  const fresh = worked.some((l) => !numbersIn(result(l)!).some((e) => [...given, ...mine].some((q) => same(e.value, q))));
  const bare = line.replace(/[^\p{L}\d]/gu, "") === said.replace(/[^\p{L}\d]/gu, "");
  if (!bare && fresh && written(said).every((n) => given.some((q) => same(n, q)))) return true;
  // the last thing the model bolds is only a step when it was given or counted: a result the model bolds last is where the reply ends
  if (last) return false;
  const forms = said.includes("%") ? mine.flatMap((n) => [n, n / 100]) : mine;
  // "48/132 = **4/11**" only restates the question's own fraction: that is the answer, not a working
  return works(line.slice(0, at).replace(/\d+\s*\/\s*\d+/gu, "")) && worked.some((l) => operands(l).some((o) => forms.some((f) => same(o, f))));
}

/** "1.  **20% off $75**" over its working is a heading, not an answer; the bold numbers in it state nothing */
const ITEM_HEADING = /^(?:[-*•]|\d+[.)])\s+\*\*[^*]*\p{L}{3,}[^*]*\*\*\W*$/u;

function withoutHeadings(lines: string[]): string[] {
  return lines.map((l, i) => (ITEM_HEADING.test(l) && result(lines[i + 1] ?? "") !== null ? l.replace(/\*\*/gu, "") : l));
}

/** "Explanation:", "Calculation:", "Here's how it works:" head the working under an answer already given; "Using the Euclidean
 *  algorithm:" does too, unless it works on to another number */
const HOW_HEAD = /^\W*(?:here['’]?s (?:how|why|the)\b.*|(?:explanation|calculations?|working|steps?|reason(?:ing)?|why)\W*)$/iu;
const USING_HEAD = /^\W*using\b[^=]*:\W*$/iu;

/** a line that is a list and nothing more: "They are: $1, 2, 3, 4, 6, 9, 12, 18, 36$" */
const LISTING = /^(?:[^\d=]*(?::|\bare)\s*)?[*$({[\\\s]*-?\d+(?:(?:\s*,\s*|\s*;\s*|\s+and\s+|\\[\s,;])+[*$({]*-?\d+[)}]*){3,}[^\p{L}\d=]*$/iu;

/** a line wholly in parentheses ("(68 × 9 = 612, then divide by 10)") glosses the line above; it commits nothing */
const gloss = (l: string): boolean => /^\(.*\)\W*$/u.test(l);

/** where a final with no bold answer ends: its last line that holds a number, read whole. A line after a result counts too:
 *  "34 × 0.85 = 28.9", then "So the final price is $34." states 34. */
function closing(lines: readonly string[], prompt: string): Region {
  const numbered = lines.filter((l) => /\d/u.test(l));
  const given = written(prompt), counts = askedUnit(prompt) !== null, asked = askedWords(prompt);
  const isGiven = (n: number): boolean => given.some((q) => same(n, q));
  const first = numbered[0] ?? "", opening = statedNumbers(first, prompt).map((n) => n.value);
  // "gcd(252, 198) = 18", "Using the Euclidean algorithm:", then its steps: the working under a stated answer
  const told = opening.some((n) => !isGiven(n)) || /^\W*-?[\d.,/]+\s*%?\W*\p{L}*\W*$/u.test(first);
  const ends = numbersIn(result(lines.findLast((l) => result(l) !== null) ?? "") ?? "").map((n) => n.value);
  const goesOn = ends.length === 1 && !opening.some((n) => same(n, ends[0]!));
  const how = told ? lines.findIndex((l, i) => i > 0 && (HOW_HEAD.test(l) || (USING_HEAD.test(l) && !goesOn))) : -1;
  // what stands under an answer already given and only bears it out: its check, a reason alone, the things the model counted, a
  // quantity beside the one asked for, or an equation that works back from its number to one the question gave ("The original
  // number is 80." "80 × 0.8 = 64")
  const worksBack = (l: string): boolean => {
    const back = result(first) === null && works(l) ? written(result(l) ?? "") : [];
    return back.length === 1 && isGiven(back[0]!) && operands(l).some((n) => !isGiven(n) && opening.some((o) => same(o, n)));
  };
  const bearsOut = (l: string): boolean =>
    CHECK_HEAD.test(l) || /^\W*验证/u.test(l) || reasonAlone(l) || /\b(?:factor|to avoid|avoids?)\b/iu.test(l) || (counts && LISTING.test(l)) || besideAsked(l, asked) || worksBack(l);
  // under a working head only a sentence that concludes states anything more
  const concludes = (l: string): boolean => lines.indexOf(l) > how && !ITEM.test(l) && /\b(?:so|therefore|thus|hence|final|answer)\b/iu.test(l);
  const stated = numbered.filter((l, i) => i === 0 || (!bearsOut(l) && (how < 0 || concludes(l))));
  const committed = stated.filter((l) => !gloss(l));
  const lastNum = (committed.length ? committed : numbered).at(-1)!;
  // a closing DISPLAY_RESULT ("$$9 \times 10 = 90$$") followed only by a short noun/unit phrase ("3-digit palindromes.") or by
  const disp = committed.findLastIndex((l) => DISPLAY_RESULT.test(l));
  if (disp >= 0 && disp === committed.length - 2 && !/^\$\$|[=,]|(?:\b(?:is|are|was|were|gives?|equals?|answer|total)\b)/iu.test(lastNum) && (lastNum.split(/\s+/u).length <= 4 || /^\p{Ll}/u.test(lastNum))) {
    return { text: texFrac(committed[disp]!), how: "last-number-line" };
  }
  if (committed.length === 2 && /^\s*-?\d+(?:\.\d+)?%\s*$/u.test(committed[0]!) && /^\s*[\d.,]+\s*[÷/]\s*[\d.,]+\s*=\s*[\d.,]+\s*$/u.test(committed[1]!)) {
    return { text: committed[0]!, how: "last-number-line" };
  }
  return { text: DISPLAY_RESULT.test(lastNum) ? texFrac(lastNum) : lastNum, how: "last-number-line" };
}

/** "Answer: 112", and a later "So the answer is 102." ; never "a common wrong answer is 1 dollar" */
const ANSWERS = /^(?:.*[*\s])?(?<!\b(?:wrong|incorrect|common|intuitive|tempting|naive)\s)answer\s*(?:[:：]|(?:is|=)\s*(?:simply|just|exactly|therefore|thus|then)?\s*[:=]?(?=\s*[$*\\({\s]*-?\d))\s*(.*)$/iu;

/** {"answer": 112, "check": 102}: the answer is the one the model names so */
function jsonAnswer(content: string): string | null {
  const body = content.replace(/^\s*```\w*\s*|\s*```\s*$/gu, "");
  if (!/^\s*\{/u.test(body)) return null;
  try {
    const said: unknown = Object.entries(JSON.parse(body) as object).find(([k]) => /^(?:final[ _]?)?answer$/iu.test(k))?.[1];
    return typeof said === "number" || typeof said === "string" ? String(said) : null;
  } catch {
    return null;
  }
}

/** its turn's raw markup leaked into the final: "<|message_model|> …thinking…<|end_message|><|message_model|><|content_text|>40 mph.<|end_message|>" */
const MARKUP = /<\|[a-z_]+\|>/u;

export function answerRegion(content: string, prompt = ""): Region {
  // the leaked turn's answer is what follows its last <|content_text|> seam; a leak with no seam ("<|message_model|> with
  // one line ANSWER: <your answer>. Write one line only…") is its reasoning whole and commits to nothing
  if (MARKUP.test(content || "")) {
    const at = content.lastIndexOf("<|content_text|>");
    if (at < 0) return { text: "", how: "none" };
    content = content.slice(at + "<|content_text|>".length).replace(/<\|[a-z_]+\|>[\s\S]*$/u, "");
  }
  // "$$" on a line of its own, the working under it, "$$" again: one display, one line
  content = (content || "").replace(/^[ \t]*\$\$[ \t]*\n([^$]*?)\n[ \t]*\$\$[ \t]*$/gmu, (_m, body: string) => `$$$$${body.replace(/\s*\n\s*/gu, " ").trim()}$$$$`);
  const json = jsonAnswer(content);
  if (json !== null) return { text: json, how: "answer-line" };
  const all = (content || "").split("\n").map((l) => l.trim()).filter(Boolean);
  const lines = all.some((l) => /(?:^|\*|\s)answer\s*[:：]/iu.test(l)) ? all : withoutHeadings(beforeAsides(beforeCheck(all), askedWords(prompt)));
  content = lines.join("\n");
  const back = correction(all, prompt);
  // "**Answer: 40 mph**", then "Thus the average speed for the round trip is **45 mph**.": a later sentence that names all that
  // was asked and bolds a number is where the reply ends, whatever the model opened with
  const words = askedWords(prompt);
  const ending = words.size < 2 || lastBoxed(content) !== null ? undefined : lines.findLast((l, i) => i > 0 && !ITEM.test(l) && !gloss(l) && !ASIDE_HEAD.test(l) && !l.includes("=") && lastBoldNumber(l) !== null && [...words].every((w) => labelWords(l).has(w)));
  for (let i = lines.length - 1; i > (back?.at ?? (ending === undefined ? -1 : lines.lastIndexOf(ending))); i--) {
    const m = ANSWERS.exec(lines[i]!.replace(/^\*\*answer\s*[:：]?\s*\*\*/iu, "Answer: "));
    // "ANSWER: <your answer>. Write one line only." is the prompt's own template leaked into its turn, not a commit
    if (m && m[1]!.replace(/\*\*/gu, "").trim() && !/^\s*</u.test(m[1]!)) return { text: lastBoldNumber(m[1]!) ?? m[1]!.replace(/\*\*/gu, "").trim(), how: "answer-line" };
  }
  if (back !== null) return { text: back.text, how: "correction" };
  if (ending !== undefined) return { text: lastBoldNumber(ending)!, how: "bold" };
  const boxed = lastBoxed(content || "");
  if (boxed !== null && boxed.trim()) return { text: boxed, how: "boxed" };
  // an Answer heading ("## Answer", "**Answer**", "Final Answer:") commits the line under it, before any bold in the working
  // ("**7**", the GCD): "## Answer" then "$$\frac{14}{35} = \frac{2}{5}$$"
  const head = lines.findLastIndex((l) => ANSWER_HEAD.test(l));
  // "## Answer", "… so it takes:", "**24 hours** …": a line that ends on a colon hands the answer to the next one
  const under = head >= 0 && /:\W*$/u.test(lines[head + 1] ?? "") && !ITEM.test(lines[head + 1]!) && /\d/u.test(lines[head + 2] ?? "") ? head + 2 : head + 1;
  if (head >= 0 && under < lines.length && /\d/u.test(lines[under]!)) return { text: texFrac(lines[under]!), how: "answer-heading" };
  const given = written(prompt), asked = askedWords(prompt);
  const bold = lastBoldNumber(content || "");
  if (bold !== null) {
    // "...the remainder is **1**. Wait, earlier I said 1, that was wrong ... So answer is 7." or a bold list item
    // ("- **3 longer diagonals**") then "Total: 6 + 3 = 9." The bold was a draft or a part; a later line that states
    // "answer is <number>" or opens "Total" with a number is where the reply ends.
    const boldAt = lines.findLastIndex((l) => lastBoldNumber(l) !== null);
    // A final that OPENS on its bold answer ("The average speed is **40 mph**.") has committed; a "Total time = d/20"
    // in the working after it is a step, not the answer. Only "answer is" overrules an opening bold.
    const opened = boldAt === 0 && !ITEM.test(lines[0]!);
    // A final that OPENS on its bold answer ("**The last digit is 1.**", "**Fraction of red marbles: 5/8**") and bolds
    // only list items after it (the cycle 7, 9, 3, 1 · "Red marbles = **5**") committed at its opening line.
    const first = lastBoldNumber(lines[0] ?? "");
    // ... and a later bold on a line that names ANOTHER quantity ("Compound interest earned = **$157.63**" after "Amount =
    // … **$1,157.63**", "the total discount is **21.76%**" after "Final price: **85.184**") does not overrule it
    // (a later line that restates a word of the opening sentence does: "of the original price" -> "The original price was
    const opening = labelWords(lines[0] ?? "");
    const openAll = new Set(((lines[0] ?? "").replace(/\\[A-Za-z]+/gu, " ").toLowerCase().match(/\p{L}{4,}/gu) ?? []).map((x) => x.replace(/s$/u, "")));
    const another = (l: string): boolean => opening.size > 0 && labelWords(l).size > 0 && [...labelWords(l)].every((w) => !opening.has(w) && !openAll.has(w));
    if (first !== null && !ITEM.test(lines[0]!) && !(isStep(lines[0]!, first, lines.slice(1), given, asked) && (boldAt > 0 || lines.slice(1).some((l) => /\d/u.test(l)))) && lines.slice(1).every((l) => lastBoldNumber(l) === null || ITEM.test(l) || another(l))) {
      return { text: first, how: "bold" };
    }
    for (let i = lines.length - 1; i > boldAt; i--) {
      // a line wholly in parentheses glosses; "(A common wrong answer is 1 dollar …)" commits nothing
      if (/^\(.*\)\W*$/u.test(lines[i]!)) continue;
      if (/\banswer\s+(?:is|=)\s*[:=]?\s*\S*\d/iu.test(lines[i]!) || (!opened && /^\W*(?:in\s+)?total\b.*\d/iu.test(lines[i]!))) return { text: lines[i]!, how: "answer-statement" };
    }
    // "The amount after 3 years is **$1,157.63**." then "Interest earned = **$157.63**.": the question asks "What is the
    // amount?", so the line that names what was asked is the answer, and the last bold answers something else
    const names = (l: string): boolean => [...labelWords(l)].some((w) => asked.has(w));
    if (asked.size > 0 && !names(lines[boldAt]!)) {
      const told = lines.slice(0, boldAt).findLast((l) => /\bis\W*\*\*[^*]*\d/iu.test(l) && names(l) && lastBoldNumber(l) !== null);
      // only a line that names a quantity of its own and works it out from the answer above ("Interest earned = $1,157.63 - …")
      if (told !== undefined && /^[^=\d]*\p{L}{4,}[^=\d]*=/u.test(lines[boldAt]!)) return { text: lastBoldNumber(told)!, how: "bold" };
    }
    // a closing display equation after a bold in the working ("* **8 litres**" then "$$\frac{8}{50} \times 100 = 16\%$$"), or
    // any closing result after a bold that was a step ("**5 choices**", "**1101**", "**40 minutes**"), is where the model committed
    const after = lines.slice(boldAt + 1);
    if (isStep(lines[boldAt]!, bold, [lines[boldAt]!.slice(lines[boldAt]!.lastIndexOf(bold) + bold.length), ...after], given, asked, true)) {
      if (after.some((l) => result(l) !== null)) return closing(after, prompt);
    }
    if (!opened && after.some((l) => DISPLAY_RESULT.test(l))) return closing(after, prompt);
    return { text: bold, how: "bold" };
  }
  if (lines.some((l) => /\d/u.test(l))) return closing(lines, prompt);
  if (lines.length) return { text: lines[lines.length - 1]!, how: "last-line" };
  return { text: "", how: "none" };
}

const NUM = /-?\d+(?:\.\d+)?(?:\s*\/\s*\d+(?:\.\d+)?)?/gu;

const SUP: Record<string, string> = { "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁻": "-" };

/** a digit carrying a superscript is a power: 10¹⁶ is 1e16 and 6² is 36, never the bare base (10¹⁶ read as "10" passed gold 10).
 *  A caret power is the same power: 10^16 · 10^{16} · 2^{-3} */
function powerOut(text: string): string {
  const pow = (base: string, exp: string): string => {
    const v = Number(base) ** Number(exp);
    return Number.isFinite(v) ? v.toLocaleString("en-US", { useGrouping: false, maximumFractionDigits: 20 }) : base;
  };
  text = text.replace(/(\d+(?:\.\d+)?)\s*\^\s*(?:\{\s*(-?\d+)\s*\}|(-?\d+))/gu, (_m, base: string, a?: string, b?: string) => pow(base, (a ?? b)!));
  return text.replace(/(\d+(?:\.\d+)?)([⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)/gu, (_m, base: string, sup: string) => {
    const v = Number(base) ** Number([...sup].map((c) => SUP[c]).join(""));
    return Number.isFinite(v) ? v.toLocaleString("en-US", { useGrouping: false, maximumFractionDigits: 20 }) : base;
  });
}

/** a mixed number 2\frac{2}{3} is 2⅔ (8/3), never 2 then 2/3 (or 22/3 once the frac is flattened) */
function mixedOut(text: string): string {
  return text.replace(/(?<![\d.])(\d+)\s*\\frac\{(\d+)\}\{(\d+)\}/gu, (_m, w: string, a: string, b: string) =>
    Number(b) ? String(Number(w) + Number(a) / Number(b)) : _m);
}

function preClean(text: string): string {
  return powerOut(mixedOut(text.replace(/\\[dt]frac/gu, "\\frac")))
    .replace(/[₀-₉]+/gu, "")
    .replace(/[⁰-⁹⁻]+/gu, "");
}

/** "1 hour 12 minutes", "2 h 40 min" — the hours they are, as one more number the final said */
function durationHours(text: string): number | null {
  const m = /(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b[\s,and]*(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|m)\b/iu.exec(normalizeGoldText(text));
  return m ? Number(m[1]) + Number(m[2]) / 60 : null;
}

/** "It is not 102 but 112", "divisible by 2 but not by 3": a number the model denies is not one the model states */
const DENIED = /(?:\bnot\b|\bnever\b|n['’]t\b)\s+(?:(?!but\b)[^\s,;:.!?\d]+\s+){0,4}?[^\s,;:!?\p{L}]*\d[\d.,]*/giu;

/** "$28.90? No, it is $27.20.", "102 is a common mistake; it is 112": a number the model asks about or calls wrong is not its answer */
const DOUBTED = /[^.!?]*\?\s*(?=(?:no|wait)\b)|(?:^|(?<=[.;,!?]\s))(?:[^.;,!?]|[.,](?=\d))*\d(?:[^.;,!?]|[.,](?=\d))*\b(?:mistake|wrong|incorrect|error)\b[^.;,!?]*(?:[.;,!?]|$)/giu;
const affirmed = (line: string): string => line.replace(DOUBTED, " ").replace(DENIED, " ");

/** "9 divisors: 1, 3, 9", "The primes are 41, 43 and 47": what the model lists spells an answer out */
const LISTED = /(?::|\bare)\s*[*$({[\\]*-?\d+[^\p{L}=]*?(?:,\s|;|&|\band\b)[^\p{L}=]*\d+(?:[^\p{L}=]|\band\b|\\[a-z]+)*$/iu;

/** a quantity beside the one asked for: "The interest earned is $157.63", "$157.63 in interest", "so the next gap is 6" */
const BESIDE = /\b(?:interest|savings?)(?: earned)?\s*(?:\bis\b|=|:)?\s*(?:about|approximately|roughly)?[^.\p{L}\d]*\d|\bdiscount\b[^.;,:=\d]{0,20}\bis\b[^.\p{L}\d]*\d[\d.]*\W{0,3}%|\d[*$\s]*(?:in|of) (?:interest|savings?)\b|\b(?:gaps?|steps?|differences?|increments?)\b[^.;,:=\d]{0,20}(?:\bis\b|\bare\b)?[^=]*\d[^=]*$/iu;
const besideAsked = (part: string, asked: ReadonlySet<string>): boolean => BESIDE.test(part) && ![...asked].some((w) => /^(?:interest|discount|saving|gap|step|difference|increment)/u.test(w));

/** what the question counts: "How many ordered pairs of …" -> pair, "in how many years will …" -> year */
function askedUnit(prompt: string): string | null {
  const phrase = /\bhow many ((?:\p{Ll}+ ){0,3}?\p{Ll}+) (?:of|are|is|does|do|did|will|would|to|for|can|could|have|has|in|past|must|from)\b/iu.exec(prompt)?.[1];
  return phrase?.split(" ").at(-1)!.replace(/s$/u, "") ?? null;
}

/** the letter the question asks for: "what is x?", "How old is A now?" */
const askedLetter = (prompt: string): string | null => /\b(?:what|how old) is ([A-Za-z])\b(?!\s+\p{Ll}+ of\b)/iu.exec(prompt)?.[1] ?? null;

/** a line with only its bold numbers left in it */
const boldOnly = (line: string): string => line.split("**").map((part, i) => (i % 2 ? part : part.replace(/\d[\d.,]*/gu, " "))).join("**");

type Said = ReturnType<typeof numbersIn>[number];

/** a line without the marks that carry digits but state no number: 13_{10}, m s⁻¹, "2 2/3" as one number, 3 × 10^3 as 3000 */
function plainNumbers(line: string): string {
  return powerOut(mixedOut(line.replace(/\*\*/gu, "").replace(/\\[()[\]]/gu, "$").replace(/⁄/gu, "/").replace(/\\[dt]frac/gu, "\\frac")
    .replace(/_\s*(?:\{\s*\d+\s*\}|\d+)/gu, "")
    .replace(/(\p{L}\}?)\s*(?:\^\s*(?:\{\s*[-−]?\d+\s*\}|[-−]?\d+)|⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)/gu, "$1")
    .replace(/(\d+(?:\.\d+)?)\s*(?:×|x|\*|·|\\times|\\cdot)\s*10\s*(?:\^\s*\{?\s*(-?\d+)\s*\}?|([⁰¹²³⁴⁵⁶⁷⁸⁹]+))/giu,
      (_m, a: string, e?: string, s?: string) => String(Number(a) * 10 ** Number(e ?? [...s!].map((c) => SUP[c]).join(""))))
    .replace(/(?<![\d./])(\d+)\s+(\d+)\s*[/⁄]\s*(\d+)(?![\d/])/gu, (m, w: string, a: string, b: string) => (Number(a) < Number(b) ? String(Number(w) + Number(a) / Number(b)) : m))
    .replace(/(\d+) out of (\d+)/giu, "$1/$2")));
}

/**
 * The number a line states, not every number in it: "18 is 75% of 24" states 75, "75% of 24 is 18, so the answer is 133%"
 * states 133. Out go what the model denies, its check, glosses (in parentheses, after a dash or "because"), what the model lists, and a
 * quantity beside the one asked for. Of the rest it is what the line works out to, or the last number, or the last that the
 * question did not give.
 */
function statedNumbers(line: string, prompt: string): Said[] {
  // a cut that would leave no number is not made: "Since 40 ÷ 8 = 5" alone still states 5
  const cut = (s: string, out: RegExp | string): string => { const kept = s.replace(out, " "); return /\d/u.test(kept) ? kept : s; };
  let t = affirmed(plainNumbers(line));
  if (!/\d/u.test(t)) return [];
  t = cut(t, /(?<=[.!?)]\s)(?:(?:Check|Verify|Verification|Let me (?:recalculate|check|verify|double-check)[^:.]*)\s*:|Note\b|验证)[\s\S]*$/u);
  for (let was = ""; was !== t; ) { was = t; t = cut(t, /\([^()]*\)/gu); }
  t = cut(t, /(?<=[^.!?\s])\s*[,;]?\s*(?:\bbecause\b[\s\S]*|\bsince\b[^,]*|\bi\.\s?e\.[\s\S]*)$/u);
  if (new Set(numbersIn(t.split(/\s[—–]\s/u)[0]!).map((n) => n.value)).size === 1 && !/\s[—–]\s.*\b(?:no|wait|actually|but|rather|sorry)\b/iu.test(t)) t = cut(t, /\s(?:—\s|–\s(?=[^\d]*\p{L}))[\s\S]*$/u);
  const asked = askedWords(prompt);
  for (const part of t.split(/(?<=[.;,:])\s+/u)) if (besideAsked(part, asked)) t = cut(t, part);
  t = cut(t, /\b(?:if |when )?rounded to [^.,;]*|\bto (?:\d+|two|three) decimals?(?: places)?/giu);
  // "… the smaller integer is 12. If negative integers are allowed, it can be -13.": the second answers another question
  t = cut(t, /[.!][\s*)]*\sIf\b(?![\s\S]*(?:=|\b(?:so|therefore|thus|hence)\b))[\s\S]*$/iu);
  t = cut(cut(t, LISTED), /-?\d+(?:,\s*-?\d+)*,\s*(?:\\[lc]?dots|…|\.{3})(?:\s*,?\s*-?\d+)?|-?\d+(?:,\s+(?:and\s+)?[+-]?\d+){2,}/gu);
  // "16%. 0.2 L + 0.6 L = 0.8 L": a bare number and its unit, then only working
  const bare = /^\W*(-?[\d.,/]+\s*(?:%|(?:\p{L}+\s?){1,2}))\.\s+(\S.*)$/u.exec(t) ?? /^\W*(-?[\d.,/]*\d)\.\s+(\d.*)$/u.exec(t);
  const alone = bare ? numbersIn(bare[1]!) : [];
  if (bare && !/\b(?:so|is|are|no|wait|actually|but|therefore|thus|final|then|add)\b/iu.test(bare[2]!) && !operands(bare[2]!).some((o) => alone.some((n) => same(n.value, o)))) return alone;
  const ns = numbersIn(t);
  if (ns.length < 2) return ns;
  const given = numbersIn(prompt);
  const isFresh = (n: Said): boolean => !given.some((q) => sameNumber(n, q.value));
  const one = (found: Said[]): Said[] | null => (new Set(found.map((n) => n.value)).size === 1 ? [found[0]!] : null);
  const NUMBER = String.raw`(-?\d[\d.,]*(?:\s*\/\s*\d[\d.]*)?)`;
  const all = (re: RegExp, s = t): Said[] => [...s.matchAll(re)].flatMap((m) => numbersIn(m[1]!));
  const letter = askedLetter(prompt);
  const solved = letter && one(all(new RegExp(String.raw`(?<![\p{L}\d\\])${letter}\s*(?:=|\bis\b)\s*[$\\]*${NUMBER}(?!\s*[-+−×*/^\\(=]|\.?\d|\p{L}|\s*(?:years? |times )?(?:older|younger|more|less|times)\b)`, "gu")));
  if (solved) return solved;
  // "n = 50, so the sum is 50² = 2500" ends at what it works out to; "x + 2 = 9, giving 7" goes on, and ends at 7
  const flat = texFrac(t);
  const end = new RegExp(String.raw`=\s*[^\d\p{L}=]{0,4}${NUMBER}[^\d=]*$`, "u").exec(flat);
  if (end) {
    const results = all(new RegExp(String.raw`=\s*[^\d\p{L}=]{0,4}${NUMBER}(?!\s*[-+−×*/^(]|\.?\d)`, "gu"), flat);
    if (results.some(isFresh)) return [numbersIn(end[1]!).at(-1)!, results.filter(isFresh).at(-1)!];
  }
  const unit = askedUnit(prompt);
  // "In 20 years the father will be 56 and the son will be 28" to "In how many years": the count is the one said the same way
  const said = /\bin how many\b/iu.test(prompt) ? String.raw`\b(?:in|after)\W+` : "";
  const counted = unit && one(all(new RegExp(String.raw`${said}${NUMBER}[\s*$°-]*(?:\p{L}+[- ]){0,3}?${unit}`, "giu")).filter(isFresh));
  if (counted && ns.filter(isFresh)[0]!.value === counted[0]!.value) return counted;
  const found = one(all(new RegExp(String.raw`(?<!\b(?:for|with|if|at|when|where|here)\W{0,3})(?<![\p{L}\d\\])[a-z]\s*=\s*${NUMBER}(?!\s*[-+−×*/^\\(=]|\.?\d)(?![\s\S]*(?:=|\b(?:so|thus|hence|therefore|is)\b))`, "giu")));
  if (found) return found;
  const fresh = ns.filter(isFresh).at(-1);
  return fresh === undefined ? [ns.at(-1)!] : [ns.at(-1)!, fresh];
}

/** "The triangle has **three** edges": a number said in a word, read only where the model wrote no digit at all */
const WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"];

function wordNumber(content: string, region: string, prompt: string): number | null {
  if (/\d/u.test(content) || /\bnot\b|n['’]t\b|\bnever\b/iu.test(region)) return null;
  const flat = (s: string): string[] => s.toLowerCase().match(/[\p{L}\d]+/gu) ?? [];
  const said = flat(region), asked = flat(prompt).map((w) => WORDS[Number(w)] ?? w);
  const at = said.flatMap((w, i) => (w !== "one" && WORDS.includes(w) ? [i] : []));
  if (at.length !== 1) return null;
  const [i] = at as [number];
  // "All but nine die" only says the question again; "three vertices" counts something it did not ask about
  if (i > 0 && asked.some((w, j) => w === said[i] && asked[j - 1] === said[i - 1])) return null;
  const counts = said[i + 1];
  return counts === undefined || asked.includes(counts) ? WORDS.indexOf(said[i]!) : null;
}

export function numbersIn(text: string): { value: number; decimals: number }[] {
  // "2 145" / "2,145": a thousands group (thin or plain space, or comma) is one number, not two
  const s = normalizeGoldText(preClean(text)).replace(/(\d)[ ,](?=\d{3}(?!\d))/gu, "$1");
  const out: { value: number; decimals: number }[] = [];
  for (const m of s.matchAll(NUM)) {
    const tok = m[0].replace(/\s+/gu, "");
    if (tok.includes("/")) {
      const [a, b] = tok.split("/").map(Number);
      if (b) out.push({ value: a! / b, decimals: 12 });
    } else {
      const dot = tok.indexOf(".");
      out.push({ value: Number(tok), decimals: dot < 0 ? 0 : tok.length - dot - 1 });
    }
  }
  return out;
}

function splitCommaLists(text: string): string {
  return text.replace(/\d+(?:,\d+)+/gu, (run) => {
    const parts = run.split(",");
    return parts[0]!.length <= 3 && parts.slice(1).every((x) => x.length === 3) ? run : parts.join(", ");
  });
}

/** equal, or the candidate is the gold rounded to the candidate's own (deliberate, ≥2) decimal places */
function sameNumber(c: { value: number; decimals: number }, g: number, tol?: number): boolean {
  if (tol !== undefined) return Math.abs(c.value - g) <= tol;
  if (Math.abs(c.value - g) <= 1e-9 * Math.max(1, Math.abs(g))) return true;
  if (c.decimals >= 2 && c.decimals < 12) return Math.abs(c.value - g) <= 0.5 * 10 ** -c.decimals + 1e-12;
  return false;
}

/** an impossible-class gold, and its ways of saying it: "No such woman exists", "cannot exist", "does not exist" */
const IMPOSSIBLE_GOLD = /\b(?:impossible|no solution|no consistent|no valid|inconsistent|contradict\w*)\b/iu;
const NO_SUCH = /\bno such\b[^.]*\bexists?\b|\bcannot exist\b|\bcan['’]t exist\b|\bdoes(?:n['’]t| not) exist\b/iu;

/** a gold or alt that is ONE number (units allowed) gives a gold number; a phrase with several stays a phrase */
function goldForms(grade: AnswerGrade): { numbers: number[]; phrases: string[] } {
  const numbers: number[] = [];
  const phrases: string[] = [...(grade.phrases ?? [])];
  // an accepted wording that is one number ("0.50") is an accepted number: "0.5 dollars" says it
  for (const ph of grade.phrases ?? []) {
    const ns = numbersIn(ph);
    if (ns.length === 1 && grade.match === "number" && /^[\s$€£\d.,]+$/u.test(ph)) numbers.push(ns[0]!.value);
  }
  for (const g of [grade.gold, ...grade.gold_alts]) {
    const ns = numbersIn(g);
    if (ns.length === 1) numbers.push(ns[0]!.value);
    else if (ns.length > 1 && grade.match !== "sequence") phrases.push(g);
  }
  return { numbers, phrases };
}

const words = (s: string): string[] =>
  normalizeGoldText(s)
    .replace(/\b(a|an|the|and|one)\b/gu, " ")
    .split(/[,;/]|\s+/u)
    .map((w) => w.replace(/[^a-z0-9.\-]/gu, ""))
    .filter(Boolean);

export interface StrictResult {
  readonly ok: boolean | null;
  readonly region: Region;
  readonly said: string;
}

export function strictMatch(grade: AnswerGrade, content: string, prompt = ""): StrictResult {
  const region = answerRegion(content, prompt);
  const said = region.text.slice(0, 160);
  if (!region.text) return { ok: false, region, said };
  const { numbers, phrases } = goldForms(grade);
  // "the pen costs **$0.50** (50 cents), and the notebook costs **$2.50**": the play's accepted wording said on the
  // line that holds the committed bold is said; the last bold alone would read the notebook
  const boldLine = region.how === "bold" ? (content.split("\n").filter((l) => l.includes(`**${region.text}**`)).at(-1) ?? "") : "";
  const phraseHit = phrases.some((p) => goldHit(p, affirmed(region.text)) || (boldLine !== "" && goldHit(p, affirmed(boldLine))));
  switch (grade.match) {
    case "text":
      // play's accepted wordings; an impossible-class gold reads "no such … exists" in the answer line
      return { ok: goldHit(grade.gold, content, grade.gold_alts) || phrases.some((p) => goldHit(p, content))
        // "Which is larger, 3/4 or 2/3?" "3/4": the model names the one the gold says is larger, and nothing else
        || (/^\S+$/u.test(normalizeGoldText(region.text)) && normalizeGoldText(grade.gold).startsWith(`${normalizeGoldText(region.text)} is `))
        || (IMPOSSIBLE_GOLD.test([grade.gold, ...grade.gold_alts].join(" ")) && NO_SUCH.test(region.text)), region, said };
    case "number": {
      // the number the model states, on the line the model committed at; one that only stands beside it proves nothing. A bold answer is
      // read with its line too: "So there are **3** prime numbers: **41, 43, and 47**."
      const text = region.how === "answer-line" ? (/^\W*-?[\d.,/]*\d\s*(?:%|(?:\p{L}+\s?){1,2})?(?=\.\s)(?!.*\b(?:no|wait|actually|but|rather)\b)/iu.exec(region.text)?.[0] ?? region.text) : region.text;
      const stated = [...statedNumbers(text, prompt), ...(boldLine ? statedNumbers(boldOnly(boldLine), prompt) : [])];
      const dur = durationHours(region.text);
      const word = wordNumber(content, region.text, prompt);
      const ok =
        stated.some((n) => numbers.some((g) => sameNumber(n, g, grade.tol))) ||
        (dur !== null && numbers.some((g) => Math.abs(dur - g) <= 1e-6)) ||
        (word !== null && numbers.includes(word)) ||
        phraseHit;
      return { ok, region, said };
    }
    case "sequence": {
      // a list the model wrote as bold bullets ("- **28** - **30** - **32**") commits to the bold numbers, in order
      const bolds = region.how === "bold" ? [...content.matchAll(/\*\*([^*\n]+)\*\*/gu)].map((m) => m[1]!).filter((t) => /\d/u.test(t)) : [];
      const forms = [grade.gold, ...grade.gold_alts].map((g) => numbersIn(g).map((n) => n.value)).filter((f) => f.length > 1);
      // "The integers are:", "28, 30, 32", then the equation that finds them: a list alone on its line is the list the model gave
      const alone = content.split("\n").map((l) => l.trim()).filter((l) => /^[*$]*-?\d+(?:\s*,\s*(?:and\s+)?-?\d+)+[*$.]*$/u.test(l));
      const list = region.how === "last-number-line" && numbersIn(region.text).length < 2 && alone.length === 1 ? alone[0]! : region.text;
      const ns = numbersIn(splitCommaLists(bolds.length > 1 ? bolds.join(", ") : list));
      const ok = forms.some((f) => {
        for (let i = ns.length - f.length; i >= 0; i--) {
          if (f.every((v, j) => sameNumber(ns[i + j]!, v, grade.tol))) return true;
        }
        return false;
      });
      return { ok, region, said };
    }
    case "set": {
      const got = words(region.text).sort();
      const ok = [grade.gold, ...grade.gold_alts].some((g) => {
        const want = words(g).sort();
        return want.length === got.length && want.every((w, i) => w === got[i]);
      });
      return { ok, region, said };
    }
    case "choice": {
      const opts = [...(grade.options ?? [])].sort((x, y) => y.length - x.length);
      const esc = (o: string): string => normalizeGoldText(o).replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");
      const nameIn = (text: string): string[] => {
        let rest = ` ${normalizeGoldText(text)} `;
        const found: string[] = [];
        for (const o of opts) {
          const re = new RegExp(`(?<![a-z0-9])${esc(o)}(?![a-z0-9])`, "u");
          if (re.test(rest)) {
            found.push(o);
            rest = rest.replace(re, " ");
          }
        }
        return found;
      };
      let named = nameIn(region.text);
      // An answer and its explanation: "the speaker's daughter (the speaker is its mother)" · "daughter; i.e., the
      // speaker is that woman's mother". The options named only in the explanation are not the answer.
      if (named.length > 1) {
        const stated = nameIn(region.text.replace(/\([^)]*\)/gu, " ").replace(/[;,]?\s*(?:i\.e\.|\b(?:that is|because|since|meaning|which means)\b)[\s\S]*$/iu, ""));
        if (stated.length === 1) named = stated;
      }
      // No ANSWER line, and the text names several options. A reply that LEADS with one ("Yes, because ... so no rils
      // ended on the option in its last clause, unless that clause negates it ("Friday, not Monday").
      if (named.length > 1 && region.how !== "answer-line") {
        const text = normalizeGoldText(region.text);
        const lead = named.filter((o) => new RegExp(`^\\W*${esc(o)}\\s*(?:[,.:;!\\u2014-]|$)`, "u").test(text));
        const clause = region.text.split(/[,;:.!?]|\s[-\u2013\u2014]\s/u).map((c) => c.trim()).filter(Boolean).at(-1) ?? "";
        const last = nameIn(clause);
        if (lead.length === 1) named = lead;
        else if (last.length === 1 && !/\b(?:not|never|neither|nor|instead of|rather than)\b|n't/iu.test(clause)) named = last;
      }
      const ok = named.length === 1 && normalizeGoldText(named[0]!) === normalizeGoldText(grade.gold);
      return { ok, region, said: named.length > 1 ? `ambiguous: ${named.join(" / ")}` : said };
    }
  }
}
