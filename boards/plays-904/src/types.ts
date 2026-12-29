// SPDX-License-Identifier: Apache-2.0
// The shapes of the board: a play, how it is graded, an answer to it, and a verdict.

export type Facet = "math" | "reasoning" | "science" | "coding" | "swe" | "agentic";

export interface Play {
  readonly id: string;
  readonly facet: Facet;
  readonly sub: string;
  readonly tier: "easy" | "medium" | "hard";
  readonly prompt: string;
  readonly grade: AnswerGrade | CodeGrade | RubricGrade | ToolCallsGrade;
  readonly gold: string;
  readonly gold_alts: readonly string[];
}

export interface AnswerGrade {
  readonly kind: "answer";
  readonly gold: string;
  readonly gold_alts: readonly string[];
  /** number: the number stated · sequence: the numbers in order · set: the items in any order · choice: exactly one of
   *  `options`, and it is the gold · text: the gold's words */
  readonly match: "number" | "sequence" | "set" | "choice" | "text";
  readonly tol?: number;
  readonly options?: readonly string[];
  /** other accepted wordings ("50 cents" beside 0.5) */
  readonly phrases?: readonly string[];
  readonly answer_line?: boolean;
}

export interface CodeTest {
  readonly expr: string;
  readonly expect: unknown;
}

export interface CodeGrade {
  readonly kind: "code";
  readonly lang: "javascript";
  readonly entry: string;
  readonly tests: readonly CodeTest[];
  /** a solution that passes every test */
  readonly ref: string;
  /** on a repair play, the broken code the model was handed; it fails at least one test */
  readonly given?: string;
  readonly rubric?: { readonly conventions?: readonly Rule[]; readonly anti_patterns?: readonly Rule[] };
  readonly quality?: unknown;
}

export interface Rule {
  /** require and forbid decide the pass; prefer never fails an answer */
  readonly kind?: "require" | "forbid" | "prefer";
  readonly pattern: string;
  readonly label: string;
  readonly points: number;
}

export interface RubricGrade {
  readonly kind: "rubric";
  readonly rules: readonly Rule[];
  readonly max_chars?: number;
}

export type ArgMatch =
  | { readonly eq: string }
  | { readonly contains: string }
  | { readonly regex: string }
  | { readonly evaluates: number }
  | { readonly present: true }
  /** left out, empty, or the repository root */
  | { readonly absent: true };

export interface ExpectedCall {
  readonly tool: string;
  readonly args: Readonly<Record<string, ArgMatch>>;
}

export interface ToolCallsGrade {
  readonly kind: "tool_calls";
  readonly tools: readonly string[];
  /** every accepted plan; the best match is the grade */
  readonly plans: readonly (readonly ExpectedCall[])[];
  readonly order: "strict" | "any";
  readonly tolerate?: readonly string[];
  /** a call to one of these is made before its input could be known */
  readonly premature?: readonly string[];
  readonly look_first?: LookFirst;
}

/** A reply that only reads before it acts is answered from the play's own small repository, and the model is asked again. */
export interface LookFirst {
  readonly tools: readonly string[];
  readonly on?: ArgMatch;
  readonly world: { readonly files: Readonly<Record<string, string>>; readonly dirs?: readonly string[] };
  readonly rounds?: number;
}

export interface Look {
  readonly content: string;
  readonly reasoning?: string;
  readonly result: string;
}

export interface Answer {
  readonly play_id: string;
  readonly content: string;
  readonly reasoning?: string;
  readonly finish?: string | null;
  readonly completion_tokens?: number | null;
  readonly secs?: number;
  readonly error?: string | null;
  /** the replies that only read, in order; `content` is the reply after them */
  readonly looks?: readonly Look[] | null;
}

export interface Verdict {
  readonly id: string;
  readonly facet: Facet;
  readonly sub: string;
  readonly tier: string;
  readonly answered: boolean;
  readonly pass: boolean;
  readonly detail: string;
}
