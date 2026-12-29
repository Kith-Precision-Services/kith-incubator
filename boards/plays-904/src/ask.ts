// SPDX-License-Identifier: Apache-2.0
// Ask a model one play over any OpenAI-compatible chat endpoint. An agentic play goes out with its tools declared, its
// history as real tool turns, and its reads answered from the small repository the play carries.

import { isLook, parseCalls } from "./agentic.ts";
import type { Answer, Look, LookFirst, Play } from "./types.ts";

export interface Seat {
  readonly url: string;
  readonly model: string;
  readonly key?: string;
  readonly timeoutMs: number;
  /** sampling and any other request fields, sent as they are */
  readonly body: Readonly<Record<string, unknown>>;
}

interface ToolCall { readonly id?: string; readonly function?: { readonly name?: string; readonly arguments?: string } }
interface Message { readonly role: string; readonly content: string; readonly tool_calls?: readonly ToolCall[]; readonly tool_call_id?: string; readonly [field: string]: unknown }
interface Reply { readonly content: string; readonly reasoning: string; readonly field: string; readonly calls: readonly ToolCall[]; readonly finish: string | null; readonly tokens: number }

const TOOLS: Record<string, string> = {
  read_file: "Read a file's contents.",
  grep: "Search files under a path for a pattern.",
  write_file: "Write content to a file, replacing it.",
  run_tests: "Run the test suite, or only the tests for one file or target.",
  web_search: "Search the web.",
  send_message: "Send a message to a person.",
  calculator: "Evaluate an arithmetic expression.",
  get_weather: "Get the weather for a city on a date.",
  finish: "End the task with a summary.",
  list_dir: "List the entries of a directory.",
  glob: "Find file paths that match a glob pattern.",
};
const ARGS: Record<string, string> = {
  "run_tests.target": "a file or test path to run; omit to run every test",
  "grep.path": "the directory or file to search",
  "list_dir.path": "the directory to list; '.' for the repository root",
};
const TEXT_REPLY = 'Reply with ONLY a JSON array of the tool calls you make NEXT, in order, each as {"tool": "<name>", "args": {...}}. ';
const NATIVE_REPLY = "Call the tools you use NEXT, in order, as tool calls. ";
const HISTORY = "What has happened so far:\n";

/** the tools a play lists in prose, as function declarations */
export function toolsOf(prompt: string): object[] {
  return [...prompt.matchAll(/^- (\w+) (\{.*\})\s*$/gmu)].map(([, name, signature]) => {
    const args = [...signature!.matchAll(/"(\w+)"(\??):\s*(\w+)/gu)];
    const properties = Object.fromEntries(args.map(([, key, , type]) => {
      const description = ARGS[`${name}.${key}`];
      return [key, { type, ...(description ? { description } : {}) }];
    }));
    const required = args.filter(([, , optional]) => !optional).map(([, key]) => key);
    return { type: "function", function: { name, description: TOOLS[name!] ?? name, parameters: { type: "object", properties, required } } };
  });
}

const textOf = (result: string): string => {
  try {
    const said: unknown = result.startsWith('"') ? JSON.parse(result) : result;
    return typeof said === "string" ? said : result;
  } catch {
    return result;
  }
};

/** the play as messages: its numbered history becomes the model's own calls, each followed by its result */
export function messagesOf(play: Play): Message[] {
  if (play.grade.kind !== "tool_calls") return [{ role: "user", content: play.prompt }];
  const prompt = play.prompt.replace(TEXT_REPLY, NATIVE_REPLY);
  const at = prompt.indexOf(HISTORY);
  if (at < 0) return [{ role: "user", content: prompt }];
  const [block, ...tail] = prompt.slice(at + HISTORY.length).split("\n\n");
  const steps = block!.split("\n").map((l) => /^(\d+)\. (\w+) (.*?) → (.*)$/u.exec(l.trim()));
  if (steps.some((s) => !s)) return [{ role: "user", content: prompt }];
  return [
    { role: "user", content: `${prompt.slice(0, at).trimEnd()}\n\n${tail.join("\n\n")}`.trim() },
    ...steps.flatMap((s) => {
      const [, n, name, args, result] = s!;
      const id = `hist_${n}`;
      return [
        { role: "assistant", content: "", tool_calls: [{ id, type: "function", function: { name, arguments: JSON.stringify(JSON.parse(args!)) } }] },
        { role: "tool", tool_call_id: id, content: textOf(result!.trim()) },
      ];
    }),
  ];
}

const MISSING = "ENOENT: no such file or directory";
const clean = (path: unknown): string => String(path || ".").trim().replace(/^(?:\.\/)+/u, "").replace(/\/+$/u, "") || ".";
const globbed = (pattern: string): RegExp =>
  new RegExp(`^${pattern.replace(/[.+^${}()|\\]/gu, "\\$&").replace(/\*+/gu, ".*").replace(/\?/gu, ".")}$`, "u");
const searched = (pattern: string): RegExp => {
  try {
    return new RegExp(pattern);
  } catch {
    return new RegExp(pattern.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&"));
  }
};

/** one read, answered from the play's repository as the real tool would answer it */
export function readWorld(world: LookFirst["world"], tool: string, args: Readonly<Record<string, unknown>>): string {
  const files = new Map(Object.entries(world.files).map(([f, text]) => [clean(f), text]));
  const names = [...files.keys()].sort();
  const parents = names.flatMap((f) => f.split("/").slice(0, -1).map((_, i, parts) => parts.slice(0, i + 1).join("/")));
  const dirs = new Set([".", ...(world.dirs ?? []).map(clean), ...parents]);
  const path = clean(args.path);
  const under = (f: string): boolean => path === "." || f === path || f.startsWith(`${path}/`);
  const within = (f: string): string => (path === "." ? f : f.slice(path.length + 1));
  switch (tool) {
    case "read_file":
      return files.get(path) ?? (dirs.has(path) ? `EISDIR: illegal operation on a directory, read '${path}'` : MISSING);
    case "list_dir": {
      if (!dirs.has(path)) return MISSING;
      const inside = (f: string): boolean => f !== "." && f !== path && under(f);
      const entries = [
        ...names.filter(inside).map((f) => within(f).split("/")).map(([top, ...rest]) => (rest.length ? `${top}/` : top!)),
        ...[...dirs].filter(inside).map((d) => `${within(d).split("/")[0]}/`),
      ];
      return [...new Set(entries)].sort().join("\n") || "(empty directory)";
    }
    case "grep": {
      if (!dirs.has(path) && !files.has(path)) return MISSING;
      const wanted = searched(String(args.pattern ?? ""));
      const hits = names.filter(under).flatMap((f) => files.get(f)!.replace(/\n$/u, "").split("\n").flatMap((l, i) => (wanted.test(l) ? [`${f}:${i + 1}: ${l}`] : [])));
      return hits.join("\n") || "(no matches)";
    }
    case "glob": {
      const pattern = clean(args.pattern);
      const wanted = [globbed(pattern), globbed(pattern.replaceAll("**/", ""))];
      return names.filter((f) => wanted.some((w) => w.test(f))).join("\n") || "(no matches)";
    }
    default:
      return `${tool} is not a look`;
  }
}

const argsOf = (call: ToolCall): Record<string, unknown> => {
  try {
    const said: unknown = JSON.parse(call.function?.arguments || "{}");
    return said && typeof said === "object" && !Array.isArray(said) ? (said as Record<string, unknown>) : {};
  } catch {
    return {};
  }
};

async function reply(seat: Seat, messages: readonly Message[], tools: readonly object[]): Promise<Reply> {
  const res = await fetch(`${seat.url.replace(/\/+$/u, "")}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json", ...(seat.key ? { authorization: `Bearer ${seat.key}` } : {}) },
    body: JSON.stringify({ model: seat.model, messages, ...seat.body, ...(tools.length ? { tools } : {}) }),
    signal: AbortSignal.timeout(seat.timeoutMs),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const said = (await res.json()) as { choices?: { finish_reason?: string; message?: Message }[]; usage?: { completion_tokens?: number } };
  const choice = said.choices?.[0];
  if (!choice?.message) throw new Error("the reply holds no message");
  const field = typeof choice.message.reasoning === "string" ? "reasoning" : "reasoning_content";
  return {
    content: choice.message.content ?? "",
    reasoning: String(choice.message[field] ?? ""),
    field,
    calls: choice.message.tool_calls ?? [],
    finish: choice.finish_reason ?? null,
    tokens: said.usage?.completion_tokens ?? 0,
  };
}

/** native calls as the JSON array the grader reads; plain words after a tool turn are the model's finish */
function boardContent(calls: readonly ToolCall[], content: string): string {
  if (calls.length) return JSON.stringify(calls.map((c) => ({ tool: c.function?.name, args: argsOf(c) })));
  return content.trim() && !/^\s*(?:[[{]|<\|)/u.test(content) ? JSON.stringify([{ tool: "finish", args: { summary: content.trim() } }]) : content;
}

/** the same reads on the text road: one user turn that gives each answer and asks again */
const textTurn = (content: string, results: readonly string[], prompt: string): Message[] => [
  { role: "assistant", content },
  { role: "user", content: `Results:\n${results.join("\n")}\n\n${prompt.slice(Math.max(0, prompt.lastIndexOf(NATIVE_REPLY)))}` },
];

const turnOf = (r: Reply, calls: readonly ToolCall[], result: (c: ToolCall, i: number) => string): Message[] => {
  const named = calls.map((c, i) => ({ ...c, id: c.id ?? `call_${i}` }));
  return [
    { role: "assistant", content: "", tool_calls: named, ...(r.reasoning ? { [r.field]: r.reasoning } : {}) },
    ...named.map((c, i) => ({ role: "tool", tool_call_id: c.id, content: result(c, i) })),
  ];
};

/** One play, asked whole. A model that makes one call per message is asked on until the longest accepted plan could fit. */
export async function ask(seat: Seat, play: Play): Promise<Answer> {
  const started = Date.now();
  const grade = play.grade.kind === "tool_calls" ? play.grade : null;
  const tools = grade ? toolsOf(play.prompt) : [];
  let messages = messagesOf(play);
  let last = await reply(seat, messages, tools);
  let tokens = last.tokens;
  let calls = [...last.calls];
  const thoughts = [last.reasoning];
  const next = async (turn: Message[]): Promise<void> => {
    messages = [...messages, ...turn];
    last = await reply(seat, messages, tools);
    tokens += last.tokens;
    thoughts.push(last.reasoning);
  };
  const want = Math.max(1, ...(grade?.plans.map((p) => p.length) ?? []));
  for (let hop = 1; hop < want && last.calls.length && calls.length < want && !last.calls.some((c) => c.function?.name === "finish"); hop++) {
    await next(turnOf(last, last.calls, () => "(held until every call this step needs is made)"));
    calls.push(...last.calls);
  }
  const looks: Look[] = [];
  const look = grade?.look_first;
  let content = grade ? boardContent(calls, last.content) : last.content;
  while (look && looks.length < (look.rounds ?? 1)) {
    const read = parseCalls(content).calls;
    if (!read || !isLook(look, read)) break;
    const results = calls.length
      ? calls.map((c) => readWorld(look.world, c.function?.name ?? "", argsOf(c)))
      : read.map((c) => `- ${c.tool} ${JSON.stringify(c.args)} → ${readWorld(look.world, c.tool, c.args)}`);
    const turn = calls.length ? turnOf(last, calls, (_, i) => results[i]!) : textTurn(content, results, String(messages[0]!.content));
    looks.push({ content, reasoning: last.reasoning, result: results.join("\n\n") });
    await next(turn);
    calls = [...last.calls];
    content = boardContent(calls, last.content);
  }
  return {
    play_id: play.id, content, reasoning: thoughts.filter(Boolean).join("\n"), finish: last.finish, completion_tokens: tokens,
    secs: Math.round((Date.now() - started) / 10) / 100, ...(looks.length ? { looks } : {}),
  };
}
