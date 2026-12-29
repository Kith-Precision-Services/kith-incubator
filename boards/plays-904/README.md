<!-- SPDX-License-Identifier: Apache-2.0 -->
# The 904

The house kit of Kith Precision Services: 904 short questions shaped by what our own work asks of a model, and the grader
that reads the answers. We run it on every chat and coding model we make. It is a check that a model is whole and ready for the work we do,
so read it beside the industry's blind benchmarks, never in place of one.

| facet | questions | what an answer has to do |
|---|---:|---|
| math | 171 | reach the number, the sequence or the choice |
| reasoning | 150 | reach the one answer the facts allow |
| science | 150 | reach the value, in the unit asked for |
| coding | 150 | write a JavaScript function that passes its tests (two ask for a line of Python) |
| swe | 150 | repair broken code so its tests pass, or name the cause and the fix |
| agentic | 133 | make the right next tool calls |

## Run it

Node 22.18 or later. Nothing to install and nothing to build.

```sh
node play904.ts check     # the board proves itself: every gold and every reference solution holds

node play904.ts run --url http://localhost:8000/v1 --model my-model --out answers.jsonl \
  --concurrency 4 --body '{"temperature": 0.7, "max_tokens": 32768}'

node play904.ts grade answers.jsonl --misses
```

`run` speaks to any OpenAI-compatible endpoint. `--body` is sent with every request, so sampling, reasoning effort and token
limits are yours to set; a reasoning model needs room to finish. A run that stops picks up where it left off. If the endpoint
wants a key, name the environment variable that holds it: `--key-env MY_KEY`. No key is ever sent unless you ask for it. `--facet` and `--limit` make a short run.

**Grade in a container or on a throwaway machine.** Coding answers are run, and `node:vm` is not a security boundary.

## How an answer is graded

No model judges another. Every verdict is a match, a test or a rule, so the same answers always give the same score.

- **An answer** counts where the reply commits to it. A number the question gave, a step on the way, a check or an aside is
  not the answer, and "it is not 102 but 112" does not pass for 102.
- **Code** has to compile, define the function and pass every test. Each repair question hands over code that fails at least one.
- **A diagnosis** has to name the cause and the fix. The rules look for the substance, in many wordings.
- **Tool calls** are matched against every plan that is right. Reading before acting is never a mistake: a reply that only
  reads is answered from the small repository the question carries, up to four times, and the act that follows is graded.

Right answers in words we did not foresee will still turn up. If the grader refuses one, open an issue with the question's id
and the reply. That is the most useful thing you can send us.

## What is here

- `plays.jsonl`: one question a line, with `id`, `facet`, `sub`, `tier`, `prompt`, `grade`, `gold` and `gold_alts`
- `play904.ts`: the three commands above
- `src/`: `ask.ts` asks a model, `grade.ts` gives the verdict, `contract.ts` reads answers, `code.ts` runs tests, `agentic.ts`
  reads tool calls

When you share a score, say which commit of this folder graded it, and how the model was sampled. Apache-2.0, questions and
code alike.
