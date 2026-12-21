---
name: research-harness
license: MIT
description: Put a research or planning question to a panel of coding-agent CLIs (Claude Code, Gemini CLI, Codex CLI) that research it independently on the web, question each other, draft a cited answer and peer-review it, producing a Markdown report with sources and a transcript. Use when the user wants a cross-checked, cited answer from several models, a second and third opinion on a plan, or a "debate" between Claude, Gemini and Codex. Needs Node.js 22+ and at least two of those CLIs signed in (or one, with you joining as the other).
---

# Research harness

The harness runs a structured debate between two or three agent CLIs and writes `report.md` (outcome, hypothesis,
cited evidence, unresolved disagreements, peer review) and `transcript.jsonl` (every message, source and call) to a
run directory. Each CLI runs under the user's own sign-in and quota.

## 1. Find the harness

Use the first that works and call it `H` below:

- This skill folder sits inside a clone of the harness: `H` is `node <clone>/harness.mjs` (the clone root is two
  folders above this file).
- Otherwise run it without cloning: `H` is `npx --yes github:KumarPriyam123/harness` (needs git and network).
- Or clone `https://github.com/KumarPriyam123/harness` and use `node harness/harness.mjs`.

Run commands from the folder where the user wants the `runs/` output (or pass `--out DIR`).

## 2. Check which CLIs can take part

```
H doctor
```

doctor sends each installed CLI a one-line request and prints `ready`, `blocked` (not signed in, or disabled by an
account or organization policy), `limited` (usage limit), `missing` or `error`, then a line such as
`Ready for a run with --agents gemini,codex`. Use exactly that list.

- Tell the user plainly about every `blocked` or `limited` CLI, quoting the provider's message. Never work around
  it: do not switch accounts, add API keys, or change the user's CLI settings unless the user asks you to.
- A `blocked` gemini on Gemini CLI with a personal Google account usually means it needs Antigravity CLI: if `agy` is
  installed and signed in, tell the user that `HARNESS_GEMINI_CLI=agy` runs the gemini seat on it (README, "Gemini
  through Antigravity CLI"). Do not change their agy permission settings unless they ask.
- If fewer than two are ready, you can take part yourself (section 5), or stop and tell the user what to fix.

## 3. Start the run

Write the question to a file to avoid shell quoting problems. A good question states the decision it informs, the
scope, the constraints and what is already known. Then start it in the background, because a run takes roughly
10 to 40 minutes:

```
H run --question-file question.txt --agents gemini,codex --rounds 2
```

The first output line names the run directory. `--rounds` (1 to 8, default 3) caps the debate; each round costs
about four turns per participant, so prefer 1 or 2 unless the user wants depth. For broad, decomposable topics where
extra search quota is acceptable, `--workers 2` (or `3`, default `1`) fans out parallel Round 0 retrieval workers per
CLI seat synthesized by an offline seat orchestrator. `--timeout` is per call (default 600 s).

## 4. Follow it and read the result

- `H status <run dir>` prints the state (running, finished, stopped), the current round and phase, who left the panel
  and the calls used so far. Check it every few minutes rather than continuously; `status --follow` streams events.
- Exit code 0: `report.md` is written. Read its **Outcome** line first:
  - *accepted by the panel*: every participant voted ready on the final draft.
  - *accepted by the remaining participants*: one participant left (sign-in, policy or usage limit) and the others
    all voted ready. Say that it was not the full panel.
  - *not accepted; the round limit was reached*: no consensus. The "Unresolved disagreements" section lists each
    remaining objection and open question. The report gives the `resume ... --rounds N` command for more rounds
    (up to 8 in total).
  - *provisional*: a later draft failed; the report holds the last reviewed draft.
- Exit code 2: the run stopped early (a sign-in or policy problem, a usage limit, a timeout, or replies that never
  matched the format). `report.md` still holds everything produced so far and says why it stopped.
  `H resume <dir>` continues from the transcript without repeating finished turns; `H resume <dir> --wait 6`
  re-checks every 15 minutes for up to 6 hours until a usage limit has reset; `H resume <dir> --rejoin` brings a
  participant that left mid-run back from the stage where it dropped once its limit resets.
- Exit code 130: interrupted. Resume works the same way.
- `H report <dir>` rebuilds `report.md` from `transcript.jsonl` at any time without calling a CLI.

When you summarise for the user, lead with the outcome, then the hypothesis, the key evidence with its links, the
unresolved disagreements, and the test that would change the answer. Do not present a run that was not accepted as
a consensus. The panel supplies the source links; check the ones a decision depends on.

## 5. Take part yourself (`--join`)

If only one CLI is ready, or the user wants you on the panel, join under the name of the model family you are
(for example `claude` if you are Claude): `H run --question-file question.txt --agents claude,codex --join claude`.
The run directory then contains `JOIN.md` and `turn.mjs`. Loop until it says DONE:

1. `node <run dir>/turn.mjs next claude` waits up to 15 s and prints `WAIT`, `DONE` or `TURN <id>` with a prompt.
2. For a TURN, do the work honestly (use your own web search for research and reply turns), write only the JSON
   object it asks for to the draft path it prints, then run `node <run dir>/turn.mjs submit claude <id>`.

Never write turns for a participant you are not, and never invent sources.

## Costs and privacy

Every turn uses the quota of the CLI that answers it: a three-participant run makes three opening calls and about
ten per round, plus retries. The question, positions and evidence are sent to every selected provider. Runs are
saved under `runs/` and may contain anything the question contained.
