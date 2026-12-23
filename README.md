# Research harness

[![test](https://github.com/KumarPriyam123/harness/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/KumarPriyam123/harness/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Node.js 22 or later](https://img.shields.io/badge/node-%E2%89%A522-339933)
![No dependencies](https://img.shields.io/badge/dependencies-0-brightgreen)

Run Claude Code, Gemini (through Gemini CLI or Antigravity CLI) and Codex CLI on one research question. Each researches it independently, they question each other, one drafts a cited answer and all of them review it. The local Node.js process delivers the messages, keeps the source catalog and records everything. Each CLI uses its own sign-in and model selection. There are no npm dependencies.

![The offline demo: three agents research a question, question each other, draft a cited answer and vote on it](docs/demo.gif)

**See a real run:** [examples/sqlite-or-postgres/report.md](examples/sqlite-or-postgres/report.md). Claude Code and Codex were asked whether a new B2B SaaS, with about 1,000 customer organizations and 50 writes per second at peak, should start on SQLite or PostgreSQL. During the questions, Claude showed that a Rails benchmark Codex had cited measured the Ruby stack rather than SQLite, and Codex withdrew it. The accepted answer is managed PostgreSQL under stated assumptions, plus the tests that would reverse it in favor of SQLite. The [transcript](examples/sqlite-or-postgres/transcript.jsonl) records every message, vote and CLI call. Gemini CLI was not signed in on that machine, so this run had two participants.

**Prefer a ready-made skill?** [Cross-Examined Research on Agensi](https://www.agensi.io/skills/cross-examined-research) is a smaller, self-contained edition of this harness that your agent can use without a clone.

## Try the conversation

From a clone, run the scripted example. It uses no network or model quota.

```powershell
node harness.mjs demo
```

Watch the questions and replies in your terminal. In the example, Gemini flags a missing failure case in round one. The next draft changes the hypothesis, and the three participants review it again.

Without cloning, the same commands run through npx (needs git):

```powershell
npx --yes github:KumarPriyam123/harness demo
```

## Run a real question

Use Node.js 22 or later. First check which CLIs can take part. `doctor` sends each installed CLI a one-line request, so it finds sign-in problems, organization policies and usage limits before a run starts, and prints the `--agents` list to use. `doctor --no-call` only checks that the executables start.

```powershell
node harness.mjs doctor
node harness.mjs run "When does a local SQLite database need a write queue?" --rounds 2
node harness.mjs run "Compare MVCC and WAL contention under mixed reads and writes" --workers 2 --rounds 2
```

With `--workers 2` (or `3`), each CLI seat fans out parallel Round 0 retrieval workers (covering primary evidence, counterexamples and replication) before an offline seat orchestrator selects up to four verified sources and represents that model in the discussion. The default is `--workers 1`.

For a two-participant run, select the pair explicitly. For a long question, put it in a file.

```powershell
node harness.mjs run --question-file question.txt --agents gemini,codex --rounds 1
```

The first line printed is the run directory. A run takes roughly 10 to 40 minutes.

### Follow, resume and rebuild

```powershell
node harness.mjs status                      # newest run: state, round, phase, calls used
node harness.mjs status runs\research-... --follow
node harness.mjs resume runs\research-...    # continue a stopped run without repeating finished turns
node harness.mjs resume runs\research-... --wait 6   # first wait up to 6 h for a usage limit to reset
node harness.mjs resume runs\research-... --rejoin   # bring a dropped participant back from the stage where it left
node harness.mjs resume runs\research-... --rounds 4 # give a run that hit its round limit more rounds
node harness.mjs report runs\research-...    # rebuild report.md from transcript.jsonl, no CLI calls
```

Exit codes: `0` the report is written (read its Outcome line), `2` the run stopped early and `report.md` holds everything produced so far, `130` interrupted, `1` a usage or setup error.

### CLI setup

The harness looks for a project installation in `.harness-tools/node_modules` and then checks PATH. Set `HARNESS_CLAUDE_BIN`, `HARNESS_GEMINI_BIN` or `HARNESS_CODEX_BIN` to use a specific executable or `.js` entry point.

| Participant | Sign in | CLI reference |
| --- | --- | --- |
| Claude Code | Start `claude` and follow its sign-in prompt. | [Claude Code headless mode](https://code.claude.com/docs/en/headless) |
| Gemini, on Antigravity CLI | Start `agy` once and sign in with your Google account. | [Antigravity CLI headless mode](https://antigravity.google/docs/cli/headless/) |
| Gemini, on Gemini CLI | Start `gemini` (API key, Vertex AI or Code Assist licence), or use the project-local command below. | [Gemini CLI authentication](https://geminicli.com/docs/get-started/authentication/) |
| Codex CLI | Run `codex login`. | [Codex non-interactive mode](https://developers.openai.com/codex/noninteractive/) |

To install Gemini CLI inside a fresh copy of this project and sign in on Windows, run the following commands. An existing project installation only needs the second command.

```powershell
npm.cmd install --prefix .harness-tools @google/gemini-cli
.\.harness-tools\node_modules\.bin\gemini.cmd
```

Model choice: `HARNESS_CLAUDE_MODEL`, `HARNESS_GEMINI_MODEL` or `HARNESS_CODEX_MODEL` override a CLI's default model for a run, and `HARNESS_CODEX_EFFORT` its reasoning effort.

### Gemini through Antigravity CLI

Since June 2026, personal Google accounts (free, AI Pro, AI Ultra) sign in to Google's [Antigravity CLI](https://antigravity.google/docs/cli/headless/) (`agy`) instead of Gemini CLI. The `gemini` participant can run on either one:

- `HARNESS_GEMINI_CLI=agy` always uses Antigravity CLI, and `HARNESS_GEMINI_CLI=gemini` always uses Gemini CLI.
- Without the setting, Gemini CLI is used when it is installed, and Antigravity CLI otherwise.
- `agy` is found through `HARNESS_AGY_BIN`, then PATH, then the installers' folders `~/.local/bin` and `~/.gemini/bin`. `HARNESS_GEMINI_BIN` may also point at `agy` or `agy.exe` directly.
- `HARNESS_GEMINI_MODEL` picks the model slug (list them with `agy models`, for example `gemini-4-neon-xhigh`) and `HARNESS_GEMINI_EFFORT` the reasoning effort (`low` to `max`, depending on the model). An unknown model stops the call with agy's own error instead of quietly running another one.

```powershell
$env:HARNESS_GEMINI_CLI = "agy"
$env:HARNESS_GEMINI_MODEL = "gemini-4-neon-xhigh"
node harness.mjs doctor
```

`doctor` then shows `gemini  ready  agy 1.6.1; answered in ...`, and the transcript's start event records `gemini: { cli: "agy", model, effort }`.

Each turn is one fresh, headless agy conversation: the assignment goes over standard input as a single `stream-json` user message (so a long prompt never hits a command-line length limit), the reply schema is passed with `--json-schema`, and the harness reads the final `result` event. Antigravity CLI has no per-call tool list, so the harness keeps it contained another way. It passes `--settings` for that call only (nothing is saved), which denies shell commands (`command(*)`) and file edits (`write_file(*)`) whatever your own settings allow, and it never passes `--dangerously-skip-permissions`. Your other permission rules still apply. Reading web pages follows your `read_url` rules: by default agy asks, which in headless mode means no. To let the Gemini seat open the pages it finds during research, add a rule to `~/.gemini/antigravity-cli/settings.json`:

```json
{ "permissions": { "allow": ["read_url(*)"] } }
```

A `toolPermission` of `always-proceed` in your settings does not apply in the harness: every call uses `request-review`.

Codex runs with `--ignore-user-config`, so personal settings such as approval reviewers, MCP servers, profiles or hooks cannot stop a non-interactive research call. The model, reasoning effort and Windows sandbox mode from your `config.toml` are passed on explicitly. Set `HARNESS_CODEX_USER_CONFIG=1` to load your whole config instead. Codex also gets a JSON Schema for each reply (`--output-schema`), a read-only sandbox, `approval_policy="never"` and web search only on research turns.

## How the CLIs talk

1. **Research independently.** Each CLI gets the question and a different assignment covering the main explanation, competing explanations or the quality of the evidence. It can search the web and returns a position, supporting sources and uncertainty. With `--workers 2` or `--workers 3`, each CLI seat first runs parallel retrieval workers with distinct search scopes, the harness checks their URLs and passages, and an offline parent orchestrator synthesizes the seat's position and acts as its sole spokesperson.
2. **Ask each peer.** All participants see the same snapshot of the findings and a compact claim ledger (`C1`, `C2`, …). Each asks one specific question of every other participant. With three CLIs this produces six directed questions per round.
3. **Deliver replies.** Each CLI receives an inbox containing the questions addressed to it. It can research further, answer by question ID and revise its position. The harness routes each reply back to the question's author and shares the exchange with the panel.
4. **Draft and review.** The drafting chair rotates deterministically across active participants round by round (starting with Codex when selected, otherwise the first selected CLI). Every participant reviews the same draft with participant identities masked and peer votes withheld, checking cited findings against any harness-fetched source excerpts and naming blocking claim IDs when asking for a revision.
5. **Finish or investigate again.** A draft with cited findings is accepted when every participant votes `ready`. A `revise` vote supplies a question for the next round. At the round limit the report says that the panel did not agree and lists each remaining objection.

Each turn starts a fresh CLI process. The harness sends the assignment and relevant history over standard input and reads the final reply from structured standard output. It keeps each participant's identity and the question-to-answer links itself.

One exchange in the offline demo looks like this. Each model also gets to ask its own questions.

```mermaid
sequenceDiagram
    participant C as Claude Code
    participant H as Harness
    participant G as Gemini CLI
    participant X as Codex CLI
    C->>H: Ask Gemini what happens when the writer lock is busy
    H->>G: Deliver Claude's question with its ID
    G->>H: Return the answer with the same ID
    H->>C: Include Gemini's answer in the panel record
    H->>X: Supply all exchanges and the source catalog
    X->>H: Return the draft hypothesis
    H->>C: Review this draft
    H->>G: Review this draft
    H->>X: Review this draft
```

## When something goes wrong

Real runs stop for ordinary reasons: an account is not allowed to use a CLI headlessly, a usage limit runs out halfway, a call takes too long, or a model's reply does not fit the required format. The harness handles each one so that no finished work is lost.

| Problem | What the harness does |
| --- | --- |
| A CLI is not signed in or is blocked by an account or organization policy (for example `oauth_not_allowed_for_organization`) | Reports the provider's message on the first call. With three participants it leaves that one out and continues, and the report then says the remaining participants accepted, not the panel; with two it stops at once, cancelling the other call. It does not try to work around the block. A participant is only left out on a clear sign-in, policy, quota or approval message; any other error stops the turn instead. |
| A usage limit (for example Codex's "You've hit your usage limit … try again at …") | Same as above, and the report repeats the provider's reset time. `resume --wait` continues once the CLI answers again. |
| The CLI asks for an approval that a non-interactive call cannot give | Treated like a block: reported and the participant is left out. Codex's isolated config prevents the known cause. |
| A network or server error (5xx, overloaded, connection reset) | Retried once after 20 seconds. |
| A call runs longer than `--timeout` (default 600 s) | The harness kills the CLI's process tree (`taskkill /t` on Windows, the process group elsewhere) and the turn fails. The call ends within a few seconds even if a leftover process keeps the output open; if the CLI survives the kill, the error names its process ID. Ctrl+C does the same for `run`, `resume`, `doctor` and `resume --wait`. |
| A reply that is not valid JSON or breaks a limit | Asked again up to twice, showing the model the exact validation error and its previous reply. Every attempt is recorded as a `call` event. |
| A later draft still fails | The report keeps the last reviewed draft and is marked provisional. |
| Anything else stops the run | `report.md` is written with the last reviewed draft (or every position so far), the reason, and the `resume` command. |

`resume` replays the transcript: each finished turn (including any completed Round 0 worker turns) is accepted again in its recorded order without calling a CLI, so source IDs and context stay identical, and only the missing turns are requested. A turn cut short in the middle is asked again, and a line half-written by a killed process is removed first. By default a participant that left the panel stays out; `resume --rejoin` backs up `transcript.jsonl` to `transcript.before-rejoin.jsonl`, rewinds to the stage where that participant left, and continues with the full panel once its sign-in or quota is ready. A transcript whose recorded turns no longer fit together (edited by hand, for example) is refused rather than replayed, so votes are never reused for a different draft. One process at a time works on a run directory (`run.lock`): a second `resume` is refused while the first is running or waiting, and `status --follow` follows a waiting resume until it finishes. A run that ended with a non-resumable error (such as an inconsistent transcript) is not resumed again.

## Output and limits

Each run gets its own directory under `runs/` with `report.md` and `transcript.jsonl`. The report opens with the outcome: accepted by the panel, not accepted at the round limit (with the unresolved disagreements), provisional, or stopped early (with the reason and the command to continue). Individual findings link to their sources. The transcript includes the research positions, source attributions, questions, replies, draft revisions, votes, every CLI call with its duration and token usage, and any participant that left. Each source URL comes from a participant. During live runs, the harness checks citation IDs, validates public http(s) destinations and resolved DNS/redirect addresses against local and private networks, fetches bounded text excerpts to check verbatim quotes and expose `404` links, and keeps paywalled or bot-blocked pages in the catalog marked as restricted (`--no-verify` skips HTTP fetching). Assess the underlying sources when relying on a conclusion.

`--rounds` defaults to 3 and supports 1–8. `--timeout` defaults to 600 seconds per invocation. `--out` changes the output directory. A three-participant run uses three opening model turns and ten more per round, plus any format corrections or tool calls. Each live turn uses the selected CLI account's quota. The topic, public positions and research evidence are shared with the selected providers.

## Use apps that are already open

An app or agent you already have open can take a participant's turns through files instead of a CLI call. `--join NAME` does this for one participant while the others run as CLIs, and `folder` does it for all of them:

```powershell
node harness.mjs run "Your research question" --agents claude,codex --join claude
node harness.mjs folder "Your research question" --rounds 3
```

Leave that terminal open and open the session directory it prints in each joining app. Tell it, for example, "Read JOIN.md and participate as claude until DONE." Each joining app needs local file access and a terminal tool to run Node. It polls its own inbox with `node turn.mjs next NAME`, writes a reply and submits it with `node turn.mjs submit NAME TURN_ID`. If an app pauses, tell it to continue in the same folder. Join only under the name of the model you are actually using.

## Use it as an Agent Skill

[`skills/research-harness/SKILL.md`](skills/research-harness/SKILL.md) teaches an agent to check the CLIs, start a run, follow it, resume it and summarise the report honestly. Copy the `skills/research-harness` folder into your agent's skills directory (for Claude Code, `~/.claude/skills/` or a project's `.claude/skills/`). The skill runs the harness from a clone or through `npx github:KumarPriyam123/harness`.

To use a skill without cloning this repository, see [Cross-Examined Research on Agensi](https://www.agensi.io/skills/cross-examined-research). It runs the same kind of debate from a single script, with fewer options than this harness.

## Development

```powershell
npm test
```

The tests need no accounts or network: `test/fixtures/fake-cli.mjs` stands in for the CLIs (Antigravity CLI included) and prints their real success and failure formats, including the organization-policy, usage-limit and approval errors seen in practice. CI runs the tests, the demo and an install from the packed package on Windows, macOS and Linux with Node.js 22 and 24.

## License

MIT. See [LICENSE](LICENSE).
