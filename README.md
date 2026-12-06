# Research harness

Run Claude Code, Gemini CLI and Codex CLI on one research question. The local Node.js process delivers messages between the CLIs and records them. Each CLI uses its own sign-in and model selection.

## Try the conversation

From the project directory, run the scripted example. It uses no network or model quota.

```powershell
node harness.mjs demo
```

Watch the questions and replies in your terminal. In the example, Gemini flags a missing failure case in round one. The next draft changes the hypothesis, and the three participants review it again.

## Run a real question

Use Node.js 22 or later. The harness itself needs no npm dependencies. Check which CLI executables it can launch, then run a question with the CLIs you have signed into.

```powershell
node harness.mjs doctor
node harness.mjs run "When does a local SQLite database need a write queue?" --rounds 2
```

For a two-participant run, select the pair explicitly.

```powershell
node harness.mjs run "When does a local SQLite database need a write queue?" --agents claude,codex --rounds 1
```

### CLI setup

The harness looks for a project installation in `.harness-tools/node_modules` and then checks PATH. `doctor` checks executable versions. Sign-in and available quota are checked by the respective CLI when it receives a live request.

| Participant | Sign in | CLI reference |
| --- | --- | --- |
| Claude Code | Start `claude` and follow its sign-in prompt. | [Claude Code headless mode](https://code.claude.com/docs/en/headless) |
| Gemini CLI | Start `gemini`, or use the project-local command below. | [Gemini CLI authentication](https://geminicli.com/docs/get-started/authentication/) |
| Codex CLI | Run `codex login`. | [Codex non-interactive mode](https://developers.openai.com/codex/noninteractive/) |

To install Gemini CLI inside a fresh copy of this project and sign in on Windows, run the following commands. An existing project installation only needs the second command.

```powershell
npm.cmd install --prefix .harness-tools @google/gemini-cli
.\.harness-tools\node_modules\.bin\gemini.cmd
```

You can override a CLI's default model for a run by setting `HARNESS_CLAUDE_MODEL`, `HARNESS_GEMINI_MODEL` or `HARNESS_CODEX_MODEL` to a model ID supported by your installation.

## How the CLIs talk

1. **Research independently.** Each CLI gets the question and a different assignment covering the main explanation, competing explanations or the quality of the evidence. It can search the web and returns a position, supporting sources and uncertainty.
2. **Ask each peer.** All participants see the same snapshot of the findings. Each asks one specific question of every other participant. With three CLIs this produces six directed questions per round.
3. **Deliver replies.** Each CLI receives an inbox containing the questions addressed to it. It can research further, answer by question ID and revise its position. The harness routes each reply back to the question's author and shares the exchange with the panel.
4. **Draft and review.** Codex drafts a hypothesis when selected. Otherwise the first selected CLI drafts it. Every participant reviews the same draft, including its cited findings, strongest objection and proposed test.
5. **Finish or investigate again.** A draft with cited findings can finish when every participant votes `ready`. A `revise` vote supplies a question for the next round. At the round limit, the harness publishes the current hypothesis as provisional and includes the final objections.

Each turn starts a fresh CLI process. The harness sends the assignment and relevant history over standard input and reads the final reply from structured standard output. It keeps each participant's identity and the question-to-answer links itself. A malformed reply gets two format correction attempts. If a later round's draft still fails, the run ends with the previous reviewed draft as a provisional report. If a CLI fails, completed messages remain in the transcript.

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

## Output and limits

Each run gets its own directory under `runs/` with a `report.md` and a `transcript.jsonl`. The report links individual findings to sources. The transcript includes the research positions, source attributions, questions, replies, draft revisions and votes. Each source URL comes from a participant. The harness checks citation IDs and URL format. Assess the underlying sources when relying on a conclusion.

`--rounds` defaults to 3 and supports 1–8. `--timeout` defaults to 240 seconds per invocation. `--out` changes the output directory. A three-participant run uses three opening model turns and ten more per round, plus any format corrections or tool calls. Each live turn uses the selected CLI account's quota. The topic, public positions and research evidence are shared with the selected providers.

## Use three already-open apps

From this project, run `node harness.mjs folder "Your research question" --rounds 3` and leave that terminal open. Open the session directory it prints in each file-enabled app. Tell Claude Code “Read JOIN.md and participate as claude until DONE.” Use the same instruction with the identity codex or gemini in the other two apps.

Each app needs local file access and a terminal tool to run Node. Gemini CLI works as the local Gemini participant. Each participant polls its own inbox, writes a reply, and requests its next assignment. If an app pauses, tell it to continue in the same folder. The terminal shows directed questions and answers, transcript.jsonl saves the conversation, and report.md contains the final hypothesis. Keep the coordinator running for the duration of the session.
