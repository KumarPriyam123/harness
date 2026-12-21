# Listing text: Research harness

Draft copy for a skills directory or marketplace. Nothing here has been submitted anywhere.

## Pitch

Ask one question, get a cross-examined answer. The research harness puts Claude Code, Gemini CLI and Codex CLI on a
panel: each researches the question independently on the web, they question each other directly, one drafts a
testable answer that may cite only sources the panel actually found, and every participant reviews it. You get a
Markdown report that says plainly whether the panel agreed, which disagreements remain, and what evidence would change
the conclusion, plus a full transcript of who said what. It runs locally on the CLIs you already use, survives usage
limits with a built-in resume, and needs no dependencies beyond Node.js.

## What it does

- Runs two or three agent CLIs through independent research (with optional `--workers 2..3` retrieval fan-out and an
  offline seat orchestrator), directed questions and answers, a rotating-chair cited draft and blind peer review, for
  up to eight rounds.
- Fetches cited public URLs with SSRF-checked HTTP requests to capture excerpts, check quotes and flag dead (`404`)
  versus paywalled/restricted links; findings can only cite catalogued sources.
- Writes `report.md` with an explicit outcome (accepted, not accepted at the round limit, provisional, or stopped
  early) and `transcript.jsonl` with every message, vote and CLI call.
- Checks each CLI with a real one-line request (`doctor`) and reports sign-in, organization-policy and usage-limit
  problems plainly instead of failing mid-run.
- Continues a stopped run from its transcript (`resume`), optionally waiting for a usage limit to reset (`--wait`) or
  bringing a dropped participant back (`--rejoin`).
- Lets an agent that is already open (including the one running the skill) take part through files (`--join`).
- Includes an offline demo and a test suite that needs no accounts.

## Requirements

- Node.js 22 or later.
- At least two of these, installed and signed in for non-interactive use: Claude Code (`claude -p`), Gemini CLI,
  Codex CLI (`codex exec`). Or one of them plus an agent that joins with `--join`.
- Web access for the CLIs. git and network access for `npx github:KumarPriyam123/harness`.

## Limits

- Each turn uses the quota of the account behind that CLI; a three-participant round is about ten model calls.
- The question and the evidence are sent to every selected provider.
- Source links come from the models. The harness checks their format and citation IDs, not their content.
- Some accounts and organizations do not allow headless use of a CLI. The harness reports this and leaves that
  participant out; it does not work around it.
- Windows, macOS and Linux are tested in CI with stand-in CLIs; live behaviour depends on each CLI's version.

## Before listing (for the owner)

- License: MIT (`LICENSE` at the repository root; `license: MIT` in `SKILL.md`). Ship `LICENSE` in any upload zip.
- Decide whether to publish to npm as well as installing from GitHub.
- Run `node harness.mjs doctor` and one short live run on a clean machine with the CLIs you will advertise.
