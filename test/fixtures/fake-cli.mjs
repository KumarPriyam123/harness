#!/usr/bin/env node
// Stands in for the Claude Code, Gemini CLI and Codex CLI executables in tests. fake-claude.mjs, fake-gemini.mjs and
// fake-codex.mjs say which CLI it is (otherwise it guesses from the arguments). It answers research turns with the
// scripted demo content and prints each provider's real output format. FAKE_CLAUDE, FAKE_GEMINI or FAKE_CODEX selects a behaviour per participant:
//   ok (default) | blocked | quota | approval | hang | garbage
// FAKE_LOG names a file that receives one JSON line per call: { agent, args, phase }. FAKE_DELAY_<AGENT> delays the reply.
import { appendFileSync, readFileSync } from 'node:fs';
import { demoClient } from '../../lib/demo.mjs';

const args = process.argv.slice(2);
const agent = globalThis.fakeAgent ?? (args[0] === 'exec' ? 'codex' : args.includes('--policy') ? 'gemini' : 'claude');
if (args.includes('--version')) {
  console.log(agent + ' fake 1.0.0');
  process.exit(0);
}
const mode = process.env['FAKE_' + agent.toUpperCase()] ?? 'ok';
const prompt = readFileSync(0, 'utf8');
const shape = prompt.match(/matching this shape\. (.*)/)?.[1] ?? '';
const phase = prompt.startsWith('Reply with exactly: OK') ? 'ping' : /"hypothesis"/.test(shape) ? 'draft' : /"verdict"/.test(shape) ? 'review' :
  /"questions"/.test(shape) ? 'question' : /"answers"/.test(shape) ? 'reply' : 'research';
if (process.env.FAKE_LOG) appendFileSync(process.env.FAKE_LOG, JSON.stringify({ agent, args, phase }) + '\n');

function fail(text, code = 1) {
  process.stdout.write(text);
  process.exit(code);
}
// FAKE_DELAY_<AGENT> (ms) holds the reply back, so tests can fix which of two parallel calls finishes first.
const wait = Number(process.env['FAKE_DELAY_' + agent.toUpperCase()] ?? 0);
if (wait) await new Promise(resolve => setTimeout(resolve, wait));
if (mode === 'hang') setTimeout(() => {}, 600_000);
else if (mode === 'blocked' && agent === 'claude') {
  fail(JSON.stringify({ type: 'result', subtype: 'success', is_error: true, api_error_status: 403, api_error_code: 'oauth_not_allowed_for_organization',
    result: 'Your organization has disabled Claude subscription access for Claude Code · Use an Anthropic API key instead, or ask your admin to enable access' }));
} else if (mode === 'blocked') {
  // Gemini CLI 0.71 prints its error envelope, pretty-printed, on stderr and exits 41.
  process.stderr.write(JSON.stringify({ session_id: 's1', error: { type: 'Error', message: 'Please set an Auth method in your settings.json or specify one of the following environment variables before running: GEMINI_API_KEY', code: 41 } }, null, 2) + '\n');
  process.exit(41);
} else if (mode === 'quota') {
  fail([{ type: 'thread.started', thread_id: 't1' }, { type: 'turn.started' },
    { type: 'error', message: "You've hit your usage limit. Upgrade to Pro or try again at 4:56 AM." },
    { type: 'turn.failed', error: { message: "You've hit your usage limit. Upgrade to Pro or try again at 4:56 AM." } }].map(e => JSON.stringify(e)).join('\n'));
} else if (mode === 'approval') {
  process.stderr.write('WARNING: This thread is configured to ask a human for approval. `codex exec` runs non-interactively and immediately rejects approval requests it receives.\n');
  process.exit(1);
} else {
  let text = 'OK';
  if (phase !== 'ping') {
    const context = JSON.parse(prompt.split('\n\n').at(-1));
    text = mode === 'garbage' ? 'I could not produce JSON this time.' : await demoClient(agent, { phase, context });
  }
  if (agent === 'codex') {
    console.log([{ type: 'thread.started', thread_id: 't1' }, { type: 'turn.started' },
      { type: 'item.completed', item: { id: 'i1', type: 'agent_message', text } },
      { type: 'turn.completed', usage: { input_tokens: 1200, cached_input_tokens: 1000, output_tokens: 80 } }].map(e => JSON.stringify(e)).join('\n'));
  } else if (agent === 'claude') {
    // Like the real CLI: with --json-schema the object also comes back in structured_output.
    let structured;
    try { structured = args.includes('--json-schema') ? JSON.parse(text) : undefined; } catch { /* not JSON */ }
    console.log(JSON.stringify({ type: 'result', is_error: false, result: text, ...(structured ? { structured_output: structured } : {}),
      usage: { input_tokens: 10, cache_read_input_tokens: 900, output_tokens: 70 } }));
  } else {
    console.log(JSON.stringify({ response: text, stats: { models: { 'gemini-fake': { tokens: { prompt: 950, candidates: 60, cached: 0 } } } } }));
  }
}
