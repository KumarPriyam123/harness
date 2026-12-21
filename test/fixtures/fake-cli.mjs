#!/usr/bin/env node
// Stands in for the Claude Code, Gemini CLI, Antigravity CLI (agy) and Codex CLI executables in tests. fake-claude.mjs,
// fake-gemini.mjs, fake-agy.mjs and fake-codex.mjs say which CLI it is (otherwise it guesses from the arguments).
// agy serves the gemini participant, so FAKE_GEMINI selects its behaviour too. It answers research turns with the
// scripted demo content and prints each provider's real output format. FAKE_CLAUDE, FAKE_GEMINI or FAKE_CODEX selects a behaviour per participant:
//   ok (default) | blocked | quota | approval | hang | garbage
// FAKE_LOG names a file that receives one JSON line per call: { agent, args, phase }. FAKE_DELAY_<AGENT> delays the reply.
import { appendFileSync, readFileSync } from 'node:fs';
import { demoClient } from '../../lib/demo.mjs';

const args = process.argv.slice(2);
const agy = globalThis.fakeFlavor === 'agy' || args.includes('--input-format');
const agent = globalThis.fakeAgent ?? (args[0] === 'exec' ? 'codex' : args.includes('--policy') || agy ? 'gemini' : 'claude');
if (args.includes('--version')) {
  console.log(agy ? '1.6.1' : agent + ' fake 1.0.0'); // agy prints only its version number
  process.exit(0);
}
const mode = process.env['FAKE_' + agent.toUpperCase()] ?? 'ok';
const stdin = readFileSync(0, 'utf8');
// agy reads one stream-json user event: {"event":"user","message":{"content":"..."}}.
const prompt = agy ? JSON.parse(stdin.split('\n')[0]).message.content : stdin;
const shape = prompt.match(/matching this shape\. (.*)/)?.[1] ?? '';
const phase = prompt.startsWith('Reply with exactly: OK') ? 'ping' : /"selectedEvidenceIds"/.test(shape) ? 'parent' :
  /"quote"/.test(shape) ? 'worker' : /"hypothesis"/.test(shape) ? 'draft' : /"verdict"/.test(shape) ? 'review' :
  /"questions"/.test(shape) ? 'question' : /"answers"/.test(shape) ? 'reply' : 'research';
if (process.env.FAKE_LOG) appendFileSync(process.env.FAKE_LOG, JSON.stringify({ agent, args, phase, ...(agy ? { cli: 'agy' } : {}) }) + '\n');
// agy's stream-json output: init, step updates, then one result event (also on failure, with exit code 1).
const agyResult = fields => [{ event: 'init', conversation_id: 'c1', init: { cwd: process.cwd(), tools: ['search_web'], permission_mode: 'request-review' } },
  { event: 'result', result: { conversation_id: 'c1', duration_seconds: 1.2, num_turns: 1, ...fields } }].map(e => JSON.stringify(e)).join('\n');

function fail(text, code = 1) {
  process.stdout.write(text);
  process.exit(code);
}
// FAKE_DELAY_<AGENT> (ms) holds the reply back, so tests can fix which of two parallel calls finishes first.
const wait = Number(process.env['FAKE_DELAY_' + agent.toUpperCase()] ?? 0);
if (wait) await new Promise(resolve => setTimeout(resolve, wait));
if (mode === 'hang') setTimeout(() => {}, 600_000);
else if (agy && mode === 'blocked') {
  process.stderr.write('Error: authentication required. Run agy once in a terminal to sign in.\n');
  fail(agyResult({ status: 'ERROR', response: '', error: 'authentication required: run agy interactively to sign in' }));
} else if (agy && mode === 'quota') {
  fail(agyResult({ status: 'ERROR', response: '', error: 'RESOURCE_EXHAUSTED: You have exhausted your capacity on this model. Your quota will reset after 3h12m.' }));
} else if (mode === 'blocked' && agent === 'claude') {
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
    if (process.env.FAKE_URL_BASE) text = text.replaceAll('https://sqlite.org', process.env.FAKE_URL_BASE);
  }
  if (agy) {
    let structured;
    try { structured = args.includes('--json-schema') ? JSON.parse(text) : undefined; } catch { /* not JSON */ }
    console.log([{ event: 'init', conversation_id: 'c1', init: { cwd: process.cwd(), tools: ['search_web'], permission_mode: 'request-review' } },
      { event: 'step_update', step_update: { conversation_id: 'c1', step_index: 0, state: 'DONE', step_type: 'user_input' } },
      { event: 'step_update', step_update: { conversation_id: 'c1', step_index: 1, state: 'DONE', step_type: 'agent_response', text_delta: text + '\n' } },
      { event: 'result', result: { conversation_id: 'c1', status: 'SUCCESS', response: text + '\n', duration_seconds: 1.2, num_turns: 1,
        ...(structured ? { structured_output: structured } : {}),
        usage: { input_tokens: 900, output_tokens: 50, thinking_tokens: 30, cache_read_tokens: 700, total_tokens: 950 } } }].map(e => JSON.stringify(e)).join('\n'));
  } else if (agent === 'codex') {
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
