import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { agySettings, agyInput, capture, commandArgs, codexSettings, decode, geminiCli, liveClient, locate, ping, waitUntilReady } from '../lib/clis.mjs';
import { classify, failureDetail, readable, retryHint } from '../lib/errors.mjs';
import { schemas } from '../lib/schemas.mjs';

const fake = fileURLToPath(new URL('./fixtures/fake-cli.mjs', import.meta.url));
const fakeAgy = fileURLToPath(new URL('./fixtures/fake-agy.mjs', import.meta.url));
const commands = { claude: [process.execPath, fake], gemini: [process.execPath, fake], codex: [process.execPath, fake] };
function temp(t) {
  const dir = mkdtempSync(path.join(tmpdir(), 'clis-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test('provider failures are classified by what the participant can do about them', () => {
  assert.equal(classify('Your organization has disabled Claude subscription access for Claude Code · Use an Anthropic API key instead'), 'auth');
  assert.equal(classify('Please set an Auth method in your settings.json or specify GEMINI_API_KEY'), 'auth');
  assert.equal(classify("You've hit your usage limit. Upgrade to Pro or try again at 4:56 AM."), 'quota');
  assert.equal(classify('429 Too Many Requests'), 'quota');
  assert.equal(classify('WARNING: This thread is configured to ask a human for approval.'), 'config');
  assert.equal(classify('503 Service Unavailable'), 'transient');
  assert.equal(classify('stream disconnected before completion'), 'transient');
  assert.equal(classify('CLI timed out after 600 seconds.'), 'timeout');
  assert.equal(classify('Run interrupted.'), 'interrupted');
  assert.equal(classify('Invalid draft response: findings must be a list'), 'other');
  // Only clear evidence leaves a participant out: these are not account problems.
  assert.equal(classify('Authentication service unavailable (503)'), 'transient');
  assert.equal(classify('Disk quota exceeded'), 'other');
  assert.equal(classify('Web fetch failed: 403 Forbidden'), 'other');
  assert.equal(classify('Web fetch failed: 401 Unauthorized'), 'other');
  assert.equal(classify('Web fetch failed: 401 Unauthorized (login required)'), 'other');
  assert.equal(classify('HTTP 503 Service Unavailable: quota check failed'), 'transient');
  assert.equal(classify('HTTP 429: usage limit of 500 requests reached'), 'quota');
  assert.equal(classify('API Error: 500 Internal server error'), 'transient');
  assert.equal(classify('Overloaded (529 overloaded_error)'), 'transient');
  assert.equal(classify('Invalid bearer token (401 authentication_error)'), 'auth');
  assert.equal(classify('Your authentication token has expired. Please try signing in again.'), 'auth');
  assert.equal(classify('unexpected status 401 Unauthorized: Missing bearer authentication'), 'auth');
  assert.equal(classify('Incorrect API key provided (invalid_api_key)'), 'auth');
  assert.equal(retryHint("You've hit your usage limit. Upgrade to Pro or try again at Dec 6th, 2026 1:08 AM."), 'try again at Dec 6th, 2026 1:08 AM');
});

test('failure details come from the provider envelope, not from raw output', () => {
  const claude = JSON.stringify({ type: 'result', is_error: true, api_error_status: 403, api_error_code: 'oauth_not_allowed_for_organization',
    result: 'Your organization has disabled Claude subscription access for Claude Code', usage: { input_tokens: 0 } });
  assert.equal(failureDetail(claude, ''), 'Your organization has disabled Claude subscription access for Claude Code (403 oauth_not_allowed_for_organization)');
  const codex = ['{"type":"thread.started","thread_id":"x"}', '{"type":"error","message":"You\'ve hit your usage limit."}',
    '{"type":"turn.failed","error":{"message":"You\'ve hit your usage limit."}}'].join('\n');
  assert.equal(failureDetail(codex, 'Reading prompt from stdin...'), "You've hit your usage limit.");
  assert.equal(failureDetail(JSON.stringify({ error: { message: 'Quota exceeded', code: 429 } }), ''), 'Quota exceeded (429)');
  assert.equal(failureDetail('', 'line one\nfatal: something broke\n'), 'line one\nfatal: something broke');
  const gemini = JSON.stringify({ session_id: 's', error: { type: 'Error', message: 'Please set an Auth method', code: 41 } }, null, 2);
  assert.equal(failureDetail('', 'Loaded cached credentials.\n' + gemini), 'Please set an Auth method (41)');
  // Transcripts from before this change stored the raw JSONL in the error message.
  assert.equal(readable('reply failed. codex: CLI exited 1. ' + codex), "You've hit your usage limit.");
});

test('decode reads each provider\'s final message and token usage', () => {
  const codex = decode('codex', ['{"type":"thread.started"}', 'not json', '{"type":"item.completed","item":{"type":"agent_message","text":"{}"}}',
    '{"type":"turn.completed","usage":{"input_tokens":100,"cached_input_tokens":60,"output_tokens":7}}'].join('\n'));
  assert.deepEqual(codex, { text: '{}', usage: { input: 100, cached: 60, output: 7 } });
  // A recoverable error followed by a completed turn is a success; the terminal event decides.
  const recovered = decode('codex', ['{"type":"error","message":"stream disconnected before completion; retrying 1/5"}',
    '{"type":"item.completed","item":{"type":"agent_message","text":"done"}}', '{"type":"turn.completed","usage":{}}'].join('\n'));
  assert.equal(recovered.text, 'done');
  assert.throws(() => decode('codex', '{"type":"turn.started"}\n{"type":"error","message":"You\'ve hit your usage limit."}'), error => error.kind === 'quota');
  const claude = decode('claude', JSON.stringify({ result: 'hi', usage: { input_tokens: 5, cache_read_input_tokens: 10, output_tokens: 2 } }));
  assert.deepEqual(claude, { text: 'hi', usage: { input: 15, cached: 10, output: 2 } });
  // --json-schema: the validated object wins over a result text that has prose around it.
  assert.equal(decode('claude', JSON.stringify({ result: 'Research done. {"verdict":"ready"}', structured_output: { verdict: 'ready' } })).text, '{"verdict":"ready"}');
  assert.throws(() => decode('claude', JSON.stringify({ is_error: true, result: 'Not logged in · Please run /login' })), error => error.kind === 'auth');
  assert.throws(() => decode('gemini', 'Loaded cached credentials.'), error => error.kind === 'format');
  assert.equal(decode('gemini', 'Loaded cached credentials.\n{"response":"fine","stats":{}}').text, 'fine');
});

test('codex runs with an isolated config, the user\'s model and effort, and an output schema', t => {
  const home = temp(t);
  writeFileSync(path.join(home, 'config.toml'), 'model = "model-a"\nmodel_reasoning_effort = "low"\napprovals_reviewer = "user"\n\n[windows]\nsandbox = "unelevated"\n');
  const env = { CODEX_HOME: home };
  const settings = codexSettings(env);
  assert.equal(settings.isolated, true);
  assert.equal(settings.model, 'model-a');
  assert.equal(settings.effort, 'low');
  const args = commandArgs('codex', { phase: 'draft', web: false, schemaFile: 'draft.json', env });
  for (const expected of ['--ignore-user-config', '--ephemeral', 'read-only', 'approval_policy="never"', 'web_search="disabled"', 'model_reasoning_effort="low"', '--output-schema']) {
    assert.ok(args.includes(expected), expected);
  }
  assert.equal(args[args.indexOf('--model') + 1], 'model-a');
  assert.equal(args.at(-1), '-');
  assert.equal(commandArgs('codex', { phase: 'research', web: true, env: { ...env, HARNESS_CODEX_MODEL: 'model-b' } }).includes('model-b'), true);
  const own = commandArgs('codex', { phase: 'review', web: false, env: { ...env, HARNESS_CODEX_USER_CONFIG: '1' } });
  assert.equal(own.includes('--ignore-user-config'), false);
  assert.equal(own.includes('--model'), false);
  const claude = commandArgs('claude', { phase: 'review', web: false, schema: '{"type":"object"}', env });
  assert.equal(claude[claude.indexOf('--json-schema') + 1], '{"type":"object"}');
  assert.equal(commandArgs('claude', { phase: 'ping', web: false, env }).includes('--json-schema'), false);
  assert.ok(commandArgs('gemini', { web: false, env }).some(arg => arg.endsWith('no-tools-policy.toml')));
  assert.ok(commandArgs('gemini', { web: true, env }).some(arg => arg.endsWith('research-policy.toml')));
});

test('every phase schema is strict: all properties required, nothing extra', () => {
  function check(schema, where) {
    if (schema.type === 'object') {
      assert.equal(schema.additionalProperties, false, where);
      assert.deepEqual([...schema.required].sort(), Object.keys(schema.properties).sort(), where);
      for (const [key, value] of Object.entries(schema.properties)) check(value, where + '.' + key);
    }
    if (schema.type === 'array') check(schema.items, where + '[]');
  }
  for (const [phase, schema] of Object.entries(schemas)) check(schema, phase);
});

test('a live client returns text and usage, and writes the schema file for codex', async t => {
  const dir = temp(t);
  const log = path.join(dir, 'calls.jsonl');
  const ask = liveClient(commands, { cwd: dir, timeout: 30_000, schemaDir: path.join(dir, 'schemas'), env: { ...process.env, FAKE_LOG: log, CODEX_HOME: dir } });
  const reply = await ask('codex', { phase: 'ping', prompt: 'Reply with exactly: OK', web: false });
  assert.deepEqual(reply, { text: 'OK', usage: { input: 1200, cached: 1000, output: 80 } });
  const context = { round: 1, peers: ['claude'], positions: {}, sources: [] };
  await ask('codex', { phase: 'question', prompt: 'x matching this shape. {"questions":[]}\n\n' + JSON.stringify(context), web: false });
  const call = readFileSync(log, 'utf8').trim().split('\n').map(line => JSON.parse(line)).at(-1);
  const schemaFile = call.args[call.args.indexOf('--output-schema') + 1];
  assert.deepEqual(JSON.parse(readFileSync(schemaFile, 'utf8')), schemas.question);
});

test('sign-in, policy, quota and approval failures surface with their kind', async t => {
  const dir = temp(t);
  const client = mode => liveClient(commands, { cwd: dir, timeout: 30_000, env: { ...process.env, FAKE_CLAUDE: mode, FAKE_GEMINI: mode, FAKE_CODEX: mode, CODEX_HOME: dir } });
  await assert.rejects(ping(client('blocked'), 'claude'), error => error.kind === 'auth' && /oauth_not_allowed_for_organization/.test(error.message) && error.exitCode === 1);
  await assert.rejects(ping(client('blocked'), 'gemini'), error => error.kind === 'auth' && /^CLI exited 41\. Please set an Auth method/.test(error.message));
  await assert.rejects(ping(client('quota'), 'codex'), error => error.kind === 'quota' && /^CLI exited 1\. You've hit your usage limit/.test(error.message));
  await assert.rejects(ping(client('approval'), 'codex'), error => error.kind === 'config');
});

test('a call that runs too long is killed and reported as a timeout', async t => {
  const dir = temp(t);
  const ask = liveClient(commands, { cwd: dir, timeout: 1500, env: { ...process.env, FAKE_CODEX: 'hang', CODEX_HOME: dir } });
  const started = Date.now();
  await assert.rejects(ping(ask, 'codex'), error => error.kind === 'timeout');
  assert.ok(Date.now() - started < 15_000);
});

test('cancelling a call stops the CLI at once', async () => {
  const controller = new AbortController();
  const started = Date.now();
  setTimeout(() => controller.abort(), 300);
  await assert.rejects(capture(commands.codex, ['exec'], 'x', { signal: controller.signal, env: { ...process.env, FAKE_CODEX: 'hang' } }),
    error => error.kind === 'interrupted');
  assert.ok(Date.now() - started < 15_000);
});

test('a call ends when the CLI exits, even if a leftover child process keeps its output open', async () => {
  // The CLI starts a background child that inherits stdout, prints its process ID and exits.
  const script = "const c=require('child_process').spawn(process.execPath,['-e','setTimeout(()=>{},30000)'],{stdio:['ignore','inherit','ignore'],detached:true});" +
    "c.unref();console.log(c.pid)";
  const started = Date.now();
  const out = await capture([process.execPath, '-e', script], [], '', { closeGrace: 500 });
  assert.ok(Date.now() - started < 10_000);
  try { process.kill(Number(out)); } catch { /* already gone */ }
});

test('HARNESS_<NAME>_BIN overrides executable discovery', () => {
  assert.deepEqual(locate('codex', { HARNESS_CODEX_BIN: fake }), [process.execPath, fake]);
  // A relative setting is resolved now: calls run in other working directories.
  assert.deepEqual(locate('codex', { HARNESS_CODEX_BIN: path.relative(process.cwd(), fake) }), [process.execPath, fake]);
  assert.throws(() => locate('codex', { HARNESS_CODEX_BIN: fake + '.missing' }), /missing file/);
  // A project-local install in .harness-tools is found without PATH, so only check the message without one.
  if (!existsSync(new URL('../.harness-tools', import.meta.url))) assert.throws(() => locate('codex', { PATH: '' }), /codex CLI was not found/);
});

test('the gemini participant runs on Antigravity CLI when asked, or when Gemini CLI is missing', t => {
  const agy = locate('gemini', { HARNESS_GEMINI_CLI: 'agy', HARNESS_AGY_BIN: fakeAgy });
  assert.deepEqual([...agy], [process.execPath, fakeAgy]);
  assert.equal(agy.cli, 'agy');
  assert.equal(locate('gemini', { HARNESS_GEMINI_BIN: fake }).cli, undefined);
  assert.throws(() => geminiCli({ HARNESS_GEMINI_CLI: 'antigravity' }), /must be agy or gemini/);
  assert.throws(() => locate('gemini', { HARNESS_GEMINI_CLI: 'agy', HARNESS_AGY_BIN: fakeAgy + '.missing' }), /HARNESS_AGY_BIN points to a missing file/);
  // HARNESS_GEMINI_BIN naming an agy executable is recognised by its name.
  const dir = temp(t);
  const exe = path.join(dir, process.platform === 'win32' ? 'agy.exe' : 'agy');
  writeFileSync(exe, '');
  assert.equal(locate('gemini', { HARNESS_GEMINI_BIN: exe }).cli, 'agy');
  // With no Gemini CLI installed, an agy on PATH takes the seat.
  if (!existsSync(new URL('../.harness-tools', import.meta.url))) {
    const bin = temp(t);
    const onPath = path.join(bin, process.platform === 'win32' ? 'agy.exe' : 'agy');
    writeFileSync(onPath, '', { mode: 0o755 });
    assert.equal(locate('gemini', { PATH: bin }).cli, 'agy');
    assert.throws(() => locate('gemini', { PATH: bin, HARNESS_GEMINI_CLI: 'gemini' }), /gemini CLI was not found/);
  }
});

test('agy calls deny shell commands and file edits, whatever the user allows', t => {
  const file = path.join(temp(t), 'settings.json');
  const denied = ['command(*)', 'write_file(*)'];
  assert.deepEqual(agySettings(file), { agentMode: '', toolPermission: 'request-review', permissions: { allow: [], ask: [], deny: denied } });
  writeFileSync(file, JSON.stringify({ toolPermission: 'always-proceed', agentMode: 'accept-edits', permissions: { allow: ['read_url(*)'], deny: ['mcp(*)'] } }));
  assert.deepEqual(agySettings(file), { agentMode: '', toolPermission: 'request-review', permissions: { allow: ['read_url(*)'], ask: [], deny: ['mcp(*)', ...denied] } });
  writeFileSync(file, 'not json');
  assert.deepEqual(agySettings(file).permissions.deny, denied);
  for (const web of [true, false]) {
    const args = commandArgs('gemini', { cli: 'agy', phase: 'draft', web, env: {} });
    const { toolPermission, permissions } = JSON.parse(args[args.indexOf('--settings') + 1]);
    assert.equal(toolPermission, 'request-review');
    for (const rule of denied) assert.ok(permissions.deny.includes(rule));
    assert.equal(args.includes('--mode') || args.includes('--dangerously-skip-permissions'), false);
  }
});

test('agy calls use stream-json over stdin, per-call settings, and its result event', async t => {
  const args = commandArgs('gemini', { cli: 'agy', phase: 'draft', web: true, schemaFile: 'draft.json', agy: { agentMode: '' }, env: { HARNESS_GEMINI_MODEL: 'm', HARNESS_GEMINI_EFFORT: 'xhigh' } });
  assert.deepEqual(args, ['--input-format', 'stream-json', '--output-format', 'stream-json', '--no-server', '--settings', '{"agentMode":""}', '--model', 'm', '--effort', 'xhigh', '--json-schema', 'draft.json']);
  assert.equal(args.includes('-p'), false);
  assert.deepEqual(JSON.parse(agyInput('line 1\nline "2"')), { event: 'user', message: { content: 'line 1\nline "2"' } });
  const ok = [{ event: 'init', init: {} }, { event: 'result', result: { status: 'SUCCESS', response: 'text {"verdict":"ready"}\n', structured_output: { verdict: 'ready' },
    usage: { input_tokens: 100, output_tokens: 9, thinking_tokens: 5, cache_read_tokens: 60, total_tokens: 109 } } }].map(e => JSON.stringify(e)).join('\n');
  assert.deepEqual(decode('agy', 'warning: something on stdout\n' + ok), { text: '{"verdict":"ready"}', usage: { input: 100, cached: 60, output: 9 } });
  assert.equal(decode('agy', JSON.stringify({ event: 'result', result: { status: 'SUCCESS', response: 'OK\n' } })).text, 'OK\n');
  assert.throws(() => decode('agy', JSON.stringify({ event: 'result', result: { status: 'ERROR', error: 'authentication required' } })), error => error.kind === 'auth');
  assert.throws(() => decode('agy', JSON.stringify({ event: 'result', result: { status: 'CANCELED' } })), /status CANCELED/);
  assert.throws(() => decode('agy', '{"event":"init"}'), error => error.kind === 'format');

  const dir = temp(t);
  const log = path.join(dir, 'calls.jsonl');
  const command = locate('gemini', { HARNESS_GEMINI_CLI: 'agy', HARNESS_AGY_BIN: fakeAgy });
  const ask = liveClient({ gemini: command }, { cwd: dir, timeout: 30_000, schemaDir: path.join(dir, 'schemas'), env: { ...process.env, FAKE_LOG: log } });
  assert.deepEqual(await ask('gemini', { phase: 'ping', prompt: 'Reply with exactly: OK', web: false }), { text: 'OK\n', usage: { input: 900, cached: 700, output: 50 } });
  const context = { round: 1, peers: ['claude'], positions: {}, sources: [] };
  await ask('gemini', { phase: 'question', prompt: 'x matching this shape. {"questions":[]}\n\n' + JSON.stringify(context), web: false });
  const call = readFileSync(log, 'utf8').trim().split('\n').map(line => JSON.parse(line)).at(-1);
  assert.deepEqual(JSON.parse(readFileSync(call.args[call.args.indexOf('--json-schema') + 1], 'utf8')), schemas.question);
  const failing = mode => liveClient({ gemini: command }, { cwd: dir, timeout: 30_000, env: { ...process.env, FAKE_GEMINI: mode } });
  await assert.rejects(ping(failing('blocked'), 'gemini'), error => error.kind === 'auth' && /^CLI exited 1\. authentication required/.test(error.message));
  await assert.rejects(ping(failing('quota'), 'gemini'), error => error.kind === 'quota' && /RESOURCE_EXHAUSTED/.test(error.message));
});

test('waiting for a usage limit re-checks only the participants that are not ready', async () => {
  const calls = [];
  let codexFailures = 2;
  const probe = async agent => {
    calls.push(agent);
    if (agent === 'codex' && codexFailures-- > 0) throw Object.assign(new Error("You've hit your usage limit."), { kind: 'quota' });
  };
  const sleeps = [];
  await waitUntilReady(['claude', 'codex'], probe, { hours: 1, everyMinutes: 15, log: () => {}, sleep: async ms => sleeps.push(ms) });
  assert.deepEqual(calls, ['claude', 'codex', 'codex', 'codex']);
  assert.deepEqual(sleeps, [900_000, 900_000]);
  const blocked = async () => { throw Object.assign(new Error('organization has disabled access'), { kind: 'auth' }); };
  await assert.rejects(waitUntilReady(['claude'], blocked, { hours: 1, log: () => {}, sleep: async () => {} }), /Waiting will not fix this/);
  const limited = async () => { throw Object.assign(new Error('usage limit'), { kind: 'quota' }); };
  await assert.rejects(waitUntilReady(['codex'], limited, { hours: 0.1, log: () => {}, sleep: async () => {} }), /Gave up after waiting/);
});
