// End-to-end: run harness.mjs as a process, with fake CLIs that print each provider's real output format.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { appendFileSync, existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { demoClient } from '../lib/demo.mjs';
import { readEvents } from '../lib/transcript.mjs';

const harness = fileURLToPath(new URL('../harness.mjs', import.meta.url));
const fake = name => fileURLToPath(new URL('./fixtures/fake-' + name + '.mjs', import.meta.url));

function setup(t) {
  const dir = mkdtempSync(path.join(tmpdir(), 'harness-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const env = { ...process.env, HARNESS_CLAUDE_BIN: fake('claude'), HARNESS_GEMINI_BIN: fake('gemini'), HARNESS_CODEX_BIN: fake('codex'), CODEX_HOME: dir,
    FAKE_LOG: path.join(dir, 'calls.jsonl'), HARNESS_VERIFY_URLS: '0' };
  for (const key of ['FAKE_CLAUDE', 'FAKE_GEMINI', 'FAKE_CODEX', 'npm_command']) delete env[key];
  const run = (args, extra = {}) => new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [harness, ...args, '--out', path.join(dir, 'runs')], { cwd: dir, env: { ...env, ...extra }, windowsHide: true });
    let stdout = '', stderr = '';
    child.stdout.on('data', chunk => { stdout += chunk; });
    child.stderr.on('data', chunk => { stderr += chunk; });
    child.on('error', reject);
    child.on('close', code => resolve({ code, stdout, stderr }));
  });
  const runs = () => readdirSync(path.join(dir, 'runs')).map(name => path.join(dir, 'runs', name));
  const calls = () => existsSync(env.FAKE_LOG) ? readFileSync(env.FAKE_LOG, 'utf8').trim().split('\n').map(line => JSON.parse(line)) : [];
  return { dir, run, runs, calls };
}

test('doctor makes a real call to each CLI and says which ones can take part', async t => {
  const { run } = setup(t);
  const result = await run(['doctor'], { FAKE_CLAUDE: 'blocked', FAKE_GEMINI: 'quota' });
  assert.equal(result.code, 1, result.stdout + result.stderr);
  assert.match(result.stdout, /claude\s+blocked\s+claude fake 1\.0\.0; it is not signed in or is blocked by an account or organization policy: .*oauth_not_allowed_for_organization/);
  assert.match(result.stdout, /codex\s+ready\s+codex fake 1\.0\.0; answered in/);
  assert.match(result.stdout, /A run needs two ready participants; only codex is ready/);
  const ok = await run(['doctor', '--agents', 'gemini,codex']);
  assert.equal(ok.code, 0);
  assert.match(ok.stdout, /Ready for a run with --agents gemini,codex/);
  const quick = await run(['doctor', '--no-call'], { FAKE_CLAUDE: 'blocked' });
  assert.match(quick.stdout, /claude\s+found/);
  assert.match(quick.stdout, /Versions only/);
});

test('a blocked participant is reported plainly and the others finish the run', async t => {
  const { run, runs } = setup(t);
  const result = await run(['run', 'Can two local workers safely increment the same SQLite counter?', '--rounds', '3'], { FAKE_CLAUDE: 'blocked' });
  assert.equal(result.code, 0, result.stderr);
  assert.match(result.stderr, /claude left the panel: it is not signed in or is blocked by an account or organization policy\. Continuing with gemini, codex\./);
  const report = readFileSync(path.join(runs()[0], 'report.md'), 'utf8');
  // The two that remained agreeing is not the whole panel agreeing.
  assert.match(report, /\*\*Outcome: accepted by the remaining participants\*\* after \d round\(s\)\. gemini and codex voted ready on this draft; claude left the panel and did not vote/);
  assert.match(report, /- claude left the panel during independent research in round 0: it is not signed in or is blocked by an account or organization policy\. Your organization has disabled/);
  assert.match(report, /CLI calls: .*claude 1 call\(s\), 1 failed/);
});

test('a run stopped by a usage limit writes a report, and resume finishes it without repeating work', async t => {
  const { run, runs, calls } = setup(t);
  // Codex's limit arrives after claude's research is done. (Had it come first, claude's call would be cancelled to save
  // quota and asked for again on resume, which is also correct, but not what this test checks.)
  const stopped = await run(['run', '--question-file', writeQuestion(t), '--agents', 'claude,codex'], { FAKE_CODEX: 'quota', FAKE_DELAY_CODEX: '2000' });
  assert.equal(stopped.code, 2, stopped.stderr);
  const [dir] = runs();
  assert.match(stopped.stderr, /Stopped: codex hit a usage or rate limit/);
  assert.match(stopped.stderr, /Continue later with: .*resume/);
  let report = readFileSync(path.join(dir, 'report.md'), 'utf8');
  assert.match(report, /\*\*Outcome: stopped early; not a panel conclusion\.\*\* The run stopped during independent research in round 0 because codex hit a usage or rate limit: You've hit your usage limit\. Upgrade to Pro or try again at 4:56 AM\. To continue/);
  assert.match(report, /## Positions so far/);
  const status = await run(['status', dir]);
  assert.match(status.stdout, /State {5}stopped: .*usage limit.* Continue with: .*resume/);

  // Another live process holding the run's lock keeps a second resume out.
  writeFileSync(path.join(dir, 'run.lock'), process.pid + ' resume');
  const busy = await run(['resume', dir]);
  assert.equal(busy.code, 1);
  assert.match(busy.stderr, /Another process \(\d+, resume\) is working on this run/);
  assert.match((await run(['status', dir])).stdout, /State {5}resuming: process \d+ holds this run/);
  rmSync(path.join(dir, 'run.lock'));
  // A process killed while writing leaves half a line; resume cuts it off instead of appending to it.
  appendFileSync(path.join(dir, 'transcript.jsonl'), '{"time":"2026-01-01T00:00:00Z","kind":"cal');

  const before = calls().length;
  const resumed = await run(['resume', dir]);
  assert.equal(resumed.code, 0, resumed.stderr);
  assert.match(resumed.stderr, /removed a half-written last line/);
  assert.ok(!existsSync(path.join(dir, 'run.lock')));
  const again = calls().slice(before);
  // claude's opening research was already in the transcript, so it is not asked for again.
  assert.equal(again.filter(c => c.agent === 'claude' && c.phase === 'research').length, 0);
  assert.equal(again.filter(c => c.agent === 'codex' && c.phase === 'research').length, 1);
  report = readFileSync(path.join(dir, 'report.md'), 'utf8');
  assert.match(report, /\*\*Outcome: accepted by the panel\*\*/);
  const events = readEvents(dir);
  assert.deepEqual(events.filter(e => ['start', 'resume', 'failed', 'finish'].includes(e.kind)).map(e => e.kind), ['start', 'failed', 'resume', 'finish']);
  assert.equal(events.filter(e => e.kind === 'position' && e.round === 0 && e.from === 'claude').length, 1);
  const refused = await run(['resume', dir]);
  assert.equal(refused.code, 1);
  assert.match(refused.stderr, /already accepted/);

  // report rebuilds the same document from the transcript alone.
  const written = readFileSync(path.join(dir, 'report.md'), 'utf8');
  assert.equal((await run(['report', dir])).code, 0);
  assert.equal(readFileSync(path.join(dir, 'report.md'), 'utf8'), written);
});

function writeQuestion(t) {
  const target = path.join(mkdtempSync(path.join(tmpdir(), 'question-')), 'q.txt');
  t.after(() => rmSync(path.dirname(target), { recursive: true, force: true }));
  writeFileSync(target, '﻿Can two local workers safely increment the same SQLite counter?\n');
  return target;
}

test('a run that reaches its round limit says so and can be given more rounds', async t => {
  const { run, runs } = setup(t);
  const result = await run(['run', 'Can two local workers safely increment the same SQLite counter?', '--rounds', '1']);
  assert.equal(result.code, 0, result.stderr);
  const [dir] = runs();
  const report = readFileSync(path.join(dir, 'report.md'), 'utf8');
  assert.match(report, /\*\*Outcome: not accepted; the round limit was reached\.\*\* After 1 of 1 round\(s\), gemini still voted revise and claude and codex voted ready\./);
  assert.match(report, /## Unresolved disagreements\n\n- \*\*gemini voted revise\.\*\* The draft leaves busy errors out of the outcome\. \*Open question:\* How are retries and failed attempts counted\?/);
  assert.match(report, /--rounds 2/);
  assert.match((await run(['status', dir])).stdout, /Continue with: .*resume .* --rounds 2/);
  const same = await run(['resume', dir]);
  assert.match(same.stderr, /used all 1 round\(s\)\. Pass --rounds 2/);
  const more = await run(['resume', dir, '--rounds', '2']);
  assert.equal(more.code, 0, more.stderr);
  assert.match(readFileSync(path.join(dir, 'report.md'), 'utf8'), /Outcome: accepted by the panel\*\* after 2 round/);
});

test('claude is given the reply schema for each phase, and doctor\'s ping is plain text', async t => {
  const { run, calls } = setup(t);
  const result = await run(['run', 'Can two local workers safely increment the same SQLite counter?', '--agents', 'claude,codex']);
  assert.equal(result.code, 0, result.stderr);
  const claude = calls().filter(c => c.agent === 'claude');
  assert.ok(claude.length >= 4);
  for (const call of claude) {
    const schema = JSON.parse(call.args[call.args.indexOf('--json-schema') + 1]);
    assert.equal(schema.additionalProperties, false, call.phase);
  }
});

test('codex is called with an isolated config and a schema for each phase', async t => {
  const { run, calls, dir } = setup(t);
  writeFileSync(path.join(dir, 'config.toml'), 'model = "model-x"\nmodel_reasoning_effort = "medium"\n');
  const result = await run(['run', 'Can two local workers safely increment the same SQLite counter?', '--agents', 'gemini,codex']);
  assert.equal(result.code, 0, result.stderr);
  const codex = calls().filter(c => c.agent === 'codex');
  assert.ok(codex.length >= 5);
  for (const call of codex) {
    assert.ok(call.args.includes('--ignore-user-config'));
    assert.equal(call.args[call.args.indexOf('--model') + 1], 'model-x');
    const schema = JSON.parse(readFileSync(call.args[call.args.indexOf('--output-schema') + 1], 'utf8'));
    assert.equal(schema.additionalProperties, false);
  }
  const start = readEvents(path.join(dir, 'runs', readdirSync(path.join(dir, 'runs'))[0])).find(e => e.kind === 'start');
  assert.deepEqual(start.codex, { isolatedConfig: true, model: 'model-x', effort: 'medium' });
});

test('the gemini seat can run on Antigravity CLI (agy) with its model, effort and a schema for each phase', async t => {
  const { run, runs, calls } = setup(t);
  const agy = { HARNESS_GEMINI_CLI: 'agy', HARNESS_AGY_BIN: fake('agy'), HARNESS_GEMINI_MODEL: 'gemini-4-neon-xhigh', HARNESS_GEMINI_EFFORT: 'max' };
  const result = await run(['run', 'Can two local workers safely increment the same SQLite counter?', '--agents', 'gemini,codex'], agy);
  assert.equal(result.code, 0, result.stderr);
  const gemini = calls().filter(c => c.agent === 'gemini');
  assert.ok(gemini.length >= 4);
  for (const call of gemini) {
    assert.equal(call.cli, 'agy');
    assert.equal(call.args.includes('--dangerously-skip-permissions'), false);
    assert.ok(['command(*)', 'write_file(*)'].every(rule => JSON.parse(call.args[call.args.indexOf('--settings') + 1]).permissions.deny.includes(rule)));
    assert.equal(call.args[call.args.indexOf('--model') + 1], 'gemini-4-neon-xhigh');
    assert.equal(call.args[call.args.indexOf('--effort') + 1], 'max');
    if (call.phase === 'ping') continue;
    const schema = JSON.parse(readFileSync(call.args[call.args.indexOf('--json-schema') + 1], 'utf8'));
    assert.equal(schema.additionalProperties, false, call.phase);
  }
  const start = readEvents(runs()[0]).find(e => e.kind === 'start');
  assert.deepEqual(start.gemini, { cli: 'agy', model: 'gemini-4-neon-xhigh', effort: 'max' });
  const doctor = await run(['doctor', '--agents', 'gemini,codex'], agy);
  assert.equal(doctor.code, 0, doctor.stdout + doctor.stderr);
  assert.match(doctor.stdout, /gemini\s+ready\s+agy 1\.6\.1; answered in/);
  const blocked = await run(['doctor', '--agents', 'gemini,codex'], { ...agy, FAKE_GEMINI: 'blocked' });
  assert.match(blocked.stdout, /gemini\s+blocked\s+agy 1\.6\.1; it is not signed in .*: authentication required/);
});

test('a participant can join through files while the others run as CLIs', async t => {
  const { run, runs, dir: root } = setup(t);
  const pending = run(['run', 'Can two local workers safely increment the same SQLite counter?', '--agents', 'claude,codex', '--join', 'claude']);
  // Play the joining app: answer each prompt in claude/ with the scripted demo content until DONE.
  let done = false;
  pending.then(() => { done = true; });
  while (!done) {
    await delay(200);
    const [dir] = existsSync(path.join(root, 'runs')) ? runs() : [];
    if (!dir || !existsSync(path.join(dir, 'claude'))) continue;
    for (const file of readdirSync(path.join(dir, 'claude')).filter(f => f.endsWith('.prompt'))) {
      const base = path.join(dir, 'claude', file.replace(/\.prompt$/, ''));
      if (existsSync(base + '.reply')) continue;
      const prompt = readFileSync(base + '.prompt', 'utf8');
      const phase = file.split('-')[1].replace('.prompt', '');
      writeFileSync(base + '.reply', await demoClient('claude', { phase, context: JSON.parse(prompt.split('\n\n').at(-1)) }));
    }
  }
  const result = await pending;
  assert.equal(result.code, 0, result.stderr);
  const [dir] = runs();
  assert.match(result.stdout, /claude: Read JOIN\.md and participate as claude until DONE\./);
  assert.equal(readFileSync(path.join(dir, 'DONE'), 'utf8'), 'Read report.md.');
  assert.match(readFileSync(path.join(dir, 'report.md'), 'utf8'), /Outcome: accepted by the panel/);
  assert.equal(readEvents(dir).find(e => e.kind === 'start').mode, 'mixed');
});

test('usage errors exit 1 with a clear message', async t => {
  const { run } = setup(t);
  for (const [args, message] of [
    [['run', 'q', '--agents', 'claude'], /Choose two or three distinct agents/],
    [['run', 'q', '--rounds', '9'], /--rounds must be an integer from 1 to 8/],
    [['run', 'q', '--join', 'gemini', '--agents', 'claude,codex'], /--join must name participants that are also in --agents/],
    [['frobnicate'], /Unknown command "frobnicate"/],
    [['resume'], /Name the run directory to resume/],
    [['run', 'q', '--workers', '4'], /--workers must be an integer from 1 to 3/],
  ]) {
    const result = await run(args);
    assert.equal(result.code, 1, args.join(' '));
    assert.match(result.stderr, message);
  }
  assert.match((await run(['--version'])).stdout, /^\d+\.\d+\.\d+/);
});

test('--workers runs retrieval workers plus an offline parent per seat with strict schemas', async t => {
  const { run, runs, calls } = setup(t);
  const result = await run(['run', 'Can two local workers safely increment the same SQLite counter?', '--agents', 'claude,codex', '--workers', '2', '--rounds', '2']);
  assert.equal(result.code, 0, result.stderr);
  const [dir] = runs();
  const logged = calls();
  assert.equal(logged.filter(c => c.phase === 'worker').length, 4);
  assert.equal(logged.filter(c => c.phase === 'parent').length, 2);
  // Offline parent calls must have web tools disabled on both CLIs.
  for (const c of logged.filter(x => x.phase === 'parent')) {
    if (c.agent === 'claude') assert.equal(c.args[c.args.indexOf('--tools') + 1], '');
    if (c.agent === 'codex') assert.ok(c.args.includes('web_search="disabled"'));
  }
  assert.match((await run(['status', dir])).stdout, /2 workers\/seat/);
  assert.equal((await run(['report', dir])).code, 0);
});

test('resume --rejoin brings a dropped participant back from the stage where it left without repeating earlier work', async t => {
  const { run, runs, calls } = setup(t);
  // Claude hits a quota limit on its first call; gemini and codex finish the 2-seat run.
  const first = await run(['run', 'Can two local workers safely increment the same SQLite counter?', '--rounds', '2'], { FAKE_CLAUDE: 'quota' });
  assert.equal(first.code, 0, first.stderr);
  const [dir] = runs();
  assert.match(readFileSync(path.join(dir, 'report.md'), 'utf8'), /accepted by the remaining participants/);

  // Once claude's limit resets, --rejoin backs up the 2-seat transcript, keeps gemini and codex's Round 0 research, and finishes with all 3.
  const before = calls().length;
  const rejoined = await run(['resume', dir, '--rejoin', '--rounds', '2']);
  assert.equal(rejoined.code, 0, rejoined.stderr);
  assert.ok(existsSync(path.join(dir, 'transcript.before-rejoin.jsonl')));
  const after = calls().slice(before);
  assert.equal(after.filter(c => c.agent === 'gemini' && c.phase === 'research').length, 0);
  assert.equal(after.filter(c => c.agent === 'codex' && c.phase === 'research').length, 0);
  assert.equal(after.filter(c => c.agent === 'claude' && c.phase === 'research').length, 1);
  assert.match(readFileSync(path.join(dir, 'report.md'), 'utf8'), /\*\*Outcome: accepted by the panel\*\*/);
});

test('live URL verification records quote matches and dead links in the report', async t => {
  const server = http.createServer((req, res) => {
    if (req.url === '/isolation.html') {
      res.writeHead(200, { 'Content-Type': 'text/html' });
      res.end('<title>Isolation</title><p>SQLite serializes writes across connections.</p>');
    } else {
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end('missing');
    }
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  const baseUrl = 'http://sqlite.org:' + server.address().port;

  const { run, runs } = setup(t);
  const result = await run(['run', 'Can two local workers safely increment the same SQLite counter?', '--agents', 'claude,codex', '--workers', '2', '--rounds', '1'], {
    HARNESS_VERIFY_URLS: '1',
    HARNESS_VERIFY_TEST_HOST: '127.0.0.1',
    FAKE_URL_BASE: baseUrl,
  });
  assert.equal(result.code, 0, result.stderr);
  // Stop before a draft or inspect the Round 1 report's Evidence links: both S1 (/isolation.html -> 200 quote verified)
  // and S2 (/whentouse.html -> 404 not found) are cited in demoClient's draft findings.
  const report = readFileSync(path.join(runs()[0], 'report.md'), 'utf8');
  assert.match(report, /\*\(quote verified\)\*/);
  assert.match(report, /\*\(not found: HTTP 404\)\*/);
});
