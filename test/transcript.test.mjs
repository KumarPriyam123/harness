import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { lastTerminal, lockOwner, lockRun, readEvents, repairTail } from '../lib/transcript.mjs';

function folder(t, text) {
  const dir = mkdtempSync(path.join(tmpdir(), 'transcript-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  if (text !== undefined) writeFileSync(path.join(dir, 'transcript.jsonl'), text);
  return dir;
}

test('a half-written last line is skipped, and resume cuts it off before appending', t => {
  const dir = folder(t, '{"kind":"start"}\n{"kind":"posi');
  assert.deepEqual(readEvents(dir), [{ kind: 'start' }]);
  assert.equal(repairTail(dir), 'removed a half-written last line');
  assert.equal(readFileSync(path.join(dir, 'transcript.jsonl'), 'utf8'), '{"kind":"start"}\n');
  assert.equal(repairTail(dir), undefined);
});

test('a complete last object that only lacks its newline is kept', t => {
  const dir = folder(t, '{"kind":"start"}\n{"kind":"finish"}');
  assert.deepEqual(readEvents(dir).map(e => e.kind), ['start', 'finish']);
  assert.equal(repairTail(dir), 'completed the last line');
  assert.equal(readFileSync(path.join(dir, 'transcript.jsonl'), 'utf8'), '{"kind":"start"}\n{"kind":"finish"}\n');
});

test('a broken line in the middle is an error', t => {
  const dir = folder(t, '{"kind":"start"}\n{"kind":\n{"kind":"finish"}\n');
  assert.throws(() => readEvents(dir), /line 2 is not valid JSON/);
});

test('one process at a time holds a run; a lock left by an ended process is taken over', t => {
  const dir = folder(t);
  writeFileSync(path.join(dir, 'run.lock'), '999999999 resume');
  const release = lockRun(dir, 'report');
  assert.equal(readFileSync(path.join(dir, 'run.lock'), 'utf8'), process.pid + ' report');
  assert.deepEqual(lockOwner(dir), { pid: process.pid, purpose: 'report' });
  release();
  assert.equal(lockOwner(dir), undefined);
  writeFileSync(path.join(dir, 'run.lock'), process.ppid + ' resume');
  assert.throws(() => lockRun(dir), /Another process \(\d+, resume\) is working on this run/);
  assert.deepEqual(readdirSync(dir), ['run.lock']); // no private or stale names left behind
});

test('processes that start on the same run at once get exactly one lock, also when taking over a stale one', async t => {
  const script = "import { lockRun } from " + JSON.stringify(new URL('../lib/transcript.mjs', import.meta.url).href) + ";" +
    "try { lockRun(process.argv[1], 'resume'); console.log('locked'); setTimeout(() => {}, 5000); } catch (e) { console.log(e.message); }";
  for (const stale of [false, true]) {
    const dir = folder(t);
    if (stale) writeFileSync(path.join(dir, 'run.lock'), '999999999 resume');
    const outputs = await Promise.all(Array.from({ length: 6 }, () => new Promise((resolve, reject) => {
      const child = spawn(process.execPath, ['--input-type=module', '-e', script, dir], { windowsHide: true });
      let out = '';
      child.stdout.on('data', chunk => { out += chunk; });
      child.on('error', reject);
      child.on('close', () => resolve(out.trim()));
    })));
    assert.equal(outputs.filter(out => out === 'locked').length, 1, (stale ? 'stale: ' : '') + outputs.join(' | '));
    assert.ok(outputs.every(out => out === 'locked' || /Another process|too many processes/.test(out)), outputs.join(' | '));
  }
});

test('only the latest launch decides how a run ended', () => {
  const events = [
    { kind: 'start' },
    { kind: 'turn_failed', round: 2, phase: 'draft', from: 'codex', error: 'Invalid draft response' },
    { kind: 'finish', outcome: 'draft-failed', status: 'Provisional (round 2 draft failed: Invalid draft response)' },
    { kind: 'resume' },
    { kind: 'turn_failed', round: 2, phase: 'review', from: 'gemini', error: 'CLI timed out' },
    { kind: 'turn_failed', round: 2, phase: 'draft', from: 'codex', error: "You've hit your usage limit." },
    { kind: 'failed', errorKind: 'quota', phase: 'draft', round: 2, agent: 'codex' },
  ];
  const { finish, failed, turn } = lastTerminal(events);
  assert.equal(finish, undefined);
  assert.equal(failed.errorKind, 'quota');
  assert.match(turn.error, /usage limit/); // the failed participant's own message, not another one's
  assert.deepEqual(lastTerminal(events.slice(0, 4)), { finish: undefined, failed: undefined, turn: undefined });
});
