import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { promisify } from 'node:util';
import { folderClient } from '../lib/folder.mjs';

function session(t) {
  const dir = mkdtempSync(path.join(tmpdir(), 'turn-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  folderClient(dir, ['claude', 'codex'], new AbortController().signal);
  const id = '0001-research';
  const participant = path.join(dir, 'claude');
  const base = path.join(participant, id);
  writeFileSync(base + '.prompt', 'Example');
  const submit = () => promisify(execFile)(process.execPath,
    [path.join(dir, 'turn.mjs'), 'submit', 'claude', id], { windowsHide: true });
  return { base, submit, files: () => readdirSync(participant).sort() };
}

test('concurrent submissions publish one complete reply and leave no staging names', async t => {
  const { base, submit, files } = session(t);
  const reply = JSON.stringify({ answer: 'example' });
  writeFileSync(base + '.json', '\uFEFF' + reply);
  await Promise.all([submit(), submit()]);
  writeFileSync(base + '.json', '{}');
  await submit();
  assert.equal(readFileSync(base + '.reply', 'utf8'), reply);
  assert.deepEqual(files(), ['0001-research.json', '0001-research.prompt', '0001-research.reply']);
});

test('a malformed draft stays editable and never becomes a reply', async t => {
  const { base, submit, files } = session(t);
  writeFileSync(base + '.json', '{');
  await assert.rejects(submit());
  assert.deepEqual(files(), ['0001-research.json', '0001-research.prompt']);
});
