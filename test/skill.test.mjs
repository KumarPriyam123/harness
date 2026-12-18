import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

test('the Agent Skill has valid frontmatter', () => {
  const text = readFileSync(new URL('../skills/research-harness/SKILL.md', import.meta.url), 'utf8').replace(/\r\n/g, '\n');
  const match = text.match(/^---\n([\s\S]*?)\n---\n/);
  assert.ok(match, 'SKILL.md must start with YAML frontmatter');
  const fields = Object.fromEntries(match[1].split('\n').map(line => [line.slice(0, line.indexOf(':')), line.slice(line.indexOf(':') + 1).trim()]));
  assert.equal(fields.name, 'research-harness');
  assert.match(fields.name, /^[a-z0-9]+(-[a-z0-9]+)*$/);
  assert.ok(fields.description.length > 50 && fields.description.length <= 1024, 'description length ' + fields.description.length);
  assert.doesNotMatch(fields.description, /[<>]/);
  // Every command the skill tells an agent to run exists.
  const help = readFileSync(new URL('../harness.mjs', import.meta.url), 'utf8');
  for (const command of ['doctor', 'run', 'status', 'resume', 'report']) assert.match(help, new RegExp('research-harness ' + command));
  for (const option of ['--question-file', '--agents', '--rounds', '--join', '--wait', '--follow']) assert.ok(help.includes("'" + option.slice(2) + "'") || help.includes(option.slice(2) + ':'), option);
});
