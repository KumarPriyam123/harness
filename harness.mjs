import { appendFileSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { parseArgs, stripVTControlCharacters } from 'node:util';
import { capture, liveClient, locate, names } from './lib/clis.mjs';
import { debate } from './lib/debate.mjs';
import { folderClient } from './lib/folder.mjs';
import { demoClient, demoTopic } from './lib/demo.mjs';

const help = [
  'Research harness for Claude Code, Gemini CLI and Codex CLI', '',
  '  node harness.mjs doctor',
  '  node harness.mjs demo',
  '  node harness.mjs folder "Your research question" [--rounds 3]',
  '  node harness.mjs run "Your research question" [--agents claude,gemini,codex] [--rounds 3]',
  '', 'Options: --timeout 240 (seconds per CLI call), --out runs (output directory).',
  'Choose two or three agents. Round limits range from 1 to 8.',
].join('\n');
function number(input, label, min, max) {
  const n = Number(input);
  if (!Number.isSafeInteger(n) || n < min || n > max) throw new Error(label + ' must be an integer from ' + min + ' to ' + max + '.');
  return n;
}
// Treat model prose as text in the Markdown report. Only catalog URLs become links.
function plain(value) {
  return stripVTControlCharacters(value).replace(/\s+/g, ' ').replace(/([\\`*_{}\[\]<>!#|~])/g, '\\$1');
}
function sourceLink(source) {
  const url = source.url.replace(/[()<>]/g, c => '%' + c.charCodeAt(0).toString(16));
  return '[' + source.id + ' · ' + plain(source.title) + '](<' + url + '>)';
}
function report(result, demo) {
  const { topic, agents, chair, rounds, status, draft, sources, reviews } = result;
  const lines = ['# ' + plain(topic), '', ...(demo ? ['**Scripted offline demonstration**', ''] : []),
    status + ' after ' + rounds + ' round(s). Participants: ' + agents.join(', ') + '. Drafted by ' + chair + '.',
    '', '## Final hypothesis', '', plain(draft.hypothesis), '', '## Evidence', ''];
  if (!draft.findings.length) lines.push('The panel supplied no cited findings.');
  for (const finding of draft.findings) lines.push('- ' + plain(finding.claim) + ' ' + finding.sources.map(id => sourceLink(sources.find(s => s.id === id))).join(' '));
  lines.push('', '## Remaining disagreement', '', plain(draft.dissent), '', '## What would change the answer', '', plain(draft.test),
    '', '## Final peer review', '');
  for (const review of reviews) lines.push('- **' + review.from + ' (' + review.verdict + ')** ' + plain(review.reason) + (review.nextQuestion ? ' ' + plain(review.nextQuestion) : ''));
  lines.push('', 'Source links were supplied by the panel. The transcript records which participant supplied each claim.', '');
  return lines.join('\n');
}
async function main() {
  const { positionals, values } = parseArgs({ allowPositionals: true, options: {
    agents: { type: 'string', default: names.join(',') }, rounds: { type: 'string', default: '3' },
    timeout: { type: 'string', default: '240' }, out: { type: 'string', default: 'runs' }, help: { type: 'boolean', short: 'h' },
  } });
  const [command, ...topicWords] = positionals;
  if (!command || values.help || command === 'help') return console.log(help);
  const agents = values.agents.split(',').map(s => s.trim());
  if (agents.length < 2 || new Set(agents).size !== agents.length || !agents.every(a => names.includes(a))) throw new Error('Choose two or three distinct agents from ' + names.join(', ') + '.');
  if (command === 'doctor') {
    for (const agent of agents) {
      try {
        const version = await capture(locate(agent), ['--version'], '', { timeout: 30_000 });
        console.log(agent + '  ' + version);
      } catch (error) { console.error(agent + '  ' + error.message); process.exitCode = 1; }
    }
    return;
  }
  const demo = command === 'demo';
  const folder = command === 'folder';
  if (!demo && !folder && command !== 'run') throw new Error(help);
  if (demo && topicWords.length) throw new Error('The demo uses a fixed example. Use run for your own question.');
  const topic = demo ? demoTopic : topicWords.join(' ').trim();
  if (!topic || topic.length > 8000) throw new Error('Supply a research question of 1 to 8,000 characters.');
  const rounds = number(values.rounds, '--rounds', 1, 8);
  const timeout = number(values.timeout, '--timeout', 1, 3600) * 1000;
  const commands = demo || folder ? {} : Object.fromEntries(agents.map(a => [a, locate(a)]));
  const base = path.resolve(values.out);
  mkdirSync(base, { recursive: true });
  const dir = mkdtempSync(path.join(base, (demo ? 'demo-' : 'research-') + new Date().toISOString().replace(/[:.]/g, '-') + '-'));
  const cwd = path.join(dir, 'work');
  mkdirSync(cwd);
  const controller = new AbortController();
  const cancel = () => controller.abort();
  process.once('SIGINT', cancel);
  process.once('SIGTERM', cancel);
  const log = path.join(dir, 'transcript.jsonl');
  function emit(message) {
    appendFileSync(log, JSON.stringify({ time: new Date().toISOString(), ...message }) + '\n');
    if (message.kind === 'question' || message.kind === 'answer') {
      console.log('  ' + message.from + ' -> ' + message.to + '  ' + stripVTControlCharacters(message.question || message.answer));
    } else if (message.kind === 'review') {
      console.log('  ' + message.from + ' voted ' + message.verdict);
    } else if (message.kind === 'position') {
      console.log('  ' + message.from + ' reported a position and ' + message.evidence.length + ' source(s).');
    } else if (message.kind === 'turn_failed') {
      console.error('  ' + message.from + ' failed during ' + message.phase + '. ' + message.error);
    }
  }
  console.log((demo ? 'Scripted offline demo' : 'Live research') + ' | ' + dir);
  emit({ kind: 'start', mode: demo ? 'demo' : folder ? 'folder' : 'live', topic, agents, maxRounds: rounds });
  try {
    let ask;
    if (folder) {
      ask = folderClient(dir, agents, controller.signal);
      console.log('Open this session directory in each app: ' + dir);
      for (const agent of agents) console.log(agent + ': Read JOIN.md and participate as ' + agent + ' until DONE.');
    } else ask = demo ? demoClient : liveClient(commands, { cwd, timeout, signal: controller.signal });
    const result = await debate({ topic, agents, rounds, ask, emit, signal: controller.signal,
      progress: (stage, round) => console.log(round === 0 ? '\nIndependent research' : '\nRound ' + round + ' | ' + stage) });
    const file = path.join(dir, 'report.md');
    writeFileSync(file, report(result, demo));
    emit({ kind: 'finish', rounds: result.rounds, status: result.status });
    if (folder) writeFileSync(path.join(dir, 'DONE'), 'Read report.md.');
    console.log('\n' + result.status + '\n' + stripVTControlCharacters(result.draft.hypothesis) + '\n\nReport: ' + file);
  } catch (error) {
    emit({ kind: 'failed', error: error.message });
    if (folder) writeFileSync(path.join(dir, 'DONE'), 'Session stopped. See transcript.jsonl.');
    throw new Error(error.message + '\nPartial transcript: ' + log);
  } finally {
    process.off('SIGINT', cancel);
    process.off('SIGTERM', cancel);
  }
}
main().catch(error => { console.error(error.message); process.exitCode = 1; });
