#!/usr/bin/env node
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs, stripVTControlCharacters } from 'node:util';
import { capture, codexSettings, liveClient, locate, names, ping, waitUntilReady } from './lib/clis.mjs';
import { MAX_ROUNDS, debate } from './lib/debate.mjs';
import { demoClient, demoTopic } from './lib/demo.mjs';
import { Stopped, classify, describe, firstLine, kindOf, readable } from './lib/errors.mjs';
import { folderClient } from './lib/folder.mjs';
import { render } from './lib/report.mjs';
import { formatUsage, lastTerminal, latestRun, lockOwner, lockRun, readEvents, recordedTurns, repairTail, summarize, transcriptPath, usageByAgent } from './lib/transcript.mjs';

const version = JSON.parse(readFileSync(new URL('./package.json', import.meta.url), 'utf8')).version;
const TRANSCRIPT_VERSION = 2;
const quote = text => /[\s"'&|<>^]/.test(text) ? '"' + text + '"' : text;
// How the user started this program, so printed commands can be pasted back.
const self = (() => {
  if (process.env.npm_command === 'exec') return 'npx github:KumarPriyam123/harness';
  const script = process.argv[1] ?? '';
  if (path.basename(script) !== 'harness.mjs') return 'research-harness';
  const relative = path.relative(process.cwd(), script);
  return 'node ' + quote(relative.startsWith('..') || path.isAbsolute(relative) ? script : relative);
})();

const help = [
  'Research harness ' + version + ': Claude Code, Gemini (Gemini CLI or Antigravity CLI) and Codex CLI research one question together.', '',
  '  research-harness doctor [--agents claude,gemini,codex] [--no-call]',
  '  research-harness demo',
  '  research-harness run "question" [--agents claude,gemini,codex] [--rounds 3] [--join NAME]',
  '  research-harness run --question-file question.txt [...]',
  '  research-harness folder "question" [--rounds 3]',
  '  research-harness status [run dir] [--follow]',
  '  research-harness resume <run dir> [--rounds N] [--wait HOURS]',
  '  research-harness report <run dir>',
  '', 'doctor makes a one-line request to each CLI to check sign-in, policy and quota (--no-call checks versions only).',
  'Options: --timeout 600 (seconds per CLI call), --out runs (output directory), --join NAME (that participant',
  'answers through files in the run directory instead of a CLI call; see JOIN.md there). Choose two or three agents.',
  'Round limits range from 1 to 8. resume --wait HOURS re-checks unavailable CLIs every 15 minutes before resuming.',
  '', 'Exit codes: 0 report written (read its Outcome line), 2 stopped early (report written; resume can continue it),',
  '130 interrupted, 1 usage or setup error. Run it with node harness.mjs from a clone, or with npx github:KumarPriyam123/harness.',
].join('\n');

function number(input, label, min, max) {
  const n = Number(input);
  if (!Number.isSafeInteger(n) || n < min || n > max) throw new Error(label + ' must be an integer from ' + min + ' to ' + max + '.');
  return n;
}
function agentList(text, min = 2) {
  const agents = text.split(',').map(s => s.trim()).filter(Boolean);
  if (agents.length < min || agents.length > names.length || new Set(agents).size !== agents.length || !agents.every(a => names.includes(a))) {
    throw new Error('Choose ' + (min === 1 ? 'one to three' : 'two or three') + ' distinct agents from ' + names.join(', ') + '.');
  }
  return agents;
}
function writeAtomic(file, text) {
  const temp = file + '.' + process.pid + '.tmp';
  writeFileSync(temp, text);
  renameSync(temp, file);
}
// The one command that continues a run, or nothing when there is nothing left to continue.
function nextStep(dir, { demo, outcome, maxRounds }) {
  if (demo || outcome === 'accepted') return undefined;
  const command = self + ' resume ' + quote(dir);
  if (outcome !== 'round-limit') return command;
  return maxRounds < MAX_ROUNDS ? command + ' --rounds ' + (maxRounds + 1) : undefined;
}
// Ctrl+C cancels the CLI calls this command started (they run in their own process group on macOS and Linux).
function interruptible() {
  const controller = new AbortController();
  const cancel = () => controller.abort();
  process.once('SIGINT', cancel);
  process.once('SIGTERM', cancel);
  return { signal: controller.signal, done: () => { process.off('SIGINT', cancel); process.off('SIGTERM', cancel); } };
}
function clip(text, max = 160) {
  const line = stripVTControlCharacters(String(text ?? '')).replace(/\s+/g, ' ').trim();
  return line.length > max ? line.slice(0, max - 1) + '…' : line;
}

// One line per transcript event on the console.
function show(event) {
  const { kind } = event;
  if (kind === 'question' || kind === 'answer') console.log('  ' + event.from + ' -> ' + event.to + '  ' + stripVTControlCharacters(event.question || event.answer));
  else if (kind === 'review') console.log('  ' + event.from + ' voted ' + event.verdict);
  else if (kind === 'position') console.log('  ' + event.from + ' reported a position and ' + event.evidence.length + ' source(s).');
  else if (kind === 'draft') console.log('  ' + event.from + ' wrote a draft with ' + event.findings.length + ' cited finding(s).');
  else if (kind === 'turn_failed') console.error('  ' + event.from + ' failed during ' + event.phase + '. ' + firstLine(event.error));
  else if (kind === 'participant_dropped') {
    console.error('  ' + event.from + ' left the panel: it ' + describe(event.reasonKind) + '. Continuing with ' + event.remaining.join(', ') + '.');
  } else if (kind === 'call' && !event.ok && event.attempt < 3 && event.errorKind === 'format') {
    console.error('  ' + event.from + "'s " + (event.phase === 'reply' ? 'reply' : event.phase + ' reply') + ' was rejected (' + clip(event.error, 200) + '). Asking again.');
  } else if (kind === 'call' && !event.ok && event.errorKind === 'transient') {
    console.error('  ' + event.from + ' hit a network or server error (' + clip(event.error, 200) + ').');
  }
}
function progress(phase, round, { live, replayed }) {
  const label = round === 0 ? 'Independent research' : 'Round ' + round + ' | ' + phase;
  const note = !live.length ? ' (from transcript)' : replayed.length ? ' (' + replayed.join(', ') + ' from transcript)' : '';
  console.log('\n' + label + note);
}

// Runs (or continues) the debate in `dir`, writes report.md, and returns the exit code.
async function execute({ dir, start, launch, commands, replay, events = [] }) {
  const { mode, topic, agents } = start;
  const demo = mode === 'demo';
  const joined = start.joined ?? (mode === 'folder' ? agents : []);
  const log = transcriptPath(dir);
  const file = path.join(dir, 'report.md');
  const { signal, done } = interruptible();
  const emit = message => {
    const event = { time: new Date().toISOString(), ...message };
    appendFileSync(log, JSON.stringify(event) + '\n');
    events.push(event);
    show(event);
  };
  mkdirSync(path.join(dir, 'work'), { recursive: true });
  console.log((demo ? 'Scripted offline demo' : launch.kind === 'resume' ? 'Resumed research' : 'Live research') + ' | ' + dir);
  emit({ ...launch, pid: process.pid });
  const resume = nextStep(dir, { demo });
  let ask = demoClient;
  if (!demo) {
    const live = Object.keys(commands).length ? liveClient(commands, {
      cwd: path.join(dir, 'work'), timeout: launch.timeout * 1000, signal, schemaDir: path.join(dir, 'schemas'),
    }) : undefined;
    const files = joined.length ? folderClient(dir, joined, signal) : undefined;
    if (files) {
      rmSync(path.join(dir, 'DONE'), { force: true });
      console.log('Open this session directory in each joining app: ' + dir);
      for (const agent of joined) console.log(agent + ': Read JOIN.md and participate as ' + agent + ' until DONE.');
    }
    ask = (agent, turn) => (joined.includes(agent) ? files(agent, turn) : live(agent, turn));
  }
  try {
    const result = await debate({ topic, agents, rounds: launch.maxRounds, ask, emit, replay, signal, progress });
    writeAtomic(file, render(result, { demo, resume: nextStep(dir, { demo, outcome: result.outcome, maxRounds: launch.maxRounds }), usage: formatUsage(usageByAgent(events)) }));
    emit({ kind: 'finish', outcome: result.outcome, rounds: result.rounds, status: result.status });
    if (joined.length) writeFileSync(path.join(dir, 'DONE'), 'Read report.md.');
    console.log('\n' + result.status + '\n' + clip(stripVTControlCharacters(result.reviewed?.draft.hypothesis ?? ''), 1200) + '\n\nReport: ' + file);
    return 0;
  } catch (error) {
    if (!(error instanceof Stopped)) {
      emit({ kind: 'failed', error: error.message, resumable: false });
      throw new Error(error.message + '\nTranscript: ' + log);
    }
    const stop = { kind: error.kind, phase: error.phase, round: error.round, agent: error.agent, message: error.detail };
    emit({ kind: 'failed', error: error.message, errorKind: error.kind, phase: error.phase, round: error.round, agent: error.agent, resumable: !demo });
    writeAtomic(file, render(error.partial, { demo, stop, resume, usage: formatUsage(usageByAgent(events)) }));
    if (joined.length) writeFileSync(path.join(dir, 'DONE'), 'Session stopped. Read report.md.');
    console.error('\nStopped: ' + firstLine(error.message) + '\nReport with everything so far: ' + file + (resume ? '\nContinue later with: ' + resume : ''));
    return error.kind === 'interrupted' ? 130 : 2;
  } finally {
    done();
  }
}

async function start(command, words, values) {
  const demo = command === 'demo';
  const folder = command === 'folder';
  const agents = agentList(values.agents ?? names.join(','));
  if (demo && (words.length || values['question-file'] || values.join)) throw new Error('The demo uses a fixed example. Use run for your own question.');
  if (words.length && values['question-file']) throw new Error('Give the question either as text or with --question-file, not both.');
  const text = demo ? demoTopic : values['question-file'] ? readFileSync(values['question-file'], 'utf8').replace(/^﻿/, '') : words.join(' ');
  const topic = text.trim();
  if (!topic || topic.length > 8000) throw new Error('Supply a research question of 1 to 8,000 characters.');
  const rounds = number(values.rounds ?? '3', '--rounds', 1, MAX_ROUNDS);
  const timeout = number(values.timeout ?? '600', '--timeout', 1, 3600);
  const joined = folder ? agents : values.join ? agentList(values.join, 1) : [];
  if (!joined.every(agent => agents.includes(agent))) throw new Error('--join must name participants that are also in --agents.');
  const commands = demo ? {} : Object.fromEntries(agents.filter(a => !joined.includes(a)).map(a => [a, locate(a)]));
  const base = path.resolve(values.out);
  mkdirSync(base, { recursive: true });
  const dir = mkdtempSync(path.join(base, (demo ? 'demo-' : 'research-') + new Date().toISOString().replace(/[:.]/g, '-') + '-'));
  const mode = demo ? 'demo' : folder ? 'folder' : joined.length ? 'mixed' : 'live';
  const codex = commands.codex ? codexSettings() : undefined;
  const launch = { kind: 'start', version: TRANSCRIPT_VERSION, harness: version, mode, topic, agents, joined, maxRounds: rounds, timeout,
    ...(codex ? { codex: { isolatedConfig: codex.isolated, model: codex.model ?? 'default', effort: codex.effort ?? 'default' } } : {}),
    ...(commands.gemini?.cli ? { gemini: { cli: commands.gemini.cli, model: process.env.HARNESS_GEMINI_MODEL || 'default', effort: process.env.HARNESS_GEMINI_EFFORT || 'default' } } : {}) };
  const unlock = lockRun(dir, 'run');
  try {
    return await execute({ dir, start: launch, launch, commands });
  } finally {
    unlock();
  }
}

async function resume(words, values) {
  if (!words[0]) throw new Error('Name the run directory to resume.');
  if (values.agents || values.join) throw new Error('A resumed run keeps its participants.');
  const dir = path.resolve(words[0]);
  readEvents(dir); // a missing or unreadable transcript is reported before anything else
  // The lock is held from here to the end, through --wait, so a second resume cannot run the same turns.
  const unlock = lockRun(dir, 'resume');
  try {
    const repaired = repairTail(dir);
    if (repaired) console.error('transcript.jsonl: ' + repaired + ' (left by a process that stopped while writing).');
    const events = readEvents(dir);
    const summary = summarize(events);
    const start = events.find(e => e.kind === 'start');
    if (summary.state === 'running') throw new Error('This run is still running (process ' + summary.pid + '). Follow it with status --follow.');
    if (summary.state === 'failed') throw new Error('This run ended with an error that resume cannot fix: ' + firstLine(summary.status, 300));
    if (start.mode === 'demo') throw new Error('The demo cannot be resumed. Run it again.');
    if (summary.outcome === 'accepted') throw new Error('The panel already accepted this run. Start a new run for a new question.');
    if (summary.outcome === 'round-limit' && summary.maxRounds >= MAX_ROUNDS) {
      throw new Error('This run used the maximum of ' + MAX_ROUNDS + ' rounds. Start a new run, perhaps with a narrower question.');
    }
    const rounds = values.rounds ? number(values.rounds, '--rounds', summary.maxRounds, MAX_ROUNDS) : summary.maxRounds;
    if (summary.outcome === 'round-limit' && rounds === summary.maxRounds) {
      throw new Error('This run used all ' + rounds + ' round(s). Pass --rounds ' + (rounds + 1) + ' (at most ' + MAX_ROUNDS + ') to continue the debate.');
    }
    const previous = events.findLast(e => e.kind === 'start' || e.kind === 'resume');
    const timeout = number(values.timeout ?? String(previous.timeout ?? 600), '--timeout', 1, 3600);
    const replay = recordedTurns(events);
    const joined = start.joined ?? (start.mode === 'folder' ? start.agents : []);
    const left = new Set([...replay.drops.keys()].map(key => key.split('/')[2]));
    const commands = Object.fromEntries(start.agents.filter(a => !joined.includes(a) && !left.has(a)).map(a => [a, locate(a)]));
    if (values.wait) await waitFor(Object.keys(commands), values.wait);
    return await execute({ dir, start, launch: { kind: 'resume', harness: version, maxRounds: rounds, timeout }, commands, replay, events });
  } finally {
    unlock();
  }
}

async function waitFor(agents, text) {
  const hours = Number(text);
  if (!(hours > 0 && hours <= 48)) throw new Error('--wait must be a number of hours from 0 to 48.');
  if (!agents.length) return;
  const commands = Object.fromEntries(agents.map(agent => [agent, locate(agent)]));
  const work = mkdtempSync(path.join(os.tmpdir(), 'harness-wait-'));
  const { signal, done } = interruptible();
  try {
    const probe = liveClient(commands, { cwd: work, timeout: 180_000, signal });
    console.log('Waiting up to ' + hours + ' hour(s) until ' + agents.join(', ') + ' can answer (one short request every 15 minutes).');
    await waitUntilReady(agents, agent => ping(probe, agent), { hours, signal });
  } catch (error) {
    if (signal.aborted) throw Object.assign(new Error('Interrupted while waiting. Nothing was run.'), { exitCode: 130 });
    throw error;
  } finally {
    done();
    rmSync(work, { recursive: true, force: true });
  }
}

async function rebuild(words) {
  if (!words[0]) throw new Error('Name the run directory.');
  const dir = path.resolve(words[0]);
  readEvents(dir);
  const unlock = lockRun(dir, 'report');
  try {
    const events = readEvents(dir);
    const summary = summarize(events);
    if (summary.state === 'running') throw new Error('This run is still running; it writes report.md when it ends.');
    const start = events.find(e => e.kind === 'start');
    const demo = start.mode === 'demo';
    const usage = formatUsage(usageByAgent(events));
    const unrecorded = async () => { throw Object.assign(new Error('This turn is not in the transcript.'), { kind: 'unrecorded' }); };
    let text;
    try {
      const result = await debate({ topic: start.topic, agents: start.agents, rounds: summary.maxRounds, ask: unrecorded, replay: recordedTurns(events) });
      text = render(result, { demo, usage, resume: nextStep(dir, { demo, outcome: result.outcome, maxRounds: summary.maxRounds }) });
    } catch (error) {
      if (!(error instanceof Stopped)) throw error;
      // Only the latest launch counts: a run that ended provisionally and then stopped on resume reports the stop.
      const { finish, failed, turn } = lastTerminal(events);
      const resume = nextStep(dir, { demo });
      if (finish && /^Provisional \(/.test(finish.status ?? '')) {
        const message = finish.status.replace(/^Provisional \(round \d+ draft failed: /, '').replace(/\)$/, '');
        text = render({ ...error.partial, outcome: 'draft-failed', failure: { round: error.round, message } }, { demo, usage, resume });
      } else {
        const message = readable(turn?.error ?? failed?.error ?? 'The run ended before this turn.');
        const stop = { kind: failed?.errorKind ?? turn?.errorKind ?? classify(message), phase: failed?.phase ?? turn?.phase ?? error.phase,
          round: failed?.round ?? turn?.round ?? error.round, agent: failed?.agent ?? turn?.from, message };
        text = render(error.partial, { demo, stop, resume, usage });
      }
    }
    const file = path.join(dir, 'report.md');
    writeAtomic(file, text);
    console.log('Wrote ' + file);
  } finally {
    unlock();
  }
}

function statusLines(dir, summary) {
  const lines = ['Run       ' + dir, 'Question  ' + clip(summary.topic),
    'Panel     ' + summary.agents.join(', ') + ' (' + summary.mode + ', up to ' + summary.maxRounds + ' rounds)'];
  const where = summary.stage ? 'round ' + summary.stage.round + ', ' + summary.stage.phase + ' (' + summary.stage.participants.join(', ') + ')' : 'starting';
  const next = nextStep(dir, { demo: summary.mode === 'demo', outcome: summary.outcome, maxRounds: summary.maxRounds });
  const resumeHint = next ? ' Continue with: ' + next : summary.outcome === 'round-limit' ? ' The run used the maximum of ' + MAX_ROUNDS + ' rounds.' : '';
  const sentence = text => clip(text, 300).replace(/[.\s]*$/, '.');
  const owner = lockOwner(dir);
  if (summary.state === 'running') lines.push('State     running (process ' + summary.pid + '): ' + where);
  else if (owner?.purpose === 'resume') lines.push('State     resuming: process ' + owner.pid + ' holds this run (it may be waiting for the CLIs with --wait).');
  else if (owner) lines.push('State     busy: process ' + owner.pid + ' is running ' + (owner.purpose ?? 'a command') + ' on this run.');
  else if (summary.state === 'finished') lines.push('State     finished: ' + sentence(summary.status) + resumeHint);
  else if (summary.state === 'stopped') lines.push('State     stopped: ' + sentence(summary.status) + resumeHint);
  else if (summary.state === 'dead') lines.push('State     ended without a final event during ' + where + '.' + resumeHint);
  else lines.push('State     failed: ' + sentence(summary.status));
  for (const d of summary.dropped) lines.push('Left      ' + d.from + ' in round ' + d.round + ' (' + d.phase + '): it ' + describe(d.reasonKind));
  const usage = formatUsage(summary.usage);
  if (usage) lines.push('Calls     ' + usage);
  const report = path.join(dir, 'report.md');
  lines.push('Report    ' + (existsSync(report) ? report : 'not written yet'));
  return lines;
}

async function status(words, values) {
  const dir = words[0] ? path.resolve(words[0]) : latestRun(path.resolve(values.out));
  let events = readEvents(dir);
  let summary = summarize(events);
  console.log(statusLines(dir, summary).join('\n'));
  if (!values.follow) return;
  let seen = events.length;
  // A resume that is still waiting for its CLIs holds the lock before it writes anything: keep following it.
  while (summary.state === 'running' || lockOwner(dir)) {
    await delay(2000);
    events = readEvents(dir);
    for (const event of events.slice(seen)) show(event);
    seen = events.length;
    summary = summarize(events);
  }
  console.log('\n' + statusLines(dir, summary).slice(3).join('\n'));
}

async function doctor(values) {
  const agents = values.agents ? agentList(values.agents, 1) : names;
  const call = !values['no-call'];
  const timeout = number(values.timeout ?? '180', '--timeout', 1, 3600) * 1000;
  const major = Number(process.versions.node.split('.')[0]);
  console.log('node     ' + process.version + (major < 22 ? '  Node.js 22 or later is required.' : ''));
  const work = mkdtempSync(path.join(os.tmpdir(), 'harness-doctor-'));
  const { signal, done } = interruptible();
  try {
    const rows = await Promise.all(agents.map(async agent => {
      let command;
      try {
        command = locate(agent);
      } catch (error) {
        return { agent, state: 'missing', detail: error.message };
      }
      let found;
      try {
        found = firstLine(await capture(command, ['--version'], '', { timeout: 30_000, signal }), 80);
        if (command.cli && !found.toLowerCase().includes(command.cli)) found = command.cli + ' ' + found; // say which CLI serves the seat
      } catch (error) {
        return { agent, state: 'broken', detail: firstLine(error.message, 300) };
      }
      if (!call) return { agent, state: 'found', detail: found };
      try {
        const { text, seconds } = await ping(liveClient({ [agent]: command }, { cwd: work, timeout, signal }), agent);
        return { agent, state: 'ready', detail: found + '; answered in ' + Math.round(seconds) + ' s' + (/^OK\b/i.test(text) ? '' : ' (reply: ' + clip(text, 60) + ')') };
      } catch (error) {
        const kind = kindOf(error);
        const state = { auth: 'blocked', config: 'blocked', quota: 'limited', timeout: 'slow' }[kind] ?? 'error';
        return { agent, state, detail: found + '; it ' + describe(kind) + ': ' + firstLine(error.message, 300) };
      }
    }));
    if (signal.aborted) {
      console.error('Interrupted.');
      process.exitCode = 130;
      return;
    }
    for (const row of rows) console.log(row.agent.padEnd(9) + row.state.padEnd(9) + row.detail);
    const ready = rows.filter(r => r.state === 'ready' || r.state === 'found').map(r => r.agent);
    console.log('');
    if (!call) console.log('Versions only: sign-in, policy and quota were not checked (run doctor without --no-call).');
    if (ready.length >= Math.min(2, agents.length)) {
      if (ready.length >= 2) console.log('Ready for a run with --agents ' + ready.join(','));
    } else {
      console.log('A run needs two ready participants; ' + (ready.length ? 'only ' + ready[0] + ' is' : 'none is') + ' ready. ' +
        'An app you already have open can take part instead with --join NAME (see README).');
      process.exitCode = 1;
    }
  } finally {
    done();
    rmSync(work, { recursive: true, force: true });
  }
}

async function main() {
  const { positionals, values } = parseArgs({ allowPositionals: true, options: {
    agents: { type: 'string' }, rounds: { type: 'string' }, timeout: { type: 'string' }, out: { type: 'string', default: 'runs' },
    join: { type: 'string' }, 'question-file': { type: 'string' }, wait: { type: 'string' }, follow: { type: 'boolean' },
    'no-call': { type: 'boolean' }, help: { type: 'boolean', short: 'h' }, version: { type: 'boolean', short: 'v' },
  } });
  const [command, ...words] = positionals;
  if (values.version) return console.log(version);
  if (!command || values.help || command === 'help') return console.log(help);
  if (command === 'doctor') return doctor(values);
  if (command === 'status') return status(words, values);
  if (command === 'report') return rebuild(words);
  if (command === 'resume') process.exitCode = await resume(words, values);
  else if (['demo', 'run', 'folder'].includes(command)) process.exitCode = await start(command, words, values);
  else throw new Error('Unknown command "' + command + '".\n\n' + help);
}
main().catch(error => { console.error(error.message); process.exitCode = error.exitCode ?? 1; });
