// Read a run's transcript.jsonl back: to resume a stopped run, rebuild its report, or show its status.
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { readable } from './errors.mjs';

export function transcriptPath(dir) {
  return path.join(dir, 'transcript.jsonl');
}

// A line still being written (no trailing newline yet) is skipped. A broken line elsewhere is an error.
export function readEvents(dir) {
  const file = transcriptPath(dir);
  if (!existsSync(file)) throw new Error('No transcript.jsonl in ' + dir);
  const text = readFileSync(file, 'utf8');
  const lines = text.split('\n');
  const complete = text.endsWith('\n') ? lines.slice(0, -1) : lines.slice(0, -1);
  return complete.filter(line => line.trim()).map((line, i) => {
    try {
      return JSON.parse(line);
    } catch {
      throw new Error('transcript.jsonl line ' + (i + 1) + ' is not valid JSON.');
    }
  });
}

// The newest run directory under `base` that has a transcript.
export function latestRun(base) {
  const runs = existsSync(base) ? readdirSync(base, { withFileTypes: true })
    .filter(entry => entry.isDirectory() && existsSync(transcriptPath(path.join(base, entry.name))))
    .map(entry => path.join(base, entry.name)) : [];
  if (!runs.length) throw new Error('No runs found in ' + base);
  return runs.sort((a, b) => statSync(transcriptPath(b)).mtimeMs - statSync(transcriptPath(a)).mtimeMs)[0];
}

// Every completed turn in the transcript, keyed "phase/round/agent", with the parsed reply it produced and the
// index of its first event. Works for transcripts written before this function existed: each turn's reply is
// rebuilt from the events the debate emitted when it accepted that reply.
export function recordedTurns(events) {
  const turns = new Map();
  const drops = new Map();
  const questions = new Map();
  const answers = new Map();
  const add = (key, index, value) => { if (!turns.has(key)) turns.set(key, { index, value }); };
  // A turn's questions (or answers) are written one after another in a single step. A block cut short by a crash
  // is followed by other events, so a later block for the same turn replaces it instead of adding to it.
  function collect(blocks, key, index, item) {
    const block = blocks.get(key);
    if (block && block.last === index - 1) {
      block.list.push(item);
      block.last = index;
    } else blocks.set(key, { index, last: index, list: [item] });
  }
  events.forEach((event, index) => {
    const { kind, round, from } = event;
    if (kind === 'question') {
      collect(questions, round + '/' + from, index, { to: event.to, question: event.question });
    } else if (kind === 'answer') {
      collect(answers, round + '/' + from, index, { questionId: event.replyTo, answer: event.answer });
    } else if (kind === 'position') {
      const value = { position: event.position, uncertainty: event.uncertainty, evidence: event.evidence ?? [], sources: event.sources };
      if (round === 0) add('research/0/' + from, index, value);
      else {
        // The answers belong to this reply only if they were written immediately before its position.
        const block = answers.get(round + '/' + from);
        const replies = block?.last === index - 1 ? block : undefined;
        add('reply/' + round + '/' + from, replies?.index ?? index, { ...value, answers: replies?.list ?? [] });
      }
    } else if (kind === 'draft') {
      add('draft/' + round + '/' + from, index,
        { hypothesis: event.hypothesis, findings: event.findings, dissent: event.dissent, test: event.test });
    } else if (kind === 'review') {
      add('review/' + round + '/' + from, index, { verdict: event.verdict, reason: event.reason, nextQuestion: event.nextQuestion ?? '' });
    } else if (kind === 'participant_dropped') {
      drops.set(event.phase + '/' + round + '/' + from, { kind: event.reasonKind, message: event.error });
    }
  });
  for (const [key, { index, list }] of questions) {
    const [round, from] = key.split('/');
    add('question/' + round + '/' + from, index, { questions: list });
  }
  return { turns, drops };
}

// Calls and token usage per participant, from the "call" events.
export function usageByAgent(events) {
  const totals = {};
  for (const event of events) {
    if (event.kind !== 'call') continue;
    const t = totals[event.from] ??= { calls: 0, failed: 0, seconds: 0, input: 0, cached: 0, output: 0 };
    t.calls++;
    if (!event.ok) t.failed++;
    t.seconds += event.seconds ?? 0;
    for (const field of ['input', 'cached', 'output']) t[field] += event.usage?.[field] ?? 0;
  }
  return totals;
}

const count = n => n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? Math.round(n / 1e3) + 'k' : String(n);
export function formatUsage(totals) {
  return Object.entries(totals).map(([agent, t]) => agent + ' ' + t.calls + ' call(s)' + (t.failed ? ', ' + t.failed + ' failed' : '') +
    ', ' + Math.round(t.seconds / 60) + ' min' + (t.input || t.output ? ', tokens in ' + count(t.input) +
    (t.cached ? ' (' + count(t.cached) + ' cached)' : '') + ' out ' + count(t.output) : '')).join('; ');
}

function alive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error.code === 'EPERM';
  }
}

// Older transcripts recorded only the status text of a finished run.
function outcomeOf(status = '') {
  if (status === 'Panel accepted') return 'accepted';
  if (status === 'Provisional at round limit') return 'round-limit';
  if (status.startsWith('Provisional (')) return 'draft-failed';
}

// What a person or an agent needs to know about a run at a glance.
export function summarize(events) {
  const start = events.find(e => e.kind === 'start');
  if (!start) throw new Error('The transcript has no start event.');
  const launches = events.filter(e => e.kind === 'start' || e.kind === 'resume');
  const pid = launches.at(-1).pid;
  const end = events.findLast(e => ['finish', 'failed', 'start', 'resume'].includes(e.kind));
  const finished = end.kind === 'finish' ? end : undefined;
  const failed = end.kind === 'failed' ? end : undefined;
  const stage = events.findLast(e => e.kind === 'stage');
  let state;
  if (finished) state = 'finished';
  else if (failed) state = failed.resumable === false ? 'failed' : 'stopped';
  else state = pid && alive(pid) ? 'running' : 'dead';
  return {
    mode: start.mode, topic: start.topic, agents: start.agents, maxRounds: launches.at(-1).maxRounds ?? start.maxRounds,
    state, pid, outcome: finished && (finished.outcome ?? outcomeOf(finished.status)), status: finished?.status ?? readable(failed?.error), stage,
    dropped: events.filter(e => e.kind === 'participant_dropped'),
    lastEvent: events.at(-1), usage: usageByAgent(events),
  };
}
