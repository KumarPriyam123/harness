import assert from 'node:assert/strict';
import test from 'node:test';
import { debate, parseTurn } from '../lib/debate.mjs';
import { demoClient, demoTopic } from '../lib/demo.mjs';
import { CliError, Stopped } from '../lib/errors.mjs';
import { recordedTurns } from '../lib/transcript.mjs';

const three = ['claude', 'gemini', 'codex'];
function recorder() {
  const events = [];
  return { events, emit: message => events.push({ time: new Date().toISOString(), ...message }) };
}
const quota = () => new CliError("CLI exited 1. You've hit your usage limit. Try again at 4:56 AM.");
const blocked = () => new CliError('CLI exited 1. Your organization has disabled Claude subscription access for Claude Code (403 oauth_not_allowed_for_organization)');

function failSecondDraft(cancel) {
  const controller = new AbortController();
  return debate({
    topic: demoTopic, agents: ['gemini', 'codex'], rounds: 2, signal: controller.signal,
    async ask(agent, turn) {
      if (turn.phase === 'draft' && turn.context.round === 2) {
        if (cancel) controller.abort();
        throw new Error(cancel ? 'Run interrupted.' : 'CLI timed out.');
      }
      return demoClient(agent, turn);
    },
  });
}

test('interrupting a later draft stops the session', async () => {
  await assert.rejects(failSecondDraft(true), /Run interrupted/);
});

test('an ordinary draft failure preserves the last reviewed round', async () => {
  const result = await failSecondDraft(false);
  assert.equal(result.rounds, 1);
  assert.equal(result.outcome, 'draft-failed');
  assert.match(result.status, /^Provisional .*CLI timed out/);
  assert.ok(result.reviews.some(review => review.verdict === 'revise'));
});

test('a blocked participant is left out and the other two finish the debate', async () => {
  const { events, emit } = recorder();
  const result = await debate({ topic: demoTopic, agents: three, rounds: 3, emit, async ask(agent, turn) {
    if (agent === 'claude') throw blocked();
    return demoClient(agent, turn);
  } });
  assert.equal(result.outcome, 'accepted');
  assert.deepEqual(result.active, ['gemini', 'codex']);
  assert.deepEqual(result.dropped.map(d => [d.agent, d.kind, d.phase]), [['claude', 'auth', 'research']]);
  const dropped = events.find(e => e.kind === 'participant_dropped');
  assert.deepEqual(dropped.remaining, ['gemini', 'codex']);
  // Nobody asks the departed participant anything after it left.
  assert.equal(events.filter(e => e.kind === 'question' && e.to === 'claude').length, 0);
  assert.equal(events.filter(e => e.kind === 'call' && e.from === 'claude').length, 1);
});

test('when too few participants remain, the stage cancels the other calls and stops at once', async () => {
  let cancelled = false;
  const started = Date.now();
  const run = debate({ topic: demoTopic, agents: ['claude', 'codex'], rounds: 2, async ask(agent, turn) {
    if (agent === 'claude') throw blocked();
    // codex would research for minutes; it must be cancelled as soon as claude is known to be unavailable.
    await new Promise((resolve, reject) => turn.signal.addEventListener('abort', () => {
      cancelled = true;
      reject(new Error('Run interrupted.'));
    }));
  } });
  await assert.rejects(run, error => error instanceof Stopped && error.kind === 'auth' && error.agent === 'claude' &&
    error.phase === 'research' && /organization has disabled/.test(error.message));
  assert.ok(cancelled);
  assert.ok(Date.now() - started < 5000);
});

test('a usage limit mid-run stops with everything produced so far', async () => {
  const { events, emit } = recorder();
  // In the demo, gemini asks for a revision in round 1, so the pair goes on to round 2.
  const run = debate({ topic: demoTopic, agents: ['gemini', 'codex'], rounds: 3, emit, async ask(agent, turn) {
    if (agent === 'codex' && turn.phase === 'reply' && turn.context.round === 2) throw quota();
    return demoClient(agent, turn);
  } });
  const error = await run.then(() => assert.fail('expected a stop'), e => e);
  assert.ok(error instanceof Stopped);
  assert.equal(error.kind, 'quota');
  assert.equal(error.agent, 'codex');
  assert.equal(error.round, 2);
  assert.equal(error.partial.reviewed.round, 1);
  assert.ok(error.partial.reviewed.draft.findings.length > 0);
  assert.ok(error.partial.sources.length > 0);
  assert.equal(events.filter(e => e.kind === 'turn_failed' && e.errorKind === 'quota').length, 1);
});

test('when the chair leaves during its draft, the next participant drafts', async () => {
  const { events, emit } = recorder();
  const result = await debate({ topic: demoTopic, agents: three, rounds: 3, emit, async ask(agent, turn) {
    if (agent === 'codex' && turn.phase === 'draft') throw quota();
    return demoClient(agent, turn);
  } });
  assert.equal(result.outcome, 'accepted');
  assert.equal(events.find(e => e.kind === 'draft' && e.round === 1).from, 'claude');
  assert.equal(result.reviewed.by, 'gemini');
  assert.deepEqual(result.active, ['claude', 'gemini']);
});

test('a rejected reply is retried with the validation error shown to the model', async () => {
  const { events, emit } = recorder();
  const prompts = [];
  const result = await debate({ topic: demoTopic, agents: ['gemini', 'codex'], rounds: 3, emit, async ask(agent, turn) {
    if (turn.phase === 'draft' && turn.context.round === 1) {
      prompts.push(turn.prompt);
      if (prompts.length === 1) return '{"hypothesis": "too thin"}';
    }
    return demoClient(agent, turn);
  } });
  assert.equal(result.outcome, 'accepted');
  assert.equal(prompts.length, 2);
  assert.match(prompts[1], /Your previous reply was rejected: findings must be a list/);
  assert.match(prompts[0], /Limits: every text field at most 6,000 characters/);
  const attempts = events.filter(e => e.kind === 'call' && e.phase === 'draft' && e.round === 1);
  assert.deepEqual(attempts.map(e => [e.attempt, e.ok, e.errorKind]), [[1, false, 'format'], [2, true, undefined]]);
});

test('a transient server error is retried once after a pause', async () => {
  let failures = 0;
  const result = await debate({ topic: demoTopic, agents: ['gemini', 'codex'], rounds: 3, retryDelay: 0, async ask(agent, turn) {
    if (agent === 'gemini' && turn.phase === 'research' && failures++ === 0) throw new CliError('CLI exited 1. 503 Service Unavailable');
    return demoClient(agent, turn);
  } });
  assert.equal(result.outcome, 'accepted');
  assert.equal(failures, 2);
});

test('a failed review keeps the newer draft separate from the last reviewed one', async () => {
  const run = debate({ topic: demoTopic, agents: ['gemini', 'codex'], rounds: 3, async ask(agent, turn) {
    if (agent === 'gemini' && turn.phase === 'review' && turn.context.round === 2) throw new Error('CLI timed out after 600 seconds.');
    return demoClient(agent, turn);
  } });
  const error = await run.then(() => assert.fail('expected a stop'), e => e);
  assert.equal(error.kind, 'timeout');
  assert.equal(error.partial.reviewed.round, 1);
  assert.equal(error.partial.draftRound, 2);
  assert.equal(error.partial.reviewsRound, 2);
  assert.deepEqual(error.partial.reviews.map(r => r.from), ['codex']);
});

test('the round limit ends the run without claiming agreement', async () => {
  const result = await debate({ topic: demoTopic, agents: three, rounds: 1, ask: demoClient });
  assert.equal(result.outcome, 'round-limit');
  assert.deepEqual(result.reviewed.reviews.filter(r => r.verdict === 'revise').map(r => r.from), ['gemini']);
});

async function fullRun(agents, rounds) {
  const { events, emit } = recorder();
  const result = await debate({ topic: demoTopic, agents, rounds, emit, ask: demoClient });
  return { events, result };
}
function counting() {
  const calls = [];
  return { calls, ask: async (agent, turn) => { calls.push(turn.phase + '/' + turn.context.round + '/' + agent); return demoClient(agent, turn); } };
}

test('resuming from any point in the transcript asks only for the missing turns and reaches the same result', async () => {
  const { events, result } = await fullRun(three, 3);
  const turnEvents = ['position', 'question', 'answer', 'draft', 'review'];
  const cuts = events.map((e, i) => i).filter(i => turnEvents.includes(events[i].kind));
  for (const cut of cuts) {
    const kept = events.slice(0, cut);
    const { calls, ask } = counting();
    const more = recorder();
    const resumed = await debate({ topic: demoTopic, agents: three, rounds: 3, ask, emit: more.emit, replay: recordedTurns(kept) });
    assert.equal(resumed.outcome, result.outcome);
    assert.deepEqual(resumed.sources, result.sources);
    assert.deepEqual(resumed.reviewed.draft, result.reviewed.draft);
    // A turn cut short in the middle (some of its questions written) is incomplete and is asked again.
    const full = recordedTurns(events).turns;
    const recorded = new Set([...recordedTurns(kept).turns].filter(([key, turn]) => JSON.stringify(turn.value) === JSON.stringify(full.get(key).value)).map(([key]) => key));
    assert.ok(calls.every(call => !recorded.has(call)), 'cut ' + cut + ' asked again for a recorded turn');
    // Replayed turns are not written to the transcript a second time.
    const phaseOf = e => e.kind === 'position' ? (e.round === 0 ? 'research' : 'reply') : e.kind === 'answer' ? 'reply' : e.kind;
    const rewritten = more.events.filter(e => turnEvents.includes(e.kind) && recorded.has(phaseOf(e) + '/' + e.round + '/' + e.from));
    assert.deepEqual(rewritten, [], 'cut ' + cut + ' wrote a replayed turn again');
  }
});

test('a reply whose events were cut short is asked for again', async () => {
  const { events } = await fullRun(['gemini', 'codex'], 3);
  const position = events.findIndex(e => e.kind === 'position' && e.round === 1);
  const kept = events.slice(0, position); // its answers were written, its revised position was not
  const { calls, ask } = counting();
  await debate({ topic: demoTopic, agents: ['gemini', 'codex'], rounds: 3, ask, replay: recordedTurns(kept) });
  assert.ok(calls.includes('reply/1/' + events[position].from));
});

test('a run at its round limit can continue with more rounds', async () => {
  const { events, result } = await fullRun(three, 1);
  assert.equal(result.outcome, 'round-limit');
  const { calls, ask } = counting();
  const resumed = await debate({ topic: demoTopic, agents: three, rounds: 2, ask, replay: recordedTurns(events) });
  assert.equal(resumed.outcome, 'accepted');
  assert.ok(calls.length > 0 && calls.every(call => call.split('/')[1] === '2'));
});

test('a participant that left stays out when the run is resumed', async () => {
  const { events, emit } = recorder();
  await debate({ topic: demoTopic, agents: three, rounds: 3, emit, async ask(agent, turn) {
    if (agent === 'claude' && turn.phase === 'question') throw quota();
    return demoClient(agent, turn);
  } });
  const cut = events.findIndex(e => e.kind === 'draft');
  const { calls, ask } = counting();
  const resumed = await debate({ topic: demoTopic, agents: three, rounds: 3, ask, replay: recordedTurns(events.slice(0, cut)) });
  assert.equal(resumed.outcome, 'accepted');
  assert.ok(calls.every(call => !call.endsWith('/claude')));
  assert.deepEqual(resumed.dropped.map(d => d.agent), ['claude']);
});

test('a transcript that does not replay consistently is refused', async () => {
  const { events } = await fullRun(['gemini', 'codex'], 1);
  const tampered = events.map(e => e.kind === 'position' && e.round === 0 && e.from === 'codex' ? { ...e, sources: ['S9'] } : e);
  await assert.rejects(debate({ topic: demoTopic, agents: ['gemini', 'codex'], rounds: 1, ask: demoClient, replay: recordedTurns(tampered) }),
    /does not replay consistently/);
});

test('a recorded turn that must be asked again invalidates every later recorded turn, before any call', async () => {
  const { events } = await fullRun(['gemini', 'codex'], 1);
  // The draft no longer validates, but the votes on it are still in the transcript: they must not be reused.
  const broken = events.map(e => e.kind === 'draft' ? { ...e, findings: [{ claim: 'c', sources: ['S99'] }] } : e);
  const { calls, ask } = counting();
  await assert.rejects(debate({ topic: demoTopic, agents: ['gemini', 'codex'], rounds: 1, ask, replay: recordedTurns(broken) }),
    /does not replay consistently: it records the review turn of \w+ in round 1, but the draft turn of codex in round 1 must be asked again first/);
  assert.deepEqual(calls, []);
  // A replacement draft recorded after the votes cannot pick them up either.
  const draft = events.findIndex(e => e.kind === 'draft');
  const moved = [...events.slice(0, draft), ...events.slice(draft + 1), events[draft]];
  await assert.rejects(debate({ topic: demoTopic, agents: ['gemini', 'codex'], rounds: 1, ask, replay: recordedTurns(moved) }),
    /does not replay consistently: the review turn of \w+ in round 1 was recorded before the stage it follows/);
  assert.deepEqual(calls, []);
});

test('validation explains exactly what to fix', () => {
  const sources = [{ id: 'S1' }];
  assert.throws(() => parseTurn('draft', '{"hypothesis":"h","findings":[{"claim":"c","sources":["S2"]}],"dissent":"d","test":"t"}', { sources }),
    /findings\[0\] cites IDs that are not in the source catalog: S2/);
  assert.throws(() => parseTurn('draft', JSON.stringify({ hypothesis: 'h', findings: [], dissent: 'd', test: 'x'.repeat(12001) }), { sources }),
    /test is 12001 characters; shorten it to at most 12000/);
  assert.throws(() => parseTurn('review', 'Sure! Here is my review.', {}), /not valid JSON/);
  assert.throws(() => parseTurn('question', '{"questions":[{"to":"codex","question":"q"}]}', { peers: ['claude', 'codex'] }),
    /questions\[\]\.to must name each of these exactly once: claude, codex \(got codex\)/);
  for (const url of ['http://localhost:8080/x', 'http://192.168.1.4/', 'https://user:pw@example.com/', 'file:///etc/passwd', 'http://[::1]/',
    'https://localhost./', 'http://[::ffff:127.0.0.1]/', 'http://2130706433/', 'http://intranet/', 'http://printer.local./', 'http://[fd00::1]/',
    'http://100.64.0.1/', 'https://example.org&commat;evil.example/', 'http://224.0.0.1/', 'http://[ff02::1]/', 'http://255.255.255.255/',
    'http://198.18.0.1/', 'http://[2001:db8::1]/', 'http://203.0.113.9/']) {
    assert.throws(() => parseTurn('research', JSON.stringify({ position: 'p', uncertainty: 'u', evidence: [{ claim: 'c', title: 't', url }] }), {}),
      /public http\(s\) address|not a valid URL/, url);
  }
  const ok = parseTurn('research', '```json\n{"position":"p","uncertainty":"u","evidence":[{"claim":"c","title":"t","url":"https://example.org/a b"}]}\n```', {});
  assert.equal(ok.evidence[0].url, 'https://example.org/a%20b');
  for (const url of ['https://xn--bcher-kva.example/', 'http://[2606:4700::1111]/', 'https://8.8.8.8/dns', 'https://192.168.example.org/', 'https://10.example/']) {
    assert.doesNotThrow(() => parseTurn('research', JSON.stringify({ position: 'p', uncertainty: 'u', evidence: [{ claim: 'c', title: 't', url }] }), {}), url);
  }
  assert.throws(() => parseTurn('parent', '{"position":"p","uncertainty":"u","selectedEvidenceIds":["E9"]}', { candidates: [{ id: 'E1' }] }),
    /selectedEvidenceIds cites IDs that are not in the candidate pool: E9/);
});

test('workers fan out in Round 0, an offline parent speaks for each seat, and resume replays finished workers', async () => {
  const { events, emit } = recorder();
  const calls = [];
  const verify = async item => ({ status: 'fetched', quoteMatch: Boolean(item.quote), excerpt: item.claim });
  const result = await debate({
    topic: demoTopic, agents: ['claude', 'codex'], rounds: 2, workers: 2, verify, emit,
    async ask(agent, turn) {
      calls.push({ agent, phase: turn.phase, worker: turn.worker, web: turn.web });
      if (turn.phase === 'worker') {
        const suffix = turn.worker;
        return JSON.stringify({
          claims: [{ claim: agent + ' ' + suffix + ' claim', title: agent + ' ' + suffix, url: 'https://example.org/' + agent + '-' + suffix, quote: agent + ' ' + suffix + ' claim' }],
          uncertainty: 'worker gap',
        });
      }
      if (turn.phase === 'parent') {
        assert.equal(turn.web, false);
        assert.equal(turn.context.candidates.length, 2);
        assert.equal(turn.context.candidates[0].check.status, 'fetched');
        return JSON.stringify({
          position: agent + ' synthesized position',
          uncertainty: 'parent gap',
          selectedEvidenceIds: turn.context.candidates.map(c => c.id),
        });
      }
      return demoClient(agent, turn);
    },
  });
  assert.equal(result.outcome, 'accepted');
  assert.equal(calls.filter(c => c.phase === 'worker' && c.web === true).length, 4);
  assert.equal(calls.filter(c => c.phase === 'parent' && c.web === false).length, 2);
  assert.equal(result.sources.length, 4);
  assert.deepEqual(result.sources.map(s => s.attributions[0].worker), ['primary', 'counter', 'primary', 'counter']);

  // Cut after claude's primary worker finished, before claude's counter worker or parent finished: resume must not repeat primary.
  const firstWorkerIdx = events.findIndex(e => e.kind === 'worker' && e.from === 'claude' && e.worker === 'primary');
  const partialEvents = events.slice(0, firstWorkerIdx + 1).filter(e => !(e.kind === 'position' && e.from === 'claude'));
  const resumedCalls = [];
  const resumed = await debate({
    topic: demoTopic, agents: ['claude', 'codex'], rounds: 2, workers: 2, verify,
    replay: recordedTurns(partialEvents),
    async ask(agent, turn) {
      resumedCalls.push(turn.phase + '/' + agent + (turn.worker ? '/' + turn.worker : ''));
      if (turn.phase === 'worker') {
        return JSON.stringify({
          claims: [{ claim: agent + ' ' + turn.worker + ' claim', title: agent + ' ' + turn.worker, url: 'https://example.org/' + agent + '-' + turn.worker, quote: agent + ' ' + turn.worker + ' claim' }],
          uncertainty: 'worker gap',
        });
      }
      if (turn.phase === 'parent') {
        return JSON.stringify({ position: agent + ' synthesized position', uncertainty: 'parent gap', selectedEvidenceIds: turn.context.candidates.map(c => c.id) });
      }
      return demoClient(agent, turn);
    },
  });
  assert.equal(resumed.outcome, 'accepted');
  assert.equal(resumedCalls.includes('worker/claude/primary'), false);
  assert.equal(resumedCalls.includes('worker/claude/counter'), true);
});

test('a failed worker degrades to the surviving worker, while a quota error cancels sibling workers at once', async () => {
  const { events, emit } = recorder();
  let parentMissing;
  const degraded = await debate({
    topic: demoTopic, agents: ['gemini', 'codex'], rounds: 2, workers: 2, emit,
    async ask(agent, turn) {
      if (agent === 'gemini' && turn.phase === 'worker' && turn.worker === 'counter') throw new Error('CLI timed out.');
      if (turn.phase === 'parent' && agent === 'gemini') parentMissing = turn.context.missingWorkers;
      return demoClient(agent, turn);
    },
  });
  assert.equal(degraded.outcome, 'accepted');
  assert.equal(events.filter(e => e.kind === 'worker_failed' && e.from === 'gemini' && e.worker === 'counter').length, 1);
  assert.deepEqual(parentMissing, [{ role: 'counter', reason: 'CLI timed out.' }]);

  let siblingCancelled = false;
  const result = await debate({
    topic: demoTopic, agents: three, rounds: 2, workers: 2,
    async ask(agent, turn) {
      if (agent === 'claude' && turn.phase === 'worker' && turn.worker === 'primary') throw quota();
      if (agent === 'claude' && turn.phase === 'worker' && turn.worker === 'counter') {
        await new Promise((_, reject) => turn.signal.addEventListener('abort', () => {
          siblingCancelled = true;
          reject(new Error('Run interrupted.'));
        }));
      }
      return demoClient(agent, turn);
    },
  });
  assert.equal(result.outcome, 'accepted');
  assert.equal(siblingCancelled, true);
  assert.deepEqual(result.dropped.map(d => d.agent), ['claude']);
});

test('the drafting chair rotates across rounds, review masks participant identities, and the claim ledger carries stable IDs', async () => {
  const chairs = [];
  const reviewContexts = [];
  const questionContexts = [];
  const result = await debate({
    topic: demoTopic, agents: three, rounds: 3,
    async ask(agent, turn) {
      if (turn.phase === 'draft') chairs.push(agent);
      if (turn.phase === 'review') {
        reviewContexts.push(turn.context);
        if (turn.context.round < 3 && agent === 'codex') {
          return JSON.stringify({ verdict: 'revise', reason: 'Check C1 under contention.', nextQuestion: 'Does C1 hold under load?' });
        }
        return JSON.stringify({ verdict: 'ready', reason: 'Supported.', nextQuestion: '' });
      }
      if (turn.phase === 'question' && turn.context.round > 1) questionContexts.push(turn.context);
      return demoClient(agent, turn);
    },
  });
  assert.equal(result.outcome, 'accepted');
  assert.deepEqual(chairs, ['codex', 'claude', 'gemini']);
  // Review contexts must never reveal real model names in positions, source attributions or exchanges.
  for (const ctx of reviewContexts) {
    const serialized = JSON.stringify({ positions: ctx.positions, sources: ctx.sources, exchanges: ctx.exchanges });
    for (const real of three) assert.doesNotMatch(serialized, new RegExp('"' + real + '"|-'+ real + '-'));
    assert.ok(ctx.claimLedger.length > 0 && ctx.claimLedger[0].id === 'C1');
  }
  assert.ok(questionContexts.every(ctx => ctx.claimLedger?.[0]?.id === 'C1' && ctx.openRequests?.length === 1));
});
