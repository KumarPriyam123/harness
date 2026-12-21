import assert from 'node:assert/strict';
import test from 'node:test';
import { code, render } from '../lib/report.mjs';

const source = { id: 'S1', title: 'A [title](javascript:alert(1))', url: 'https://example.org/a (b)', attributions: [{ agent: 'codex', claim: 'c' }] };
const draft = { hypothesis: 'Use <script>alert(1)</script> and [click](javascript:x) **now**', findings: [{ claim: 'Claim `x`', sources: ['S1'] }],
  dissent: 'Some # heading', test: 'Measure it' };
const base = { topic: 'Question?', agents: ['claude', 'codex'], sources: [source], positions: {}, maxRounds: 2 };

test('model text cannot inject Markdown, HTML or links into the report', () => {
  const reviewed = { draft, by: 'codex', round: 1, reviews: [{ from: 'claude', verdict: 'ready', reason: 'Fine', nextQuestion: '' }], reviewers: ['claude'] };
  const text = render({ ...base, outcome: 'accepted', rounds: 1, reviewed, draft, draftBy: 'codex', draftRound: 1 });
  assert.match(text, /Use \\<script\\>alert\(1\)\\<\/script\\> and \\\[click\\\]\(javascript:x\) \\\*\\\*now\\\*\\\*/);
  assert.match(text, /\[S1 · A \\\[title\\\]\(javascript:alert\(1\)\)\]\(<https:\/\/example\.org\/a%20%28b%29>\)/);
  assert.doesNotMatch(text, /<script>/);
});

test('a stop before any draft lists the positions and the reason, with the provider\'s retry time', () => {
  const positions = { codex: { round: 0, position: 'P', uncertainty: 'U', sources: ['S1'] } };
  const stop = { kind: 'quota', phase: 'question', round: 1, agent: 'codex', message: "CLI exited 1. You've hit your usage limit. Try again at 4:56 AM." };
  const text = render({ ...base, positions, reviewed: null, draft: null }, { stop, resume: 'node harness.mjs resume runs/x' });
  assert.match(text, /\*\*Outcome: stopped early; not a panel conclusion\.\*\* The run stopped during questions in round 1 because codex hit a usage or rate limit: You've hit your usage limit\. Try again at 4:56 AM\. To continue from where it stopped, run `node harness\.mjs resume runs\/x`\./);
  assert.match(text, /## Positions so far/);
  assert.match(text, /### codex \(round 0\)/);
  assert.match(text, /## Sources/);
});

test('an interrupted run says so and names the missing reviews', () => {
  const reviewed = { draft, by: 'codex', round: 1, reviews: [{ from: 'codex', verdict: 'ready', reason: 'OK', nextQuestion: '' }], reviewers: ['claude', 'codex'] };
  const text = render({ ...base, reviewed, draft, draftBy: 'codex', draftRound: 1 }, { stop: { kind: 'interrupted', phase: 'reply', round: 2 } });
  assert.match(text, /\*\*Outcome: interrupted; not a panel conclusion\.\*\* The run was stopped during replies in round 2\./);
  assert.match(text, /## Last reviewed draft \(round 1\)/);
  assert.match(text, /- No review from claude\./);
});

test('a long question is shortened in the title and kept in full at the end', () => {
  const topic = 'Background paragraph that sets the scene for the panel and keeps going for quite a while, well past the title limit of the report.\n\nQuestion: what now?';
  const text = render({ ...base, topic, positions: {}, reviewed: null, draft: null }, { stop: { kind: 'other', phase: 'research', round: 0, message: 'x' } });
  assert.match(text, /^# Background paragraph that sets the scene for the panel and keeps going for quite a while, well past the title limit of…\n/);
  assert.match(text, /## Question as asked\n\nBackground paragraph[^\n]*report\.\n\nQuestion: what now\?/);
});

test('commands and links cannot be broken by backticks or character references', () => {
  assert.equal(code('node harness.mjs resume runs/a`b'), '``node harness.mjs resume runs/a`b``');
  assert.equal(code('`x'), '`` `x ``');
  assert.equal(code('resume "runs/A  B"'), '`resume "runs/A  B"`');
  const tricky = { ...source, url: 'https://example.org/?a=1&b=2&commat;' };
  const reviewed = { draft, by: 'codex', round: 1, reviews: [{ from: 'claude', verdict: 'ready', reason: 'Fine', nextQuestion: '' }], reviewers: ['claude'] };
  const text = render({ ...base, sources: [tricky], outcome: 'accepted', rounds: 1, reviewed, draft, draftBy: 'codex', draftRound: 1 });
  assert.match(text, /\(<https:\/\/example\.org\/\?a=1&amp;b=2&amp;commat;>\)/);
});

test('agreement of the participants that remained is not called agreement of the panel', () => {
  const reviews = [{ from: 'claude', verdict: 'ready', reason: 'Fine', nextQuestion: '' }, { from: 'codex', verdict: 'ready', reason: 'OK', nextQuestion: '' }];
  const reviewed = { draft, by: 'codex', round: 2, reviews, reviewers: ['claude', 'codex'] };
  const dropped = [{ agent: 'gemini', phase: 'review', round: 2, kind: 'quota', message: 'usage limit' }];
  const text = render({ ...base, agents: ['claude', 'gemini', 'codex'], dropped, outcome: 'accepted', rounds: 2, reviewed, draft, draftBy: 'codex', draftRound: 2 });
  assert.match(text, /\*\*Outcome: accepted by the remaining participants\*\* after 2 round\(s\)\. claude and codex voted ready on this draft; gemini left the panel and did not vote/);
  assert.match(text, /- gemini left the panel during review in round 2: it hit a usage or rate limit\./);
});

test('a run at the maximum number of rounds offers no impossible continuation', () => {
  const reviews = [{ from: 'claude', verdict: 'revise', reason: 'Gap', nextQuestion: 'Why?' }, { from: 'codex', verdict: 'ready', reason: 'OK', nextQuestion: '' }];
  const reviewed = { draft, by: 'codex', round: 8, reviews, reviewers: ['claude', 'codex'] };
  const text = render({ ...base, maxRounds: 8, outcome: 'round-limit', rounds: 8, reviewed, draft, draftBy: 'codex', draftRound: 8 });
  assert.match(text, /The run used the maximum of 8 rounds\./);
  assert.doesNotMatch(text, /--rounds/);
});

test('votes are listed in panel order, whatever order they arrived in', () => {
  const reviews = [{ from: 'codex', verdict: 'ready', reason: 'OK', nextQuestion: '' }, { from: 'gemini', verdict: 'revise', reason: 'Gap', nextQuestion: 'Why?' },
    { from: 'claude', verdict: 'ready', reason: 'Fine', nextQuestion: '' }];
  const reviewed = { draft, by: 'codex', round: 1, reviews, reviewers: ['claude', 'gemini', 'codex'] };
  const text = render({ ...base, agents: ['claude', 'gemini', 'codex'], outcome: 'round-limit', rounds: 1, reviewed, draft, draftBy: 'codex', draftRound: 1 });
  assert.match(text, /gemini still voted revise and claude and codex voted ready/);
  assert.match(text, /- \*\*claude \(ready\)\*\*[^\n]*\n- \*\*gemini \(revise\)\*\*[^\n]*\n- \*\*codex \(ready\)\*\*/);
});

test('source verification badges and worker provenance appear when recorded', () => {
  const checkedSources = [
    { id: 'S1', title: 'Live doc', url: 'https://example.org/1', check: { status: 'fetched', quoteMatch: true }, attributions: [{ agent: 'claude', worker: 'primary', claim: 'c1' }] },
    { id: 'S2', title: 'Dead doc', url: 'https://example.org/2', check: { status: 'not_found', httpStatus: 404 }, attributions: [{ agent: 'codex', worker: 'counter', claim: 'c2' }] },
    { id: 'S3', title: 'Paywalled', url: 'https://example.org/3', check: { status: 'restricted', httpStatus: 403 }, attributions: [{ agent: 'gemini', claim: 'c3' }] },
  ];
  const early = render({ ...base, sources: checkedSources, positions: {}, reviewed: null, draft: null }, { stop: { kind: 'other', phase: 'research', round: 0, message: 'stop' } });
  assert.match(early, /\*\(quote verified\)\* \(claude\/primary: c1\)/);
  assert.match(early, /\*\(not found: HTTP 404\)\* \(codex\/counter: c2\)/);
  assert.match(early, /\*\(access restricted; full text unverified\)\* \(gemini: c3\)/);
});
