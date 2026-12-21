// The Markdown report. Model prose is always rendered as plain text; only catalog URLs become links.
import { stripVTControlCharacters } from 'node:util';
import { MAX_ROUNDS } from './debate.mjs';
import { describe, firstLine, retryHint } from './errors.mjs';

export function plain(value) {
  return stripVTControlCharacters(String(value ?? '')).replace(/\s+/g, ' ').trim().replace(/([\\`*_{}\[\]<>!#|~])/g, '\\$1');
}
// An inline code span that no backtick in the text can close early.
export function code(text) {
  const value = String(text).replace(/\r?\n/g, ' '); // spaces inside a code span are kept as they are
  const fence = '`'.repeat(Math.max(0, ...(value.match(/`+/g) ?? []).map(run => run.length)) + 1);
  return fence + (/^`|`$/.test(value) ? ' ' + value + ' ' : value) + fence;
}
function checkBadge(check) {
  if (!check || typeof check !== 'object') return '';
  if (check.status === 'not_found') return ' *(not found' + (check.httpStatus ? ': HTTP ' + check.httpStatus : '') + ')*';
  if (check.status === 'restricted') return ' *(access restricted; full text unverified)*';
  if (check.status === 'unreachable') return ' *(unreachable; unverified)*';
  if (check.status === 'fetched' && check.quoteMatch === true) return ' *(quote verified)*';
  if (check.status === 'fetched' && check.quoteMatch === false) return ' *(quote not found on page)*';
  return '';
}
function sourceLink(source) {
  if (!source) return '';
  // Markdown decodes character references such as &commat; inside a link destination, so & is written as &amp;.
  const url = source.url.replace(/[()<>\s]/g, c => '%' + c.charCodeAt(0).toString(16).padStart(2, '0')).replace(/&/g, '&amp;');
  return '[' + source.id + ' · ' + plain(source.title) + '](<' + url + '>)' + checkBadge(source.check);
}
const phaseName = { research: 'independent research', question: 'questions', reply: 'replies', draft: 'drafting', review: 'review' };
const listNames = items => items.length < 2 ? items.join('') : items.slice(0, -1).join(', ') + ' and ' + items.at(-1);

function headline(result, { stop, resume }) {
  const { outcome, rounds, maxRounds, reviewed } = result;
  // Names are listed in panel order, not in the order the votes happened to arrive.
  const votes = [...(reviewed?.reviews ?? [])].sort((a, b) => result.agents.indexOf(a.from) - result.agents.indexOf(b.from));
  const ready = votes.filter(v => v.verdict === 'ready').map(v => v.from);
  const revise = votes.filter(v => v.verdict === 'revise').map(v => v.from);
  const continueWith = resume ? ' To continue from where it stopped, run ' + code(resume) + '.' : '';
  if (outcome === 'accepted') {
    // Say plainly when a participant left: the remaining ones agreeing is not the whole panel agreeing.
    const absent = result.agents.filter(agent => !votes.some(v => v.from === agent));
    if (absent.length) {
      return '**Outcome: accepted by the remaining participants** after ' + rounds + ' round(s). ' + listNames(ready) +
        ' voted ready on this draft; ' + listNames(absent) + ' left the panel and did not vote (see below).';
    }
    return '**Outcome: accepted by the panel** after ' + rounds + ' round(s). Every participant voted ready on this draft.';
  }
  if (outcome === 'round-limit') {
    return '**Outcome: not accepted; the round limit was reached.** After ' + rounds + ' of ' + maxRounds + ' round(s), ' +
      (revise.length ? listNames(revise) + ' still voted revise' + (ready.length ? ' and ' + listNames(ready) + ' voted ready' : '') :
        'the draft had no cited findings') +
      '. The hypothesis below is the last draft, not a consensus. The unresolved points are listed under "Unresolved disagreements".' +
      (resume ? ' To give the panel more rounds, run ' + code(resume) + '.' : maxRounds >= MAX_ROUNDS ? ' The run used the maximum of ' + MAX_ROUNDS + ' rounds.' : '');
  }
  if (outcome === 'draft-failed') {
    const failure = result.failure ?? {};
    return '**Outcome: provisional.** The round ' + failure.round + ' draft failed (' + plain(failure.message?.split('\n')[0]) +
      '). Below is the last reviewed draft, from round ' + rounds + '.' + continueWith;
  }
  if (stop?.kind === 'interrupted') {
    return '**Outcome: interrupted; not a panel conclusion.** The run was stopped during ' + (phaseName[stop.phase] ?? stop.phase) +
      ' in round ' + stop.round + '.' + continueWith;
  }
  const who = stop?.agent ? stop.agent + ' ' + describe(stop.kind) : 'a participant ' + describe(stop?.kind);
  const hint = retryHint(stop?.message);
  const message = firstLine(stop?.message, 600).replace(/[.\s]+$/, '');
  return '**Outcome: stopped early; not a panel conclusion.** The run stopped during ' + (phaseName[stop?.phase] ?? stop?.phase ?? 'the run') +
    ' in round ' + (stop?.round ?? '?') + ' because ' + who + ': ' + plain(message) + (hint && !message.includes(hint) ? ' (' + plain(hint) + ')' : '') + '.' + continueWith;
}

function positionLines(positions, sources, filter = () => true) {
  const lines = [];
  for (const [agent, p] of Object.entries(positions)) {
    if (!filter(p)) continue;
    lines.push('### ' + agent + ' (round ' + p.round + ')', '', plain(p.position), '', '*Uncertainty:* ' + plain(p.uncertainty));
    if (p.sources?.length) lines.push('', 'Sources: ' + p.sources.map(id => sourceLink(sources.find(s => s.id === id))).join(' '));
    lines.push('');
  }
  return lines;
}

// result: what debate() returned, or a Stopped error's `partial`. stop: { kind, phase, round, agent, message }.
export function render(result, { demo = false, stop, resume, usage } = {}) {
  const { topic, agents, dropped = [], outcome, sources = [], positions = {}, reviewed, draft, draftBy, draftRound } = result;
  // A long question is shortened in the title and given in full at the end.
  const firstLine = String(topic).trim().split(/\r?\n/)[0];
  const title = firstLine.length > 120 ? firstLine.slice(0, 119).replace(/\s+\S*$/, '') + '…' : firstLine;
  const shortened = title !== String(topic).trim();
  const lines = ['# ' + plain(title), '', ...(demo ? ['**Scripted offline demonstration**', ''] : []), headline(result, { stop, resume }), ''];
  const inPanelOrder = reviews => [...reviews].sort((a, b) => agents.indexOf(a.from) - agents.indexOf(b.from));
  const found = reviewed ?? (draft ? { draft, by: draftBy, round: draftRound, reviews: result.reviews ?? [], reviewers: result.active ?? agents, unreviewed: true } : null);
  const main = found && { ...found, reviews: inPanelOrder(found.reviews) };
  lines.push('Participants: ' + agents.join(', ') + '.' + (main ? ' Drafted by ' + main.by + '.' : ''));
  for (const d of dropped) lines.push('', '- ' + d.agent + ' left the panel during ' + (phaseName[d.phase] ?? d.phase) + ' in round ' + d.round + ': it ' + describe(d.kind) + '. ' + plain(d.message));
  lines.push('');

  if (!main) {
    lines.push('## Positions so far', '', 'No draft was written before the run stopped. These are the latest positions of each participant.', '',
      ...positionLines(positions, sources));
    if (sources.length) {
      lines.push('## Sources', '');
      for (const s of sources) {
        lines.push('- ' + sourceLink(s) + ' ' + s.attributions.map(a => '(' + a.agent + (a.worker ? '/' + a.worker : '') + ': ' + plain(a.claim) + ')').join(' '));
      }
      lines.push('');
    }
  } else {
    const title = outcome === 'accepted' ? 'Final hypothesis' : main.unreviewed ? 'Latest draft (round ' + main.round + ', not reviewed)' :
      outcome === 'round-limit' ? 'Last draft (round ' + main.round + ', not accepted)' : 'Last reviewed draft (round ' + main.round + ')';
    lines.push('## ' + title, '', plain(main.draft.hypothesis), '', '## Evidence', '');
    if (!main.draft.findings.length) lines.push('The panel supplied no cited findings.');
    for (const finding of main.draft.findings) lines.push('- ' + plain(finding.claim) + ' ' + finding.sources.map(id => sourceLink(sources.find(s => s.id === id))).join(' '));
    const revise = main.reviews.filter(r => r.verdict === 'revise');
    if (outcome === 'accepted') {
      lines.push('', '## Remaining disagreement', '', plain(main.draft.dissent));
    } else {
      lines.push('', '## Unresolved disagreements', '');
      if (!revise.length && !main.unreviewed) lines.push('No reviewer asked for a revision of this draft.');
      for (const r of revise) lines.push('- **' + r.from + ' voted revise.** ' + plain(r.reason) + (r.nextQuestion ? ' *Open question:* ' + plain(r.nextQuestion) : ''));
      lines.push('', '*Strongest objection recorded in the draft:* ' + plain(main.draft.dissent));
    }
    lines.push('', '## What would change the answer', '', plain(main.draft.test), '', '## Peer review' + (main.unreviewed ? ' (incomplete)' : ''), '');
    for (const review of main.reviews) lines.push('- **' + review.from + ' (' + review.verdict + ')** ' + plain(review.reason) + (review.nextQuestion ? ' ' + plain(review.nextQuestion) : ''));
    const missing = (main.reviewers ?? []).filter(agent => !main.reviews.some(r => r.from === agent));
    if (missing.length) lines.push('- No review from ' + listNames(missing) + '.');
    if (!main.reviews.length && !missing.length) lines.push('No reviews were recorded.');
    if (!main.unreviewed && draft && draftRound > main.round) {
      const partial = result.reviewsRound === draftRound ? result.reviews ?? [] : [];
      lines.push('', '## Newer round ' + draftRound + ' draft (' + (partial.length ? 'review incomplete' : 'not reviewed') + ')', '',
        'The run stopped before every participant reviewed this draft by ' + draftBy + ':', '', plain(draft.hypothesis));
      for (const review of partial) lines.push('', '- **' + review.from + ' (' + review.verdict + ')** ' + plain(review.reason) + (review.nextQuestion ? ' ' + plain(review.nextQuestion) : ''));
    }
    const later = Object.values(positions).some(p => p.round > main.round);
    if (later) lines.push('', '## Positions after this draft', '', ...positionLines(positions, sources, p => p.round > main.round));
  }
  if (shortened) lines.push('', '## Question as asked', '', ...String(topic).trim().split(/\n\s*\n/).map(paragraph => plain(paragraph) + '\n'));
  lines.push('', 'Source links were supplied by the panel. The transcript records which participant supplied each claim.');
  if (usage) lines.push('', 'CLI calls: ' + usage + '.');
  lines.push('');
  return lines.join('\n').replace(/\n{3,}/g, '\n\n');
}
