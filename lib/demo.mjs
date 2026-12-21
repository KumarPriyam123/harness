// A fixed example makes message routing visible without signing in or using quota.
export const demoTopic = 'Can two local workers safely increment the same SQLite counter?';
const notes = {
  claude: { title: 'Isolation in SQLite', url: 'https://sqlite.org/isolation.html', claim: 'SQLite serializes writes across connections.' },
  gemini: { title: 'SQLite transaction control', url: 'https://sqlite.org/lang_transaction.html', claim: 'A competing write transaction can return SQLITE_BUSY.' },
  codex: { title: 'Appropriate uses for SQLite', url: 'https://sqlite.org/whentouse.html', claim: 'Writers take turns, so the time each spends holding the write lock matters.' },
};
// Each pair is the question and the recipient's answer for that exchange.
const firstRound = {
  'claude/gemini': ['What happens to a competing writer that cannot acquire the lock?', 'It can get SQLITE_BUSY. Count that attempt separately from an acknowledged commit.'],
  'claude/codex': ['How would you identify a lost increment in a load test?', 'Compare the change in the counter to the number of acknowledged commits.'],
  'gemini/claude': ['Can separate read and write statements overwrite a newer value?', 'Yes, if the read is outside the write transaction. One UPDATE can add one to the stored value directly.'],
  'gemini/codex': ['Would an average latency figure reveal contention?', 'Averages can hide long waits. Measure high-percentile completion time and count busy failures.'],
  'codex/claude': ['Does a single-file database need an application lock around each increment?', 'For a single atomic UPDATE, SQLite already serializes the writers.'],
  'codex/gemini': ['Should a failed attempt count against the expected final value?', 'Only acknowledged commits contribute to the expected value. Track rejected operations as a separate outcome.'],
};
const secondRound = {
  'claude/gemini': ['What should a worker do when its retry deadline expires?', 'Report the operation as failed and exclude it from the acknowledged total.'],
  'claude/codex': ['Which observation would make you reject our revised claim?', 'After both workers have finished, a counter change different from the acknowledged total would reject it.'],
  'gemini/claude': ['What exactly should be retried after a failed transaction?', 'Resolve the failed transaction and retry the whole increment within the deadline.'],
  'gemini/codex': ['Can the experiment distinguish an incorrect count from excessive waiting?', 'Yes. Record the final count, acknowledgements, retry count, failures and completion latency separately.'],
  'codex/claude': ['What application assumption must the final hypothesis include?', 'Each acknowledged operation represents one committed increment. The worker acknowledges only after commit succeeds.'],
  'codex/gemini': ['Which workload could meet the count invariant and still perform poorly?', 'A long-lived writer can hold up the other worker even if every acknowledged increment is preserved.'],
};
const answers = {
  claude: 'Use a single UPDATE that increments the stored value. Two workers can otherwise read the same old value and each write back the same result.',
  gemini: 'After a busy failure, roll back as applicable and retry the complete transaction within a deadline. Count a permanent failure separately.',
  codex: 'Record every acknowledged increment, every failed attempt and the initial and final counts. Compare the change in the count to the acknowledgements.',
};
export async function demoClient(agent, { phase, context }) {
  const note = notes[agent];
  const position = { position: note.claim, evidence: [note], uncertainty: 'The application workload has not been measured.' };
  const exchange = context.round === 1 ? firstRound : secondRound;
  switch (phase) {
    case 'research': return JSON.stringify(position);
    case 'worker':
      return JSON.stringify({
        claims: context.worker === 'primary' ? [{ ...note, quote: note.claim }] : [],
        uncertainty: 'The application workload has not been measured.',
      });
    case 'parent':
      return JSON.stringify({
        position: note.claim,
        uncertainty: 'The application workload has not been measured.',
        selectedEvidenceIds: (context.candidates ?? []).slice(0, 1).map(c => c.id),
      });
    case 'question':
      return JSON.stringify({ questions: context.peers.map(to => ({ to, question: exchange[agent + '/' + to][0] })) });
    case 'reply':
      return JSON.stringify({ ...position, position: answers[agent], evidence: [],
        answers: context.inbox.map(q => ({ questionId: q.id, answer: exchange[q.from + '/' + agent][1] })) });
    case 'draft':
      return JSON.stringify({
        hypothesis: context.round === 1 ? 'Two workers should preserve increments if each uses an atomic UPDATE.' :
          'Two local workers should preserve every acknowledged increment with an atomic UPDATE. Use bounded retries for contention and report operations that still fail.',
        findings: context.sources.map(s => ({ claim: s.attributions[0].claim, sources: [s.id] })),
        dissent: 'A long-held write lock may push completion latency beyond the application deadline.',
        test: 'Start at zero. Have each worker attempt 1,000 increments under contention. Any mismatch between the final count and acknowledged commits would challenge the hypothesis.',
      });
    case 'review':
      if (context.round === 1 && agent === 'gemini') {
        return JSON.stringify({ verdict: 'revise', reason: 'The draft leaves busy errors out of the outcome.', nextQuestion: 'How are retries and failed attempts counted?' });
      }
      return JSON.stringify({ verdict: 'ready', reason: 'The proposed experiment can distinguish lost increments from failed requests.', nextQuestion: '' });
  }
}
