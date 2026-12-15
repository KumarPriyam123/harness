import assert from 'node:assert/strict';
import test from 'node:test';
import { debate } from '../lib/debate.mjs';
import { demoClient, demoTopic } from '../lib/demo.mjs';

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
  assert.match(result.status, /^Provisional .*CLI timed out/);
  assert.ok(result.reviews.some(review => review.verdict === 'revise'));
});
