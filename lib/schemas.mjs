// JSON Schemas for the final reply of each phase. Codex, Claude Code and Antigravity CLI receive them natively, so
// replies already have the right shape; parseTurn in debate.mjs still validates every reply from every CLI.
// Strict structured output requires every object to list all of its properties as required and to forbid
// additional ones, so optional values are empty strings instead of missing fields.
const text = { type: 'string' };
const object = properties => ({ type: 'object', additionalProperties: false, required: Object.keys(properties), properties });
const evidence = { type: 'array', items: object({ claim: text, title: text, url: text }) };
const workerClaims = { type: 'array', items: object({ claim: text, title: text, url: text, quote: text }) };

export const schemas = {
  research: object({ position: text, uncertainty: text, evidence }),
  worker: object({ claims: workerClaims, uncertainty: text }),
  parent: object({ position: text, uncertainty: text, selectedEvidenceIds: { type: 'array', items: text } }),
  question: object({ questions: { type: 'array', items: object({ to: text, question: text }) } }),
  reply: object({
    answers: { type: 'array', items: object({ questionId: text, answer: text }) },
    position: text, uncertainty: text, evidence,
  }),
  draft: object({
    hypothesis: text,
    findings: { type: 'array', items: object({ claim: text, sources: { type: 'array', items: text } }) },
    dissent: text, test: text,
  }),
  review: object({ verdict: { type: 'string', enum: ['ready', 'revise'] }, reason: text, nextQuestion: text }),
};
