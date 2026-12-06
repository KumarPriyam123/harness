# Can two local workers safely increment the same SQLite counter?

**Scripted offline demonstration**

Panel accepted after 2 round(s). Participants: claude, gemini, codex. Drafted by codex.

## Final hypothesis

Two local workers should preserve every acknowledged increment with an atomic UPDATE. Use bounded retries for contention and report operations that still fail.

## Evidence

- SQLite serializes writes across connections. [S1 · Isolation in SQLite](<https://sqlite.org/isolation.html>)
- A competing write transaction can return SQLITE\_BUSY. [S2 · SQLite transaction control](<https://sqlite.org/lang_transaction.html>)
- Writers take turns, so the time each spends holding the write lock matters. [S3 · Appropriate uses for SQLite](<https://sqlite.org/whentouse.html>)

## Remaining disagreement

A long-held write lock may push completion latency beyond the application deadline.

## What would change the answer

Start at zero. Have each worker attempt 1,000 increments under contention. Any mismatch between the final count and acknowledged commits would challenge the hypothesis.

## Final peer review

- **claude (ready)** The proposed experiment can distinguish lost increments from failed requests.
- **gemini (ready)** The proposed experiment can distinguish lost increments from failed requests.
- **codex (ready)** The proposed experiment can distinguish lost increments from failed requests.

Source links were supplied by the panel. The transcript records which participant supplied each claim.
