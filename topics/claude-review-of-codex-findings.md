# Claude Code's check of the Codex app findings (5 December 2026)

Script and output: `runs/weight-context-2026-12-05/claude_check.py`, `claude_check.json` (pinned base checkpoint,
byte-range downloads, numpy). Layer and channel IDs are zero-based, as in the Codex memo.

## Confirmed

- **Normalization does not change the result.** Layer 19's `post_attention_layernorm` uses the zero-centred
  convention (weights −0.05 to 0.50, mean 0.36, so gain = 1 + weight ≈ 0.95–1.50). With the gain applied, the
  L15 column 2 → L19 gate row 95 cosine is 0.672 (raw 0.679), and row 95 is still the best receiver.
- **The pair is genuinely unusual, not a selection artifact.** Over all 3,584 L15 down columns (not only the 64
  edited ones), the median best-match cosine with any L19 gate row is 0.15 (90th percentile 0.28, 99th 0.52).
  Sender 2's best match is at the 99.6th percentile, and the pair ranks 15th of all 12.8 million sender–receiver
  pairs. Random sender directions reach only 0.12–0.15 against the same receivers.
- **Not a single-coordinate artifact.** The largest per-coordinate contribution is 0.107 (coordinate 807) out of
  0.68; the rest is spread over many coordinates, matching the memo's leave-out checks.

## Qualification

- **The edit does not target strongly coupled channels.** Only 24 L15 senders have a best L19 gate match of at
  least 0.6, and only one of them (channel 2) is among the 64 edited columns (0.43 expected by chance). The
  median best match is 0.140 for edited columns versus 0.152 for all columns. So the 2 → 95 coupling is a
  property of the base model, not evidence about how the edit works. This agrees with the memo's change-vector
  cosine of −0.04.

## New observation (unexplained)

- 20 of the 24 strongly coupled senders have channel index below 700 (1, 2, 8, 14, 212–663), although channel
  order should be arbitrary. Possible causes include model growth or distillation from a narrower MLP, or
  initialization order. Cheap check: repeat the screen for other layer pairs and for up/down projections; if low
  indices are enriched everywhere, the channel index carries training-history structure that any pruning or
  circuit analysis should account for.

## Comment on ranked experiment 1

Reasonable and cheap (0.5–1 GPU-hour). It tests a base-model pathway, not the edit. Use the 24 strong pairs as a
pool, so the result generalizes beyond one hand-picked pair, and keep the memo's decoys and sealed families.
