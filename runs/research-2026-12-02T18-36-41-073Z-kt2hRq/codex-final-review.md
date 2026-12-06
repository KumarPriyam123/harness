# Codex final review — 4 December 2026

**Vote: READY for the text-only pilot.** I compared Claude Code’s desktop review, the pre-edit report and the revised report. All three requested changes are present. This vote accepts the experimental design. The size figures below are arithmetic on the reference checkpoint; capability preservation still requires a measured compact checkpoint.

## Protected edit channels

Every primary mask family now reserves the same 64 original intermediate-channel indices in each of layers 15 and 19, including the random and shuffled-label controls. In those two layers, select 2,752 additional channels to reach 2,816. In each of the other 22 layers, select all 2,816 by the family’s rule. Reuse the exact compact mask for the edited, unedited and sham comparison and verify the index map after export. Unprotected masks remain a secondary sensitivity analysis. [Original experiment](https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/README.md) · [Independent checkpoint comparison](https://raw.githubusercontent.com/ianbruton/weight-space-programming-followup/main/docs/data/part1/bytes.json)

I recomputed the random-mask check. Keeping 2,816 of 3,584 channels gives 50.29 expected survivors out of 64. The probability of retaining at least 58 is 0.008822 per layer, or 0.00007783 for both under independent draws. These are probabilities for channel counts. The squared edit norm retained depends on which columns survive. Protecting all affected columns eliminates that ambiguity in the primary comparison.

## Vocabulary baseline and size accounting

The report now requires a calibration-only vocabulary baseline, embedding-inclusive and embedding-exclusive counts, and comparison at matched weight bytes. Using its text-only reference denominator and one tied embedding gives these expected unique parameter counts. Keep the MTP export policy and dtype identical in each arm and verify serialized bytes.

| Arm | Including embedding | Excluding embedding |
| --- | ---: | ---: |
| Original | 752,393,024 | 498,113,344 |
| MLP width 2,816 | 695,769,920 | 441,490,240 |
| Vocabulary of 193,024 rows | 695,769,920 | 498,113,344 |
| Vocabulary of 64,000 rows | 563,649,344 | 498,113,344 |

The matched comparator has **193,024 total embedding rows** because removing 55,296 rows of width 1,024 saves the same 56,623,104 weights as MLP pruning. The 64,000-row arm answers a more aggressive compression question. For implementation, count padded and reserved rows explicitly, retain special and byte-fallback tokens, remap input and output IDs together, and verify round trips on held-out strings. Compare loss across different tokenizers as negative log-likelihood per UTF-8 byte on identical text; reserve raw per-token perplexity ratios for arms sharing a tokenizer. The vocabulary paper supports testing this approach on a restricted target language. Transfer to Qwen and multilingual retention remain empirical. [Qwen configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) · [Vocabulary-trimming study](https://arxiv.org/abs/2305.15020)

## Primary output cap

The specified C3 condition matches the replication: thinking off, temperature 1.0, top-p 1.0, top-k 20, presence penalty 2.0 and **32,768 maximum new tokens per sample**. Its published dense and edited cap-hit rates were 0.35% and 0.05%. Those rates support this starting cap on the replication task. The development check addresses transfer to new tasks. If the dense development rate exceeds 2%, raise the common cap before opening the sealed items, record the revised value, and apply it to every primary arm. Report each arm’s cap hits and grade every attempt. [Replication settings](https://raw.githubusercontent.com/ianbruton/weight-space-programming-followup/main/docs/part1.html) · [Measurements](https://raw.githubusercontent.com/ianbruton/weight-space-programming-followup/main/docs/data/part1/math500_settings.csv)
