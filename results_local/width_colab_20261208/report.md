# Prefix utility: MLP-width arms vs dense (held-out loss)

500 documents (math_prose, prose). Dense: 0.650 nats/byte, token perplexity 9.05.

| width | family | arms | nats/byte (range) | vs dense | token ppl | math_prose | prose |
|---|---|---|---|---|---|---|---|
| 896 | prefix | 1 | 1.136 | +0.486 | 47.0 | 0.950 | 1.225 |
| 896 | norm | 1 | 2.727 | +2.077 | 10338.2 | 3.157 | 2.521 |
| 896 | act | 1 | 1.084 | +0.434 | 39.4 | 0.890 | 1.177 |
| 896 | suffix | 1 | 4.039 | +3.389 | 882050.3 | 5.176 | 3.492 |
| 896 | rand | 3 | 2.247 (2.116-2.354) | +1.597 | 2137.8 | 2.701 | 2.028 |
| 1792 | prefix | 1 | 0.941 | +0.291 | 24.3 | 0.692 | 1.061 |
| 1792 | norm | 1 | 1.682 | +1.031 | 298.6 | 1.662 | 1.691 |
| 1792 | act | 1 | 0.878 | +0.228 | 19.6 | 0.648 | 0.988 |
| 1792 | actm | 3 | 0.958 (0.947-0.977) | +0.308 | 25.7 | 0.745 | 1.060 |
| 1792 | suffix | 1 | 3.729 | +3.079 | 308351.6 | 4.919 | 3.157 |
| 1792 | rand | 3 | 1.443 (1.378-1.501) | +0.793 | 135.0 | 1.396 | 1.466 |
| 2688 | prefix | 1 | 0.786 | +0.135 | 14.3 | 0.545 | 0.901 |
| 2688 | norm | 1 | 1.156 | +0.506 | 50.3 | 0.945 | 1.258 |
| 2688 | act | 1 | 0.743 | +0.093 | 12.4 | 0.516 | 0.853 |
| 2688 | suffix | 1 | 2.799 | +2.149 | 13179.8 | 3.436 | 2.492 |
| 2688 | rand | 3 | 0.926 (0.893-0.966) | +0.276 | 23.2 | 0.746 | 1.013 |

## Paired contrasts (nats/byte; negative = first family better; intervals resample documents within domain; act-prefix intervals are simultaneous over widths)

| width | contrast | difference | interval | math_prose | prose |
|---|---|---|---|---|---|
| 896 | prefix-rand | -1.1108 | -1.1461 to -1.0757 (95.0%) | -1.7507 [-1.8152, -1.6881] | -0.8031 [-0.8213, -0.7857] |
| 896 | prefix-norm | -1.5915 | -1.6353 to -1.5485 (95.0%) | -2.2068 [-2.2989, -2.1191] | -1.2955 [-1.3215, -1.2710] |
| 896 | norm-rand | +0.4807 | +0.4610 to +0.5001 (95.0%) | +0.4561 [+0.4072, +0.5067] | +0.4925 [+0.4763, +0.5091] |
| 896 | suffix-rand | +1.7926 | +1.7466 to +1.8386 (95.0%) | +2.4753 [+2.3715, +2.5784] | +1.4642 [+1.4396, +1.4882] |
| 896 | act-prefix | -0.0521 | -0.0564 to -0.0474 (98.3%) | -0.0605 [-0.0698, -0.0507] | -0.0480 [-0.0532, -0.0429] |
| 1792 | prefix-rand | -0.5016 | -0.5140 to -0.4893 (95.0%) | -0.7031 [-0.7295, -0.6767] | -0.4048 [-0.4143, -0.3954] |
| 1792 | prefix-norm | -0.7402 | -0.7548 to -0.7242 (95.0%) | -0.9693 [-0.9989, -0.9405] | -0.6300 [-0.6419, -0.6173] |
| 1792 | norm-rand | +0.2385 | +0.2291 to +0.2481 (95.0%) | +0.2662 [+0.2438, +0.2910] | +0.2252 [+0.2174, +0.2325] |
| 1792 | suffix-rand | +2.2861 | +2.2221 to +2.3495 (95.0%) | +3.5231 [+3.4061, +3.6444] | +1.6912 [+1.6638, +1.7181] |
| 1792 | act-prefix | -0.0634 | -0.0676 to -0.0597 (98.3%) | -0.0440 [-0.0508, -0.0373] | -0.0728 [-0.0779, -0.0680] |
| 1792 | actm-prefix | +0.0166 | +0.0140 to +0.0191 (95.0%) | +0.0527 [+0.0484, +0.0575] | -0.0007 [-0.0039, +0.0023] |
| 2688 | prefix-rand | -0.1405 | -0.1446 to -0.1366 (95.0%) | -0.2010 [-0.2111, -0.1913] | -0.1115 [-0.1153, -0.1079] |
| 2688 | prefix-norm | -0.3705 | -0.3782 to -0.3626 (95.0%) | -0.3995 [-0.4152, -0.3839] | -0.3565 [-0.3655, -0.3480] |
| 2688 | norm-rand | +0.2300 | +0.2236 to +0.2358 (95.0%) | +0.1985 [+0.1871, +0.2092] | +0.2451 [+0.2380, +0.2524] |
| 2688 | suffix-rand | +1.8728 | +1.8255 to +1.9185 (95.0%) | +2.6902 [+2.6069, +2.7750] | +1.4798 [+1.4536, +1.5065] |
| 2688 | act-prefix | -0.0422 | -0.0454 to -0.0390 (98.3%) | -0.0295 [-0.0348, -0.0248] | -0.0484 [-0.0526, -0.0444] |

Share of the norm mask inside the prefix (mean over layers): 896: 0.27, 1792: 0.45, 2688: 0.71

**Registered reading: nested-width** (a performance pattern; rules in 15_width_report.py).

**Activity reading: beyond-activity** (actm replaces 39% of the prefix on average).
Ranked-mask equivalence (act within +/-0.01 of prefix at all widths): False. Weight-side export-sort check: False (0 layers pass). Export sort raised: False.

## Generation check (24 MATH level 1-2 problems, greedy, 384 tokens)

| arm | items | accuracy | loop at end | cap hit |
|---|---|---|---|---|
| dense | 24 | 0.50 | 0.00 | 0.54 |
| w_prefix1792 | 24 | 0.08 | 0.92 | 1.00 |
| w_act1792 | 24 | 0.04 | 0.75 | 0.88 |

| gap | items | accuracy difference | 95% interval |
|---|---|---|---|
| dense-w_prefix1792 | 24 | +0.417 | +0.167 to +0.625 |
| dense-w_act1792 | 24 | +0.458 | +0.208 to +0.708 |
| w_prefix1792-w_act1792 | 24 | +0.042 | +0.000 to +0.125 |

## Boundary screen at MLP index 896

Pilot: 24 docs, mean D -0.0060, MDE 0.0131 (max 0.005), simulated power 0.29 -> underpowered.

**underpowered: screen skipped, use the generation check (g24)**
