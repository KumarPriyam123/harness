# Harness v8 steps 1-2: MLP masks at 1,792 (CPU, Qwen3.5-0.8B)

dense loss 0.8272 nats/byte (mean of 4 domains)

| arm | loss A | loss B | gain vs child_mixed | interval | by half | verdict |
|---|---|---|---|---|---|---|
| prefix | 1.0892 | 1.0892 | -0.0390 | [-0.0476, -0.0306] | [-0.0382, -0.0398] |  |
| child_mixed | 1.0510 | 1.0494 | (incumbent) | | | |
| child_code | 1.0701 | 1.0695 | -0.0196 | [-0.0253, -0.0134] | [-0.0191, -0.0201] | keep mixed calibration |
| child_x_down | 1.1051 | 1.0991 | -0.0519 | [-0.0564, -0.0473] | [-0.0541, -0.0497] | keep child_mixed |
| child_l2batch | 1.0237 | 1.0227 | +0.0270 | [+0.0235, +0.0305] | [0.0274, 0.0267] | PROMOTE |
| staged | 1.0467 | 1.0464 | +0.0037 | [+0.0016, +0.0059] | [0.0043, 0.0031] | keep child_mixed |
| parent_mixed | 1.0591 | 1.0528 | -0.0057 | [-0.0108, -0.0006] | [-0.008, -0.0034] | keep child_mixed |

child_code excess-loss upper bounds by domain: {'code': -0.0196, 'repo_prose': 0.0162, 'wiki': 0.0566, 'math': 0.0704}

