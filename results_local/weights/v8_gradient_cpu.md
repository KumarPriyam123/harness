# Harness v8 step 3: gradient key at 1,792 (CPU, Qwen3.5-0.8B)

grad_mixed loss A 1.0544, B 1.0547 nats/byte (dense 0.8272). Verdict: **keep child_l2batch**

| incumbent | gain of grad_mixed | simultaneous 95% | by half | MATH gain | passes | gain >= 0.02 ruled out |
|---|---|---|---|---|---|---|
| child_mixed | -0.0043 | [-0.0087, +0.0004] | [-0.0033, -0.0053] | -0.0047 | False | True |
| child_l2batch | -0.0313 | [-0.0352, -0.0275] | [-0.0307, -0.032] | -0.0394 | False | True |

Gain by domain: vs child_mixed: {'code': 0.0155, 'repo_prose': 0.0068, 'wiki': -0.0349, 'math': -0.0047}; vs child_l2batch: {'code': -0.0184, 'repo_prose': -0.0131, 'wiki': -0.0545, 'math': -0.0394}

Kept-neuron overlap: {'prefix': [0.638, 0.639], 'child_mixed': [0.85, 0.851], 'child_l2batch': [0.834, 0.834], 'half A vs B': 0.891}
