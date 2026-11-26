# Paired comparisons and variance (MIRACL-ar dev, nDCG@10)

Differences are on the same 2,896 queries; the interval is a paired bootstrap (95%).

## Seeds (pre-declared setup: 1 epoch, hard negatives)

| Run | nDCG@10 | Δ vs base (paired 95% CI) |
|---|---|---|
| seed 0 | 0.402 | +0.257 (+0.244 – +0.271) |
| seed 1 | 0.385 | +0.240 (+0.227 – +0.253) |
| seed 2 | 0.394 | +0.249 (+0.236 – +0.262) |

**Mean over 3 seeds: 0.394 ± 0.009 (sample sd)**; base: 0.145.

## Training-data scaling (seed 0, 1 epoch, hard negatives)

| Training data | Triplets | nDCG@10 | Δ vs base | Δ vs MIRACL-only (all) |
|---|---|---|---|---|
| 1,000 MIRACL triplets | 1,000 | 0.217 | +0.072 (+0.065 – +0.079) | -0.185 (-0.198 – -0.173) |
| 2,500 MIRACL triplets | 2,500 | 0.321 | +0.176 (+0.164 – +0.188) | -0.081 (-0.089 – -0.073) |
| 5,267 MIRACL triplets (all) | 5,267 | 0.402 | +0.257 (+0.244 – +0.271) | — |
| MIRACL + Mr.TyDi (deduplicated) | 13,623 | 0.508 | +0.363 (+0.349 – +0.377) | +0.106 (+0.098 – +0.114) |
