# arabic-retrieval-finetune

Fine-tuning a small multilingual embedding model for Arabic retrieval and evaluating it
**against the full MIRACL-ar corpus** (2.06M passages, 2,896 dev queries) — not on a
re-ranking subset — with bootstrap confidence intervals.

## Result

| Model | nDCG@10 (95% CI) | Recall@100 (95% CI) |
|---|---|---|
| MiniLM-L12, not fine-tuned | 0.145 (0.135–0.156) | 0.371 (0.354–0.386) |
| **MiniLM + fine-tuning, 1 epoch, hard negatives** (pre-declared setup) | **0.402** (0.388–0.416) | **0.733** (0.719–0.747) |
| *same setup, seeds 1 / 2* | 0.385 / 0.394 | 0.724 / 0.729 |
| MiniLM + fine-tuning, 1 epoch, random negatives (ablation) | 0.406 (0.392–0.420) | 0.750 (0.736–0.763) |
| MiniLM + fine-tuning, 3 epochs, hard negatives (ablation) | 0.459 (0.445–0.472) | 0.791 (0.778–0.804) |
| MiniLM + fine-tuning on MIRACL **+ Mr.TyDi** (13,623 triplets, deduplicated) | 0.508 (0.494–0.522) | 0.820 (0.808–0.832) |
| multilingual-e5-small (reference) | 0.724 (0.712–0.736) | 0.965 (0.960–0.971) |
| bge-m3 (reference) | 0.785 (0.774–0.795) | 0.976 (0.971–0.981) |

Training (pre-declared row): 5,267 (query, positive, hard-negative) triplets from MIRACL-ar *train*, MNRL loss,
batch 64, lr 2e-5. **About 30 seconds on one laptop GPU.** The published model is seed 0; across three seeds
the same setup scores **0.394 ± 0.009** (sample sd).

What this shows, and what it does not:

- **A small amount of in-domain data moves a weak model a long way**: nDCG@10 0.145 → 0.402
  (+0.257), well outside the confidence intervals.
- **It does not close the gap to purpose-built retrievers.** e5-small and bge-m3 are 0.72–0.79.
  To my knowledge both were trained on data that includes MIRACL-style training sets, so this is
  not a like-for-like comparison — they are reference points, not competitors.
- **Hard negatives did not beat random negatives at 1 epoch** (0.402 vs 0.406; seed-to-seed sd is 0.009, so a gap this size is noise).
  The judged "not relevant" passages I used as hard negatives gave no measurable advantage here.
  I expected otherwise; the result is reported as measured.
- **More epochs helped** (3 epochs: 0.459). Caveat: MIRACL test labels are not public, so *dev* is
  the only evaluation set, and choosing epochs on it overstates generalisation. The
  1-epoch/hard-negative setup was fixed before running; the other rows are ablations.

## Variance and data scaling

Paired over the same 2,896 queries (paired bootstrap, 95%); full tables in [results_paired.md](results_paired.md).

| Run | nDCG@10 | Δ vs base |
|---|---|---|
| seed 0 / 1 / 2 | 0.402 / 0.385 / 0.394 | +0.257 / +0.240 / +0.249 (each CI excludes 0, half-width ≈ 0.013) |

| Training data (seed 0, 1 epoch) | Triplets | nDCG@10 | Δ vs MIRACL-only (all) |
|---|---|---|---|
| MIRACL, first 1,000 | 1,000 | 0.217 | −0.185 (−0.198 – −0.173) |
| MIRACL, first 2,500 | 2,500 | 0.321 | −0.081 (−0.089 – −0.073) |
| MIRACL, all | 5,267 | 0.402 | — |
| MIRACL + Mr.TyDi-ar | 13,623 | 0.508 | **+0.106** (+0.098 – +0.114) |

- **Seed noise is small relative to the effect** (sd 0.009 vs +0.25), and the hard-vs-random gap (0.004) is smaller than the seed sd (0.009)
  — so that comparison is a tie, not a ranking. Ablation rows other than the three seed runs are single-seed.
- **More data kept helping across the range tested**: each ~2–2.6× in training size added +0.08 to +0.11 nDCG@10, with no sign of saturation yet.
- **The Mr.TyDi step mixes two things**: more data *and* a different source. I did not run MIRACL + a Mr.TyDi
  subset sized to 5,267, so the two effects are not separated.
- **Leakage guard (Mr.TyDi):** 12,377 queries; removed 94 matching MIRACL dev queries, 3,545 duplicating MIRACL train queries
  (kept on the MIRACL side, where negatives are human-judged), and 378 triplets whose positive passage text equals a dev-relevant passage.
  This only catches *exact* matches (after punctuation normalisation). Paraphrased or same-topic overlap is not detected, and both
  datasets derive from TyDi-style Arabic questions, so part of the +0.106 may be topical proximity to dev rather than general quality.
  Mr.TyDi negatives are unjudged BM25 results and can contain false negatives.
- The published Hugging Face model is still the MIRACL-only seed-0 model; the union model was not uploaded.

**Model:** [Alialrikabi313/multilingual-minilm-arabic-retrieval](https://huggingface.co/Alialrikabi313/multilingual-minilm-arabic-retrieval) (the 1-epoch, hard-negative model above; verified to load from the Hub with embeddings identical to the evaluated local copy).

## Pipeline

```
01_download_data.py   MIRACL-ar queries, judgements, corpus (Apache-2.0) → data dir
02_eval_miracl.py     full-corpus embedding (resumable blocks), search, nDCG@10 / Recall@100, bootstrap CIs
03_finetune.py        triplets → MNRL fine-tuning  (--epochs, --negatives hard|random, --seed, --max-triplets, --mrtydi, --out)
04_report.py          results/*.json → results.md
05_paired.py          paired bootstrap vs base, seed variance, data-scaling table → results_paired.md
```

```bash
pip install sentence-transformers datasets
python 01_download_data.py
python 02_eval_miracl.py --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
python 03_finetune.py
python 02_eval_miracl.py --model <path to fine-tuned model>
python 04_report.py
```

Requires a CUDA GPU for the full evaluation (the corpus encodes in ~10 min for MiniLM-sized
models on a laptop RTX 5090; roughly 50 min for bge-m3). On CPU, 20k passages took 12 minutes.

## Details that matter

- **Same truncation for every model** (`MAX_SEQ_LEN = 256`) and fp16 on GPU, so differences are not
  caused by different cut-offs. Real-corpus passages are often longer than 256 tokens.
- **e5 prefixes** (`query: ` / `passage: `) are applied, otherwise e5 degrades silently.
- **Train/dev leakage checks**: training aborts if any query text appears in both MIRACL splits; Mr.TyDi data is filtered against dev (queries and passages) and MIRACL train — see above.
- **Queries with no relevant passage** are excluded (nDCG undefined); judged-negative (rel 0)
  entries never count as relevant.
- Tests (`pytest tests`) cover the metrics against hand-computed values and the triplet rules.
- Decisions and rejected alternatives: [decisions.md](decisions.md).

## Precision check on the evaluation itself

The full-corpus eval stores embeddings in fp16 and multiplies in fp16, so ties between scores are possible (4.4% of adjacent top-10 pairs tie). Re-scoring the fine-tuned model with an fp32 matmul over the same cached embeddings gives nDCG@10 0.4018 vs 0.4022 (difference −0.0005, 95% CI −0.0009 to −0.0001): negligible next to the effects reported above. One model, one seed; not repeated for the other rows.

## Not done

- Variance is measured for the pre-declared setup only (3 seeds); ablation and Mr.TyDi rows are single-seed.
- Source vs quantity in the Mr.TyDi gain is not separated; near-duplicate leakage is not detected.
- Arabic only, Wikipedia-domain only.

MIT licensed. MIRACL data: Apache-2.0.
