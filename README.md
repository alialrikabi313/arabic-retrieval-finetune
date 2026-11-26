# arabic-retrieval-finetune

Fine-tuning a small multilingual embedding model for Arabic retrieval and evaluating it
**against the full MIRACL-ar corpus** (2.06M passages, 2,896 dev queries) — not on a
re-ranking subset — with bootstrap confidence intervals.

## Result

| Model | nDCG@10 (95% CI) | Recall@100 (95% CI) |
|---|---|---|
| MiniLM-L12, not fine-tuned | 0.145 (0.135–0.156) | 0.371 (0.354–0.386) |
| **MiniLM + fine-tuning, 1 epoch, hard negatives** (pre-declared setup) | **0.402** (0.388–0.416) | **0.733** (0.719–0.747) |
| MiniLM + fine-tuning, 1 epoch, random negatives (ablation) | 0.406 (0.392–0.420) | 0.750 (0.736–0.763) |
| MiniLM + fine-tuning, 3 epochs, hard negatives (ablation) | 0.459 (0.445–0.472) | 0.791 (0.778–0.804) |
| multilingual-e5-small (reference) | 0.724 (0.712–0.736) | 0.965 (0.960–0.971) |
| bge-m3 (reference) | 0.785 (0.774–0.795) | 0.976 (0.971–0.981) |

Training: 5,267 (query, positive, hard-negative) triplets from MIRACL-ar *train*, MNRL loss,
batch 64, lr 2e-5. **About 30 seconds on one laptop GPU.**

What this shows, and what it does not:

- **A small amount of in-domain data moves a weak model a long way**: nDCG@10 0.145 → 0.402
  (+0.257), well outside the confidence intervals.
- **It does not close the gap to purpose-built retrievers.** e5-small and bge-m3 are 0.72–0.79.
  To my knowledge both were trained on data that includes MIRACL-style training sets, so this is
  not a like-for-like comparison — they are reference points, not competitors.
- **Hard negatives did not beat random negatives at 1 epoch** (0.402 vs 0.406, intervals overlap).
  The judged "not relevant" passages I used as hard negatives gave no measurable advantage here.
  I expected otherwise; the result is reported as measured.
- **More epochs helped** (3 epochs: 0.459). Caveat: MIRACL test labels are not public, so *dev* is
  the only evaluation set, and choosing epochs on it overstates generalisation. The
  1-epoch/hard-negative setup was fixed before running; the other rows are ablations.

**Model:** [Alialrikabi313/multilingual-minilm-arabic-retrieval](https://huggingface.co/Alialrikabi313/multilingual-minilm-arabic-retrieval) (the 1-epoch, hard-negative model above; verified to load from the Hub with embeddings identical to the evaluated local copy).

## Pipeline

```
01_download_data.py   MIRACL-ar queries, judgements, corpus (Apache-2.0) → data dir
02_eval_miracl.py     full-corpus embedding (resumable blocks), search, nDCG@10 / Recall@100, bootstrap CIs
03_finetune.py        triplets → MNRL fine-tuning  (--epochs, --negatives hard|random, --out)
04_report.py          results/*.json → results.md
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
- **Train/dev leakage check**: training aborts if any query text appears in both splits.
- **Queries with no relevant passage** are excluded (nDCG undefined); judged-negative (rel 0)
  entries never count as relevant.
- Tests (`pytest tests`) cover the metrics against hand-computed values and the triplet rules.
- Decisions and rejected alternatives: [decisions.md](decisions.md).

## Not done

- Single seed; no variance across training runs.
- Arabic only, Wikipedia-domain only.

MIT licensed. MIRACL data: Apache-2.0.
