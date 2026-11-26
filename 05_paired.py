# -*- coding: utf-8 -*-
"""المرحلة 5: مقارنات مقترنة (على نفس استعلامات dev) وتباين البذور ومنحنى حجم البيانات.

يقرأ: results/*-dev.perquery.json و results/train-*.json (مخرج 02 و 03). ينتج: results_paired.md.
الاقتران يلغي صعوبة السؤال فيكشف فروقاً لا تظهرها فترات الاستقلال العريضة.
"""

import json
import sys

import numpy as np

from config import RESULTS_DIR
from metrics import paired_bootstrap

_BASE = "sentence-transformers_paraphrase-multilingual-MiniLM-L12-v2"
_PREFIX = "D_projects_arabic-retrieval-finetune-data_models_"
# ترتيب العرض: (اسم المجلد، التسمية)
SEEDS = [("minilm-miracl-ar", "seed 0"), ("seed1-ep1-hard", "seed 1"), ("seed2-ep1-hard", "seed 2")]
SCALING = [("n1000-ep1-hard", "1,000 MIRACL triplets"), ("n2500-ep1-hard", "2,500 MIRACL triplets"),
           ("minilm-miracl-ar", "5,267 MIRACL triplets (all)"), ("miracl-mrtydi-ep1-hard", "MIRACL + Mr.TyDi (deduplicated)")]


def load(name: str) -> dict:
    stem = _BASE if name == "base" else _PREFIX + name
    path = RESULTS_DIR / f"{stem}-dev.perquery.json"
    if not path.exists():
        sys.exit(f"لا توجد قيم لكل استعلام: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(r: dict) -> str:
    return f"{r['diff']:+.3f} ({r['lo']:+.3f} – {r['hi']:+.3f})"


def triplets(name: str) -> str:
    p = RESULTS_DIR / f"train-{name}.json"
    return f"{json.loads(p.read_text(encoding='utf-8'))['triplets']:,}" if p.exists() else "5,267"


def main() -> None:
    base = load("base")
    base_nd = np.array(base["ndcg@10"])
    out = ["# Paired comparisons and variance (MIRACL-ar dev, nDCG@10)", "",
           "Differences are on the same 2,896 queries; the interval is a paired bootstrap (95%).", "",
           "## Seeds (pre-declared setup: 1 epoch, hard negatives)", "",
           "| Run | nDCG@10 | Δ vs base (paired 95% CI) |", "|---|---|---|"]
    vals = []
    for name, label in SEEDS:
        r = load(name)
        assert r["qids"] == base["qids"], "qids differ between runs"
        nd = np.array(r["ndcg@10"])
        vals.append(nd.mean())
        out.append(f"| {label} | {nd.mean():.3f} | {fmt(paired_bootstrap(nd, base_nd))} |")
    out += ["", f"**Mean over {len(vals)} seeds: {np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f} (sample sd)**; "
            f"base: {base_nd.mean():.3f}.", "",
            "## Training-data scaling (seed 0, 1 epoch, hard negatives)", "",
            "| Training data | Triplets | nDCG@10 | Δ vs base | Δ vs MIRACL-only (all) |", "|---|---|---|---|---|"]
    full = np.array(load("minilm-miracl-ar")["ndcg@10"])
    for name, label in SCALING:
        nd = np.array(load(name)["ndcg@10"])
        vs_full = "—" if name == "minilm-miracl-ar" else fmt(paired_bootstrap(nd, full))
        out.append(f"| {label} | {triplets(name)} | {nd.mean():.3f} | {fmt(paired_bootstrap(nd, base_nd))} | {vs_full} |")
    (RESULTS_DIR.parent / "results_paired.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
