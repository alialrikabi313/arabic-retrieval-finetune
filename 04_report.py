# -*- coding: utf-8 -*-
"""المرحلة 4: يجمع results/*.json في results.md (جدول واحد بفترات الثقة).

يقرأ: RESULTS_DIR (مخرج 02_eval_miracl.py). ينتج: results.md.
"""

import json
import sys

from config import RESULTS_DIR

# اسم النموذج في الملف → (تسمية ظاهرة، ترتيب). المسارات المحلية لا تظهر في التقرير
_LABELS = {
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": ("MiniLM-L12 (خط الأساس، غير مضبوط)", 0),
    "minilm-miracl-ar": ("MiniLM + ضبط: حقبة 1، سلبيات صعبة (الإعداد المُعلَن مسبقاً)", 1),
    "ep1-random": ("MiniLM + ضبط: حقبة 1، سلبيات عشوائية (استئصال)", 2),
    "ep3-hard": ("MiniLM + ضبط: 3 حقب، سلبيات صعبة (استئصال)", 3),
    "seed1-ep1-hard": ("MiniLM + ضبط: حقبة 1، سلبيات صعبة، بذرة 1", 1.1),
    "seed2-ep1-hard": ("MiniLM + ضبط: حقبة 1، سلبيات صعبة، بذرة 2", 1.2),
    "n1000-ep1-hard": ("MiniLM + ضبط: 1000 ثلاثية MIRACL فقط", 1.3),
    "n2500-ep1-hard": ("MiniLM + ضبط: 2500 ثلاثية MIRACL فقط", 1.4),
    "miracl-mrtydi-ep1-hard": ("MiniLM + ضبط: MIRACL + Mr.TyDi (بعد حارس التسرّب)", 1.5),
    "intfloat/multilingual-e5-small": ("multilingual-e5-small (مرجع)", 4),
    "BAAI/bge-m3": ("bge-m3 (مرجع)", 5),
}


def label_of(model: str) -> tuple[str, int]:
    for key, val in _LABELS.items():
        if model == key or model.rstrip("/").endswith("/" + key):
            return val
    sys.exit(f"نموذج بلا تسمية في _LABELS: {model}")


def main() -> None:
    rows = []
    for f in RESULTS_DIR.glob("*-dev.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["smoke"]:
            continue
        name, order = label_of(d["model"])
        n_lo, n_hi = d["ndcg@10_ci"]
        r_lo, r_hi = d["recall@100_ci"]
        rows.append((order, f"| {name} | {d['ndcg@10']:.3f} ({n_lo:.3f}–{n_hi:.3f}) | "
                            f"{d['recall@100']:.3f} ({r_lo:.3f}–{r_hi:.3f}) |"))
    first = json.loads(next(RESULTS_DIR.glob("*-dev.json")).read_text(encoding="utf-8"))
    lines = [
        "# النتائج — MIRACL-ar dev (معيار كامل)",
        "",
        f"{first['queries']} استعلاماً × {first['passages']:,} مقطعاً (كامل الكوربس العربي، لا عيّنة). "
        "فترات الثقة 95% بـbootstrap على الاستعلامات.",
        "",
        "| النموذج | nDCG@10 | Recall@100 |",
        "|---|---|---|",
        *[r for _, r in sorted(rows)],
        "",
    ]
    (RESULTS_DIR.parent / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("✓ results.md")


if __name__ == "__main__":
    main()
