# -*- coding: utf-8 -*-
"""مقاييس الاسترجاع وقراءة ملفات MIRACL. دوال نقية بلا GPU فتُختبر بسرعة."""

import gzip
import json
import math
from pathlib import Path

import numpy as np


def read_topics(path: Path) -> dict[str, str]:
    topics = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            qid, query = line.rstrip("\n").split("\t", 1)
            topics[qid] = query
    return topics


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    """qid → {docid: صلة}. الصيغة: qid<TAB>Q0<TAB>docid<TAB>rel (rel ∈ {0,1} في MIRACL)."""
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            qid, _, docid, rel = line.split()
            qrels.setdefault(qid, {})[docid] = int(rel)
    return qrels


def read_corpus(shards: list[Path]):
    """يولّد (docid, title, text) من الشظايا بالترتيب."""
    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                yield d["docid"], d["title"], d["text"]


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    """nDCG بصلة ثنائية (rel ≥ 1)؛ الاستعلام بلا مقطع صالح لا يُحسب (يُستبعد قبل الاستدعاء)."""
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if rels.get(d, 0) > 0)
    n_rel = sum(1 for r in rels.values() if r > 0)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(n_rel, k)))
    return dcg / ideal if ideal else 0.0


def recall_at_k(ranked: list[str], rels: dict[str, int], k: int = 100) -> float:
    relevant = {d for d, r in rels.items() if r > 0}
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


def paired_bootstrap(a: np.ndarray, b: np.ndarray, rounds: int = 2000, seed: int = 0) -> dict[str, float]:
    """فرق المتوسطات a − b على نفس الاستعلامات مع فترة ثقة 95% بإعادة سحب الأزواج (الاقتران يلغي صعوبة السؤال)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    pick = np.random.default_rng(seed).integers(0, len(d), size=(rounds, len(d)))
    boot = d[pick].mean(axis=1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))}
