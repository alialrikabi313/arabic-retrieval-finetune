# -*- coding: utf-8 -*-
"""اختبارات المقاييس. حالات تُحسب يدوياً، وصيغة qrels من ملف MIRACL-ar الفعلي."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from metrics import ndcg_at_k, paired_bootstrap, read_qrels, read_topics, recall_at_k


def test_ndcg_single_relevant_at_rank_one_is_one():
    assert ndcg_at_k(["a", "b"], {"a": 1}) == 1.0


def test_ndcg_single_relevant_at_rank_three():
    # DCG = 1/log2(4) = 0.5 ؛ المثالي = 1/log2(2) = 1 ؛ إذن 0.5
    assert math.isclose(ndcg_at_k(["x", "y", "a"], {"a": 1}), 0.5)


def test_ndcg_two_relevant_one_found_at_rank_two():
    # DCG = 1/log2(3) ؛ المثالي (صلتان) = 1 + 1/log2(3)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert math.isclose(ndcg_at_k(["x", "a"], {"a": 1, "b": 1}), expected)


def test_judged_negative_is_not_relevant():
    # MIRACL يحوي أحكام صلة 0 صريحة؛ لا تُحتسب صالحة ولا تدخل المثالي
    assert ndcg_at_k(["n", "a"], {"n": 0, "a": 1}) == 1 / math.log2(3)


def test_ndcg_ignores_results_beyond_k():
    ranked = ["x"] * 10 + ["a"]
    assert ndcg_at_k(ranked, {"a": 1}, k=10) == 0.0


def test_recall_counts_distinct_relevant_found():
    assert recall_at_k(["a", "x", "b"], {"a": 1, "b": 1, "c": 1}, k=3) == 2 / 3


def test_qrels_and_topics_parse_miracl_format(tmp_path):
    qrels = tmp_path / "q.tsv"
    # الصيغة الفعلية: qid  Q0  docid  rel (وقد تكون rel = 0)
    qrels.write_text("5\tQ0\t7#1\t1\n5\tQ0\t9#2\t0\n", encoding="utf-8")
    topics = tmp_path / "t.tsv"
    topics.write_text("5\tما هي المسألة الشرقية ؟\n", encoding="utf-8")
    assert read_qrels(qrels) == {"5": {"7#1": 1, "9#2": 0}}
    assert read_topics(topics) == {"5": "ما هي المسألة الشرقية ؟"}


def test_paired_bootstrap_constant_gain_has_zero_width_interval():
    # كل استعلام يكسب 0.1 بالضبط: الفرق 0.1 والفترة منطبقة عليه (لا تباين)
    a = np.array([0.5, 0.2, 0.9, 0.1])
    r = paired_bootstrap(a + 0.1, a)
    assert abs(r["diff"] - 0.1) < 1e-12 and abs(r["lo"] - 0.1) < 1e-12 and abs(r["hi"] - 0.1) < 1e-12


def test_paired_bootstrap_noise_around_zero_covers_zero():
    d = np.array([0.3, -0.3] * 50)
    r = paired_bootstrap(d, np.zeros(100))
    assert r["lo"] < 0 < r["hi"]
