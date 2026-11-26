# -*- coding: utf-8 -*-
"""اختبارات بناء الثلاثيات. الاستعلام «ما هي المسألة الشرقية ؟» أول استعلام فعلي في train."""

import gzip
import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ft = importlib.import_module("03_finetune")


def _write(raw: Path, train_topics: str, dev_topics: str, qrels: str, docs: list[dict]) -> None:
    for sub in ("topics", "qrels"):
        (raw / "miracl-v1.0-ar" / sub).mkdir(parents=True, exist_ok=True)
    base = raw / "miracl-v1.0-ar"
    (base / "topics/topics.miracl-v1.0-ar-train.tsv").write_text(train_topics, encoding="utf-8")
    (base / "topics/topics.miracl-v1.0-ar-dev.tsv").write_text(dev_topics, encoding="utf-8")
    (base / "qrels/qrels.miracl-v1.0-ar-train.tsv").write_text(qrels, encoding="utf-8")
    (raw / "docs.jsonl.gz").write_bytes(gzip.compress("\n".join(json.dumps(d, ensure_ascii=False) for d in docs).encode()))


_DOCS = [
    {"docid": "1#0", "title": "المسألة الشرقية", "text": "نزاع القوى الأوروبية على أملاك الدولة العثمانية"},
    {"docid": "2#0", "title": "فاكهة", "text": "نص لا علاقة له"},
    {"docid": "3#0", "title": "بحر", "text": "نص آخر"},
]
_Q = "7\tما هي المسألة الشرقية ؟\n"


def test_judged_zero_is_negative_and_one_is_positive(tmp_path):
    _write(tmp_path, _Q, "9\tسؤال آخر\n", "7\tQ0\t1#0\t1\n7\tQ0\t2#0\t0\n", _DOCS)
    rows = ft.build_triplets(tmp_path, ["docs.jsonl.gz"])
    assert len(rows) == 1
    assert rows[0]["anchor"] == "ما هي المسألة الشرقية ؟"
    assert "المسألة الشرقية" in rows[0]["positive"] and rows[0]["negative"].startswith("فاكهة")


def test_query_without_judged_negative_yields_no_triplet(tmp_path):
    # بلا سلبي مُحكَّم لا نخترع سلبياً عشوائياً قد يكون صالحاً (سلبي كاذب)
    _write(tmp_path, _Q, "9\tسؤال آخر\n", "7\tQ0\t1#0\t1\n", _DOCS)
    assert ft.build_triplets(tmp_path, ["docs.jsonl.gz"]) == []


def test_train_dev_query_overlap_aborts(tmp_path):
    _write(tmp_path, _Q, _Q, "7\tQ0\t1#0\t1\n7\tQ0\t2#0\t0\n", _DOCS)
    with pytest.raises(SystemExit) as e:
        ft.build_triplets(tmp_path, ["docs.jsonl.gz"])
    assert "train" in str(e.value)


def test_mrtydi_filter_removes_dev_and_miracl_train_queries_and_dev_passages(tmp_path):
    # حالات فعلية: «ما هي المسألة الشرقية ؟» أول استعلام في train لدى MIRACL و Mr.TyDi معاً،
    # وسؤال الأرق هو أول استعلام في MIRACL dev
    base = tmp_path / "miracl-v1.0-ar" / "topics"
    base.mkdir(parents=True)
    (base / "topics.miracl-v1.0-ar-dev.tsv").write_text("9\tهل عدم القيام بجهد جسماني ممكن ان يسبب الأرق؟\n", encoding="utf-8")
    (base / "topics.miracl-v1.0-ar-train.tsv").write_text("7\tما هي المسألة الشرقية ؟\n", encoding="utf-8")

    def item(q, pos_text):
        return {"query_id": q, "query": q,
                "positive_passages": [{"docid": "p", "title": "ت", "text": pos_text}],
                "negative_passages": [{"docid": "n", "title": "س", "text": "نص سلبي"}]}

    items = [
        item("ما هي المسألة الشرقية؟", "نص أ"),                                  # مكرر مع MIRACL train
        item("هل عدم القيام بجهد جسماني ممكن ان يسبب الأرق ؟", "نص ب"),            # مكرر مع dev
        item("من هو عمر المختار؟", "نص مطابق لمقطع dev"),                          # استعلام جديد، مقطعه من dev
        item("ما هو خزان النفط؟", "نص سليم"),                                      # يبقى
    ]
    (tmp_path / "train.jsonl.gz").write_bytes(gzip.compress("\n".join(json.dumps(i, ensure_ascii=False) for i in items).encode()))
    rows, stats = ft.build_mrtydi_triplets(tmp_path, dev_texts={"ت نص مطابق لمقطع dev"}, train_file="train.jsonl.gz")
    assert stats["removed_dev_overlap"] == 1 and stats["removed_miracl_train_overlap"] == 1
    assert stats["removed_dev_passage_overlap"] == 1
    assert [r["anchor"] for r in rows] == ["ما هو خزان النفط؟"]
