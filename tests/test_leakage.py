# -*- coding: utf-8 -*-
"""اختبارات حارس التسرّب. الحالة الأولى فعلية: «ما هي المسألة الشرقية ؟» أول استعلام في train
لكل من MIRACL-ar و Mr.TyDi-ar (كتابةٌ بمسافة قبل علامة الاستفهام)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from leakage import norm_query, split_overlap


def test_space_before_question_mark_does_not_hide_a_duplicate():
    assert norm_query("ما هي المسألة الشرقية ؟") == norm_query("ما هي المسألة الشرقية؟")


def test_split_overlap_blocks_first_list_before_second_and_counts():
    dev = ["هل عدم القيام بجهد جسماني ممكن ان يسبب الأرق؟"]
    train = ["ما هي المسألة الشرقية ؟"]
    cands = ["ما هي المسألة الشرقية؟", "هل عدم القيام بجهد جسماني ممكن ان يسبب الأرق ؟", "من هو عمر المختار؟"]
    kept, removed = split_overlap(cands, dev, train)
    assert kept == [2] and removed == {"list0": 1, "list1": 1}


def test_different_questions_that_share_a_prefix_are_kept():
    kept, removed = split_overlap(["ما هو خزان النفط؟"], ["ما هو خزان الغاز؟"])
    assert kept == [0] and removed == {"list0": 0}
