# -*- coding: utf-8 -*-
"""حارس التسرّب بين بيانات التدريب والتقييم على مستوى نص الاستعلام. دوال نقية."""

import re
import unicodedata

_PUNCT = re.compile(r"[\s؟?!.،,:;\"'«»()\[\]]+")


def norm_query(q: str) -> str:
    """تطبيع للمقارنة فقط: NFKC، حذف علامات الترقيم والفراغات (يختلف «ما هي X ؟» عن «ما هي X؟» حرفياً فقط)."""
    return _PUNCT.sub("", unicodedata.normalize("NFKC", q))


def split_overlap(candidates: list[str], *blocklists: list[str]) -> tuple[list[int], dict[str, int]]:
    """يعيد فهارس المرشّحين غير الموجودين في أي قائمة حجب (بعد التطبيع) + عدد المحجوب من كل قائمة.

    القائمة الأولى تُحتسب أولاً: استعلام موجود في الأولى والثانية يُعدّ من الأولى.
    """
    sets = [{norm_query(b) for b in bl} for bl in blocklists]
    kept: list[int] = []
    removed = {f"list{i}": 0 for i in range(len(sets))}
    for idx, c in enumerate(candidates):
        n = norm_query(c)
        for i, s in enumerate(sets):
            if n in s:
                removed[f"list{i}"] += 1
                break
        else:
            kept.append(idx)
    return kept, removed
