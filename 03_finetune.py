# -*- coding: utf-8 -*-
"""المرحلة 3: ضبط نموذج التضمين على MIRACL-ar train بخسارة MNRL مع سلبيات صعبة.

يقرأ: RAW_DIR (استعلامات train وأحكام الصلة والمقاطع). ينتج: FINETUNED_DIR (نموذج sentence-transformers).
الخطوات: بناء ثلاثيات (استعلام، موجب، سلبي صعب) ← تدريب ← حفظ.
لا يُستخدم dev في التدريب إطلاقاً؛ التقييم في 02_eval_miracl.py على dev فقط.
"""

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

from config import (
    BASE_MODEL,
    CORPUS_SHARDS,
    EPOCHS,
    FINETUNED_DIR,
    HARD_NEG_PER_QUERY,
    LEARNING_RATE,
    MAX_SEQ_LEN,
    MRTYDI_TRAIN_FILE,
    RAW_DIR,
    RESULTS_DIR,
    TRAIN_BATCH,
    TRAIN_SEED,
)
from leakage import split_overlap
from metrics import read_corpus, read_qrels, read_topics


def _flat(text: str) -> str:
    return " ".join(text.split())


def build_triplets(raw_dir: Path = RAW_DIR, shards: list[str] = CORPUS_SHARDS,
                   negatives: str = "hard", seed: int = TRAIN_SEED) -> list[dict[str, str]]:
    topics = read_topics(raw_dir / "miracl-v1.0-ar/topics/topics.miracl-v1.0-ar-train.tsv")
    qrels = read_qrels(raw_dir / "miracl-v1.0-ar/qrels/qrels.miracl-v1.0-ar-train.tsv")
    dev_q = read_topics(raw_dir / "miracl-v1.0-ar/topics/topics.miracl-v1.0-ar-dev.tsv")
    # تسرّب الاستعلامات بين train و dev يفسد القياس؛ نتحقق بدل الافتراض
    leaked = set(topics.values()) & set(dev_q.values())
    if leaked:
        sys.exit(f"استعلامات مشتركة بين train و dev ({len(leaked)}): أزِلها قبل التدريب")

    need = {d for r in qrels.values() for d in r}
    text: dict[str, str] = {}
    for docid, title, body in read_corpus([raw_dir / s for s in shards]):
        if docid in need:
            text[docid] = f"{title} {body}"
    print(f"← {len(text)} مقطع لازم من {len(need)}")

    rng = random.Random(seed)
    pool = sorted(text)
    rows = []
    for qid, rels in qrels.items():
        pos = [d for d, r in rels.items() if r > 0 and d in text]
        if negatives == "hard":
            neg = [d for d, r in rels.items() if r == 0 and d in text]
        else:
            # خط مقارنة للاستئصال: سلبيات عشوائية من مقاطع التدريب (قد يصدف أن يكون أحدها صالحاً؛ احتمال ضئيل)
            neg = rng.sample(pool, 8)
            neg = [d for d in neg if rels.get(d, 0) == 0]
        if not pos or not neg:
            continue
        for p in pos:
            for n in rng.sample(neg, min(HARD_NEG_PER_QUERY, len(neg))):
                rows.append({"anchor": topics[qid], "positive": text[p], "negative": text[n]})
    rng.shuffle(rows)
    return rows


def dev_positive_texts(raw_dir: Path = RAW_DIR, shards: list[str] = CORPUS_SHARDS) -> set[str]:
    """نصوص (عنوان + نص) كل المقاطع الصالحة لاستعلامات dev، مطبَّعة المسافات: للكشف عن تسرّب على مستوى المقطع."""
    qrels = read_qrels(raw_dir / "miracl-v1.0-ar/qrels/qrels.miracl-v1.0-ar-dev.tsv")
    need = {d for r in qrels.values() for d, rel in r.items() if rel > 0}
    return {_flat(f"{t} {b}") for d, t, b in read_corpus([raw_dir / s for s in shards]) if d in need}


def build_mrtydi_triplets(raw_dir: Path = RAW_DIR, seed: int = TRAIN_SEED, dev_texts: set[str] | None = None,
                          train_file: str = MRTYDI_TRAIN_FILE) -> tuple[list[dict[str, str]], dict[str, int]]:
    """ثلاثيات من Mr.TyDi-ar بعد حجب استعلامات MIRACL dev (ثم MIRACL train: مكررة هناك وبسلبياتها المُحكَّمة).

    سلبيات Mr.TyDi استرجاع BM25 بلا حكم بشري (قد تحوي سلبياً كاذباً)؛ البديل العشوائي أضعف إشارة.
    `dev_texts`: نصوص مقاطع dev الصالحة؛ ثلاثي موجَبه نصّ مطابق لأحدها يُستبعد (تسرّب مقطع).
    """
    topics_dev = read_topics(raw_dir / "miracl-v1.0-ar/topics/topics.miracl-v1.0-ar-dev.tsv")
    topics_train = read_topics(raw_dir / "miracl-v1.0-ar/topics/topics.miracl-v1.0-ar-train.tsv")
    with gzip.open(raw_dir / train_file, "rt", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    kept, removed = split_overlap([i["query"] for i in items], list(topics_dev.values()), list(topics_train.values()))
    stats = {"mrtydi_queries": len(items), "removed_dev_overlap": removed["list0"],
             "removed_miracl_train_overlap": removed["list1"], "kept_queries": len(kept)}

    rng = random.Random(seed)
    rows, passage_leaks, no_neg = [], 0, 0
    for idx in kept:
        it = items[idx]
        pos, neg = it["positive_passages"], it["negative_passages"]
        if not pos or not neg:
            no_neg += 1
            continue
        for p in pos:
            p_text = f"{p['title']} {p['text']}"
            if dev_texts is not None and _flat(p_text) in dev_texts:
                passage_leaks += 1
                continue
            n = rng.choice(neg)
            rows.append({"anchor": it["query"], "positive": p_text, "negative": f"{n['title']} {n['text']}"})
    stats |= {"removed_dev_passage_overlap": passage_leaks, "skipped_no_negative": no_neg, "triplets": len(rows)}
    return rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--negatives", choices=["hard", "random"], default="hard")
    ap.add_argument("--out", type=Path, default=FINETUNED_DIR)
    ap.add_argument("--seed", type=int, default=TRAIN_SEED, help="بذرة بناء الثلاثيات والتدريب معاً")
    ap.add_argument("--max-triplets", type=int, default=0, help="أول N ثلاثية بعد الخلط (منحنى الحجم)")
    ap.add_argument("--mrtydi", action="store_true", help="أضِف ثلاثيات Mr.TyDi-ar بعد حارس التسرّب")
    cli = ap.parse_args()

    rows = build_triplets(negatives=cli.negatives, seed=cli.seed)
    if not rows:
        sys.exit("لا توجد ثلاثيات: شغّل 01_download_data.py أولاً")
    meta: dict = {"seed": cli.seed, "epochs": cli.epochs, "negatives": cli.negatives, "miracl_triplets": len(rows)}
    if cli.mrtydi:
        extra, stats = build_mrtydi_triplets(seed=cli.seed, dev_texts=dev_positive_texts())
        print(f"← Mr.TyDi: {stats}")
        meta["mrtydi"] = stats
        rows += extra
        random.Random(cli.seed).shuffle(rows)
    if cli.max_triplets:
        rows = rows[: cli.max_triplets]
    meta["triplets"] = len(rows)
    print(f"✓ {len(rows)} ثلاثية تدريب")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"train-{cli.out.name}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    # استيراد كسول: مكتبات ثقيلة
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )
    from sentence_transformers.training_args import BatchSamplers

    model = SentenceTransformer(BASE_MODEL)
    model.max_seq_length = MAX_SEQ_LEN
    args = SentenceTransformerTrainingArguments(
        output_dir=str(cli.out / "checkpoints"),
        num_train_epochs=cli.epochs,
        per_device_train_batch_size=TRAIN_BATCH,
        learning_rate=LEARNING_RATE,
        warmup_steps=0.1,
        fp16=True,
        # NO_DUPLICATES: نفس الاستعلام بموجبين في دفعة واحدة يجعل أحد موجبيه «سلبياً» داخل الدفعة
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        seed=cli.seed,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=Dataset.from_list(rows),
        loss=losses.MultipleNegativesRankingLoss(model),
    )
    trainer.train()
    cli.out.mkdir(parents=True, exist_ok=True)
    model.save(str(cli.out))
    print(f"✓ حُفظ النموذج ← {cli.out}")


if __name__ == "__main__":
    main()
