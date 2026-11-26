# -*- coding: utf-8 -*-
"""المرحلة 3: ضبط نموذج التضمين على MIRACL-ar train بخسارة MNRL مع سلبيات صعبة.

يقرأ: RAW_DIR (استعلامات train وأحكام الصلة والمقاطع). ينتج: FINETUNED_DIR (نموذج sentence-transformers).
الخطوات: بناء ثلاثيات (استعلام، موجب، سلبي صعب) ← تدريب ← حفظ.
لا يُستخدم dev في التدريب إطلاقاً؛ التقييم في 02_eval_miracl.py على dev فقط.
"""

import argparse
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
    RAW_DIR,
    TRAIN_BATCH,
    TRAIN_SEED,
)
from metrics import read_corpus, read_qrels, read_topics


def build_triplets(raw_dir: Path = RAW_DIR, shards: list[str] = CORPUS_SHARDS,
                   negatives: str = "hard") -> list[dict[str, str]]:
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

    rng = random.Random(TRAIN_SEED)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--negatives", choices=["hard", "random"], default="hard")
    ap.add_argument("--out", type=Path, default=FINETUNED_DIR)
    args = ap.parse_args()

    rows = build_triplets(negatives=args.negatives)
    if not rows:
        sys.exit("لا توجد ثلاثيات: شغّل 01_download_data.py أولاً")
    print(f"✓ {len(rows)} ثلاثية تدريب")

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
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=TRAIN_BATCH,
        learning_rate=LEARNING_RATE,
        warmup_steps=0.1,
        fp16=True,
        # NO_DUPLICATES: نفس الاستعلام بموجبين في دفعة واحدة يجعل أحد موجبيه «سلبياً» داخل الدفعة
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        seed=TRAIN_SEED,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=Dataset.from_list(rows),
        loss=losses.MultipleNegativesRankingLoss(model),
    )
    trainer.train()
    args.out.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out))
    print(f"✓ حُفظ النموذج ← {args.out}")


if __name__ == "__main__":
    main()
