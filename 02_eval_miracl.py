# -*- coding: utf-8 -*-
"""المرحلة 2: تقييم نموذج تضمين على MIRACL-ar dev بالمعيار الكامل (كل المقاطع).

يقرأ: RAW_DIR (مخرج المرحلة 1). ينتج: results/<نموذج>.json (nDCG@10 و Recall@100 مع فترات ثقة).
الخطوات: تضمين المقاطع على دفعات محفوظة (استئناف) ← تضمين الاستعلامات ← بحث cosine
على الـGPU مع دمج أعلى 100 ← مقاييس لكل استعلام ← bootstrap.
يقبل مسار نموذج مضبوط محلياً بدل اسم HF (مع تحديد البادئات).
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from config import (
    CACHE_DIR,
    CORPUS_SHARDS,
    ENCODE_BATCH,
    EVAL_DEPTH,
    MAX_SEQ_LEN,
    MODEL_SPECS,
    RAW_DIR,
    RESULTS_DIR,
    SEARCH_CHUNK,
)
from metrics import ndcg_at_k, read_corpus, read_qrels, read_topics, recall_at_k

BLOCK = 200_000  # حجم الكتلة المحفوظة: توازن بين تكرار العمل عند الانقطاع وعدد الملفات
BOOTSTRAP_ROUNDS = 2000


def safe_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def embed_corpus(model, passage_prefix: str, cache: Path, max_passages: int) -> list[str]:
    """يضمّن المقاطع كتلاً ويحفظها؛ يعيد قائمة docid بترتيب الصفوف."""
    cache.mkdir(parents=True, exist_ok=True)
    docids: list[str] = []
    block: list[str] = []
    block_no = 0

    def flush() -> None:
        nonlocal block, block_no
        path = cache / f"block_{block_no:04d}.npy"
        if not path.exists():
            t0 = time.time()
            vecs = model.encode(block, batch_size=ENCODE_BATCH, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
            np.save(path, vecs.astype(np.float16))
            print(f"… كتلة {block_no}: {len(block)} مقطع في {time.time() - t0:.0f}ث", flush=True)
        block, block_no = [], block_no + 1

    shards = [RAW_DIR / s for s in CORPUS_SHARDS]
    for docid, title, text in read_corpus(shards):
        if max_passages and len(docids) >= max_passages:
            break
        docids.append(docid)
        block.append(passage_prefix + f"{title} {text}")
        if len(block) == BLOCK:
            flush()
    if block:
        flush()
    return docids


def search(corpus_blocks: list[Path], q_vecs: np.ndarray, depth: int):
    """أعلى `depth` لكل استعلام بدمج النتائج عبر كتل المقاطع. تعيد (فهارس، درجات)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # fp16 على GPU فقط: ضرب المصفوفات بنصف الدقة على المعالج بطيء/غير مدعوم
    dt = np.float16 if dev == "cuda" else np.float32
    q = torch.from_numpy(q_vecs.astype(dt)).to(dev)
    best_s = torch.full((q.shape[0], depth), -1e9, device=dev, dtype=torch.float32)
    best_i = torch.zeros((q.shape[0], depth), device=dev, dtype=torch.int64)
    offset = 0
    for path in corpus_blocks:
        block = np.load(path)
        for start in range(0, len(block), SEARCH_CHUNK):
            chunk = torch.from_numpy(block[start : start + SEARCH_CHUNK].astype(dt)).to(dev)
            scores = (q @ chunk.T).float()
            s, i = scores.topk(min(depth, scores.shape[1]), dim=1)
            all_s = torch.cat([best_s, s], dim=1)
            all_i = torch.cat([best_i, i + offset + start], dim=1)
            best_s, idx = all_s.topk(depth, dim=1)
            best_i = all_i.gather(1, idx)
        offset += len(block)
    return best_i.cpu().numpy(), best_s.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="اسم HF أو مسار نموذج محلي")
    ap.add_argument("--query-prefix", default=None)
    ap.add_argument("--passage-prefix", default=None)
    ap.add_argument("--max-passages", type=int, default=0, help="للتجربة السريعة فقط؛ نتائجها غير معيارية")
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()

    spec = MODEL_SPECS.get(args.model, {"query": "", "passage": ""})
    qp = spec["query"] if args.query_prefix is None else args.query_prefix
    pp = spec["passage"] if args.passage_prefix is None else args.passage_prefix

    topics_path = RAW_DIR / f"miracl-v1.0-ar/topics/topics.miracl-v1.0-ar-{args.split}.tsv"
    qrels_path = RAW_DIR / f"miracl-v1.0-ar/qrels/qrels.miracl-v1.0-ar-{args.split}.tsv"
    if not topics_path.exists():
        sys.exit(f"لا توجد بيانات: شغّل 01_download_data.py أولاً ({topics_path})")
    topics, qrels = read_topics(topics_path), read_qrels(qrels_path)
    # استعلام بلا أي مقطع صالح لا يُعرَّف له nDCG فيُستبعد
    qids = [q for q in topics if any(r > 0 for r in qrels.get(q, {}).values())]

    # استيراد كسول: المكتبة ثقيلة
    from sentence_transformers import SentenceTransformer

    import torch

    device = os.environ.get("AFT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(args.model, device=device)
    model.max_seq_length = MAX_SEQ_LEN
    if device == "cuda":
        model.half()
    print(f"◄ الجهاز: {device}", flush=True)

    smoke = bool(args.max_passages)
    cache = CACHE_DIR / (safe_name(args.model) + ("-smoke" if smoke else ""))
    t0 = time.time()
    docids = embed_corpus(model, pp, cache, args.max_passages)
    blocks = sorted(cache.glob("block_*.npy"))
    encode_s = time.time() - t0

    q_vecs = model.encode([qp + topics[q] for q in qids], batch_size=ENCODE_BATCH,
                          normalize_embeddings=True, convert_to_numpy=True)
    idx, _ = search(blocks, q_vecs, EVAL_DEPTH)

    ndcgs, recalls = [], []
    for row, qid in zip(idx, qids):
        ranked = [docids[j] for j in row]
        ndcgs.append(ndcg_at_k(ranked, qrels[qid], 10))
        recalls.append(recall_at_k(ranked, qrels[qid], 100))
    ndcgs, recalls = np.array(ndcgs), np.array(recalls)

    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(qids), size=(BOOTSTRAP_ROUNDS, len(qids)))
    ci = lambda a: [float(np.percentile(a[pick].mean(axis=1), 2.5)), float(np.percentile(a[pick].mean(axis=1), 97.5))]
    result = {
        "model": args.model, "split": args.split, "queries": len(qids), "passages": len(docids),
        "ndcg@10": float(ndcgs.mean()), "ndcg@10_ci": ci(ndcgs),
        "recall@100": float(recalls.mean()), "recall@100_ci": ci(recalls),
        "max_seq_len": MAX_SEQ_LEN, "fp16": device == "cuda", "device": device, "encode_seconds": round(encode_s),
        "smoke": smoke, "date": date.today().isoformat(),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / (safe_name(args.model) + ("-smoke" if smoke else "") + f"-{args.split}.json")
    # القيم لكل استعلام تتيح مقارنة مقترنة بين النماذج (الفرق على نفس الأسئلة) في 05_paired.py
    out.with_suffix(".perquery.json").write_text(
        json.dumps({"qids": qids, "ndcg@10": ndcgs.tolist(), "recall@100": recalls.tolist()}), encoding="utf-8")
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
