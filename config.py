# -*- coding: utf-8 -*-
"""الإعدادات. عدّل هنا فقط عند تغيير البيانات أو النماذج أو إعدادات القياس والتدريب."""

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent

# كل البيانات والنماذج والتضمينات خارج الريبو (حجمها بالجيجابايت)
DATA_DIR = Path(os.environ.get("AFT_DATA_DIR", _HERE.parent / "arabic-retrieval-finetune-data"))
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "embeddings"
RESULTS_DIR = _HERE / "results"

# MIRACL v1.0 (Apache-2.0): مقاطع ويكيبيديا العربية + استعلامات مع أحكام صلة
MIRACL_REPO = "miracl/miracl"
MIRACL_CORPUS_REPO = "miracl/miracl-corpus"
MIRACL_FILES = [
    "miracl-v1.0-ar/topics/topics.miracl-v1.0-ar-dev.tsv",
    "miracl-v1.0-ar/qrels/qrels.miracl-v1.0-ar-dev.tsv",
    "miracl-v1.0-ar/topics/topics.miracl-v1.0-ar-train.tsv",
    "miracl-v1.0-ar/qrels/qrels.miracl-v1.0-ar-train.tsv",
]
CORPUS_SHARDS = [f"miracl-corpus-v1.0-ar/docs-{i}.jsonl.gz" for i in range(5)]

# نموذج → بادئات الاستعلام/المقطع (e5 يتطلب البادئتين وإلا تنخفض الدقة بصمت)
MODEL_SPECS: dict[str, dict[str, str]] = {
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": {"query": "", "passage": ""},
    "intfloat/multilingual-e5-small": {"query": "query: ", "passage": "passage: "},
    "BAAI/bge-m3": {"query": "", "passage": ""},
}

# طول واحد لكل النماذج كي لا يتفاوت القص بين خط الأساس والمضبوط.
# MiniLM مدرَّب على 128 لكن موضعاته تدعم 512؛ 256 يغطي أغلب مقاطع MIRACL
MAX_SEQ_LEN = 256
ENCODE_BATCH = 256

EVAL_DEPTH = 100  # عمق البحث: يكفي لـ nDCG@10 و Recall@100
SEARCH_CHUNK = 500_000  # مقاطع تُقارَن دفعة واحدة على الـGPU كي لا تتجاوز الذاكرة

# Mr.TyDi-ar (Apache-2.0): استعلامات TyDi QA العربية مع موجبات وسلبيات BM25 مضمَّنة النص
MRTYDI_REPO = "castorini/mr-tydi"
MRTYDI_TRAIN_FILE = "mrtydi-v1.1-arabic/train.jsonl.gz"

# ── التدريب ──
BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FINETUNED_DIR = DATA_DIR / "models" / "minilm-miracl-ar"
# سلبيات صعبة: أحكام صلة 0 الصريحة في MIRACL (مقاطع استرجعها BM25 وحكم المقيّمون بعدم صلتها)؛
# أصعب من العشوائية وبلا خطر «سلبي كاذب» لأنها مُحكَّمة بشرياً
HARD_NEG_PER_QUERY = 1
EPOCHS = 1  # فوق 1 يرتفع خطر التحفّظ على بيانات صغيرة (6 آلاف زوج)؛ يُرفع فقط إن دلّ منحنى التطوير
TRAIN_BATCH = 64  # MNRL: السلبيات داخل الدفعة تزيد مع حجمها فيتحسن الإشارة
LEARNING_RATE = 2e-5
TRAIN_SEED = 0
