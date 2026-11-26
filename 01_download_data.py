# -*- coding: utf-8 -*-
"""المرحلة 1: تنزيل MIRACL-ar (استعلامات، أحكام صلة، مقاطع).

ينزّل إلى RAW_DIR ملفات الاستعلامات والـqrels لمجموعتي train و dev ومقاطع ويكيبيديا العربية.
قابل للاستئناف: hf_hub_download يتخطى الملف المكتمل.
"""

from huggingface_hub import hf_hub_download

from config import CORPUS_SHARDS, MIRACL_CORPUS_REPO, MIRACL_FILES, MIRACL_REPO, RAW_DIR


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(MIRACL_REPO, f) for f in MIRACL_FILES] + [(MIRACL_CORPUS_REPO, f) for f in CORPUS_SHARDS]
    for repo, filename in jobs:
        print(f"◄ {repo}/{filename}")
        hf_hub_download(repo, filename, repo_type="dataset", local_dir=RAW_DIR)
    print(f"✓ {len(jobs)} ملفات ← {RAW_DIR}")


if __name__ == "__main__":
    main()
