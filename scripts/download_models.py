#!/usr/bin/env python
"""
Download the Hugging Face models into the local cache (HF_HOME).

Run at image-build time so containers start offline and fast, instead of
fetching ~130 MB from the Hub on every cold start:

    HF_HOME=/opt/hf python scripts/download_models.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from App.config.base import BaseConfig  # noqa: E402


def main() -> int:
    from transformers import AutoModel, AutoTokenizer

    name, rev = BaseConfig.EMBEDDING_MODEL_NAME, BaseConfig.EMBEDDING_MODEL_REVISION
    print(f"Downloading {name}@{rev} ...")
    AutoTokenizer.from_pretrained(name, revision=rev)
    AutoModel.from_pretrained(name, revision=rev)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
