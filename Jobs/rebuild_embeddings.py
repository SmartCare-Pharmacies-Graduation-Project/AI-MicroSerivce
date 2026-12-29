"""
Rebuild every embedding from scratch.

Run this after anything that changes the vector space:
    * a new embedding model / revision (EMBEDDING_MODEL_NAME, EMBEDDING_MODEL_REVISION)
    * changed text-building logic in SyncService._build_embedding_text
    * a changed EMBEDDING_DIM (the Qdrant collection is recreated on mismatch)

    python -m Jobs.rebuild_embeddings

It is a full sync (the watermark is ignored). Exit codes: 0 success,
2 finished with skipped products, 1 failed. Because upserts are idempotent it is
safe to interrupt and re-run.
"""
import sys

from Jobs.sync_products import main

if __name__ == "__main__":
    sys.exit(main(["--full"]))
