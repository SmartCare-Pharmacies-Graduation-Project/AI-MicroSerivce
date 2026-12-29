"""
MSSQL -> vector DB synchronisation.

MSSQL is the system of record; the vector DB is a *derived* index that this
service keeps up to date. The sync is incremental (rows created/updated since
the last successful run) and idempotent (upserts), so it is always safe to
re-run.
"""
import time
from datetime import datetime, timezone
from typing import Any, Dict

from App.observability import metrics
from App.observability.logger import get_logger

logger = get_logger(__name__)


class SyncService:
    SYNC_NAME = "products"
    BATCH_SIZE = 100

    def __init__(self, product_repo=None, sync_state_repo=None, embedding_service=None, vector_repo=None):
        # Dependencies are injectable for tests; defaults are the real ones.
        # Imports are local so importing this module never needs MSSQL/torch.
        if product_repo is None:
            from App.repositories.mssql.product_repo import ProductRepository
            product_repo = ProductRepository()
        if sync_state_repo is None:
            from App.repositories.mssql.sync_state_repo import VectorSyncStateRepository
            sync_state_repo = VectorSyncStateRepository()
        if embedding_service is None:
            from App.services.EmbeddingService.embedding_service import EmbeddingService
            embedding_service = EmbeddingService()
        if vector_repo is None:
            from App.repositories.vector.repository_factory import get_repo
            vector_repo = get_repo()

        self.product_repo = product_repo
        self.sync_state_repo = sync_state_repo
        self.embeddingService = embedding_service
        self.vector_repo = vector_repo

    def sync_products(self, full: bool = False) -> Dict[str, Any]:
        """
        Run one sync pass.

        full=True ignores the stored watermark and re-embeds every product
        (needed after changing the embedding model).

        The watermark only advances when *every* product in the run was handled.
        Previously a failed embedding batch still advanced it, so those products
        were silently never retried. The new watermark is the time the run
        *started* (not finished), so a row updated while the run was in flight
        is picked up by the next run instead of being missed.
        """
        started_at = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        logger.info("Starting product vector sync job (full=%s)", full)

        last_sync = None if full else self.sync_state_repo.get_last_sync(self.SYNC_NAME)
        logger.info("Last sync time: %s", last_sync)

        products = self.product_repo.get_products_for_sync(last_sync)
        total_products = len(products)
        logger.info("Fetched %d products for sync", total_products)

        stats = {"processed": 0, "upserted": 0, "deleted": 0, "skipped": 0}

        for i in range(0, total_products, self.BATCH_SIZE):
            batch = products[i:i + self.BATCH_SIZE]
            batch_no = i // self.BATCH_SIZE + 1
            logger.info("Processing batch %d (%d products)", batch_no, len(batch))

            texts, ids, metadatas, to_delete = [], [], [], []

            for product in batch:
                stats["processed"] += 1
                product_id = str(product.ProductId)

                try:
                    if product.IsDeleted or not product.IsAvailable:
                        to_delete.append(product_id)
                        continue

                    # Build EVERYTHING first, then append all three lists together.
                    # Appending text/id before the metadata used to leave the lists
                    # misaligned when metadata construction failed, silently pairing
                    # the remaining ids with the wrong metadata.
                    text = self._build_embedding_text(product)
                    metadata = {
                        "product_id": product_id,
                        "category_id": str(product.CategoryId),
                        "company_id": str(product.CompanyId),
                        "is_available": product.IsAvailable,
                        "dosage_form": product.DosageForm,
                        "price": float(product.Price),
                        "discount_pct": float(product.DiscountPercentage),
                        "rating_avg": float(product.AverageRating),
                        "rating_count": int(product.TotalRatings),
                        "updated_at": product.UpdatedAt.isoformat(),
                        "created_at": product.CreatedAt.isoformat(),
                        "vector_version": "v1",
                        "source": "mssql",
                        # Used by the GNN interaction check; None until backfilled.
                        "smiles": product.Smiles,
                    }
                    texts.append(text)
                    ids.append(product_id)
                    metadatas.append(metadata)
                except Exception as exc:  # noqa: BLE001
                    stats["skipped"] += 1
                    logger.error("Failed to prepare product %s: %s", product_id, exc, exc_info=True)

            if to_delete:
                try:
                    self.vector_repo.delete(to_delete)
                    stats["deleted"] += len(to_delete)
                except Exception as exc:  # noqa: BLE001
                    stats["skipped"] += len(to_delete)
                    logger.error("Failed to delete %d vectors: %s", len(to_delete), exc, exc_info=True)

            if texts:
                try:
                    embeddings = self.embeddingService.embed_texts(texts)
                    self.vector_repo.add(vectors=embeddings, metadata=metadatas, ids=ids)
                    stats["upserted"] += len(ids)
                    logger.info("Upserted %d vectors in batch %d", len(ids), batch_no)
                except Exception as exc:  # noqa: BLE001
                    stats["skipped"] += len(texts)
                    logger.error("Failed to embed/upsert batch %d (%d products): %s",
                                 batch_no, len(ids), exc, exc_info=True)

        complete = stats["skipped"] == 0
        if complete:
            try:
                self.sync_state_repo.update_last_sync(self.SYNC_NAME, started_at)
                logger.info("Updated last sync timestamp: %s", started_at.isoformat())
            except Exception as exc:  # noqa: BLE001
                complete = False
                logger.error("Failed to update sync state: %s", exc, exc_info=True)
        else:
            logger.warning(
                "Sync finished with %d skipped product(s); watermark NOT advanced so they are retried",
                stats["skipped"],
            )

        stats["complete"] = complete
        stats["duration_seconds"] = round(time.perf_counter() - t0, 3)

        metrics.SYNC_RUNS.labels(result="success" if complete else "partial").inc()
        for outcome in ("upserted", "deleted", "skipped"):
            if stats[outcome]:
                metrics.SYNC_ITEMS.labels(outcome=outcome).inc(stats[outcome])
        if complete:
            metrics.SYNC_LAST_SUCCESS.set(time.time())

        logger.info("Product vector sync completed | Stats: %s", stats)
        return stats

    @staticmethod
    def _build_embedding_text(product) -> str:
        parts = [
            product.NameEn,
            product.NameAr or "",
            f"Description: {product.Description}",
            f"Medical Description: {product.MedicalDescription}",
            f"Active Ingredients: {product.ActiveIngredients}",
            f"Side Effects: {product.SideEffects or ''}",
            f"Contraindications: {product.Contraindications or ''}",
            f"Tags: {product.Tags}",
            f"Dosage Form: {product.DosageForm or ''}",
        ]
        return " | ".join(parts)
