import threading
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from App.services.Sync_vector_Db.runner import SyncRunner
from App.services.Sync_vector_Db.sync_db_service import SyncService

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def product(pid, available=True, deleted=False):
    return SimpleNamespace(
        ProductId=pid, NameEn=f"name{pid}", NameAr=None, CategoryId="c", CompanyId="co",
        Description="d", MedicalDescription="m", Tags="t", AverageRating=4.5, TotalRatings=3,
        DiscountPercentage=0, ActiveIngredients="ai", SideEffects=None, Contraindications=None,
        Smiles="CCO", Price=9.5, IsDeleted=deleted, IsAvailable=available, DosageForm="tablet",
        CreatedAt=NOW, UpdatedAt=NOW,
    )


@pytest.fixture
def deps():
    d = SimpleNamespace(
        products=MagicMock(), state=MagicMock(), embedder=MagicMock(), vectors=MagicMock(),
    )
    d.state.get_last_sync.return_value = datetime(2025, 12, 1, tzinfo=timezone.utc)
    d.embedder.embed_texts.side_effect = lambda texts: np.ones((len(texts), 4))
    d.service = SyncService(d.products, d.state, d.embedder, d.vectors)
    return d


def test_upserts_available_and_deletes_unavailable_in_one_call(deps):
    deps.products.get_products_for_sync.return_value = [
        product("1"), product("2"), product("3", available=False), product("4", deleted=True),
    ]
    stats = deps.service.sync_products()
    assert (stats["processed"], stats["upserted"], stats["deleted"], stats["skipped"]) == (4, 2, 2, 0)
    deps.vectors.delete.assert_called_once_with(["3", "4"])           # one batched delete
    kwargs = deps.vectors.add.call_args.kwargs
    assert kwargs["ids"] == ["1", "2"] and kwargs["metadata"][0]["smiles"] == "CCO"
    deps.state.update_last_sync.assert_called_once()
    assert stats["complete"] is True


def test_watermark_is_the_run_start_time(deps):
    deps.products.get_products_for_sync.return_value = []
    before = datetime.now(timezone.utc)
    deps.service.sync_products()
    stamp = deps.state.update_last_sync.call_args.args[1]
    assert before <= stamp <= datetime.now(timezone.utc)


def test_failed_batch_does_not_advance_the_watermark(deps):
    """Regression: failed products used to be skipped forever because the watermark still moved."""
    deps.products.get_products_for_sync.return_value = [product("1"), product("2")]
    deps.embedder.embed_texts.side_effect = RuntimeError("model OOM")
    stats = deps.service.sync_products()
    assert stats["skipped"] == 2 and stats["complete"] is False
    deps.state.update_last_sync.assert_not_called()


def test_one_bad_product_does_not_sink_the_batch(deps):
    broken = product("2")
    broken.Price = "not-a-number"
    deps.products.get_products_for_sync.return_value = [product("1"), broken]
    stats = deps.service.sync_products()
    assert stats["upserted"] == 1 and stats["skipped"] == 1
    deps.state.update_last_sync.assert_not_called()


def test_full_sync_ignores_the_watermark(deps):
    deps.products.get_products_for_sync.return_value = []
    deps.service.sync_products(full=True)
    deps.products.get_products_for_sync.assert_called_once_with(None)
    deps.state.get_last_sync.assert_not_called()


def test_incremental_sync_passes_the_watermark(deps):
    deps.products.get_products_for_sync.return_value = []
    deps.service.sync_products()
    assert deps.products.get_products_for_sync.call_args.args[0] == deps.state.get_last_sync.return_value


def test_batches_of_batch_size(deps):
    deps.service.BATCH_SIZE = 2
    deps.products.get_products_for_sync.return_value = [product(str(i)) for i in range(5)]
    deps.service.sync_products()
    assert deps.vectors.add.call_count == 3


def test_embedding_text_contains_the_searchable_fields():
    text = SyncService._build_embedding_text(product("1"))
    assert "name1" in text and "Active Ingredients: ai" in text and "Dosage Form: tablet" in text


class TestRunner:
    def test_runs_and_records_result(self):
        svc = MagicMock()
        svc.sync_products.return_value = {"complete": True}
        runner = SyncRunner(lambda: svc)
        assert runner.run_blocking(full=True) == {"complete": True}
        svc.sync_products.assert_called_once_with(full=True)
        assert runner.last_result == {"complete": True} and runner.last_error is None

    def test_single_flight(self):
        gate, started = threading.Event(), threading.Event()
        svc = MagicMock()
        svc.sync_products.side_effect = lambda full=False: (started.set(), gate.wait(5), {"complete": True})[2]
        runner = SyncRunner(lambda: svc)
        assert runner.trigger() == "started"
        assert started.wait(5)
        assert runner.running and runner.trigger() == "already_running"
        assert runner.run_blocking() is None                          # second caller backs off
        gate.set()
        for _ in range(100):
            if not runner.running:
                break
            threading.Event().wait(0.02)
        assert svc.sync_products.call_count == 1 and not runner.running

    def test_failure_is_recorded_and_lock_released(self):
        svc = MagicMock()
        svc.sync_products.side_effect = RuntimeError("db down")
        runner = SyncRunner(lambda: svc)
        with pytest.raises(RuntimeError):
            runner.run_blocking()
        assert runner.last_error == "RuntimeError" and not runner.running


class TestJobs:
    def test_scheduler_disabled_returns_none(self):
        from Jobs.sync_products import start_vector_sync_scheduler
        assert start_vector_sync_scheduler(SimpleNamespace(SYNC_SCHEDULER_ENABLED=False)) is None

    def test_scheduler_registers_jobs_without_blocking(self):
        from Jobs.sync_products import start_vector_sync_scheduler
        cfg = SimpleNamespace(SYNC_SCHEDULER_ENABLED=True, SYNC_RUN_ON_STARTUP=True, SYNC_CRON_HOUR=3, SYNC_CRON_MINUTE=15)
        scheduler = start_vector_sync_scheduler(cfg)       # must return immediately (used to run the sync inline)
        try:
            assert {j.id for j in scheduler.get_jobs()} == {"initial_vector_sync", "daily_vector_sync"}
        finally:
            scheduler.shutdown(wait=False)

    def test_scheduler_without_startup_run(self):
        from Jobs.sync_products import start_vector_sync_scheduler
        cfg = SimpleNamespace(SYNC_SCHEDULER_ENABLED=True, SYNC_RUN_ON_STARTUP=False, SYNC_CRON_HOUR=2, SYNC_CRON_MINUTE=0)
        scheduler = start_vector_sync_scheduler(cfg)
        try:
            assert [j.id for j in scheduler.get_jobs()] == ["daily_vector_sync"]
        finally:
            scheduler.shutdown(wait=False)

    @pytest.mark.parametrize("stats,code", [({"complete": True}, 0), ({"complete": False}, 2), (None, 0)])
    def test_cli_exit_codes(self, monkeypatch, stats, code):
        import Jobs.sync_products as jobs
        monkeypatch.setattr(jobs, "run_sync_once", lambda full=False: stats)
        assert jobs.main([]) == code

    def test_cli_failure_and_full_flag(self, monkeypatch):
        import Jobs.sync_products as jobs
        seen = {}
        monkeypatch.setattr(jobs, "run_sync_once", lambda full=False: seen.setdefault("full", full) and {"complete": True})
        assert jobs.main(["--full"]) == 0 and seen["full"] is True
        monkeypatch.setattr(jobs, "run_sync_once", lambda full=False: (_ for _ in ()).throw(RuntimeError("x")))
        assert jobs.main([]) == 1

    def test_rebuild_job_is_a_full_sync(self, monkeypatch):
        import Jobs.rebuild_embeddings  # noqa: F401  (import must work without MSSQL/torch)
        import Jobs.sync_products as jobs
        calls = []
        monkeypatch.setattr(jobs, "run_sync_once", lambda full=False: calls.append(full) or {"complete": True})
        import runpy
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_module("Jobs.rebuild_embeddings", run_name="__main__")
        assert exit_info.value.code == 0 and calls == [True]
