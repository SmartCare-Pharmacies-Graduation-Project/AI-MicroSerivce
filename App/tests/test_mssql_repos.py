from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from App.models.vector_sync_state import Base as SyncBase
from App.utils.exceptions import ConfigurationError


class TestConnection:
    def test_importing_does_not_need_a_connection_string(self):
        """Regression: the engine used to be built at import, crashing gunicorn when MSSQL was unconfigured."""
        import importlib
        import App.repositories.mssql.connection as conn
        importlib.reload(conn)

    def test_engine_is_lazy_and_cached_and_configurable(self, monkeypatch):
        from App.config.base import BaseConfig
        from App.repositories.mssql import connection
        connection.get_engine.cache_clear()
        monkeypatch.setattr(BaseConfig, "MSSQL_CONNECTION_STRING", None)
        with pytest.raises(ConfigurationError):
            connection.get_engine()
        monkeypatch.setattr(BaseConfig, "MSSQL_CONNECTION_STRING", "mssql+pyodbc://example")
        with patch.object(connection, "create_engine") as spy:
            first, second = connection.get_engine(), connection.get_engine()
        assert first is second and spy.call_count == 1
        assert spy.call_args.args[0] == "mssql+pyodbc://example" and spy.call_args.kwargs["pool_pre_ping"] is True
        connection.get_engine.cache_clear()
        connection._session_factory.cache_clear()


@pytest.fixture
def sync_repo():
    """The real VectorSyncStateRepository on an in-memory SQLite database."""
    engine = create_engine("sqlite://")
    SyncBase.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    with patch("App.repositories.mssql.sync_state_repo.get_session", return_value=session):
        from App.repositories.mssql.sync_state_repo import VectorSyncStateRepository
        yield VectorSyncStateRepository()
    session.close()


class TestSyncStateRepository:
    def test_unknown_entity_has_no_watermark(self, sync_repo):
        assert sync_repo.get_last_sync("products") is None

    def test_update_inserts_then_updates(self, sync_repo):
        first = datetime(2026, 1, 1, 12, 0)
        second = datetime(2026, 2, 1, 12, 0)
        sync_repo.update_last_sync("products", first)
        assert sync_repo.get_last_sync("products") == first
        sync_repo.update_last_sync("products", second)
        assert sync_repo.get_last_sync("products") == second
        from App.models.vector_sync_state import VectorSyncState
        assert sync_repo.session.query(VectorSyncState).count() == 1

    def test_entities_are_independent(self, sync_repo):
        sync_repo.update_last_sync("products", datetime(2026, 1, 1))
        assert sync_repo.get_last_sync("categories") is None

    def test_insert_new_is_idempotent(self, sync_repo):
        sync_repo.insert_new("products")
        sync_repo.insert_new("products")
        assert sync_repo.get_last_sync("products") is None
        from App.models.vector_sync_state import VectorSyncState
        assert sync_repo.session.query(VectorSyncState).count() == 1

    def test_database_errors_are_contained(self, sync_repo):
        from sqlalchemy.exc import OperationalError
        sync_repo.session = MagicMock()
        sync_repo.session.query.side_effect = OperationalError("q", {}, Exception("db down"))
        assert sync_repo.get_last_sync("products") is None            # falls back to a full sync
        sync_repo.update_last_sync("products", datetime(2026, 1, 1))  # must not raise
        sync_repo.session.rollback.assert_called()


class TestProductRepository:
    def _orm_product(self, **over):
        base = dict(
            ProductId="11111111-1111-1111-1111-111111111111", NameEn="Aspirin", NameAr=None,
            CategoryId="c", CompanyId="co", Description="d", MedicalDescription="m", Tags="t",
            AverageRating=None, TotalRatings=None, DiscountPercentage=None, ActiveIngredients="asa",
            SideEffects=None, Contraindications=None, Smiles=None, Price=None, IsDeleted=None,
            IsAvailable=1, DosageForm=None,
            CreatedAt=datetime(2026, 1, 1, tzinfo=timezone.utc), UpdatedAt=datetime(2026, 1, 2, tzinfo=timezone.utc),
        )
        base.update(over)
        return SimpleNamespace(**base)

    def test_converts_orm_rows_to_schemas_with_null_safe_defaults(self):
        session = MagicMock()
        session.query.return_value.all.return_value = [self._orm_product()]
        with patch("App.repositories.mssql.product_repo.get_session", return_value=session):
            from App.repositories.mssql.product_repo import ProductRepository
            (drug,) = ProductRepository().get_products_for_sync(None)
        assert drug.NameEn == "Aspirin" and drug.Price == 0 and drug.TotalRatings == 0
        assert drug.IsAvailable is True and drug.IsDeleted is False
        session.query.return_value.filter.assert_not_called()          # no watermark -> full table
        session.close.assert_called_once()

    def test_incremental_query_filters_and_always_closes_the_session(self):
        session = MagicMock()
        session.query.return_value.filter.return_value.all.side_effect = RuntimeError("boom")
        with patch("App.repositories.mssql.product_repo.get_session", return_value=session):
            from App.repositories.mssql.product_repo import ProductRepository
            with pytest.raises(RuntimeError):
                ProductRepository().get_products_for_sync(datetime(2026, 1, 1))
        session.query.return_value.filter.assert_called_once()
        session.close.assert_called_once()
