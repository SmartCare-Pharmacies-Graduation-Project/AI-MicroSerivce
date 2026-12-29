"""
MSSQL connection handling.

The SQLAlchemy engine is created lazily, on first use. Previously it was built
at import time, so merely importing this module (which gunicorn_conf.py does,
via the sync job) crashed the whole process whenever MSSQL_CONNECTION_STRING
was unset — even in deployments that don't touch MSSQL at all.
"""
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from App.config.base import BaseConfig
from App.utils.exceptions import ConfigurationError


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    if not BaseConfig.MSSQL_CONNECTION_STRING:
        raise ConfigurationError("MSSQL_CONNECTION_STRING is not set")
    return create_engine(
        BaseConfig.MSSQL_CONNECTION_STRING,
        pool_pre_ping=True,
        pool_recycle=1800,
        pool_size=10,
        max_overflow=20,
    )


@lru_cache(maxsize=1)
def _session_factory() -> sessionmaker:
    return sessionmaker(autocommit=False, autoflush=False, bind=get_engine())


def get_session() -> Session:
    return _session_factory()()
