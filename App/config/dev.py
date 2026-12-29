"""Development configuration."""
from .base import BaseConfig


class DevConfig(BaseConfig):
    DEBUG = True
    ENV = "development"
    VECTOR_DB_TYPE = "faiss"
    LOG_LEVEL = "DEBUG"
