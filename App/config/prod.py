"""Production configuration."""
from .base import BaseConfig


class ProdConfig(BaseConfig):
    DEBUG = False
    ENV = "production"
    # Production default is Qdrant; set VECTOR_DB_TYPE explicitly to override.
    VECTOR_DB_TYPE = BaseConfig.VECTOR_DB_TYPE if BaseConfig.VECTOR_DB_TYPE != "faiss" else "qdrant"
    LOG_LEVEL = "INFO"
    # NOTE: the previous implementation defined SECRET_KEY as a @property here.
    # Flask's config.from_object() reads *class* attributes, so it received the
    # property object instead of a string and the guard never ran. Misconfig is
    # now reported by BaseConfig.readiness_warnings() at boot.
