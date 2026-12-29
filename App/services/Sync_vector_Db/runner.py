"""
Single-flight runner for the vector sync.

Guarantees at most ONE sync runs at a time *within this process* and lets a
caller (the REST endpoint, the scheduler, a CLI) start one without blocking.
Cross-process/cross-replica exclusion is the job of the deployment: run exactly
one scheduler (see Docs/08-deployment-and-cicd.md).
"""
import threading
from typing import Any, Callable, Dict, Optional

from App.observability import metrics
from App.observability.logger import get_logger

logger = get_logger(__name__)


class SyncRunner:
    def __init__(self, service_factory: Optional[Callable[[], Any]] = None):
        self._service_factory = service_factory
        self._lock = threading.Lock()
        self.last_result: Optional[Dict[str, Any]] = None
        self.last_error: Optional[str] = None

    def _make_service(self):
        if self._service_factory is not None:
            return self._service_factory()
        from App.services.Sync_vector_Db.sync_db_service import SyncService
        return SyncService()

    @property
    def running(self) -> bool:
        return self._lock.locked()

    def run_blocking(self, full: bool = False) -> Optional[Dict[str, Any]]:
        """Run now in this thread. Returns None if a sync is already running."""
        if not self._lock.acquire(blocking=False):
            logger.info("Sync already running; skipping this trigger")
            return None
        try:
            try:
                self.last_result = self._make_service().sync_products(full=full)
                self.last_error = None
            except Exception as exc:  # noqa: BLE001
                self.last_error = type(exc).__name__
                metrics.SYNC_RUNS.labels(result="error").inc()
                logger.exception("Vector sync failed")
                raise
            return self.last_result
        finally:
            self._lock.release()

    def trigger(self, full: bool = False) -> str:
        """Start a sync in a background thread. Returns "started" | "already_running"."""
        if self.running:
            return "already_running"

        def _target():
            try:
                self.run_blocking(full=full)
            except Exception:  # already logged in run_blocking
                pass

        threading.Thread(target=_target, name="vector-sync", daemon=True).start()
        return "started"


sync_runner = SyncRunner()
