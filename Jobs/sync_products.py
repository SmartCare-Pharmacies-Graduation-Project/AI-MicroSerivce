"""
Product vector sync — the MSSQL -> vector DB job.

Three ways to run it:

1. Embedded scheduler (legacy default). gunicorn_conf.on_starting() calls
   ``start_vector_sync_scheduler()``; it syncs shortly after boot and then daily.
   Controlled by SYNC_SCHEDULER_ENABLED / SYNC_RUN_ON_STARTUP / SYNC_CRON_*.
   The first run happens on a background thread: it no longer blocks the web
   server from binding its port (it used to run synchronously and delay start-up
   by however long the sync took — or forever if MSSQL was unreachable).

2. One-shot CLI, ideal for a cron job / Kubernetes CronJob / CI:
       python -m Jobs.sync_products            # incremental
       python -m Jobs.sync_products --full     # re-embed everything

3. Dedicated scheduler process (recommended in production):
       python -m Jobs.sync_products --scheduler
   Run exactly one of these, and set SYNC_SCHEDULER_ENABLED=false on the web
   replicas. A heavy embedding job inside the gunicorn master is a poor idea:
   every replica would run it, and the master forks replacement workers while
   PyTorch/OpenMP threads may be busy.
"""
import argparse
import atexit
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from App.observability.logger import get_logger

logger = get_logger(__name__)


def _settings():
    from App.config.base import BaseConfig
    return BaseConfig


def run_sync_once(full: bool = False) -> Optional[dict]:
    from App.services.Sync_vector_Db.runner import sync_runner
    return sync_runner.run_blocking(full=full)


def start_vector_sync_scheduler(config=None):
    """
    Start the APScheduler background scheduler. Returns it, or None when
    disabled. Never raises and never blocks.
    """
    from apscheduler.schedulers.background import BackgroundScheduler

    config = config or _settings()
    if not config.SYNC_SCHEDULER_ENABLED:
        logger.info("Vector sync scheduler disabled (SYNC_SCHEDULER_ENABLED=false)")
        return None

    scheduler = BackgroundScheduler(timezone="UTC")

    def sync_job():
        try:
            run_sync_once()
        except Exception:  # noqa: BLE001 — a failed sync must not kill the scheduler
            logger.exception("Scheduled vector sync failed")

    if config.SYNC_RUN_ON_STARTUP:
        scheduler.add_job(
            sync_job, "date",
            run_date=datetime.now(timezone.utc) + timedelta(seconds=5),
            id="initial_vector_sync",
        )
    scheduler.add_job(
        sync_job, "cron",
        hour=config.SYNC_CRON_HOUR, minute=config.SYNC_CRON_MINUTE,
        id="daily_vector_sync", max_instances=1, coalesce=True,
    )
    scheduler.start()
    logger.info(
        "Vector sync scheduler started (daily %02d:%02d UTC, on-startup=%s)",
        config.SYNC_CRON_HOUR, config.SYNC_CRON_MINUTE, config.SYNC_RUN_ON_STARTUP,
    )
    atexit.register(lambda: scheduler.running and scheduler.shutdown(wait=False))
    return scheduler


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Sync products from MSSQL into the vector DB")
    parser.add_argument("--full", action="store_true", help="ignore the watermark; re-embed all products")
    parser.add_argument("--scheduler", action="store_true", help="run the scheduler in the foreground")
    args = parser.parse_args(argv)

    if args.scheduler:
        scheduler = start_vector_sync_scheduler()
        if scheduler is None:
            logger.error("Scheduler is disabled; nothing to run")
            return 1
        try:
            while True:
                time.sleep(3600)
        except (KeyboardInterrupt, SystemExit):
            scheduler.shutdown(wait=False)
            return 0

    try:
        stats = run_sync_once(full=args.full)
    except Exception:  # noqa: BLE001
        return 1
    if stats is None:
        return 0
    return 0 if stats.get("complete") else 2


if __name__ == "__main__":
    sys.exit(main())
