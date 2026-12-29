"""
Gunicorn configuration tuned for a CPU-bound ML inference workload
(PyTorch embedding model + sklearn intent model).

Key decisions:

- ``preload_app = True`` loads the Flask app (and therefore the embedding model)
  ONCE in the master before forking. Workers share the model pages
  copy-on-write instead of each loading a full copy, and none pays a cold start.

- ``workers`` ≈ core count (not the I/O-bound 2N+1 rule): inference is CPU-bound,
  so extra workers only fight each other for cores. Override with WEB_CONCURRENCY.

- ``timeout`` raised from 30s to 120s: embedding / transcription / LLM calls can
  legitimately run longer, and a too-low value makes Gunicorn kill workers
  mid-request (random 502s).

- ``max_requests`` (+ jitter) recycles workers to bound slow memory growth.

- ``/dev/shm`` as the worker tmp dir avoids the classic "heartbeat blocked on
  slow disk in containers" false timeouts.

Everything is overridable with environment variables (see Docs/03-configuration.md).
"""
import multiprocessing
import os

bind = f"0.0.0.0:{os.getenv('PORT', '5000')}"

workers = int(os.getenv("WEB_CONCURRENCY", max(2, multiprocessing.cpu_count())))
threads = int(os.getenv("GUNICORN_THREADS", "2"))
worker_class = os.getenv("GUNICORN_WORKER_CLASS", "gthread")
worker_tmp_dir = os.getenv("GUNICORN_WORKER_TMP_DIR", "/dev/shm" if os.path.isdir("/dev/shm") else None)

timeout = int(os.getenv("GUNICORN_TIMEOUT", "120"))
graceful_timeout = int(os.getenv("GUNICORN_GRACEFUL_TIMEOUT", "30"))
keepalive = int(os.getenv("GUNICORN_KEEPALIVE", "5"))

max_requests = int(os.getenv("GUNICORN_MAX_REQUESTS", "500"))
max_requests_jitter = int(os.getenv("GUNICORN_MAX_REQUESTS_JITTER", "50"))

preload_app = True

# The app logs its own structured request line (with request id); Gunicorn's
# access log is off by default to avoid double logging. Set GUNICORN_ACCESSLOG=-
# to turn it back on.
accesslog = os.getenv("GUNICORN_ACCESSLOG") or None
errorlog = "-"
loglevel = os.getenv("GUNICORN_LOG_LEVEL", "info")


def on_starting(server):
    """Runs ONCE in the master, before workers are forked."""
    # Imported here, not at module top, so that a missing apscheduler/MSSQL setup
    # can never stop Gunicorn itself from loading this file.
    try:
        from Jobs.sync_products import start_vector_sync_scheduler

        start_vector_sync_scheduler()
    except Exception:  # noqa: BLE001
        server.log.exception("Could not start the vector sync scheduler; continuing without it")


def child_exit(server, worker):
    """Tidy Prometheus multiprocess files of a dead worker."""
    from App.observability.metrics import mark_process_dead

    mark_process_dead(worker.pid)
