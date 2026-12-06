"""Celery worker: each worker process runs one browser task; --concurrency=N runs N at once (WA_WORKERS).

Windows: celery -A webagent.worker.celery_app worker --pool=solo -l info
Linux:   celery -A webagent.worker.celery_app worker --concurrency=4 -l info  (or more worker machines)

One account never runs more than WA_PER_USER tasks at once: its next task goes back to the queue for a short
while, so the free browsers serve the other people first.
"""
from __future__ import annotations

import logging

from celery import Celery
from celery.signals import worker_ready

from webagent.config import settings

app = Celery("webagent", broker=settings.redis_url)
app.conf.update(
    task_serializer="json", accept_content=["json"], worker_prefetch_multiplier=1, task_acks_late=False,
    broker_connection_retry_on_startup=True, worker_hijack_root_logger=False,
    task_default_queue="webagent",
    beat_schedule={"watches-every-minute": {"task": "webagent.watch_tick", "schedule": 60.0,
                                            "options": {"queue": "webagent", "expires": 55}}},
)
log = logging.getLogger(__name__)


@app.task(name="webagent.watch_tick")
def watch_tick() -> int:
    from webagent.scheduler import tick

    return len(tick())


PER_USER_WAIT = 10   # seconds before a task over the per-account limit is tried again


@app.task(name="webagent.run_task", bind=True, max_retries=None)
def run_task_job(self, task_id: str, resume: bool = False) -> str:
    from webagent.runner import run_task
    from webagent.store import db

    task = db.get_task(task_id)
    owner = (task or {}).get("user_id")
    if task and not resume and owner and db.running_count(owner, except_id=task_id) >= settings.per_user:
        raise self.retry(countdown=PER_USER_WAIT)

    result = run_task(task_id, resume=resume)
    return result.get("status", "unknown") if result else "missing"


@worker_ready.connect
def _resume_unfinished(**_):
    """Tasks that were running when a worker stopped continue from their LangGraph checkpoint."""
    import threading

    from webagent import tracing
    from webagent.store import db

    threading.Thread(target=tracing.warm, daemon=True, name="tracing-warm").start()

    for t in db.list_tasks(limit=200):
        if t["status"] in ("running", "waiting_approval", "waiting_user"):
            last = db.last_interaction(t["id"])
            if t["status"] != "running" and last and last["parked"] and not last["decided_at"]:
                continue  # waits for the person without a browser: their answer starts it
            log.info("Resuming unfinished task %s", t["id"])
            run_task_job.apply_async(args=[t["id"], True], queue="webagent")
