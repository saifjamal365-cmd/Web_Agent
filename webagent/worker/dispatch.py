"""Send a task to the worker (Celery), or to the API's own worker threads when WA_INLINE=1.

Inline mode runs up to settings.workers tasks at the same time, each in its own browser. The waiting line is
first come, first served, except that one account never runs more than settings.per_user tasks at once: its
next task waits and others go first (6 Dec: on the server one task at a time blocked every other account).
"""
from __future__ import annotations

import logging
import threading

from webagent.config import settings

log = logging.getLogger(__name__)
_cv = threading.Condition()
_waiting: list[tuple[str, bool, str | None]] = []   # (task id, resume, owner account) in arrival order
_running: dict[str, str | None] = {}                # task id -> owner account
_threads: list[threading.Thread] = []


def _owner(task_id: str) -> str | None:
    from webagent.store import db

    return (db.get_task(task_id) or {}).get("user_id")


def _may_start(owner: str | None) -> bool:
    """Accounts off (owner None): one person, no limit. Else at most per_user tasks of this account at once."""
    return owner is None or sum(1 for o in _running.values() if o == owner) < settings.per_user


def _pick() -> tuple[str, bool, str | None] | None:
    """The oldest waiting task whose account may start one more (call with _cv held)."""
    for i, item in enumerate(_waiting):
        if item[0] not in _running and _may_start(item[2]):
            return _waiting.pop(i)
    return None


def _loop() -> None:
    from webagent import runner

    while True:
        with _cv:
            item = _pick()
            while item is None:
                _cv.wait()
                item = _pick()
            task_id, resume, owner = item
            _running[task_id] = owner
        try:
            runner.run_task(task_id, resume=resume)
        except Exception:
            log.exception("inline task %s failed", task_id)
        finally:
            with _cv:
                _running.pop(task_id, None)
                _cv.notify_all()


def _ensure_threads() -> None:
    alive = [t for t in _threads if t.is_alive()]
    _threads[:] = alive
    for i in range(len(alive), settings.workers):
        t = threading.Thread(target=_loop, name=f"webagent-worker-{i + 1}", daemon=True)
        t.start()
        _threads.append(t)


def submit(task_id: str, resume: bool = False) -> None:
    if settings.inline:
        owner = _owner(task_id)
        with _cv:
            if not any(w[0] == task_id for w in _waiting):
                _waiting.append((task_id, resume, owner))
            _ensure_threads()
            _cv.notify_all()
        return
    from webagent.worker.celery_app import run_task_job

    run_task_job.apply_async(args=[task_id, resume], queue="webagent")


def position(task_id: str) -> int | None:
    """Place in the waiting line (1 = next), counting only tasks that would start before this one.
    None when it is not waiting here (running, finished, or Celery mode: see db.queue_position)."""
    if not settings.inline:
        from webagent.store import db

        return db.queue_position(task_id)
    with _cv:
        ids = [w[0] for w in _waiting]
        if task_id not in ids:
            return None
        return ids.index(task_id) + 1


def busy() -> dict:
    """How many run and wait now (inline mode), for /api/health."""
    with _cv:
        return {"running": len(_running), "waiting": len(_waiting), "workers": settings.workers}


def queue_ok() -> str:
    if settings.inline:
        return "inline"
    try:
        import redis

        redis.Redis.from_url(settings.redis_url, socket_connect_timeout=2).ping()
        return "ok"
    except Exception as exc:
        return f"error: {type(exc).__name__}"
