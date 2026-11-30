"""Take over: the person's clicks and keys on the live view, carried from the API to the worker's browser.

The person may type a password, so events are never written to the database, a log or a trace: they live a few
seconds in memory (one process: inline mode) or in a Redis list that expires (API and worker apart).
"""
from __future__ import annotations

import json
import logging
import re
import threading
from collections import defaultdict

from webagent.config import settings

log = logging.getLogger(__name__)

TTL = 30          # seconds an event may wait for the worker
MAX_BATCH = 200   # events per request
MAX_TEXT = 500    # characters per text event

# Keys the page may press (with Control/Shift/Alt/Meta in front). Anything else is ignored.
KEYS = {"Enter", "Backspace", "Tab", "Escape", "Delete", "Home", "End", "PageUp", "PageDown", "ArrowUp",
        "ArrowDown", "ArrowLeft", "ArrowRight", "Space"}
_COMBO = re.compile(r"^((Control|Shift|Alt|Meta)\+){0,3}([A-Za-z0-9]|" + "|".join(sorted(KEYS)) + r")$")

_mem: dict[str, list] = defaultdict(list)
_lock = threading.Lock()
_redis = None


def _key(task_id: str) -> str:
    return f"wa:takeover:{task_id}"


def _r():
    global _redis
    if _redis is None:
        import redis
        _redis = redis.Redis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2)
    return _redis


def clean(events: list) -> list[dict]:
    """Only well-formed events: click/dblclick/move (x, y), scroll (x, y, dy), key (a known key), text."""
    out = []
    for e in (events or [])[:MAX_BATCH]:
        if not isinstance(e, dict):
            continue
        kind = e.get("type")
        try:
            if kind in ("click", "dblclick", "move"):
                out.append({"type": kind, "x": float(e["x"]), "y": float(e["y"])})
            elif kind == "scroll":
                out.append({"type": "scroll", "x": float(e.get("x", 0)), "y": float(e.get("y", 0)),
                            "dy": max(-3000.0, min(3000.0, float(e.get("dy", 0))))})
            elif kind == "key" and isinstance(e.get("key"), str) and _COMBO.match(e["key"]):
                out.append({"type": "key", "key": e["key"]})
            elif kind == "text" and isinstance(e.get("text"), str) and e["text"]:
                out.append({"type": "text", "text": e["text"][:MAX_TEXT]})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def push(task_id: str, events: list[dict]) -> None:
    if not events:
        return
    if settings.inline:
        with _lock:
            _mem[task_id].extend(events)
        return
    r = _r()
    pipe = r.pipeline()
    pipe.rpush(_key(task_id), *[json.dumps(e) for e in events])
    pipe.expire(_key(task_id), TTL)
    pipe.execute()


def pop(task_id: str) -> list[dict]:
    if settings.inline:
        with _lock:
            return _mem.pop(task_id, [])
    try:
        pipe = _r().pipeline()
        pipe.lrange(_key(task_id), 0, -1)
        pipe.delete(_key(task_id))
        raw, _ = pipe.execute()
    except Exception as exc:  # the live view must never stop a task
        log.warning("take-over events could not be read: %s", type(exc).__name__)
        return []
    return [json.loads(x) for x in raw]


def drop(task_id: str) -> None:
    """Forget events nobody will play (take-over ended)."""
    if settings.inline:
        with _lock:
            _mem.pop(task_id, None)
        return
    try:
        _r().delete(_key(task_id))
    except Exception:
        pass
