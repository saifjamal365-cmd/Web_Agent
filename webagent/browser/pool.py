"""One browser per chat, not per task (user 16 Dec: "if a new task comes it drops the whole plan and restarts the Edge
browser"). When a task ends, its worker thread keeps the browser open for a few minutes, tied to the chat; the next
task of that chat takes it, with the same tabs, the same page and the same filled-in fields.

Playwright's browser can only be used from the thread that opened it, so each worker thread keeps its own: at most
one waiting browser per thread (memory stays as before: one browser per worker), and the dispatcher sends a chat's
next task to the thread that holds its browser (`holder`). WA_KEEP_BROWSER_S sets how long (0 turns it off).
"""
from __future__ import annotations

import logging
import os
import threading
import time

log = logging.getLogger(__name__)

_local = threading.local()          # this thread's waiting browser: (chat, browser, kept at)
_lock = threading.Lock()
_holders: dict[str, str] = {}       # chat -> the name of the thread that keeps its browser


def keep_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("WA_KEEP_BROWSER_S", "300")))
    except ValueError:
        return 300.0


def _me() -> str:
    return threading.current_thread().name


def holder(conv: str | None) -> str | None:
    """The thread that keeps this chat's browser, if one does."""
    if not conv:
        return None
    with _lock:
        return _holders.get(conv)


def chat_of(thread_name: str | None) -> str | None:
    """The chat whose browser this thread keeps, if any."""
    with _lock:
        return next((c for c, t in _holders.items() if t == thread_name), None)


def holding_threads() -> set[str]:
    with _lock:
        return set(_holders.values())


def _forget(conv: str) -> None:
    with _lock:
        if _holders.get(conv) == _me():
            _holders.pop(conv, None)


def _close(browser) -> None:
    try:
        browser.close()
    except Exception as exc:   # closing is best effort
        log.info("A kept browser did not close cleanly: %s", exc)


def drop() -> None:
    """Close this thread's waiting browser (another chat's task runs here now, or it waited too long)."""
    held = getattr(_local, "held", None)
    _local.held = None
    if held:
        _forget(held[0])
        _close(held[1])


def sweep() -> None:
    """Close this thread's waiting browser when its time is up."""
    held = getattr(_local, "held", None)
    if held and time.monotonic() - held[2] > keep_seconds():
        log.info("The browser of chat %s waited %.0f s with no new task: closed", held[0], keep_seconds())
        drop()


def take(conv: str | None, task_id: str, *, live_dir=None, downloads_dir=None):
    """This chat's waiting browser for its next task (None when there is none in this thread). A waiting browser of
    another chat is closed first, so a thread never holds two."""
    held = getattr(_local, "held", None)
    if not held:
        return None
    if not conv or held[0] != conv or time.monotonic() - held[2] > keep_seconds() or not held[1].alive():
        drop()
        return None
    _local.held = None
    _forget(conv)
    browser = held[1]
    browser.adopt(task_id, live_dir=live_dir, downloads_dir=downloads_dir)
    log.info("Task %s goes on in the browser its chat already has open (%s)", task_id, browser.url or "no page")
    return browser


def keep(conv: str | None, browser) -> bool:
    """Keep `browser` open for the chat's next task. False when it cannot be kept (then the caller closes it)."""
    if not conv or keep_seconds() <= 0 or browser is None or not browser.alive():
        return False
    drop()   # one waiting browser per thread
    _local.held = (conv, browser, time.monotonic())
    with _lock:
        _holders[conv] = _me()
    return True


def held_chat() -> str | None:
    """The chat whose browser waits in this thread (for tests and logs)."""
    held = getattr(_local, "held", None)
    return held[0] if held else None
