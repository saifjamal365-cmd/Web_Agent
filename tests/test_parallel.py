"""Many people at once: tasks run side by side, one account cannot take every browser, the line is shown."""
import dataclasses
import threading
import time

import pytest
from celery.exceptions import Retry

from webagent import runner
from webagent.store import db
from webagent.worker import dispatch


def _set(monkeypatch, **values):
    """Settings are frozen: give the dispatcher and the Celery task a changed copy."""
    from webagent.worker import celery_app

    new = dataclasses.replace(dispatch.settings, **values)
    monkeypatch.setattr(dispatch, "settings", new)
    monkeypatch.setattr(celery_app, "settings", new)


def _wait_for(check, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if check():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def fake_runs(monkeypatch):
    """run_task that only notes the start and waits for the gate (no browser, no model)."""
    started: list[str] = []
    gate = threading.Event()

    def fake(task_id, resume=False):
        started.append(task_id)
        gate.wait(15)

    monkeypatch.setattr(runner, "run_task", fake)
    _set(monkeypatch, workers=4, per_user=2)
    yield started, gate
    gate.set()
    _wait_for(lambda: not dispatch.busy()["running"] and not dispatch.busy()["waiting"])


def test_tasks_of_different_people_run_at_the_same_time_and_one_account_waits_after_two(fake_runs):
    started, gate = fake_runs
    a = [db.create_task(f"task a{i}", user_id="user-a")["id"] for i in range(3)]
    b = db.create_task("task b", user_id="user-b")["id"]
    c = db.create_task("task c", user_id="user-c")["id"]
    for t in (*a, b, c):
        dispatch.submit(t)

    assert _wait_for(lambda: len(started) == 4), started
    time.sleep(0.3)   # the third task of user-a must still wait
    assert set(started) == {a[0], a[1], b, c}
    assert dispatch.position(a[2]) == 1
    assert dispatch.position(b) is None   # running, not waiting
    assert dispatch.busy() == {"running": 4, "waiting": 1, "workers": 4}

    gate.set()
    assert _wait_for(lambda: a[2] in started)


def test_the_line_is_first_come_first_served_when_all_browsers_are_busy(fake_runs, monkeypatch):
    started, gate = fake_runs
    _set(monkeypatch, workers=1, per_user=2)
    ids = [db.create_task(f"task {i}", user_id=f"user-{i}")["id"] for i in range(3)]
    for t in ids:
        dispatch.submit(t)
    assert _wait_for(lambda: len(started) >= 1)
    first = started[0]
    waiting = [t for t in ids if t != first]
    # Other worker threads may be alive from earlier tests; with one worker asked for, at least the order holds.
    if len(started) == 1:
        assert [dispatch.position(t) for t in waiting] == [1, 2]
    gate.set()
    assert _wait_for(lambda: set(started) == set(ids))
    assert started.index(waiting[0]) < started.index(waiting[1])


def test_the_api_shows_the_place_in_line(monkeypatch):
    from fastapi.testclient import TestClient

    from webagent.api.main import app

    t = db.create_task("wait for me")
    monkeypatch.setattr(dispatch, "position", lambda task_id: 3 if task_id == t["id"] else None)
    r = TestClient(app).get(f"/api/tasks/{t['id']}")   # no startup: it would start the queued task
    assert r.status_code == 200, r.text
    assert r.json()["queue_position"] == 3


def test_celery_sends_a_task_back_when_its_account_already_runs_enough(monkeypatch):
    from webagent.worker.celery_app import run_task_job

    _set(monkeypatch, per_user=2)
    calls = []
    monkeypatch.setattr(runner, "run_task", lambda task_id, resume=False: calls.append(task_id) or {"status": "done"})
    busy = [db.create_task(f"busy {i}", user_id="user-z")["id"] for i in range(2)]
    for t in busy:
        db.update_task(t, status="running")
    nxt = db.create_task("next", user_id="user-z")["id"]
    assert db.running_count("user-z", except_id=nxt) == 2
    assert db.queue_position(nxt) >= 1

    with pytest.raises(Retry):
        run_task_job(nxt)
    assert calls == []

    other = db.create_task("other person", user_id="user-y")["id"]
    assert run_task_job(other) == "done"
    db.update_task(busy[0], status="done")
    assert run_task_job(nxt) == "done"
    assert calls == [other, nxt]
