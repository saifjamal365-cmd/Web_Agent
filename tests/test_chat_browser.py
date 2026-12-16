"""Fix 6 (user 16 Dec): one browser per chat, not per task. When a task ends, its browser stays open for the chat; the
next task of that chat goes on in it, with the same page and the fields already filled in. Another chat never gets
it, a thread keeps at most one, and it closes after WA_KEEP_BROWSER_S."""
import threading
import time
import uuid

import pytest

from conftest import FakeLLM, ref_for
from webagent.browser import pool
from webagent.runner import run_task
from webagent.store import db
from webagent.worker import dispatch


@pytest.fixture()
def keep(monkeypatch):
    monkeypatch.setenv("WA_KEEP_BROWSER_S", "300")
    yield
    pool.drop()


def _fill_name(site_url, name="Saif Jamal"):
    return FakeLLM([
        ("go_to", {"url": site_url + "/contact.html"}),
        ("type", lambda page: {"ref": ref_for(page, "Your name"), "text": name}),
        ("finish", {"answer": f"I typed {name} in the name field.", "sources": [site_url + "/contact.html"]}),
    ])


def _read_name(seen):
    def look(page):
        seen["page"] = page
        return {"answer": "The form is open.", "sources": []}
    return FakeLLM([("finish", look)])


def test_the_next_task_of_a_chat_goes_on_in_the_same_browser_with_the_fields_filled(site_url, keep):
    conv = uuid.uuid4().hex[:12]
    a = db.create_task("Open the contact form and type my name Saif Jamal", conv, None)
    assert run_task(a["id"], llm=_fill_name(site_url), poll=0.1)["status"] == "done"
    assert pool.held_chat() == conv and pool.holder(conv) == threading.current_thread().name
    kept = pool._local.held[1]

    b = db.create_task("what is in the name field now?", conv, None)
    seen = {}
    run_task(b["id"], llm=_read_name(seen), poll=0.1)
    assert pool._local.held[1] is kept                  # the same browser went on, and is kept again
    assert kept.task_id == b["id"]                      # the live picture and downloads are the new task's
    assert "contact.html" in kept.url
    assert kept.page.input_value("#name") == "Saif Jamal"   # not reloaded: the filled field is still there
    assert "Saif Jamal" in seen["page"]


def test_another_chat_never_gets_the_browser_and_a_thread_keeps_only_one(site_url, keep):
    conv_a, conv_b = uuid.uuid4().hex[:12], uuid.uuid4().hex[:12]
    a = db.create_task("Open the contact form and type my name Saif Jamal", conv_a, None)
    run_task(a["id"], llm=_fill_name(site_url), poll=0.1)
    first = pool._local.held[1]
    b = db.create_task("Open the contact form and type my name Other Person", conv_b, None)
    run_task(b["id"], llm=_fill_name(site_url, "Other Person"), poll=0.1)
    second = pool._local.held[1]
    assert second is not first and not first.alive()    # chat A's browser was closed, never handed to chat B
    assert pool.held_chat() == conv_b and pool.holder(conv_a) is None
    assert second.page.input_value("#name") == "Other Person"


def test_a_kept_browser_closes_when_its_time_is_up(site_url, keep, monkeypatch):
    conv = uuid.uuid4().hex[:12]
    a = db.create_task("Open the contact form and type my name Saif Jamal", conv, None)
    run_task(a["id"], llm=_fill_name(site_url), poll=0.1)
    kept = pool._local.held[1]
    monkeypatch.setenv("WA_KEEP_BROWSER_S", "0.2")
    time.sleep(0.4)
    pool.sweep()
    assert pool.held_chat() is None and pool.holder(conv) is None and not kept.alive()


def test_with_keeping_off_every_task_closes_its_browser(site_url, monkeypatch):
    monkeypatch.setenv("WA_KEEP_BROWSER_S", "0")
    conv = uuid.uuid4().hex[:12]
    a = db.create_task("Open the contact form and type my name Saif Jamal", conv, None)
    run_task(a["id"], llm=_fill_name(site_url), poll=0.1)
    assert pool.held_chat() is None and pool.holder(conv) is None


def test_a_given_browser_is_never_kept(site_url, keep):
    from webagent.runner import default_browser
    opened = []

    def factory(tid):
        opened.append(default_browser(tid))
        return opened[-1]

    conv = uuid.uuid4().hex[:12]
    a = db.create_task("Open the contact form and type my name Saif Jamal", conv, None)
    run_task(a["id"], llm=_fill_name(site_url), poll=0.1, browser_factory=factory)
    assert pool.held_chat() is None and not opened[0].alive()


def test_the_dispatcher_sends_a_chats_task_to_the_thread_that_keeps_its_browser(monkeypatch):
    """The browser can only be used in the thread that opened it, so the chat's next task waits for that thread when
    it is free; a thread that keeps one chat's browser leaves a new chat to a free thread that keeps none."""
    monkeypatch.setattr(pool, "_holders", {"chat-a": "w1"})
    with dispatch._cv:
        saved_wait, saved_idle = list(dispatch._waiting), set(dispatch._idle)
        dispatch._waiting[:] = [("t1", False, None, "chat-a"), ("t2", False, None, "chat-b")]
        dispatch._idle.clear()
        dispatch._idle.update({"w1", "w2"})
        try:
            assert dispatch._pick("w2")[0] == "t2"      # w2 leaves chat A's task to w1 and takes chat B's
            dispatch._waiting.insert(0, ("t3", False, None, "chat-c"))
            assert dispatch._pick("w1")[0] == "t1"      # w1 takes its own chat first, leaves chat C to w2
            assert dispatch._pick("w2")[0] == "t3"
            dispatch._idle.discard("w1")                # w1 busy: chat A's next task does not wait for it
            dispatch._waiting[:] = [("t4", False, None, "chat-a")]
            assert dispatch._pick("w2")[0] == "t4"
        finally:
            dispatch._waiting[:] = saved_wait
            dispatch._idle.clear()
            dispatch._idle.update(saved_idle)
