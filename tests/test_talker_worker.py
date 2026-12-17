"""The talker's worker over the real web agent: what it reads from the database, what it tells, and its commands, with
the API's own functions. The last part runs the real runner and graph, with the fake model and the test website."""
import asyncio
import json
import threading
import time
import uuid
from dataclasses import replace

import pytest

from conftest import FakeLLM, ref_for
from webagent import auth, followup
from webagent.api import main
from webagent.llm import Reply
from webagent.runner import TAKEOVER_NOTE, run_task
from webagent.store import db
from webagent.talker import step_words
from webagent.talker.shapes import RefusedError
from webagent.talker.worker import WebAgentWorker

SEND = {"en": "send the contact form", "ar": "إرسال نموذج التواصل", "pays": False}


class Words:
    """The model that words a step: one reply, after `wait` seconds."""

    def __init__(self, reply=SEND, wait=0.0):
        self.reply, self.wait, self.asked = reply, wait, []

    def chat(self, messages, **options):
        self.asked.append(messages[-1]["content"])
        time.sleep(self.wait)
        if isinstance(self.reply, Exception):
            raise self.reply
        return Reply(text=self.reply if isinstance(self.reply, str) else json.dumps(self.reply, ensure_ascii=False))


@pytest.fixture(autouse=True)
def sent(monkeypatch):
    """The jobs handed to the runner, which does not run here."""
    jobs = []
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: jobs.append((task_id, resume)))
    return jobs


@pytest.fixture()
def chat():
    return uuid.uuid4().hex[:12]


def job(chat, request="Find a laptop", status="running", **fields):
    time.sleep(0.03)   # Windows' clock moves in ticks of 16 ms, and the newest job is told by its time
    t = db.create_task(request, chat, fields.pop("start_url", None), watch_id=fields.pop("watch_id", None),
                       user_id=fields.pop("user_id", None))
    db.update_task(t["id"], status=status, **fields)
    return t["id"]


def step(tid, why, tool="click", **kw):
    db.add_step(tid, node="act", tool=tool, why=why, result="ok", **kw)


def approval(tid, what='Click button "Send" on https://shop.example/contact', **action):
    return db.open_interaction(tid, "approval", "This may send something.", {"tool": "click", "what": what, **action})


def kinds(worker, since=0):
    return [e.kind for e in worker.events[since:]]


async def until(worker, kind, since=0, timeout=30):
    """Look, as the desk does, until an event of `kind` comes."""
    end = time.time() + timeout
    while time.time() < end:
        await worker.look()
        found = [e for e in worker.events[since:] if e.kind == kind]
        if found:
            return found[-1]
        await asyncio.sleep(0.05)
    raise AssertionError(f"no {kind}: {worker.events}, {worker.snapshot()}")


# ---------------------------------------------------------------- which job, and its snapshot

def test_no_job_then_one_from_the_chat_box(chat):
    async def go():
        w = WebAgentWorker(chat, None)
        await w.look()
        assert w.snapshot() is None and w.task_id is None
        heard = []
        w.listen(heard.append)
        tid = job(chat, "Find a laptop\nLinks the person gave: https://shop.example/a\n"
                        "(The voice assistant understood: Find one)", status="queued")
        await w.look()
        assert w.task_id == tid and w.snapshot().goal == "Find a laptop" and w.snapshot().state == "working"
        assert [(e.number, e.kind, e.text) for e in heard] == [(1, "started", "Find a laptop")]
        await w.look()
        assert len(heard) == 1
    asyncio.run(go())


def test_the_job_is_the_newest_one_going_not_a_watch_or_a_greeting(chat):
    async def go():
        going = job(chat, "Find a laptop")
        job(chat, "An older question", status="done", answer="Yes.")
        job(chat, "hi", status="queued")
        job(chat, "Check the price", watch_id="w1")
        w = WebAgentWorker(chat, None)
        await w.look()
        assert w.task_id == going
        db.update_task(going, status="done", answer="The Aero.")
        await w.look()
        assert w.task_id == going and w.events[-1].kind == "done"   # it ended last, though another is newer
        later = job(chat, "And a mouse")
        await w.look()
        assert w.task_id == later and kinds(w) == ["started", "done", "started"]
    asyncio.run(go())


def test_a_job_already_over_tells_nothing(chat):
    async def go():
        job(chat, status="done", answer="The Aero Laptop, 999 JOD.")
        w = WebAgentWorker(chat, None)
        await w.look()
        assert w.snapshot().over and w.snapshot().result == "The Aero Laptop, 999 JOD." and not w.events
    asyncio.run(go())


def test_a_live_job_first_seen_tells_its_open_question(chat):
    async def go():
        tid = job(chat)
        n = db.open_interaction(tid, "question", "Which color? (Black / Silver)")
        w = WebAgentWorker(chat, None)
        await w.look()
        s = w.snapshot()
        assert s.state == "waiting"
        assert (s.open.number, s.open.kind, s.open.options) == (n, "question", ("Black", "Silver"))
        assert kinds(w) == ["started", "question"] and w.events[-1].ref == n
    asyncio.run(go())


def test_steps_changes_and_pause(chat):
    async def go():
        tid = job(chat)
        w = WebAgentWorker(chat, None)
        await w.look()
        step(tid, "Open the shop")
        db.add_step(tid, node="check", tool="check", why="Check the answer")
        step(tid, "Try the blocked page", ok=False)
        step(tid, "Read https://shop.example/a?b=1 for the price")
        db.add_instruction(tid, followup.as_addition("also a mouse"))
        db.add_instruction(tid, TAKEOVER_NOTE)
        db.update_task(tid, pause_requested=True)
        await w.look()
        s = w.snapshot()
        assert s.state == "paused" and s.steps == ("Open the shop",) and s.current == "Read for the price"
        assert s.goal == "Find a laptop. also a mouse"
        assert kinds(w) == ["started", "changed", "step", "step", "step", "paused"]
        assert w.events[1].text == "also a mouse"
        await w.resume()
        assert w.snapshot().state == "working" and kinds(w)[-1] == "resumed"
        assert [e.number for e in w.events] == list(range(1, 8))
    asyncio.run(go())


def test_a_question_that_opens_as_a_pause_ends_is_told_once(chat):
    async def go():
        tid = job(chat, pause_requested=True)
        w = WebAgentWorker(chat, None)
        await w.look()
        db.update_task(tid, pause_requested=False)
        db.open_interaction(tid, "question", "Which color?")
        await w.look()
        assert kinds(w) == ["started", "question"]   # "resumed" would have the desk ask it a second time
    asyncio.run(go())


def test_the_result_is_words_and_the_checkers_reason_stays_on_the_page(chat):
    """Live 17 Dec: told that its answer "lacks details", the talker made them up: a price trend nobody had found."""
    async def go():
        tid = job(chat)
        w = WebAgentWorker(chat, None)
        await w.look()
        answer = ("## Laptops\n\n| Name | Price |\n|---|---|\n| **Aero** | 999 |\n\n"
                  "- See [the shop](https://shop.example/a)\n"
                  "```chart\n{\"type\": \"bar\"}\n```\nSource: https://shop.example/a")
        answer += "\n\n(Note: the automatic check was not fully satisfied: the trend (a week) is missing)"
        db.update_task(tid, status="partial", answer=answer, error="The second price was not found.",
                       handover={"notes": ["The Aero is rated 4.5 (shop.example)", ""]})
        await w.look()
        result = w.snapshot().result
        assert w.snapshot().state == "done" and w.events[-1].kind == "done" and w.events[-1].text == result
        assert result.startswith("(It may not be all they asked for.) Laptops")
        assert not any(x in result for x in ("second price", "automatic check", "trend"))
        assert len(w.snapshot().notes) == 1 and w.snapshot().notes[0].startswith("The Aero is rated 4.5")
        assert "Aero, 999" in result and "See the shop" in result
        assert not any(x in result for x in ("http", "chart", "|", "*", "#", "---"))
    asyncio.run(go())


def test_words_the_agent_never_read_are_not_told_as_done(chat):
    """Passed on while the job was finishing: the old result was told as the answer to them."""
    async def go():
        tid = job(chat)
        w = WebAgentWorker(chat, None)
        await w.look()
        db.add_instruction(tid, "under 2000")
        db.take_instructions(tid)
        db.add_instruction(tid, "only Lenovo")
        db.update_task(tid, status="done", answer="The HP is 1,999.\n\n(Note: not checked fully: Open the next page.)")
        await w.look()
        job_ = w.snapshot()
        assert "under 2000" in job_.goal and "Lenovo" not in job_.goal
        assert job_.result.startswith("(NOT done") and '"only Lenovo"' in job_.result
        assert job_.result.endswith("The HP is 1,999.")
    asyncio.run(go())


def test_a_number_used_again_never_lends_its_words_to_another_step(chat):
    """SQLite gives a deleted approval's number to the next one: a payment was read out as "send the contact form"."""
    async def go():
        model = Words()
        w = WebAgentWorker(chat, None, model=model)
        tid = job(chat)
        approval(tid)
        while w.snapshot() is None or w.snapshot().open is None:
            await w.look()
            await asyncio.sleep(0.02)
        assert not w.snapshot().open.pays
        db.update_task(tid, status="cancelled")
        main.delete_task(tid)
        model.reply = {"en": "pay 900 SAR", "ar": "دفع 900 ريال", "pays": True}
        approval(job(chat), 'Click button "Pay 900 SAR"')
        for _ in range(50):
            await w.look()
            await asyncio.sleep(0.02)
        assert w.snapshot().open.pays and "900" in w.snapshot().open.text
    asyncio.run(go())


@pytest.mark.parametrize("kind", ["approval", "question"])
def test_an_answer_on_the_page_ends_a_pause(chat, kind):
    """Approved on the page after "wait", the job did the step, then stood still until it was cancelled."""
    tid = job(chat)
    approval(tid) if kind == "approval" else db.open_interaction(tid, "question", "Which city?", {})
    main.pause(tid)
    main.approve(tid, main.Approval(approved=True)) if kind == "approval" else main.reply(tid, main.ReplyIn(text="Jeddah"))
    assert not db.get_task(tid)["paused"]


def test_a_failed_job_and_a_long_answer(chat):
    async def go():
        tid = job(chat)
        w = WebAgentWorker(chat, None)
        await w.look()
        db.update_task(tid, status="failed", answer="The task stopped because of an internal error.",
                       error="KeyError: 'x'")
        await w.look()
        assert w.snapshot().state == "failed" and "KeyError" not in w.events[-1].text and w.events[-1].kind == "failed"
        job(chat, status="done", answer="word " * 1000)
        await w.look()
        assert 2900 < len(w.snapshot().result) <= 3000
    asyncio.run(go())


# ---------------------------------------------------------------- commands

def test_start_runs_beside_another_job_and_takes_long_words_whole(chat, sent):
    async def go():
        job(chat)
        w = WebAgentWorker(chat, None)
        await w.look()
        await asyncio.sleep(0.03)
        await w.start("Compare " + "the laptops and " * 180 + "the last one")
        t = db.get_task(w.task_id)
        assert sent == [(t["id"], False)] and t["request"].endswith("the last one") and t["conversation_id"] == chat
        assert kinds(w) == ["started", "started"]
        with pytest.raises(RefusedError):
            await w.start("  ")
    asyncio.run(go())


def test_a_job_begun_here_that_ends_at_once_is_still_told(chat, monkeypatch):
    monkeypatch.setattr(main.dispatch, "submit", lambda tid, resume=False: db.update_task(
        tid, status="done", answer="I am the agent."))

    async def go():
        w = WebAgentWorker(chat, None)
        await w.look()
        await w.start("who are you")
        assert kinds(w) == ["started", "done"] and w.events[-1].text == "I am the agent."
    asyncio.run(go())


def test_stop_counts_at_once_and_an_ended_job_takes_no_command(chat):
    async def go():
        w = WebAgentWorker(chat, None)
        await w.look()
        with pytest.raises(RefusedError):
            await w.pause()   # no job at all
        tid = job(chat)
        await w.look()
        await w.stop()
        assert db.cancel_requested(tid) and db.get_task(tid)["status"] == "running"   # the agent ends its step first
        assert w.snapshot().state == "stopped" and w.events[-1].kind == "stopped"
        for command in (w.change("x"), w.answer(1, "x"), w.approve(1), w.decline(1), w.pause(), w.resume(), w.stop()):
            with pytest.raises(RefusedError):
                await command
        db.update_task(tid, status="cancelled", answer="Cancelled by the person.")
        await w.look()
        assert kinds(w).count("stopped") == 1 and w.snapshot().result == ""
    asyncio.run(go())


def test_an_answer_is_for_its_own_question_and_ends_a_pause(chat, sent):
    async def go():
        tid = job(chat)
        first = db.open_interaction(tid, "question", "Which color?")
        w = WebAgentWorker(chat, None)
        await w.look()
        assert db.answer_interaction(tid, {"text": "black"})   # typed in the chat box
        second = db.open_interaction(tid, "question", "Which size?")
        with pytest.raises(RefusedError):
            await w.answer(first, "silver")
        assert db.pending_interaction(tid)["id"] == second     # the late answer was not taken for the next question
        assert kinds(w) == ["started", "question", "closed", "question"] and w.events[2].ref == first
        db.park_interaction(second)
        await w.pause()
        assert w.snapshot().state == "paused" and w.snapshot().open.number == second
        await w.answer(second, "14 inches")
        assert db.last_interaction(tid)["answer"] == {"text": "14 inches"}
        assert sent == [(tid, True)] and w.snapshot().state == "working" and w.snapshot().open is None
        with pytest.raises(RefusedError):
            await w.answer(second, "again")
    asyncio.run(go())


def test_only_the_first_of_two_answers_counts(chat):
    tid = job(chat)
    n = db.open_interaction(tid, "approval", "Send?")
    assert not db.answer_interaction(tid, {"approved": True}, interaction_id=n + 1)
    assert not db.answer_interaction(tid, {"text": "x"}, kind="question", interaction_id=n)
    assert db.answer_interaction(tid, {"approved": False}, interaction_id=n)
    assert not db.answer_interaction(tid, {"approved": True}, interaction_id=n)
    assert db.interaction_answer(n) == {"approved": False}


def test_an_approval_opens_once_its_words_are_ready(chat):
    async def go():
        tid = job(chat)
        n = approval(tid)
        w = WebAgentWorker(chat, None, model=Words(wait=1.5))
        began = time.time()
        await w.look()
        assert time.time() - began < 1.2 and w.snapshot().open is None and w.snapshot().state == "working"
        event = await until(w, "approval")
        opened = w.snapshot().open
        assert (event.ref, event.text) == (n, SEND["en"]) and w.snapshot().state == "waiting"
        assert (opened.kind, opened.text, opened.text_ar, opened.pays) == ("step", SEND["en"], SEND["ar"], False)
        with pytest.raises(RefusedError):
            await w.approve(n + 1)
        await w.approve(n)
        assert db.interaction_answer(n)["approved"] is True and w.events[-1].kind == "closed"
        m = approval(tid)
        await until(w, "approval", since=len(w.events))
        await w.decline(m)
        assert db.interaction_answer(m) == {"approved": False, "note": ""}
        assert len(w._model.asked) == 2   # worded once each, however often it was looked at
        await w.aclose()
    asyncio.run(go())


def test_a_long_change_arrives_whole_and_answers_nothing(chat, sent):
    async def go():
        tid = job(chat)
        n = db.open_interaction(tid, "question", "Which color?")
        db.park_interaction(n)
        w = WebAgentWorker(chat, None)
        await w.look()
        words = ("also this one and " * 220)[:3990] + "the end"
        await w.change(words)
        assert db.take_instructions(tid) == [words]
        assert db.interaction_answer(n) == {"withdrawn": True} and sent == [(tid, True)]
        assert kinds(w) == ["started", "question", "closed", "changed"]
    asyncio.run(go())


def test_with_accounts_on_only_the_owner_reaches_the_chat(chat, monkeypatch):
    monkeypatch.setattr(auth, "settings", replace(auth.settings, accounts=True))
    mine = db.create_user(f"{uuid.uuid4().hex}@t2.sa", "A", "x")["id"]
    other = db.create_user(f"{uuid.uuid4().hex}@t2.sa", "B", "x")["id"]

    async def go():
        w = WebAgentWorker(chat, mine)
        await w.start("Find a laptop")
        assert db.get_task(w.task_id)["user_id"] == mine
        await w.pause()
        assert w.snapshot().state == "paused"
        theirs = WebAgentWorker(chat, other)
        await theirs.look()
        assert theirs.snapshot() is None
        with pytest.raises(RefusedError):
            await theirs.start("Mine now")
        with pytest.raises(RefusedError):
            await WebAgentWorker(chat, "no-such-account").start("Find a laptop")
    asyncio.run(go())


# ---------------------------------------------------------------- the words of a step

def _pending(what, message="This may send something.", **action):
    return {"id": 1, "kind": "approval", "message": message, "action": {"tool": "click", "what": what, **action}}


def test_a_step_is_worded_from_what_it_is_without_its_address():
    model = Words({"en": 'Send the form to "Dr. Lina", lina@clinic.example, at 4 PM.',
                   "ar": "إرسال النموذج للدكتورة «Dr. Lina» الساعة ٤",
                   "pays": False})
    said = step_words.word(_pending('Click button "Send" on https://www.clinic.example/form?id=77', why="Send the form",
                                    args={"ref": "e9", "note": 'to "Dr. Lina" lina@clinic.example at 4.00'}), model)
    assert said.pays is False and said.en.startswith("Send the form") and not said.en.endswith(".")
    assert "clinic.example" in model.asked[0] and "https" not in model.asked[0] and "e9" not in model.asked[0]


@pytest.mark.parametrize("reply", [
    RuntimeError("no network"), "no json", {"en": "send it", "ar": "", "pays": False},
    {"en": "send it", "ar": "إرسالها"},                                              # it does not say whether it pays
    {"en": "send 3 forms", "ar": "إرسال النموذج", "pays": False},
    {"en": "send it", "ar": "إرسال ٩ نماذج", "pays": False},
    {"en": "send it to a@b.com", "ar": "إرسالها", "pays": False},
    {"en": 'press "Delete"', "ar": "إرسالها", "pays": False},
    {"en": "send it on https://shop.example", "ar": "إرسالها", "pays": False},
])
def test_words_that_cannot_be_had_or_trusted_leave_the_raw_line_to_the_button(reply):
    said = step_words.word(_pending('Click button "Send" on https://shop.example/contact'), Words(reply))
    assert said == ('click button "Send"', 'click button "Send"', True)


@pytest.mark.parametrize(("en", "ar"), [
    ("The job is ready to submit the form", "الخطوة الجاية: إرسال النموذج"), ("I'm ready to submit the form", "إرسال النموذج"),
    ("submit the form", "الخطوة التالية إرسال النموذج")])
def test_the_words_before_a_step_are_not_said_twice(en, ar):
    """Live 17 Dec: "The job is ready to The job is ready to submit the form."."""
    pending = {"id": 1, "message": "This may send something.", "action": {"tool": "click", "what": "Submit the form"}}
    words = step_words.word(pending, Words({"en": en, "ar": ar, "pays": False}))
    assert words == ("submit the form", "إرسال النموذج", False)


def test_either_the_model_or_the_money_words_make_a_step_pay():
    buy = {"en": "go on with the laptop", "ar": "المتابعة", "pays": False}
    assert step_words.word(_pending('Click button "Buy now" on https://x.example'), Words(buy)).pays
    book = {"en": "book the table", "ar": "حجز الطاولة", "pays": True}
    assert step_words.word(_pending('Click button "Continue" on https://x.example'), Words(book)).pays
    assert not step_words.word(_pending('Click button "Send" on https://x.example'), Words(SEND)).pays


# ---------------------------------------------------------------- with the real runner: a change is no answer and no no

def _run(tid, llm, resume=False):
    how = {"llm": llm, "poll": 0.1, "resume": resume}
    thread = threading.Thread(target=run_task, args=(tid,), kwargs=how, daemon=True)
    thread.start()
    return thread


def test_a_change_during_a_question_reaches_the_agent_as_words(site_url, chat):
    llm = FakeLLM([
        ("go_to", {"url": site_url + "/index.html"}),
        ("ask_user", {"question": "Which item do you want?"}),
        ("finish", lambda page: {"answer": "ok" if "look for a mouse instead" in llm.calls[-1]["user"]
                                 else "words missed"}),
    ])

    async def go():
        tid = db.create_task("Find an item on the test shop", chat)["id"]
        w = WebAgentWorker(chat, None)
        thread = _run(tid, llm)
        asked = await until(w, "question")
        await w.change("look for a mouse instead")
        with pytest.raises(RefusedError):
            await w.answer(asked.ref, "the laptop")   # a late answer
        await until(w, "done")
        await asyncio.to_thread(thread.join, 20)
        steps = db.get_steps(tid)
        assert not [s for s in steps if s["tool"] == "ask_user"], steps            # nothing counts as answered
        assert [s["result"] for s in steps if s["tool"] == "person"] == ["look for a mouse instead"]
        assert w.snapshot().result.startswith("ok"), w.snapshot()
    asyncio.run(go())


@pytest.mark.parametrize("parked", [False, True])
def test_a_change_during_an_approval_is_no_lasting_no(site_url, chat, monkeypatch, parked):
    """The same step may be asked for again after it; parked: the job had given its browser back meanwhile."""
    from webagent.config import settings
    monkeypatch.setattr(settings.__class__, "park_after", property(lambda self: 1 if parked else 0), raising=False)
    buy = ("click", lambda page: {"ref": ref_for(page, "Buy now")})
    llm = FakeLLM([("go_to", {"url": site_url + "/product-laptop.html"}), buy, buy,
                   ("finish", {"answer": "Bought.", "sources": []})])
    monkeypatch.setattr(main.dispatch, "submit", lambda tid, resume=False: _run(tid, llm, resume))

    async def go():
        w = WebAgentWorker(chat, None, model=Words({"en": "buy the laptop", "ar": "شراء اللابتوب", "pays": True}))
        await w.start("Buy the Aero Laptop")
        first = await until(w, "approval")
        tid, end = w.task_id, time.time() + 30
        while parked and not db.last_interaction(tid)["parked"] and time.time() < end:
            await asyncio.sleep(0.1)
        assert bool(db.last_interaction(tid)["parked"]) == parked
        since = len(w.events)
        await w.change("the silver one")
        second = await until(w, "approval", since=since)
        assert second.ref > first.ref and db.interaction_answer(first.ref) == {"withdrawn": True}
        await w.approve(second.ref)
        await until(w, "done")
        steps = db.get_steps(tid)
        clicks = [s for s in steps if s["tool"] == "click"]
        assert len(clicks) == 1 and clicks[0]["ok"], [(s["tool"], s["result"]) for s in steps]   # bought once
        assert not any("REJECTED" in s["result"] or "Refused" in s["result"] for s in steps)
        assert any("the silver one" in c["user"] for c in llm.calls if c["tools"])
    asyncio.run(go())
