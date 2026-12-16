"""One call from end to end over the real web agent: what the person says goes through the talker, the chat's desk and the
worker into the database, and the real runner does the job on the test website. Only the two models are scripted: the
talker's (talker_support.py's `Model`) and the agent's (conftest's `FakeLLM`)."""
import asyncio
import threading
import time
import uuid

import pytest

pytest.importorskip("t2_agentic_voice")

from conftest import FakeLLM, ref_for  # noqa: E402
from talker_support import DONE, DeskCall, in_a_loop  # noqa: E402
from test_talker_worker import Words  # noqa: E402

from webagent.api import main  # noqa: E402
from webagent.runner import run_task  # noqa: E402
from webagent.store import db  # noqa: E402
from webagent.talker.worker import WebAgentWorker  # noqa: E402

REQUEST = "send the test shop a message is the arrow laptop in stock"   # as it was heard: "arrow" for "Aero"
READ_AS = "Send the test shop a message: is the Aero laptop in stock?"
ASKED = "Which email should they answer to?"
EMAIL = "lina@example.com"
CHANGE = "ask about the mouse too"
STEP = {"en": "send your message to the test shop", "ar": "إرسال رسالتك للمتجر التجريبي", "pays": False}
RESULT = "The shop has your message about the laptop and the mouse."


class WholeCall(DeskCall):
    """A call over the real worker. The call's clock is virtual and the job's is real, so `until` moves the one while it
    lets the other run."""

    async def until(self, done, what, timeout=60):
        end = time.monotonic() + timeout
        while not done():
            assert time.monotonic() < end, f"never: {what}. Said: {self.said!r}. {self.worker.snapshot()}"
            await self.advance(0.2)
            await asyncio.sleep(0.05)

    async def keep(self, job, who, text):
        await super(type(self.desks), self.desks).keep_line(job, who, text)   # into the database, as the app does


@in_a_loop
async def test_a_whole_job_by_voice(site_url, monkeypatch):
    busy, going_on = threading.Event(), threading.Event()   # in the middle of its work, until the change was passed on

    def message(page):
        busy.set()
        assert going_on.wait(30)
        return {"ref": ref_for(page, "Message", "textarea"), "text": "Is the Aero laptop in stock?"}

    agent = FakeLLM([
        ("go_to", {"url": site_url + "/contact.html"}),
        ("ask_user", {"question": ASKED}),
        ("type", lambda page: {"ref": ref_for(page, "Email"), "text": EMAIL}),
        ("type", message),
        ("type", lambda page: {"ref": ref_for(page, "Message", "textarea"),
                               "text": "Are the Aero laptop and the mouse in stock?" if CHANGE in agent.calls[-1]["user"]
                               else "the change was missed"}),
        ("click", lambda page: {"ref": ref_for(page, "Send message")}),
        ("finish", {"answer": RESULT, "sources": []}),
    ])
    runs = []

    def submit(task_id, resume=False):
        runs.append(threading.Thread(target=run_task, args=(task_id,), daemon=True,
                                     kwargs={"llm": agent, "poll": 0.1, "resume": resume}))
        runs[-1].start()

    monkeypatch.setattr(main.dispatch, "submit", submit)
    chat = uuid.uuid4().hex[:12]
    orders = {REQUEST: ("start_task", {"message": READ_AS}), EMAIL: ("answer_question", {"message": EMAIL}),
              CHANGE: ("change_task", {"message": CHANGE})}
    async with WholeCall(chat=chat, worker=WebAgentWorker(chat, None, model=Words(STEP)), orders=orders) as call:
        monkeypatch.setattr(call.desks, "keep_line", call.keep)
        await call.user(REQUEST)
        await call.until(lambda: call.told(ASKED), "the agent's question")
        tid = call.worker.task_id
        assert db.get_task(tid)["request"] == f"{REQUEST}\n(The voice assistant understood: {READ_AS})"
        await call.advance(5)

        await call.user(EMAIL)
        await call.until(busy.is_set, "the work goes on after the answer")
        await call.user(CHANGE)
        await call.until(lambda: db.has_instructions(tid), "the change in the database")
        going_on.set()

        await call.until(lambda: "Shall I go ahead?" in call.said, "the step read back")
        assert call.told(STEP["en"]) == 1 and db.pending_interaction(tid)["kind"] == "approval"
        await call.advance(2)
        yes = await call.user("Yes, go ahead.")
        await call.until(lambda: any(RESULT in line["text"] for line in db.call_lines(tid)), "the result, told and kept")
        await call.advance(60)   # and not told again
        yes.expect.action_completed("approve_step")
        assert call.told(RESULT) == 1 and call.told(ASKED) == 1 and call.told(DONE) == 3 and call.violations == ()
    await asyncio.to_thread(runs[0].join, 20)

    steps = db.get_steps(tid)
    assert len(runs) == 1 and db.get_task(tid)["status"] == "done" and not agent.script
    assert [s["result"] for s in steps if s["tool"] == "ask_user"] == [f"The person answered: {EMAIL}"]
    assert [s["result"] for s in steps if s["tool"] == "person"] == [CHANGE]
    assert [(s["args"] or {}).get("text") for s in steps if s["tool"] == "type"][-1].startswith("Are the Aero laptop and")
    clicks = [s for s in steps if s["tool"] == "click"]
    assert len(clicks) == 1 and clicks[0]["ok"]   # sent once, after the yes
    said = [line["text"] for line in db.call_lines(tid) if line["who"] == "caller"]
    assert said == [REQUEST, EMAIL, CHANGE, "Yes, go ahead."]   # in the chat, with the job
