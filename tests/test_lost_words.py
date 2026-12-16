"""The teammate's notes of 16 Dec, "words that get lost today": each case with the real runner and graph, the fake
model and the test website."""
import threading
import time

from conftest import FakeLLM, ref_for
from webagent.runner import run_task
from webagent.store import db


def _when_asked(task_id, kind, then, timeout=40):
    """Play the person: when the task asks, run `then()` (like the dashboard does)."""
    def go():
        end = time.time() + timeout
        while time.time() < end:
            p = db.pending_interaction(task_id)
            if p and p["kind"] == kind:
                then()
                return
            time.sleep(0.1)
    threading.Thread(target=go, daemon=True).start()


def test_1_an_answer_is_used_even_when_new_words_wait(site_url):
    llm = FakeLLM([
        ("go_to", {"url": site_url + "/index.html"}),
        ("ask_user", {"question": "Which item do you want?"}),
        ("finish", lambda page: {"answer": "ok" if "the mouse" in llm.calls[-1]["user"] else "words missed"}),
    ])
    t = db.create_task("Find an item on the test shop", None, None)

    def person():   # new words arrive just before the answer
        db.add_instruction(t["id"], "and keep it cheap")
        db.answer_interaction(t["id"], {"text": "the mouse"}, kind="question")
    _when_asked(t["id"], "question", person)
    out = run_task(t["id"], llm=llm, poll=0.1)
    steps = db.get_steps(t["id"])
    asks = [s for s in steps if s["tool"] == "ask_user"]
    assert len(asks) == 1 and "the mouse" in asks[0]["result"], [(s["tool"], s["result"]) for s in steps]
    assert any(s["tool"] == "person" and "keep it cheap" in s["result"] for s in steps)   # and the words were read
    assert out["status"] == "done" and out["answer"].startswith("ok"), out


def test_2_words_sent_during_the_final_check_are_read(site_url):
    seen = {}
    llm = FakeLLM([
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("finish", {"answer": "The Aero Laptop 14 costs 999.00 JOD.", "sources": [site_url + "/product-laptop.html"]}),
        ("finish", lambda page: {"answer": "999.00 JOD, about 1409 USD" if "in USD" in llm.calls[-1]["user"]
                                 else "words missed", "sources": [site_url + "/product-laptop.html"]}),
    ])
    t = db.create_task("What does the Aero Laptop cost on the test shop?", None, None)
    chat = llm.chat

    def chat_and_speak(messages, **kw):
        system = messages[0]["content"] if messages else ""
        if kw.get("json_mode") and "check the final answer" in system and not seen:
            seen["said"] = True
            db.add_instruction(t["id"], "also give the price in USD")
        return chat(messages, **kw)
    llm.chat = chat_and_speak
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert seen and out["status"] == "done" and "USD" in out["answer"], out
    assert db.has_instructions(t["id"]) is False


def test_3_stop_blocks_an_approved_click(site_url):
    llm = FakeLLM([
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("click", lambda page: {"ref": ref_for(page, "Buy now")}),
        ("finish", {"answer": "should not get here"}),
    ])
    t = db.create_task("Buy the Aero Laptop", None, None)

    def person():   # "stop" and then "yes" (a late tap) on the approval
        db.update_task(t["id"], cancel_requested=True)
        db.answer_interaction(t["id"], {"approved": True}, kind="approval")
    _when_asked(t["id"], "approval", person)
    out = run_task(t["id"], llm=llm, poll=0.1)
    clicks = [s for s in db.get_steps(t["id"]) if s["tool"] == "click" and s["ok"]]
    assert out["status"] == "cancelled" and not clicks, (out, clicks)


def test_4_a_helper_stops_when_the_person_speaks(site_url):
    def go_mouse(page):
        db.add_instruction(seen["task"], "only the mouse")
        return {"url": site_url + "/product-mouse.html"}

    seen = {}
    llm = FakeLLM([
        ("delegate", {"tasks": ["Price of the Silent Mouse on the test shop", "Price of the Aero Laptop 14"]}),
        ("go_to", go_mouse),   # helper 1, then the person speaks
        ("finish", lambda page: {"answer": "ok" if "only the mouse" in llm.calls[-1]["user"] else "words missed"}),
    ])
    t = db.create_task("Compare the mouse and laptop prices on the test shop", None, None)
    seen["task"] = t["id"]
    out = run_task(t["id"], llm=llm, poll=0.1)
    steps = db.get_steps(t["id"])
    tools = [s["tool"] for s in steps]
    assert "helper 2: go_to" not in tools, tools                     # the second helper never started
    deleg = next(s for s in steps if s["tool"] == "delegate")
    assert "The person spoke" in deleg["result"]
    assert out["status"] == "done" and out["answer"].startswith("ok"), out


def test_5_a_later_go_ahead_lifts_a_decline(site_url):
    buy = ("click", lambda page: {"ref": ref_for(page, "Buy now")})
    llm = FakeLLM([("go_to", {"url": site_url + "/product-laptop.html"}), buy,
                   ("scroll", lambda page: (db.add_instruction(seen["task"], "ok go ahead, buy it"), {"direction": "down"})[1]),
                   buy, ("finish", {"answer": "Done."})])
    seen = {}
    t = db.create_task("Buy the Aero Laptop", None, None)
    seen["task"] = t["id"]
    answers = iter([{"approved": False}, {"approved": True}])

    def watch():
        end, done = time.time() + 40, set()
        while time.time() < end and db.get_task(t["id"])["status"] not in db.FINAL:
            p = db.pending_interaction(t["id"])
            if p and p["kind"] == "approval" and p["id"] not in done:
                done.add(p["id"])
                db.answer_interaction(t["id"], next(answers), kind="approval")
            time.sleep(0.1)
    threading.Thread(target=watch, daemon=True).start()
    run_task(t["id"], llm=llm, poll=0.1)
    clicks = [s for s in db.get_steps(t["id"]) if s["tool"] == "click"]
    assert len(clicks) == 2 and "already REJECTED" not in clicks[1]["result"], [c["result"] for c in clicks]
    with db.session() as s:   # the person was asked again, and said yes
        n = s.query(db.Interaction).filter_by(task_id=t["id"], kind="approval").count()
    assert n == 2


def test_6_words_sent_while_queued_are_in_the_plan(site_url):
    llm = FakeLLM([("finish", {"answer": "Done."})])
    t = db.create_task("What does the Aero Laptop cost on the test shop?", None, None)
    db.add_instruction(t["id"], "give the price in USD too")   # while it waits in the queue
    run_task(t["id"], llm=llm, poll=0.1)
    plan_calls = [c for c in llm.calls if c["json"] and c["user"].startswith("TASK:")]
    assert plan_calls and "give the price in USD too" in plan_calls[0]["user"]
    assert any(s["tool"] == "person" for s in db.get_steps(t["id"]))


def test_7_a_paused_job_shows_as_paused_to_the_voice():
    from webagent import task_view
    t = db.create_task("Find something", None, None)
    db.update_task(t["id"], status="running", pause_requested=True)
    v = task_view.view(db.get_task(t["id"]))
    assert v["state"] == "paused", v


def test_8_a_link_after_long_words_is_kept():
    from webagent.agent.graph import _said_text, _task_with_changes
    text = "x " * 400 + "the form is https://forms.gle/abc123"
    assert "https://forms.gle/abc123" in _said_text(text, 500)
    told = [{"n": i, "text": f"note {i}"} for i in range(10)]
    assert "note 0" in _task_with_changes({"task": "t", "told": told})   # more than the last 8
