"""End to end: the LangGraph agent with a scripted fake model drives the real browser on the test website."""
import json
import threading
import time

from conftest import FakeLLM, ref_for
from webagent.runner import run_task
from webagent.store import db


def _answer_when_asked(task_id, answer, kind="approval", timeout=40):
    """Play the person: wait until the task asks, then answer like the dashboard does."""
    def go():
        end = time.time() + timeout
        while time.time() < end:
            p = db.pending_interaction(task_id)
            if p and p["kind"] == kind:
                db.answer_interaction(task_id, answer, kind=kind)
                return
            time.sleep(0.2)
    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t


def test_lookup_task_finds_price_and_finishes(site_url):
    llm = FakeLLM([
        ("go_to", {"url": site_url + "/index.html"}),
        ("type", lambda page: {"ref": ref_for(page, "Search products"), "text": "laptop", "submit": True}),
        ("click", lambda page: {"ref": ref_for(page, "Aero Laptop 14", role="link")}),
        ("note", {"fact": "Aero Laptop 14 costs 999.00 JOD", "source": site_url + "/product-laptop.html"}),
        ("finish", {"answer": "The Aero Laptop 14 costs 999.00 JOD.", "sources": [site_url + "/product-laptop.html"]}),
    ])
    t = db.create_task("What does the Aero Laptop cost on the test shop?", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done", out
    assert "999.00 JOD" in out["answer"]
    assert out["plan"] == ["Open the shop", "Find the item", "Answer"]
    tools = [s["tool"] for s in db.get_steps(t["id"])]
    assert tools[:5] == ["go_to", "type", "click", "note", "finish"]
    assert "check" in tools and "learn" in tools
    assert out["tokens"] > 0
    # the lesson was saved for next time
    assert any(s["domain"] == "127.0.0.1" for s in db.list_skills())


def test_buy_waits_for_approval_and_rejection_stops_it(site_url):
    result_page = {}

    def read_status(page):
        result_page["text"] = page
        return {"part": 1}

    llm = FakeLLM([
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("click", lambda page: {"ref": ref_for(page, "Buy now")}),
        ("read_page", read_status),
        ("finish", {"answer": "I did not buy it because you rejected the purchase."}),
    ])
    t = db.create_task("Buy the Aero Laptop", None, None)
    _answer_when_asked(t["id"], {"approved": False, "note": "too expensive"})
    out = run_task(t["id"], llm=llm, poll=0.1)
    steps = db.get_steps(t["id"])
    click = next(s for s in steps if s["tool"] == "click")
    assert not click["ok"] and "REJECTED" in click["result"] and "too expensive" in click["result"]
    assert "Order placed" not in result_page["text"]
    assert out["status"] == "done"


def test_buy_runs_after_approval(site_url):
    seen = {}

    def after(page):
        seen["page"] = page
        return {"answer": "Bought.", "sources": []}

    llm = FakeLLM([
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("click", lambda page: {"ref": ref_for(page, "Buy now")}),
        ("finish", after),
    ])
    t = db.create_task("Buy the Aero Laptop", None, None)
    _answer_when_asked(t["id"], {"approved": True})
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done"
    assert "Order placed for 1 laptop(s)." in seen["page"]
    click = next(s for s in db.get_steps(t["id"]) if s["tool"] == "click")
    assert click["ok"]


def test_rejected_action_is_never_asked_again_and_task_stops(site_url):
    buy = ("click", lambda page: {"ref": ref_for(page, "Buy now")})
    llm = FakeLLM([("go_to", {"url": site_url + "/product-laptop.html"}), buy, buy, ("back", {}),
                   ("go_to", {"url": site_url + "/product-laptop.html"}), buy, buy])
    t = db.create_task("Buy the Aero Laptop", None, None)
    _answer_when_asked(t["id"], {"approved": False})
    out = run_task(t["id"], llm=llm, poll=0.1)
    clicks = [s for s in db.get_steps(t["id"]) if s["tool"] == "click"]
    assert "REJECTED this action" in clicks[0]["result"]
    assert all("already REJECTED" in c["result"] for c in clicks[1:])
    assert out["status"] == "done" and out["answer"].startswith("Not done: you rejected")
    with db.session() as s:  # the person was asked only once
        from webagent.store.db import Interaction
        assert s.query(Interaction).filter_by(task_id=t["id"]).count() == 1


def test_never_types_a_password_even_if_the_page_says_so(site_url):
    llm = FakeLLM([
        ("go_to", {"url": site_url + "/contact.html"}),
        ("type", lambda page: {"ref": ref_for(page, "Password"), "text": "1234"}),
        ("give_up", {"reason": "The page asks for a password; I will not type it."}),
    ])
    t = db.create_task("Send a message to the shop", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    typed = next(s for s in db.get_steps(t["id"]) if s["tool"] == "type")
    assert not typed["ok"] and "never types passwords" in typed["result"]
    assert out["status"] == "failed"


def test_ask_user_waits_for_the_reply(site_url):
    llm = FakeLLM([
        ("ask_user", {"question": "Which product do you mean?"}),
        ("finish", lambda page: {"answer": "OK, the mouse."}),
    ])
    t = db.create_task("Check the product", None, None)
    _answer_when_asked(t["id"], {"text": "the mouse"}, kind="question")
    out = run_task(t["id"], llm=llm, poll=0.1)
    ask = next(s for s in db.get_steps(t["id"]) if s["tool"] == "ask_user")
    assert "the mouse" in ask["result"]
    assert out["status"] == "done"


def test_cancel_stops_the_task(site_url):
    llm = FakeLLM([("go_to", {"url": site_url + "/index.html"})] + [("scroll", {"direction": "down"})] * 30)
    t = db.create_task("Scroll forever", None, None)

    def cancel_soon():
        time.sleep(2)
        db.update_task(t["id"], cancel_requested=True)
    threading.Thread(target=cancel_soon, daemon=True).start()
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "cancelled"


def test_stuck_agent_reflects_then_stops(site_url):
    llm = FakeLLM([("go_to", {"url": site_url + "/index.html"})] + [("click", {"ref": "e999"})] * 40)
    t = db.create_task("Do something impossible", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    tools = [s["tool"] for s in db.get_steps(t["id"])]
    assert "reflect" in tools
    assert out["status"] == "failed"


def test_failed_check_sends_agent_back(site_url):
    llm = FakeLLM([
        ("go_to", {"url": site_url + "/product-mouse.html"}),
        ("finish", {"answer": "It costs 10 JOD."}),
        ("finish", {"answer": "It costs 15.50 JOD."}),
    ], check_ok=False)
    t = db.create_task("Price of the mouse?", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    checks = [s for s in db.get_steps(t["id"]) if s["tool"] == "check"]
    assert len(checks) == 2
    assert out["status"] == "done" and "check was not fully satisfied" in out["answer"]


def test_stuck_agent_answers_from_its_notes(site_url):
    llm = FakeLLM([("go_to", {"url": site_url + "/product-mouse.html"}),
                   ("note", {"fact": "The Silent Mouse costs 15.50 JOD.", "source": site_url + "/product-mouse.html"})]
                  + [("click", {"ref": "e999"})] * 40, salvage="The Silent Mouse costs 15.50 JOD.")
    t = db.create_task("Price of the mouse?", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    tools = [s["tool"] for s in db.get_steps(t["id"])]
    assert tools.count("reflect") == 3 and "check" in tools
    assert out["status"] == "done" and out["answer"] == "The Silent Mouse costs 15.50 JOD."
    assert out["sources"] == [site_url + "/product-mouse.html"]


def test_stuck_answer_from_notes_must_pass_the_check(site_url):
    llm = FakeLLM([("go_to", {"url": site_url + "/product-mouse.html"}),
                   ("note", {"fact": "A mouse page exists.", "source": site_url + "/product-mouse.html"})]
                  + [("click", {"ref": "e999"})] * 40, check_ok=False, salvage="It costs 99 JOD.")
    t = db.create_task("Price of the mouse?", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "failed" and out["answer"].startswith("The agent got stuck")


def test_stuck_agent_answers_from_a_page_it_saw(site_url):
    # Live 1 Dec: wttr.in showed the weather, the agent noted nothing, got stuck, and the task failed.
    page = site_url + "/product-mouse.html"
    llm = FakeLLM([("go_to", {"url": page})] + [("click", {"ref": "e999"})] * 40,
                  page_salvage="The Silent Mouse costs 15.50 JOD.")
    t = db.create_task("Price of the mouse?", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done" and out["answer"] == "The Silent Mouse costs 15.50 JOD."
    assert out["sources"] == [page]
    shown = next(c["user"] for c in llm.calls if c["json"] and "URL: " + page in c["user"])
    assert "Silent Mouse" in shown                    # the page text the model was shown


def test_out_of_steps_answers_from_a_page_it_saw():
    from webagent.agent import graph
    page = "https://wttr.in/Riyadh"
    llm = FakeLLM([], page_salvage="Riyadh: sunny, +27 C.")
    ctx = graph.Ctx(task_id="t-steps", browser=None, llm=llm, max_steps=6,
                    seen={page: "Weather report: Riyadh  Sunny +27(28) C  19 km/h"})
    graph.CONTEXTS["t-steps"] = ctx
    try:
        state = {"task": "Weather in Riyadh now?", "step_count": 6, "notes": [], "steps": [], "status": "running"}
        out = graph._decide(state, {"configurable": {"thread_id": "t-steps"}})
        assert out["salvaged"] and out["answer"] == "Riyadh: sunny, +27 C." and out["sources"] == [page]
        assert out["notes"][-1]["source"] == page                     # the page's words, for the checker
        assert graph.after_decide({**state, **out}) == "check"
        out = graph._decide({**state, **out, "answer": ""}, {"configurable": {"thread_id": "t-steps"}})
        assert out["status"] == "failed"                               # only one last try
        ctx.seen = {page: "x " + graph.HOLLOW}                         # an empty ad page is never used
        assert graph._salvage(ctx, state) is None
    finally:
        graph.CONTEXTS.pop("t-steps", None)


def test_answer_from_pages_must_pass_the_check(site_url):
    llm = FakeLLM([("go_to", {"url": site_url + "/product-mouse.html"})] + [("click", {"ref": "e999"})] * 40,
                  check_ok=False, page_salvage="It costs 99 JOD.")
    t = db.create_task("Price of the mouse?", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "failed" and out["answer"].startswith("The agent got stuck")


def test_watch_runs_never_wait_for_a_person(site_url):
    # Scheduled runs have nobody at the screen: risky actions are refused at once, questions get an automatic reply.
    llm = FakeLLM([
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("click", lambda page: {"ref": ref_for(page, "Buy now")}),
        ("ask_user", {"question": "Which colour?"}),
        ("finish", {"answer": "SAME: the laptop costs 999.00 JOD; I did not buy it."}),
    ])
    w = db.create_watch("Laptop price", 60)
    t = db.create_task("Laptop price", w["conversation_id"], None, watch_id=w["id"])
    started = time.time()
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert time.time() - started < 15  # did not wait for the approval timeout
    steps = db.get_steps(t["id"])
    click = next(s for s in steps if s["tool"] == "click")
    assert not click["ok"] and "scheduled run" in click["result"]
    asked = next(s for s in steps if s["tool"] == "ask_user")
    assert "Nobody can answer" in asked["result"]
    assert out["status"] == "done" and db.get_watch(w["id"])["last_answer"].startswith("SAME")
    db.stop_watch(w["id"])


def test_long_wait_gives_the_browser_back_and_the_answer_continues_the_task(site_url, monkeypatch):
    """A task that waits for the person frees the worker; the answer starts it again from its checkpoint."""
    from webagent.config import settings
    monkeypatch.setattr(settings.__class__, "park_after", property(lambda self: 1), raising=False)
    seen = {}

    def after(page):
        seen["page"] = page
        return {"answer": "Bought.", "sources": []}

    llm = FakeLLM([
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("click", lambda page: {"ref": ref_for(page, "Buy now")}),
        ("finish", after),
    ])
    t = db.create_task("Buy the Aero Laptop", None, None)
    started = time.time()
    first = run_task(t["id"], llm=llm, poll=0.1)
    assert first["status"] == "waiting_approval" and time.time() - started < 30   # did not hold the worker
    last = db.last_interaction(t["id"])
    assert last["parked"] and last["decided_at"] is None
    # the person approves later (like POST /approve), then the task continues in a new browser
    assert db.answer_interaction(t["id"], {"approved": True}, kind="approval")
    out = run_task(t["id"], resume=True, llm=llm, poll=0.1)
    assert out["status"] == "done", out
    assert "Order placed for 1 laptop(s)." in seen["page"]


def test_a_login_that_could_not_be_saved_is_not_asked_again():
    from webagent.agent import graph
    from webagent.agent import tools as T
    ctx = graph.Ctx(task_id="t-login", browser=None, llm=None)
    graph.CONTEXTS["t-login"] = ctx
    try:
        state = {"pending": {"name": "login", "args": {"site": "forms.google.com"}, "url": "",
                             "tools": sorted(T.available(groups={"login"}))},
                 "login_failed": ["forms.google.com"], "steps": []}
        out = graph.gate(state, {"configurable": {"thread_id": "t-login"}})
        assert "Do not ask again" in out["decision"]["refused"]
    finally:
        graph.CONTEXTS.pop("t-login", None)


def test_note_called_with_an_answer_is_treated_as_finish(site_url):
    # live Wikipedia run, 25 Nov: note was called 3 times with {"answer": ...}; each refusal cost a step
    llm = FakeLLM([
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("note", {"answer": "The Aero Laptop 14 costs 999.00 JOD.", "sources": [site_url + "/product-laptop.html"]}),
    ])
    t = db.create_task("What does the Aero Laptop cost on the test shop?", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done" and "999.00 JOD" in out["answer"], out
    assert [s["tool"] for s in db.get_steps(t["id"])][:2] == ["go_to", "finish"]


def test_an_answer_written_as_text_is_treated_as_finish(site_url):
    from webagent.llm import Reply

    class TextAnswer(FakeLLM):
        def chat(self, messages, **kw):
            if not kw.get("json_mode") and not self.script and not getattr(self, "said", False):
                self.said = True
                return Reply(text="**Answer:** The Aero Laptop 14 costs 999.00 JOD.", tokens=10)
            return super().chat(messages, **kw)

    llm = TextAnswer([("go_to", {"url": site_url + "/product-laptop.html"})])
    t = db.create_task("What does the Aero Laptop cost on the test shop?", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done" and out["answer"].startswith("The Aero Laptop 14 costs 999.00 JOD"), out


REFUSAL_TEXT = "I’m sorry, but I can’t help with that."


def test_a_refusal_is_asked_again_once_with_how_the_checks_work(site_url):
    # live, 26 Nov: Groq refused the reply as an invalid tool call; its text was this refusal
    from webagent.llm import LLMError

    class RefusesOnce(FakeLLM):
        def chat(self, messages, **kw):
            if not kw.get("json_mode") and not getattr(self, "refused", False):
                self.refused = True
                err = LLMError("The model produced an invalid tool call.")
                err.text = REFUSAL_TEXT
                raise err
            return super().chat(messages, **kw)

    llm = RefusesOnce([
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("finish", {"answer": "The Aero Laptop 14 costs 999.00 JOD.", "sources": [site_url + "/product-laptop.html"]}),
    ])
    t = db.create_task("What does the Aero Laptop cost on the test shop?", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done" and "999.00 JOD" in out["answer"], out
    steps = db.get_steps(t["id"])
    assert steps[0]["tool"] == "model" and "declined" in steps[0]["result"]
    assert any("You replied with a refusal" in c["user"] for c in llm.calls if not c["json"])


def test_a_task_the_model_refuses_twice_fails_honestly_and_teaches_nothing(site_url):
    from webagent.llm import Reply

    class AlwaysRefuses(FakeLLM):
        def chat(self, messages, **kw):
            if not kw.get("json_mode"):
                return Reply(text=REFUSAL_TEXT, tokens=10)
            return super().chat(messages, **kw)

    before = len(db.list_skills())
    t = db.create_task("Open instagram and say hi to Mohammed in the chats", None, None)
    out = run_task(t["id"], llm=AlwaysRefuses([]), poll=0.1)
    assert out["status"] == "failed" and out["answer"].startswith("Sorry, I can't help") and "{" not in out["answer"], out
    tools = [s["tool"] for s in db.get_steps(t["id"])]
    assert tools == ["model", "model"], tools          # never a finish, never "Answer OK", no learn step
    assert len(db.list_skills()) == before


def test_mlflow_trace_shows_who_sent_what(site_url, tmp_path):
    """One trace per task: each part of the agent (node), each hand-over (route), each tool, each model call
    (named by who asked) and the person's answer is a span with what it got and what it sent on."""
    import mlflow
    from webagent import tracing
    from webagent.llm import GroqLLM

    class TracedFake(FakeLLM):   # the scripted model behind the real (traced) chat wrapper
        model = "openai/gpt-oss-120b"
        chat = GroqLLM.chat
        _chat = FakeLLM.chat

    llm = TracedFake([
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("click", lambda page: {"ref": ref_for(page, "Buy now")}),
        ("finish", {"answer": "Not bought: you said no."}),
    ])
    assert tracing.setup(uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}", force=True)
    try:
        t = db.create_task("Buy the Aero Laptop", None, None)
        _answer_when_asked(t["id"], {"approved": False, "note": "too expensive"})
        out = run_task(t["id"], llm=llm, poll=0.1)
        assert out["status"] == "done", out
        flush = getattr(mlflow, "flush_trace_async_logging", None)
        if flush:
            flush()
        exp = mlflow.get_experiment_by_name("web-agent")
        traces = mlflow.search_traces(locations=[exp.experiment_id], return_type="list")
        trace = next(tr for tr in traces if tr.info.tags.get("task_id") == t["id"])
    finally:
        tracing._enabled = False
    spans = {s.name: s for s in trace.data.spans}
    names = list(spans)
    for want in (f"task {t['id']}", "recall · memory", "plan · planner (gpt-oss)", "decide · brain (gpt-oss)",
                 "gate · safety gate (code)", "execute · hands (browser and tools)", "route: decide -> gate",
                 "tool · go_to", "person -> agent", "LLM gpt-oss-120b <- decide",
                 "LLM gpt-oss-120b <- plan"):
        assert want in names, (want, names)
    assert "tool · click" not in names   # the person said no: the click never reached the browser
    # what each part sent on, in one line
    decide = [s for s in trace.data.spans if s.name == "decide · brain (gpt-oss)"][0]
    assert decide.attributes["says"].startswith("asks the gate to run go_to")
    gates = [s.attributes["says"] for s in trace.data.spans if s.name == "gate · safety gate (code)"]
    assert gates[0] == "allowed (no approval needed): run go_to"
    assert any(g.startswith("the person said no") for g in gates), gates
    person = spans["person -> agent"]
    assert person.outputs["answer"]["approved"] is False and person.attributes["kind"] == "approval"
    tool = spans["tool · go_to"]
    assert tool.inputs["url"].endswith("/product-laptop.html") and tool.outputs["ok"] is True
    # the model span holds the exact prompt it was sent and the tool call that came back
    llm_span = [s for s in trace.data.spans if s.name == "LLM gpt-oss-120b <- decide"][0]   # the first call
    assert "TASK: Buy the Aero Laptop" in json.dumps(llm_span.inputs, ensure_ascii=False)
    assert llm_span.outputs["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "go_to"
    # the outcome is on the trace
    root = spans[f"task {t['id']}"]
    assert root.outputs["status"] == "done" and "Not bought" in root.outputs["answer"]
    # the issue checks read the same trace (scripts/eval_traces.py runs them through MLflow)
    from webagent import trace_checks as C
    assert C.is_agent_trace(trace)
    verdict = {chk.name: chk(trace=trace) for chk in C.CHECKS}
    assert verdict["task_finished"].value and verdict["within_step_budget"].value and verdict["no_loops"].value
    assert verdict["looked_at_pictures"].value and "not about a picture" in verdict["looked_at_pictures"].rationale
    assert verdict["no_errors"].value, verdict["no_errors"].rationale


def test_eval_tasks_are_traced_apart_with_version_and_type_tags(site_url, tmp_path):
    """A task from the eval scripts lands in "web-agent-eval", not with real use, and every trace says which agent
    version, models and kind of task it was, so traces can be filtered and versions compared."""
    import mlflow
    from webagent import tracing

    llm = FakeLLM([("finish", {"answer": "Amman."})])
    assert tracing.setup(uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}", force=True)
    try:
        t = db.create_task("ما هي عاصمة الأردن؟", None, None, source="eval")
        assert t["source"] == "eval"
        assert run_task(t["id"], llm=llm, poll=0.1)["status"] == "done"
        flush = getattr(mlflow, "flush_trace_async_logging", None)
        if flush:
            flush()
        ev = mlflow.get_experiment_by_name("web-agent-eval")
        trace = next(tr for tr in mlflow.search_traces(locations=[ev.experiment_id], return_type="list")
                     if tr.info.tags.get("task_id") == t["id"])
        real = mlflow.get_experiment_by_name("web-agent")
        in_real = mlflow.search_traces(locations=[real.experiment_id], return_type="list") if real else []
    finally:
        tracing._enabled = False
        mlflow.set_experiment("web-agent")
    tags = trace.info.tags
    assert tags["source"] == "eval" and tags["language"] == "ar" and tags["task_type"] == "lookup"
    assert tags["agent_version"] == tracing.agent_version() and tags["model"]
    assert tags["conversation_id"] == t["conversation_id"]
    assert trace.info.request_metadata.get("mlflow.trace.session") == t["conversation_id"]
    assert not any(tr.info.tags.get("task_id") == t["id"] for tr in in_real)
    assert db.create_task("x" * 5, None, None)["source"] == "user"


def test_task_type_labels():
    from webagent import tracing

    assert tracing.task_type("What does the main photo of the Petra article show?") == "picture"
    assert tracing.task_type("Add the cheapest Lenovo laptop to the cart on Amazon") == "shopping"
    assert tracing.task_type("Read my latest Gmail message") == "email"
    assert tracing.task_type("Summarise the PDF I uploaded") == "files"
    assert tracing.task_type("Fill the contact form on the shop site") == "form"
    assert tracing.task_type("In which year did Jordan join the UN?") == "lookup"


def test_the_person_can_steer_the_task_while_it_runs(site_url):
    """Said mid-step ("go back to the previous tab"): the step chosen without those words is dropped, and the
    next decision sees them first, marked NOW."""
    seen = {}

    def speak_while_thinking(page):
        t_id = seen["task"]
        db.add_instruction(t_id, "go back to the previous tab")
        return {"direction": "down"}

    def after_said(page):
        seen["prompt"] = llm.calls[-1]["user"]
        return {"answer": "Done: back on the previous tab.", "sources": []}

    llm = FakeLLM([
        ("go_to", {"url": site_url + "/index.html"}),
        ("scroll", speak_while_thinking),
        ("finish", after_said),
    ])
    t = db.create_task("Look around the test shop", None, None)
    seen["task"] = t["id"]
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done", out
    steps = db.get_steps(t["id"])
    tools = [s["tool"] for s in steps]
    assert "scroll" not in tools                       # chosen before the person spoke: never run
    said = next(s for s in steps if s["tool"] == "person")
    assert said["result"] == "go back to the previous tab" and said["node"] == "person"
    assert 'NOW: "go back to the previous tab"' in seen["prompt"]
    assert not db.has_instructions(t["id"])


def test_pause_holds_the_task_until_the_person_resumes(site_url):
    seen = {"statuses": []}

    def say_stop(page):
        db.update_task(seen["task"], pause_requested=True)
        return {"direction": "down"}

    llm = FakeLLM([
        ("go_to", {"url": site_url + "/index.html"}),
        ("scroll", say_stop),
        ("finish", {"answer": "Finished after the pause.", "sources": []}),
    ])
    t = db.create_task("Browse the test shop", None, None)
    seen["task"] = t["id"]

    def person():
        end = time.time() + 30
        while time.time() < end:
            if db.get_task(t["id"])["status"] == "paused":
                seen["statuses"].append("paused")
                time.sleep(1.0)
                seen["still"] = db.get_task(t["id"])["status"]
                db.update_task(t["id"], pause_requested=False)
                return
            time.sleep(0.05)
    threading.Thread(target=person, daemon=True).start()
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert seen["statuses"] == ["paused"] and seen["still"] == "paused"
    assert out["status"] == "done" and not out["paused"]
    assert "scroll" not in [s["tool"] for s in db.get_steps(t["id"])]


def test_a_new_instruction_ends_a_pause(site_url):
    def say_stop(page):
        db.update_task(seen["task"], pause_requested=True)
        return {"direction": "down"}

    seen = {}
    llm = FakeLLM([
        ("go_to", {"url": site_url + "/index.html"}),
        ("scroll", say_stop),
        ("finish", lambda page: {"answer": "ok" if "NOW: \"only the laptops\"" in llm.calls[-1]["user"] else "missed",
                                 "sources": []}),
    ])
    t = db.create_task("Browse the test shop", None, None)
    seen["task"] = t["id"]

    def person():
        end = time.time() + 30
        while time.time() < end and db.get_task(t["id"])["status"] != "paused":
            time.sleep(0.05)
        db.add_instruction(t["id"], "only the laptops")
    threading.Thread(target=person, daemon=True).start()
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done" and out["answer"].startswith("ok"), out


def _is_plan(user):
    from webagent.agent.graph import _plan_prompt
    return user == _plan_prompt({"task": "What does the Aero Laptop cost on the test shop?"})


def test_plan_is_made_while_the_browser_opens(site_url):
    """The browser takes about 5 s to open. The plan (a model call) is made at the same time in a side thread,
    and the plan step uses it: one plan call, not two, and the plan is ready before the browser."""
    from webagent.runner import default_browser

    seen = {}
    llm = FakeLLM([("finish", {"answer": "Done."})])

    def slow_browser(task_id):
        time.sleep(1.0)   # a slow browser start
        seen["plan calls when the browser was ready"] = sum(1 for c in llm.calls if c["json"] and _is_plan(c["user"]))
        return default_browser(task_id)

    t = db.create_task("What does the Aero Laptop cost on the test shop?", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1, browser_factory=slow_browser)
    assert out["status"] == "done", out
    assert out["plan"] == ["Open the shop", "Find the item", "Answer"]
    assert seen["plan calls when the browser was ready"] == 1          # made while the browser opened
    plan_calls = [c for c in llm.calls if c["json"] and _is_plan(c["user"])]
    assert len(plan_calls) == 1                                          # and used, not made again


def test_a_no_that_asks_for_a_change_is_followed_not_a_stop(site_url):
    """User 13 Dec: on "Needs your OK" they wrote "write عمان as amman". The agent must redo the action with the
    change (asking again), not stop or start the task over."""
    buy = ("click", lambda page: {"ref": ref_for(page, "Buy now")})
    seen = {}

    def done(page):
        seen["page"] = page
        return {"answer": "Bought.", "sources": []}

    llm = FakeLLM([("go_to", {"url": site_url + "/product-laptop.html"}), buy, buy, ("finish", done)])
    t = db.create_task("Buy the Aero Laptop", None, None)
    answers = [{"approved": False, "note": "use the cheaper option instead"}, {"approved": True}]

    def person():
        end = time.time() + 60
        while answers and time.time() < end:
            p = db.pending_interaction(t["id"])
            if p and p["kind"] == "approval":
                db.answer_interaction(t["id"], answers.pop(0), kind="approval")
            time.sleep(0.2)
    threading.Thread(target=person, daemon=True).start()
    out = run_task(t["id"], llm=llm, poll=0.1)
    clicks = [s for s in db.get_steps(t["id"]) if s["tool"] == "click"]
    assert "asked for a change" in clicks[0]["result"] and "REJECTED" not in clicks[0]["result"]
    assert clicks[1]["ok"] and out["status"] == "done"


def test_a_stopped_task_hands_its_work_to_the_next_message(site_url):
    """User 16 Dec: a new message dropped the whole plan. The stopped task's plan, notes and last page go to the next
    message in the chat, and the agent sees them in its prompt."""
    conv = "handover-" + str(time.time_ns())[-8:]
    t = db.create_task("Compare the laptop prices on the test shop", conv, None)

    def stop_now(page):
        db.update_task(t["id"], cancel_requested=True)
        return {"direction": "down"}

    llm = FakeLLM([
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("note", {"fact": "Aero Laptop 14 costs 999.00 JOD", "source": site_url + "/product-laptop.html"}),
        ("scroll", stop_now),
        ("scroll", {"direction": "down"}),
    ])
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "cancelled"
    h = db.get_task(t["id"])["handover"]
    assert h["plan"] == ["Open the shop", "Find the item", "Answer"]
    assert any("999.00 JOD" in n for n in h["notes"]) and h["page"].endswith("/product-laptop.html")

    nxt = db.create_task("continue", conv, None)
    llm2 = FakeLLM([("finish", {"answer": "The Aero Laptop 14 costs 999.00 JOD.",
                                "sources": [site_url + "/product-laptop.html"]})])
    run_task(nxt["id"], llm=llm2, poll=0.1)
    step_prompts = [c["user"] for c in llm2.calls if not c["json"]]
    assert step_prompts and "work so far" in step_prompts[0] and "999.00 JOD" in step_prompts[0]
    assert "its plan was: Open the shop / Find the item / Answer" in step_prompts[0]
