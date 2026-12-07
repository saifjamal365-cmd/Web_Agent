"""End to end: the agent uses the new abilities (one-step forms, helper agents) with a scripted fake model.
(A separate file: the browser of test_abilities.py must be closed before run_task starts its own.)"""
import threading
import time

from conftest import FakeLLM, ref_for
from webagent.runner import run_task
from webagent.store import db

def _answer_when_asked(task_id, answer, kind="approval", timeout=40):
    def go():
        end = time.time() + timeout
        while time.time() < end:
            p = db.pending_interaction(task_id)
            if p and p["kind"] == kind:
                db.answer_interaction(task_id, answer, kind=kind)
                return
            time.sleep(0.2)
    threading.Thread(target=go, daemon=True).start()


def test_agent_fills_a_form_in_one_step_then_sends_after_approval(site_url):
    seen = {}

    def finish(page):
        seen["page"] = page
        return {"answer": "The application was sent.", "sources": [site_url + "/forms.html"]}

    llm = FakeLLM([
        ("go_to", {"url": site_url + "/forms.html"}),
        ("fill_form", lambda page: {"fields": [{"ref": ref_for(page, "Full name"), "value": "Omar"},
                                              {"ref": ref_for(page, "Position"), "value": "Cashier"}]}),
        ("click", lambda page: {"ref": ref_for(page, "Submit application")}),
        ("finish", finish),
    ])
    t = db.create_task("Apply for the cashier job as Omar on the test shop", None, None)
    _answer_when_asked(t["id"], {"approved": True})
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done", out
    steps = db.get_steps(t["id"])
    fill = next(s for s in steps if s["tool"] == "fill_form")
    assert fill["ok"] and "Filled 2 field(s)" in fill["result"]
    click = next(s for s in steps if s["tool"] == "click")
    assert "Application received. Thank you, Omar!" in click["result"]


def test_delegate_runs_helper_agents_and_collects_their_answers(site_url):
    llm = FakeLLM([
        ("delegate", {"tasks": ["Price of the Silent Mouse on the test shop", "Price of the Aero Laptop 14"]}),
        # helper 1
        ("go_to", {"url": site_url + "/product-mouse.html"}),
        ("finish", {"answer": "The Silent Mouse costs 15.50 JOD.", "sources": [site_url + "/product-mouse.html"]}),
        # helper 2 tries to buy: refused automatically, then finishes
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("click", lambda page: {"ref": ref_for(page, "Buy now")}),
        ("finish", {"answer": "The Aero Laptop 14 costs 999.00 JOD.", "sources": [site_url + "/product-laptop.html"]}),
        # the main agent
        ("finish", {"answer": "Mouse 15.50 JOD, laptop 999.00 JOD.", "sources": [site_url + "/product-mouse.html"]}),
    ])
    t = db.create_task("Compare the mouse and laptop prices on the test shop", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done", out
    steps = db.get_steps(t["id"])
    tools = [s["tool"] for s in steps]
    assert "helper 1: go_to" in tools and "helper 2: click" in tools
    buy = next(s for s in steps if s["tool"] == "helper 2: click")
    assert not buy["ok"] and "helper agent" in buy["result"]  # helpers never buy, nobody is asked
    deleg = next(s for s in steps if s["tool"] == "delegate")
    assert "Helper 1" in deleg["result"] and "15.50 JOD" in deleg["result"] and "999.00 JOD" in deleg["result"]
    assert db.pending_interaction(t["id"]) is None


def test_a_task_with_separate_parts_gets_one_helper_per_part_without_the_model_asking(site_url):
    """Capability check 7 Dec (C11): on a task about 3 programs the one agent got lost between the sites, and the
    model never chose delegate itself. Now code splits the task, helpers do the parts, and the agent joins them."""
    llm = FakeLLM([
        # helper 1
        ("go_to", {"url": site_url + "/product-mouse.html"}),
        ("finish", {"answer": "The Silent Mouse costs 15.50 JOD.", "sources": [site_url + "/product-mouse.html"]}),
        # helper 2
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("finish", {"answer": "The Aero Laptop 14 costs 999.00 JOD.", "sources": [site_url + "/product-laptop.html"]}),
        # the main agent: its first step is to join the answers
        ("finish", {"answer": "Silent Mouse: 15.50 JOD. Aero Laptop 14: 999.00 JOD.",
                    "sources": [site_url + "/product-mouse.html", site_url + "/product-laptop.html"]}),
    ], parts=["Find the price of the Silent Mouse on the test shop",
              "Find the price of the Aero Laptop 14 on the test shop"])
    t = db.create_task("Compare the prices of the Silent Mouse and the Aero Laptop 14 on the test shop", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done", out
    steps = db.get_steps(t["id"])
    tools = [s["tool"] for s in steps]
    assert "helper 1: go_to" in tools and "helper 2: go_to" in tools
    deleg = next(s for s in steps if s["tool"] == "delegate")
    assert deleg["ok"] and "15.50 JOD" in deleg["result"] and "999.00 JOD" in deleg["result"]
    assert db.get_task(t["id"])["plan"][0] == "Helper 1: Find the price of the Silent Mouse on the test shop"
    # the main agent's first turn: told to join the answers, both answers in its notes, no delegate of its own
    main = next(c for c in llm.calls if not c["json"] and "Helper agents already did all 2 parts" in c["user"])
    assert "Silent Mouse costs 15.50 JOD" in main["user"] and "Aero Laptop 14 costs 999.00 JOD" in main["user"]
    assert "delegate" not in main["tools"] and "finish" in main["tools"]


def test_a_task_that_acts_is_never_split(site_url):
    """Helpers cannot act (no approvals): a task that buys or fills a form stays with one agent, and the splitter
    model is not even asked."""
    llm = FakeLLM([("finish", {"answer": "Not done.", "sources": []})],
                  parts=["Buy the Silent Mouse on the test shop", "Buy the Aero Laptop 14 on the test shop"])
    t = db.create_task("Add the Silent Mouse, the USB hub and the Aero Laptop 14 to my cart on the test shop",
                       None, None)
    run_task(t["id"], llm=llm, poll=0.1)
    assert not any("SEPARATE parts" in c["system"] for c in llm.calls)
    assert "delegate" not in [s["tool"] for s in db.get_steps(t["id"])]


def test_five_options_get_five_helpers(site_url, monkeypatch):
    """Up to 6 options: one helper each (WA_MAX_HELPERS=6 by default)."""
    import dataclasses
    from webagent.agent import graph as G
    monkeypatch.setattr(G, "settings", dataclasses.replace(G.settings, helpers=6))   # settings are frozen
    pages = ["product-mouse.html", "product-laptop.html", "table.html", "list.html", "about.html"]
    script = []
    for p in pages:
        script += [("go_to", {"url": f"{site_url}/{p}"}),
                   ("finish", {"answer": f"Read {p}.", "sources": [f"{site_url}/{p}"]})]
    script.append(("finish", {"answer": "All 5 pages read.", "sources": [f"{site_url}/{p}" for p in pages]}))
    parts = [f"Read the test shop page {p} and say what it shows" for p in pages]
    llm = FakeLLM(script, parts=parts)
    t = db.create_task("Compare the test shop pages mouse, laptop, table, list and about", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done", out
    tools = [s["tool"] for s in db.get_steps(t["id"])]
    assert all(f"helper {i}: go_to" in tools for i in range(1, 6)) and "helper 6: go_to" not in tools
    assert [p.split(": ", 1)[1] for p in db.get_task(t["id"])["plan"][:5]] == parts


def test_more_options_than_helpers_are_grouped_not_dropped(site_url, monkeypatch):
    """A server still set to fewer helpers: the first helper takes 2 options, none is lost."""
    import dataclasses
    from webagent.agent import graph as G
    monkeypatch.setattr(G, "settings", dataclasses.replace(G.settings, helpers=2))   # settings are frozen
    llm = FakeLLM([
        # helper 1: two look-ups
        ("go_to", {"url": site_url + "/product-mouse.html"}),
        ("go_to", {"url": site_url + "/product-laptop.html"}),
        ("finish", {"answer": "(1) Mouse 15.50 JOD. (2) Laptop 999.00 JOD.", "sources": [site_url + "/product-mouse.html"]}),
        # helper 2
        ("go_to", {"url": site_url + "/table.html"}),
        ("finish", {"answer": "The table page lists products.", "sources": [site_url + "/table.html"]}),
        ("finish", {"answer": "Mouse 15.50 JOD, laptop 999.00 JOD, and the table page.", "sources": []}),
    ], parts=["Find the price of the Silent Mouse on the test shop", "Find the price of the Aero Laptop 14 on the test shop",
              "Read the test shop table page"])
    t = db.create_task("Compare the Silent Mouse, the Aero Laptop 14 and the table page on the test shop", None, None)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done", out
    plan = db.get_task(t["id"])["plan"]
    assert plan[0].startswith("Helper 1: Do these 2 look-ups") and "Silent Mouse" in plan[0] and "Aero Laptop" in plan[0]
    assert plan[1] == "Helper 2: Read the test shop table page"
    tools = [s["tool"] for s in db.get_steps(t["id"])]
    assert tools.count("helper 1: go_to") == 2 and "helper 3: go_to" not in tools
