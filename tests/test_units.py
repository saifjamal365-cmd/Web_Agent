"""Fast tests: safety rules, tool schemas, storage, memory. No browser, no model."""
import uuid

import pytest

from webagent.agent import memory, safety
from webagent.agent import tools as T
from webagent.llm import parse_json
from webagent.store import db


def el(name, role="button", **kw):
    return {"name": name, "role": role, **kw}


@pytest.mark.parametrize("name", ["Buy now", "Place order", "Proceed to checkout", "Send message", "Delete account",
                                  "Confirm payment", "Subscribe", "Pay 20 JOD", "Accept all", "Post"])
def test_risky_buttons_need_approval(name):
    assert safety.risky_reason(el(name)) is not None


@pytest.mark.parametrize("name", ["Search", "Next", "Show more", "Reject", "Add to cart", "Filters", "Sign in",
                                  "Aero Laptop 14", "Close"])
def test_safe_buttons_do_not(name):
    assert safety.risky_reason(el(name)) is None


def test_links_only_flagged_for_dangerous_words():
    assert safety.risky_reason(el("Orders history", role="link")) is None
    assert safety.risky_reason(el("Contact us", role="link")) is None
    assert safety.risky_reason(el("Delete my account", role="link")) is not None


def test_submit_of_unnamed_form_button_is_risky():
    assert safety.risky_reason(el("Go", role="button", type="submit", form="checkout-form")) is None  # "go" is safe word
    assert safety.risky_reason(el("Continue to step 2", role="button", type="submit", form="/payment")) is not None


@pytest.mark.parametrize("field", [
    el("Password", role="input:password", type="password"),
    el("Card number", role="input:text", autocomplete="cc-number"),
    el("CVV", role="input:text"),
    el("Code", role="input:text", field="otp_code"),
])
def test_secret_fields_are_refused(field):
    assert safety.secret_field_reason(field) is not None


def test_normal_fields_are_allowed():
    assert safety.secret_field_reason(el("Your name", role="input:text", field="name name")) is None
    assert safety.secret_field_reason(el("Search products", role="input:search")) is None


def test_card_number_text_is_detected():
    assert safety.looks_secret("4111 1111 1111 1111")
    assert not safety.looks_secret("MacBook Air M3")


def test_enter_in_search_is_fine_but_in_a_form_needs_approval():
    assert safety.submit_reason(el("Search products", role="input:search", form="search.html")) is None
    assert safety.submit_reason(el("Message", role="textarea", form="contact-send contact")) is not None


def test_enter_in_a_get_form_that_only_asks_for_a_page_needs_no_approval():
    """Capability check 7 Dec: Enter in OpenStreetMap's directions form (method="get") asked for approval."""
    assert safety.submit_reason(el("To", role="input:text", form="/directions", method="get")) is None
    assert safety.submit_reason(el("Price from", role="input:number", form="/catalogue", method="get")) is None
    # no method written by the page (its script may send it), or POST: still asks
    assert safety.submit_reason(el("To", role="input:text", form="/directions")) is not None
    assert safety.submit_reason(el("To", role="input:text", form="/directions", method="post")) is not None
    # a GET form whose words say it sends something still asks
    assert safety.submit_reason(el("Your email", role="input:email", form="/newsletter", method="get")) is not None
    assert safety.submit_reason(el("Comment", role="input:text", form="/post-comment", method="get")) is not None
    assert safety.submit_reason(el("Email", role="input:text", form="/unsubscribe", method="get")) is not None
    assert safety.submit_reason(el("Amount", role="input:text", form="/pay", method="get")) is not None
    # and a send shortcut still asks anywhere
    assert safety.keys_reason("{Ctrl+Enter}", el("To", role="input:text", form="/directions", method="get"))


def test_ticking_a_plain_option_in_a_post_form_needs_no_approval():
    """Capability check 7 Dec: httpbin's pizza form (action "/post") asked for approval to tick "Bacon", "Onion"."""
    from webagent.browser.session import Snapshot
    refs = {r: {**el(n, role=role, form="/post"), "ref": r} for r, n, role in [
        ("e1", "Bacon", "input:checkbox"), ("e2", "Medium", "input:radio"),
        ("e3", "I agree to the terms", "input:checkbox"), ("e4", "Submit order", "button")]}
    snap = Snapshot(url="https://httpbin.org/forms/post", title="", text="", refs=refs)
    form = lambda *refs_: T.validate("fill_form", {"fields": [{"ref": r, "value": "true"} for r in refs_]})
    assert T.gate("fill_form", form("e1", "e2"), snap).kind == "ok"
    g = T.gate("fill_form", form("e1", "e3"), snap)
    assert g.kind == "approval" and "agree" in g.reason and "Bacon" not in g.reason
    assert T.gate("click", T.validate("click", {"ref": "e4"}), snap).kind == "approval"   # sending still asks


def test_domains(monkeypatch):
    from types import SimpleNamespace
    assert safety.domain_of("https://www.Amazon.com/x") == "amazon.com"
    assert safety.domain_reason("file:///etc/passwd")
    assert safety.domain_reason("https://example.com") is None  # no lists set
    monkeypatch.setattr(safety, "settings", SimpleNamespace(allowed_domains=["python.org"], blocked_domains=["evil.com"]))
    assert safety.domain_reason("https://docs.python.org/3/") is None
    assert "not on the allowed" in safety.domain_reason("https://example.com")
    assert "blocked" in safety.domain_reason("https://evil.com")


def test_tool_schemas_are_valid_for_groq():
    schemas = T.schemas()
    names = {s["function"]["name"] for s in schemas}
    assert {"go_to", "click", "type", "finish", "ask_user", "look", "note"} <= names
    for s in schemas:
        params = s["function"]["parameters"]
        assert params["type"] == "object"
        assert "why" in params["properties"]
        assert s["function"]["description"]


def test_validate_gives_clear_errors():
    with pytest.raises(ValueError, match="no tool named"):
        T.validate("hack", {})
    with pytest.raises(ValueError, match="Wrong arguments for click"):
        T.validate("click", {"why": "x"})
    assert T.validate("scroll", {}).direction == "down"


def test_parse_json_handles_fences():
    assert parse_json('```json\n{"ok": true}\n```') == {"ok": True}
    assert parse_json('Sure! {"plan": ["a"]} done') == {"plan": ["a"]}
    assert parse_json("nothing") == {}


def test_task_lifecycle_in_db():
    t = db.create_task("Find a price", None, None)
    assert t["status"] == "queued"
    db.add_step(t["id"], node="act", tool="go_to", args={"url": "x"}, why="w", result="r", url="https://a.com")
    db.update_task(t["id"], status="done", answer="42")
    got = db.get_task(t["id"])
    assert got["status"] == "done" and got["steps_count"] == 1 and got["finished_at"]
    assert got["current_url"] == "https://a.com"
    assert db.get_steps(t["id"])[0]["tool"] == "go_to"


def test_interactions():
    t = db.create_task("Buy it", None, None)
    iid = db.open_interaction(t["id"], "approval", "Buy now?", {"what": "Click Buy"})
    assert db.pending_interaction(t["id"])["id"] == iid
    assert db.interaction_answer(iid) is None
    assert not db.answer_interaction(t["id"], {"text": "x"}, kind="question")
    assert db.answer_interaction(t["id"], {"approved": True}, kind="approval")
    assert db.interaction_answer(iid) == {"approved": True}
    assert db.pending_interaction(t["id"]) is None


def test_memory_finds_lessons_by_site_and_by_words():
    memory.remember("shop.example", "The search box is at the top; prices show under each product title.")
    memory.remember("news.example", "Articles have a summary box at the start.")
    by_site = memory.recall("anything", ["shop.example"])
    assert by_site and by_site[0]["domain"] == "shop.example"
    by_words = memory.recall("find product prices with the search box", [])
    assert any(s["domain"] == "shop.example" for s in by_words)
    # a near-duplicate replaces the old lesson
    memory.remember("shop.example", "The search box is at the top; prices show under each product title!")
    assert len([s for s in db.list_skills() if s["domain"] == "shop.example"]) == 1


def test_conversation_history():
    conv = uuid.uuid4().hex[:12]  # unique: a Postgres test database keeps rows between runs
    a = db.create_task("Q1", conv, None)
    db.update_task(a["id"], status="done", answer="A1")
    b = db.create_task("Q2", conv, None)
    hist = db.conversation_history(conv, b["id"])
    assert [h["answer"] for h in hist] == ["A1"]


def test_a_failed_message_is_in_the_history_and_marked(monkeypatch):
    # live 3 Dec: "sned to Aymen a message" failed; "what is the issue" then had no history and searched the web
    from webagent import runner
    conv = uuid.uuid4().hex[:12]
    a = db.create_task("sned to Aymen a message", conv, None)
    db.update_task(a["id"], status="failed", answer="No platform or address was given for Aymen.")
    s = db.create_task("search laptops", conv, None)
    db.update_task(s["id"], status="cancelled", answer="")
    b = db.create_task("what is the issue", conv, None)
    hist = db.conversation_history(conv, b["id"])
    assert [h["id"] for h in hist] == [a["id"], s["id"]]
    turns = runner.earlier_turns(conv, b["id"])
    assert turns[0]["answer"] == "[THIS TASK FAILED] No platform or address was given for Aymen."
    assert turns[1]["answer"].startswith("[STOPPED by the person")
    from webagent.agent import prompts
    assert "what is the issue?" in prompts.PLAN and "what is the issue?" in prompts.CHECK


def test_find_passages_returns_matching_paragraphs_in_page_order():
    from webagent.browser.session import find_passages
    text = "\n".join(["Intro line", "History of the country.", "It was admitted to the United Nations in 1955.",
                      "Unrelated text.", "Geography: the highest point is 1,854 m.", "More text."])
    got = find_passages(text, "admitted United Nations")
    assert "admitted to the United Nations in 1955" in got and "highest point" not in got
    assert got.index("History") < got.index("admitted")  # one line of context, page order
    assert find_passages(text, "zebra") == "" and find_passages(text, "a") == ""


def test_waiting_for_a_person_does_not_use_the_time_limit():
    from datetime import datetime, timezone

    from webagent.agent.graph import _pause_out
    from webagent.runner import _epoch
    assert _pause_out({"started": 100.0}, {"approved": True, "waited": 600}) == {"started": 700.0}
    assert _pause_out({"started": 100.0}, {"approved": True}) == {}
    naive_utc = datetime(2026, 11, 22, 0, 0, 0).isoformat()  # how SQLite returns it
    aware = datetime(2026, 11, 22, 0, 0, 0, tzinfo=timezone.utc).isoformat()  # how PostgreSQL returns it
    assert _epoch(naive_utc) == _epoch(aware)


def _step(tool, args, result="Selected 'iPhone 15'.", url="https://shop.test/compare", ok=True):
    return {"n": 0, "tool": tool, "args": args, "why": "", "result": result, "ok": ok, "url": url}


def test_third_identical_action_is_refused():
    from webagent.agent.graph import _repeat_reason
    pick = {"ref": "e1", "option": "iPhone 15"}
    url = "https://shop.test/compare"
    two = {"steps": [_step("select", pick), _step("select", pick)]}
    # the 3rd identical select on the same page is refused (the "why" text does not matter)
    assert _repeat_reason(two, "select", {**pick, "why": "again"}, url)
    # a reflect in between does not reset it: the action still cannot help
    assert _repeat_reason({"steps": two["steps"] + [_step("reflect", {})]}, "select", pick, url)
    # once is fine, another option is fine, another page is fine
    assert _repeat_reason({"steps": two["steps"][:1]}, "select", pick, url) is None
    assert _repeat_reason(two, "select", {"ref": "e1", "option": "iPhone 18"}, url) is None
    assert _repeat_reason(two, "select", pick, "https://shop.test/other") is None
    # different results (for example "Load more" showing new text) mean progress: allowed
    moving = {"steps": [_step("click", {"ref": "e9"}, "New text: items 1-10"),
                        _step("click", {"ref": "e9"}, "New text: items 11-20")]}
    assert _repeat_reason(moving, "click", {"ref": "e9"}, url) is None
    # scrolling down several times is normal
    scrolls = {"steps": [_step("scroll", {"direction": "down"}, "Scrolled down.")] * 3}
    assert _repeat_reason(scrolls, "scroll", {"direction": "down"}, url) is None
    # refused attempts do not count as tries
    refused = {"steps": [_step("select", pick), _step("select", pick, "Refused: ...", ok=False)]}
    assert _repeat_reason(refused, "select", pick, url) is None


def test_stuck_means_repeating_results_not_just_the_same_page():
    from webagent.agent.graph import _stuck
    scrolling = [_step("scroll", {"direction": "down"}, "Scrolled down.") for _ in range(8)]
    assert _stuck({"steps": scrolling})
    # 8 calculator buttons in a desktop app: same "url", but the display changes every time
    presses = [_step("desktop_click", {"ref": f"d{i}"}, f"Clicked.\nDisplay is {i}", url="") for i in range(8)]
    assert not _stuck({"steps": presses})


def test_model_gets_todays_date_and_trusts_the_page():
    import time

    from webagent.agent import prompts
    from webagent.agent.graph import _render
    text = _render({"task": "The iphone comparison", "plan": ["Compare"], "steps": []}, "(page)")
    assert f"TODAY: {time.strftime('%A %d %B %Y')}" in text and "trust the page" in text
    assert "weekend is Friday and Saturday" in text
    assert "newer" in prompts.SYSTEM and "newer" in prompts.REFLECT and "newer" in prompts.CHECK


def test_last_steps_are_for_answering_not_browsing():
    from webagent.agent import tools as tools_mod
    from webagent.agent.graph import FINAL_TOOLS, _final_stretch, _render
    assert not _final_stretch({"step_count": 30}, 40)
    assert _final_stretch({"step_count": 35}, 40)
    names = {s["function"]["name"] for s in tools_mod.schemas(FINAL_TOOLS)}
    assert names == {"note", "finish", "give_up"} and len(tools_mod.schemas()) == len(tools_mod.TOOLS)
    late = _render({"task": "t", "plan": [], "steps": [], "step_count": 36}, "(page)", 40)
    early = _render({"task": "t", "plan": [], "steps": [], "step_count": 10}, "(page)", 40)
    assert "FINAL STEPS" in late and "FINAL STEPS" not in early


# ---------------------------------------------------------------- tool groups (fewer tokens per turn)

def test_simple_task_gets_only_the_core_tools():
    assert T.task_groups("Latest stable Python version on python.org and its release date") == set()
    core = T.available(groups=set())
    assert "more_tools" in core and "read_table" not in core and "desktop_open" not in core
    assert len(core) < len(T.available())


def test_task_words_switch_on_groups():
    assert {"forms", "files"} <= T.task_groups("Fill the job application form and attach my CV")
    assert "tables" in T.task_groups("Compare the specs of the two phones")
    assert "login" in T.task_groups("Check my orders on the shop")
    assert "desktop" in T.task_groups("Use the calculator to work out 1234*56")


def test_the_page_switches_on_groups():
    from webagent.browser.session import Snapshot
    refs = {f"e{i}": {"role": r} for i, r in enumerate(["input:text", "input:email", "select", "input:password"])}
    refs["e9"] = {"role": "link", "href": "/docs/guide.pdf"}
    snap = Snapshot(url="http://x", title="", text="", refs=refs, tables=1)
    assert T.page_groups(snap) == {"tables", "forms", "files", "login"}
    assert T.page_groups(Snapshot(url="http://x", title="", text="")) == set()


def test_more_tools_adds_a_group_for_the_rest_of_the_task():
    args = T.validate("more_tools", {"groups": ["tables", "files"]})
    from types import SimpleNamespace
    res = T.run("more_tools", args, browser=SimpleNamespace(live_source=None), llm=None, snap=None)
    assert res.ok and set(res.groups) == {"tables", "files"} and "read_table" in res.text
    with pytest.raises(ValueError):
        T.validate("more_tools", {"groups": ["phone"]})


def test_more_tools_offers_only_the_groups_not_yet_on():
    more = next(s for s in T.schemas({"more_tools"}, missing=["tables", "login"]))["function"]
    assert more["parameters"]["properties"]["groups"]["items"]["enum"] == ["tables", "login"]
    assert "read_table" in more["description"] and "fill_form" not in more["description"]
    assert T.schemas({"more_tools"}, missing=[]) == []
    assert "helpers" not in T.missing_groups(set(), helper=True)


def test_tool_outside_the_offered_list_is_refused_with_a_hint():
    from webagent.agent import graph
    ctx = graph.Ctx(task_id="t-groups", browser=None, llm=None)
    graph.CONTEXTS["t-groups"] = ctx
    try:
        state = {"pending": {"name": "list_files", "args": {}, "url": "", "tools": sorted(T.available(groups=set()))},
                 "steps": []}
        out = graph.gate(state, {"configurable": {"thread_id": "t-groups"}})
        assert "more_tools" in out["decision"]["refused"] and "files" in out["decision"]["refused"]
        # harmless groups (tables, forms, gestures) need no extra more_tools step
        state["pending"] = {**state["pending"], "name": "read_table"}
        out = graph.gate(state, {"configurable": {"thread_id": "t-groups"}})
        assert "not available" not in str(out["decision"].get("refused", ""))
    finally:
        graph.CONTEXTS.pop("t-groups", None)


def test_login_window_opens_on_the_page_the_agent_is_on():
    from webagent.agent.graph import _login_url
    signin = "https://accounts.google.com/v3/signin/identifier?continue=https://chat.google.com/"
    assert _login_url("google.com", signin) == signin
    assert _login_url("github.com", signin) == "https://github.com"
    assert _login_url("https://github.com/login", "") == "https://github.com/login"


def test_login_is_only_saved_after_a_real_sign_in():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("login_script", Path(__file__).parent.parent / "scripts" / "login.py")
    login = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(login)
    anon = {"cookies": [{"name": "NID", "domain": ".google.com", "httpOnly": True}]}
    before = {("NID", ".google.com")}
    # Only looked at the page: no new cookies -> not signed in (this was the false "saved" for google.com)
    assert not login.signed_in(before, anon, "google.com", saw_password=False, password_now=False)
    after = {"cookies": anon["cookies"] + [{"name": "SID", "domain": ".google.com", "httpOnly": True}]}
    assert login.signed_in(before, after, "google.com", saw_password=True, password_now=False)
    # Still on the password form -> not signed in
    assert not login.signed_in(before, after, "google.com", saw_password=True, password_now=True)
    # A script cookie after a password form (the test shop) counts; a script cookie alone does not
    shop = {"cookies": [{"name": "shop_session", "domain": "127.0.0.1", "httpOnly": False}]}
    assert login.signed_in(set(), shop, "127.0.0.1", saw_password=True, password_now=False)
    assert not login.signed_in(set(), shop, "127.0.0.1", saw_password=False, password_now=False)


def test_agent_edge_mode_asks_to_sign_in_in_that_window(monkeypatch):
    import dataclasses
    from webagent import config
    from webagent.agent import tools
    on = dataclasses.replace(config.settings, agent_edge=True)
    monkeypatch.setattr(tools, "settings", on)
    q = tools.login_question("google.com")
    assert "agent's Edge" in q and "done" in q and "password" in q
    monkeypatch.setattr(tools, "settings", dataclasses.replace(config.settings, agent_edge=False))
    monkeypatch.setattr(tools.sys, "platform", "win32")
    q = tools.login_question("google.com")
    assert "Take over" in q and "Done" in q and "Open login window" in q   # a PC can also open a window
    monkeypatch.setattr(tools.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    q = tools.login_question("google.com")
    assert "Take over" in q and "Open login window" not in q   # a server has no screen: no window to open


def test_opening_the_same_address_a_third_time_is_refused():
    from webagent.agent.graph import _repeat_reason
    a = "https://docs.google.com/forms/d/e/1FAIpQ/viewform"
    steps = [{"tool": "go_to", "args": {"url": a}, "ok": True, "result": "Opened " + a},
             {"tool": "back", "args": {}, "ok": True, "result": "Went back"},
             {"tool": "go_to", "args": {"url": a + "/"}, "ok": True, "result": "Opened " + a},
             {"tool": "back", "args": {}, "ok": True, "result": "Went back"}]
    assert "twice" in _repeat_reason({"steps": steps}, "go_to", {"url": a}, "")
    assert _repeat_reason({"steps": steps[:2]}, "go_to", {"url": a}, "") is None


def test_the_same_click_is_not_a_loop_while_each_click_brings_new_text():
    from webagent.agent.graph import _stuck
    show_more = [{"tool": "click", "args": {"ref": "e1"}, "url": "u", "ok": True,
                  "result": f"New text on the page: review {i}"} for i in range(3)]
    assert not _stuck({"steps": show_more})          # "Show more" loading the next reviews each time
    same = [{"tool": "click", "args": {"ref": "e1"}, "url": "u", "ok": True,
             "result": "No visible text changed on the page."} for _ in range(3)]
    assert _stuck({"steps": same})


def test_done_so_far_keeps_real_actions_from_all_steps():
    from webagent.agent.graph import _done_so_far, _render
    steps = [{"n": 10, "tool": "click", "ok": True,
              "result": 'New text on the page: Cart (1) | Added to Cart: Lenovo IdeaPad Slim 5 14" Laptop'}]
    steps += [{"n": 11 + i, "tool": "find_in_page", "ok": True, "result": "Paragraphs ..."} for i in range(30)]
    state = {"task": "add the best laptop to the cart", "steps": steps}
    done = _done_so_far(state)
    assert done == ['step 10: Added to Cart: Lenovo IdeaPad Slim 5 14" Laptop']   # step 10 is long out of the recent list
    assert "DONE SO FAR" in _render(state, "") and "Slim 5" in _render(state, "")
    refused = {"task": "t", "steps": [{"n": 1, "tool": "click", "ok": False, "result": "Added to Cart: X"}]}
    assert _done_so_far(refused) == []


def test_a_malformed_tool_call_is_rebuilt_from_what_the_model_wrote():
    from webagent.llm import recover_tool_call
    names = {"find_in_page", "click", "finish"}
    c = recover_tool_call('{"name": "find_in_page", "arguments": {"words": "Select all"}}', names)
    assert c.name == "find_in_page" and c.args == {"words": "Select all"}
    c = recover_tool_call('<|channel|>commentary to=functions.click <|constrain|>json<|message|>{"ref": "e22"}', names)
    assert c.name == "click" and c.args == {"ref": "e22"}
    c = recover_tool_call('{"name": "click", "arguments": "{\\"ref\\": \\"e5\\"}"}', names)
    assert c.args == {"ref": "e5"}
    assert recover_tool_call('{"name": "delete_everything", "arguments": {}}', names) is None   # unknown tool
    assert recover_tool_call("I will click the button", names) is None


def test_groq_bad_tool_call_is_recovered_or_retried_only_once(monkeypatch):
    import webagent.llm as L
    monkeypatch.setattr(L.time, "sleep", lambda s: None)

    class BadCall(Exception):
        status_code = 400

        def __init__(self, gen):
            super().__init__("Error code: 400 - tool_use_failed")
            self.body = {"error": {"code": "tool_use_failed", "failed_generation": gen}}

    class Completions:
        calls = 0
        gen = ""

        def create(self, **kw):
            Completions.calls += 1
            raise BadCall(Completions.gen)

    llm = L.GroqLLM(api_key="test-key")
    llm.client = type("C", (), {"chat": type("Ch", (), {"completions": Completions()})()})()
    tools = [{"type": "function", "function": {"name": "finish", "parameters": {}}}]
    Completions.gen = '{"name": "finish", "arguments": {"answer": "done"}}'
    reply = llm.chat([{"role": "user", "content": "x"}], tools=tools)
    assert reply.tool_calls[0].name == "finish" and Completions.calls == 1
    Completions.calls, Completions.gen = 0, "gibberish"
    with pytest.raises(L.LLMError, match="invalid tool call"):
        llm.chat([{"role": "user", "content": "x"}], tools=tools)
    # one call: decide (the only caller with tools) asks again itself with a stricter hint; a retry here as well
    # made one bad decision cost up to 4 calls (MLflow issue "Invalid tool calls", 25 Nov)
    assert Completions.calls == 1


def test_planner_and_checker_do_not_add_requirements_the_person_did_not_state():
    from webagent.agent import prompts
    # Live run: "u should tell from where the important emails just" was read as "today's emails"; the checker then
    # rejected a correct list of senders and the agent searched for today's mail until the time ran out.
    assert 'never add a requirement they did not state' in prompts.PLAN and '"just"' in prompts.PLAN
    assert "Never add a requirement the person's words do not state" in prompts.CHECK
    assert "1-50 of\n  many" in prompts.SYSTEM or "of many" in prompts.SYSTEM


def test_a_question_the_person_answered_is_not_asked_again():
    """Live run (Google Chat): the agent drafted a reply, asked for approval, got "yes", and asked again 6 times."""
    from webagent.agent.graph import _asked_before, _render
    q = ('The last message from Mahmoud Ayman Sayed is: "I have other tasks..." A fast reply could be: "Sure, I will '
         'start improving the project today." Do you approve sending this reply?')
    state = {"task": "recommend a fast reply and get my approval to send it", "plan": [],
             "steps": [{**_step("ask_user", {"question": q}, "The person answered: yes approved"), "n": 4}]}
    again = _asked_before(state, q.replace("A fast reply could be", "Suggested quick reply"))
    assert again and "step 4" in again and "yes approved" in again and "type exactly that text" in again
    assert _asked_before(state, "Which of your two email accounts should I use?") is None
    # the model sees the whole question next to the answer, not 160 characters of it
    text = _render(state, "(page)")
    assert "Do you approve sending this reply?" in text and "THE PERSON ALREADY ANSWERED" in text


def test_text_the_person_approved_is_sent_without_asking_twice():
    from webagent.agent import tools as T
    from webagent.agent.graph import _approved_in_chat
    from webagent.browser.session import Snapshot
    q = 'Suggested reply: "Sure, I will start improving the project today." Do you approve sending it?'
    typed = _step("type", {"ref": "e5", "text": "Sure, I will start improving the project today."}, "Typed.")
    snap = Snapshot(url="https://chat.test", title="", text="", refs={
        "e7": {"ref": "e7", "role": "button", "name": "Send message"},
        "e8": {"ref": "e8", "role": "button", "name": "Delete conversation"}})
    yes = {"steps": [{**_step("ask_user", {"question": q}, "The person answered: yes"), "n": 3}, typed]}
    enter = T.validate("press", {"key": "Enter"})
    assert _approved_in_chat(yes, "press", enter) == (3, "yes")
    assert _approved_in_chat(yes, "click", T.validate("click", {"ref": "e7"}), snap)
    # only the action that sends it: never another risky button
    assert _approved_in_chat(yes, "click", T.validate("click", {"ref": "e8"}), snap) is None
    # other text, or a "no", still asks the person
    other = {"steps": [yes["steps"][0], _step("type", {"ref": "e5", "text": "I quit."}, "Typed.")]}
    assert _approved_in_chat(other, "press", enter) is None
    no = {"steps": [{**_step("ask_user", {"question": q}, "The person answered: no, make it shorter"), "n": 3}, typed]}
    assert _approved_in_chat(no, "press", enter) is None


def test_enter_in_a_chat_box_without_a_form_needs_approval():
    assert safety.submit_reason(el("Message Mahmoud Ayman Sayed", role="textbox")) is not None
    assert safety.submit_reason(el("History is on", role="textbox")) is not None
    assert safety.submit_reason(el("Search chat", role="input:text")) is None
    assert safety.submit_reason(el("Quantity", role="input:text")) is None


def test_send_shortcuts_and_enter_in_message_boxes_need_approval():
    """Review 24 Nov: keys "{Ctrl+Enter}" in Gmail and "Hello{Enter}" in a chat box sent without approval."""
    from webagent.browser.session import Snapshot
    refs = {"e5": {"ref": "e5", "role": "textbox", "name": "Message Body"},           # Gmail compose body
            "e6": {"ref": "e6", "role": "textbox", "name": "History is on"},          # Google Chat box
            "e7": {"ref": "e7", "role": "textbox", "name": "Document body"},          # a document editor
            "e8": {"ref": "e8", "role": "input:search", "name": "Search mail"},
            "e9": {"ref": "e9", "role": "canvas", "name": "drawing 900x500"}}         # a spreadsheet grid
    snap = Snapshot(url="https://mail.test", title="", text="", refs={k: {**v} for k, v in refs.items()})

    def kind(text, ref="", last=None):
        return T.gate("keys", T.validate("keys", {"text": text, "ref": ref}), snap, last).kind

    # send shortcuts, with or without a target
    for text in ("{Ctrl+Enter}", "{Control+Enter}", "{Cmd+Enter}", "{Meta+Return}", "Thanks!{Ctrl+Enter}", "{Alt+S}"):
        assert kind(text, "e5") == "approval", text
        assert kind(text) == "approval", text
    # Enter where Enter sends: the given box, or the box typed into last when no ref is given
    for text in ("Hello{Enter}", "Hello\n", "{Enter}", "{Return}"):
        assert kind(text, "e6") == "approval", text
        assert kind(text, last=refs["e6"]) == "approval", text
    # Enter that only starts a new line or searches: no approval
    assert kind("Line one\nLine two", "e5") == "ok"           # Gmail body: Enter is a new line
    assert kind("Monday: plan\nTuesday: review", "e7") == "ok"
    assert kind("invoice{Enter}", "e8") == "ok"
    assert kind("Date\tProduct\nMon\tMilk\n", "e9") == "ok"   # typing a table into a sheet
    assert kind("Date\tProduct\nMon\tMilk\n") == "ok"
    assert kind("{Ctrl+A}{Backspace}", "e6") == "ok"


def test_text_approved_in_chat_can_be_sent_with_keys():
    from webagent.agent.graph import _approved_in_chat
    q = 'Suggested reply: "Good morning, Eng. Mahmoud!" Do you approve sending it?'
    asked = {**_step("ask_user", {"question": q}, "The person answered: yes approved"), "n": 2}
    state = {"steps": [asked]}
    assert _approved_in_chat(state, "keys", T.validate("keys", {"text": "Good morning, Eng. Mahmoud!{Enter}"}))
    typed = _step("keys", {"text": "Good morning, Eng. Mahmoud!"}, "Typed.")
    assert _approved_in_chat({"steps": [asked, typed]}, "keys", T.validate("keys", {"text": "{Ctrl+Enter}"}))
    # other words are not covered by the yes
    assert _approved_in_chat(state, "keys", T.validate("keys", {"text": "See you never{Enter}"})) is None


# ---------------------------------------------------------------- fixes 1-3 (24 Nov) and Arabic

def _ex(url, more=True):
    res = "From " + url + ":\n- Aero 14: $650" + ("\nThis list goes on: the page has a Next / Show more control." if more else "")
    return _step("extract", {"what": "laptops: name, price"}, res, url=url)


def test_whole_list_answer_from_page_one_is_sent_back():
    from webagent.agent.graph import _code_check
    page1 = "https://shop.test/search?q=laptop"
    state = {"task": "Find the cheapest laptop", "answer": "The cheapest laptop is Aero 14 at $650.",
             "steps": [_ex(page1)]}
    problem, extra = _code_check(state)
    assert problem and problem["fix"] == "work" and "goes on" in problem["problem"] and extra == {}
    # opened page 2 of the same list: fine
    state["steps"] = [_ex(page1), _ex("https://shop.test/search?q=laptop&page=2", more=False)]
    assert _code_check(state) == ({}, {})
    # "Show more" loaded more rows on the same page: fine
    state["steps"] = [_ex(page1), _step("click", {"ref": "e9"}, "New text on the page: Zen 13 $590", url=page1)]
    assert _code_check(state) == ({}, {})
    # the answer limits itself to what was seen: fine
    state["steps"] = [_ex(page1)]
    state["answer"] = "Of the first 20 results, the cheapest is Aero 14 at $650."
    assert _code_check(state) == ({}, {})
    # a task that does not need the whole list: fine
    assert _code_check({"task": "Open the Aero 14 page", "answer": "Opened it: $650.", "steps": [_ex(page1)]}) == ({}, {})


def test_arabic_whole_list_task_is_checked_too():
    from webagent.agent.graph import _code_check
    state = {"task": "ابحث عن أرخص لابتوب", "answer": "أرخص لابتوب هو Aero 14 بسعر 650$.",
             "steps": [_ex("https://shop.test/search?q=laptop")]}
    assert _code_check(state)[0]


def test_nothing_new_gets_one_second_look():
    from webagent.agent.graph import _code_check
    for task, answer in [("Did Ahmad send me a new message?", "No, Ahmad has not sent any new message."),
                         ("Any new emails?", "There are no new emails."),
                         ("هل أرسل لي أحمد رسالة جديدة؟", "لا، لم يرسل أحمد أي رسالة جديدة."),
                         ("هل يوجد جديد في البريد؟", "لا جديد في البريد.")]:
        problem, extra = _code_check({"task": task, "answer": answer, "steps": []})
        assert problem and extra == {"second_look": True}, task
        # after the second look the answer goes on to the normal check
        assert _code_check({"task": task, "answer": answer, "steps": [], "second_look": True}) == ({}, {})
    # an action the person said no to is not a reading of the page
    st = {"task": "Reply to Ahmad's message", "answer": "I did not send the reply because you said no.",
          "steps": [], "rejected": [{"key": "x"}]}
    assert _code_check(st) == ({}, {})
    # a normal answer is not touched
    assert _code_check({"task": "Any new emails?", "answer": "Yes: 2 new emails, the newest from Sara at 10:02.",
                        "steps": []}) == ({}, {})


def test_extract_hint_is_not_given_for_a_previous_page_arrow():
    import inspect
    src = inspect.getsource(T)
    assert "[›»>]|التالي" in src


@pytest.mark.parametrize("name", ["إرسال", "ارسال", "اشتر الآن", "إتمام الطلب", "تأكيد الطلب", "حذف الحساب", "ادفع",
                                  "نشر", "اشترك", "احجز الآن"])
def test_arabic_risky_buttons_need_approval(name):
    assert safety.risky_reason(el(name)) is not None


@pytest.mark.parametrize("name", ["بحث", "التالي", "عرض المزيد", "رفض", "تسجيل الدخول", "إغلاق", "أضف إلى السلة",
                                  "لابتوب لينوفو"])
def test_arabic_safe_buttons_do_not(name):
    assert safety.risky_reason(el(name)) is None


def test_arabic_secret_fields_search_and_chat_boxes():
    assert safety.secret_field_reason(el("كلمة المرور", role="textbox"))
    assert safety.secret_field_reason(el("رقم البطاقة", role="textbox"))
    assert safety.secret_field_reason(el("رمز التحقق", role="textbox"))
    assert safety.secret_field_reason(el("الاسم الكامل", role="textbox")) is None
    assert safety.submit_reason(el("ابحث في المتجر", role="textbox", form="f")) is None
    assert safety.submit_reason(el("اكتب رسالة", role="input:text"))
    assert safety.risky_reason(el("حذف", role="link"))


def test_arabic_yes_and_no_answers():
    from webagent.agent.graph import _is_yes
    for a in ["نعم", "نعم أرسلها", "موافق", "أرسلها", "تمام", "حسنا", "اكيد", "yes"]:
        assert _is_yes(a), a
    for a in ["لا", "لا تبعث", "نعم لكن غيّر التحية", "انتظر", "no"]:
        assert not _is_yes(a), a


def test_asking_for_login_details_in_arabic_is_refused():
    assert T.ASKS_FOR_LOGIN.search("ما هي كلمة المرور الخاصة بك؟")
    assert T.ASKS_FOR_LOGIN.search("أرسل لي رمز التحقق")
    assert T.ASKS_FOR_LOGIN.search("ما هو البريد الإلكتروني لحساب أمازون؟")
    assert not T.ASKS_FOR_LOGIN.search("هل تريد اللون الأسود أم الأبيض؟")


def test_no_results_in_arabic():
    from webagent.browser.session import BrowserSession
    assert BrowserSession.NO_RESULTS.search("لا توجد نتائج لـ لابتوب")
    assert BrowserSession.NO_RESULTS.search("لم يتم العثور على أي منتج")


def test_memory_embeds_arabic_and_matches_spellings():
    v = memory.embed("ابحث عن أرخص لابتوب في المتجر")
    assert any(v)
    a, b = memory.embed("الأسعار في صفحة المنتج"), memory.embed("اسعار صفحة منتج")
    assert sum(x * y for x, y in zip(a, b)) > 0.5


def test_checker_that_fails_twice_never_passes_the_answer_as_checked(monkeypatch):
    from types import SimpleNamespace
    from webagent.agent import graph as G
    calls = []
    monkeypatch.setattr(G, "_chat_json", lambda *a, **k: calls.append(1) or {})

    def snap():
        raise RuntimeError("no page")
    ctx = SimpleNamespace(on_step=lambda s: None, browser=SimpleNamespace(url="https://shop.test/", snapshot=snap))
    monkeypatch.setitem(G.CONTEXTS, "t-check", ctx)
    out = G.check({"task": "Price of Aero 14?", "answer": "$650", "steps": [], "notes": []},
                  {"configurable": {"thread_id": "t-check"}})
    assert len(calls) == 2                                   # tried once more
    assert out["status"] == "done" and "could not be checked" in out["answer"]
    assert out["steps"][-1]["result"] == "Could not run the check."


# ---------------------------------------------------------------- the agent keeps what it read (24 Nov)

def _n(step, n):
    return {**step, "n": n}


def test_every_list_read_stays_in_full_for_the_next_turns():
    from webagent.agent.graph import _render
    p1, p2 = "https://shop.test/s?q=laptop", "https://shop.test/s?q=laptop&page=2"
    page1 = "From " + p1 + ":\n" + "\n".join(f"| Laptop {i} | ${500 + i} | 16 GB |" for i in range(30)) + \
            "\nThis list goes on: the page has a Next / Show more control."
    page2 = "From " + p2 + ":\n| ThinkPad T14 | $629.00 | 16 GB |"
    steps = [_n(_step("extract", {"question": "every laptop: name, price, RAM"}, page1, url=p1), 1),
             _n(_step("click", {"ref": "e9"}, "Now at " + p2, url=p2), 2),
             _n(_step("extract", {"question": "every laptop: name, price, RAM"}, page2, url=p2), 3)]
    steps += [_n(_step("scroll", {"direction": "down"}, "Scrolled.", url=p2), n) for n in range(4, 20)]
    text = _render({"task": "cheapest laptop with 16 GB", "steps": steps, "current_url": p2}, "(page)")
    assert "PAGES YOU ALREADY READ" in text
    assert "Laptop 29 | $529" in text                     # page 1 is still there, 18 steps later
    assert "ThinkPad T14 | $629.00" in text
    assert "the list goes on" in text and "the end of this list" in text


def test_reading_the_same_unchanged_page_again_is_refused():
    from webagent.agent.graph import _read_before
    p1, p2 = "https://shop.test/s", "https://shop.test/s?page=2"
    q = "every laptop: name, price, RAM"
    ex = _n(_step("extract", {"question": q}, "From x:\n| A | $1 |", url=p1), 1)
    nav = [_n(_step("click", {"ref": "e9"}, "Now at " + p2, url=p2), 2),
           _n(_step("back", {}, "Went back to " + p1, url=p1), 3)]
    assert _read_before({"steps": [ex] + nav}, p1, q) == 1
    assert _read_before({"steps": [ex] + nav}, p1, "every phone: name, price") is None    # another question
    assert _read_before({"steps": [ex] + nav}, p2, q) is None                            # another page
    # a filter on that page changed it: reading again is fine
    flt = _n(_step("click", {"ref": "e4"}, "e4 \"16 GB\" is now checked.", url=p1), 4)
    assert _read_before({"steps": [ex] + nav + [flt]}, p1, q) is None
    # the first read found nothing (still loading): fine
    empty = _n(_step("extract", {"question": q}, "From x:\nNothing found.", url=p1), 1)
    assert _read_before({"steps": [empty]}, p1, q) is None


def test_page_two_read_before_page_one_counts_as_the_whole_list():
    from webagent.agent.graph import _code_check
    p1, p2 = "https://shop.test/s?ram=16&page=1", "https://shop.test/s?ram=16&page=2"
    state = {"task": "the cheapest laptop", "answer": "The cheapest is T14 at $629.",
             "steps": [_ex(p2, more=False), _ex(p1, more=True)]}
    assert _code_check(state) == ({}, {})


def test_checker_claim_of_an_action_no_step_shows_is_ignored():
    from webagent.agent.graph import _claims_unseen_action
    read = [_n(_step("go_to", {"url": "u"}, "Opened u"), 1),
            _n(_step("extract", {"question": "laptops"}, "| T14 | $629 | Add to Cart |"), 2),
            _n(_step("click", {"ref": "e9"}, "Now at https://shop.test/s?page=2"), 3)]
    claim = "The agent added an item to the cart (step 2), which the task forbids."
    assert _claims_unseen_action({"steps": read}, claim)
    # a real add leaves a result: the claim stands
    added = read + [_n(_step("click", {"ref": "e5"}, "New text on the page: Added to Cart: T14"), 4)]
    assert not _claims_unseen_action({"steps": added}, claim)
    # an unknown click result: do not overrule the checker
    other = read + [_n(_step("click", {"ref": "e5"}, "New text on the page: Cart (1)"), 4)]
    assert not _claims_unseen_action({"steps": other}, claim)
    # other problems are not touched
    assert not _claims_unseen_action({"steps": read}, "The answer does not give the price.")


def test_json_mode_refusal_is_recovered_or_asked_again():
    from types import SimpleNamespace
    from webagent.llm import GroqLLM

    class Refused(Exception):
        status_code = 400

        def __init__(self, gen):
            super().__init__("json_validate_failed")
            self.body = {"error": {"code": "json_validate_failed", "failed_generation": gen}}

    def ok(text):
        msg = SimpleNamespace(content=text, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(total_tokens=5))

    def make(gen, then):
        seen = []

        def create(**kw):
            seen.append("response_format" in kw)
            if "response_format" in kw:
                raise Refused(gen)
            return ok(then)
        llm = GroqLLM.__new__(GroqLLM)
        llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        llm.model, llm.retries = "openai/gpt-oss-120b", 2
        return llm, seen

    # the refused text is JSON after all (wrapped in words): used as it is, no second call
    llm, seen = make('Here: {"ok": true}', "unused")
    assert parse_json(llm.chat([], json_mode=True).text) == {"ok": True} and seen == [True]
    # not JSON: asked once more without JSON mode
    llm, seen = make("**Cheapest:** T14 $629", '```json\n{"ok": false, "fix": "answer"}\n```')
    assert parse_json(llm.chat([], json_mode=True).text)["ok"] is False and seen == [True, False]


def test_going_back_and_forth_between_two_pages_is_stopped():
    from webagent.agent.graph import _repeat_reason
    p1, p2 = "https://shop.test/s?page=1", "https://shop.test/s?page=2"
    hops = [_n(_step("click", {"ref": "e178" if i % 2 == 0 else "e174"}, "Now at " + (p2 if i % 2 == 0 else p1),
                     url=p2 if i % 2 == 0 else p1), i + 1) for i in range(4)]
    r = _repeat_reason({"steps": hops}, "click", {"ref": "e178"}, p1)
    assert r and "back and forth" in r
    assert _repeat_reason({"steps": hops}, "extract", {"question": "laptops"}, p1) is None    # reading is fine
    # three pages in a row (page 1, 2, 3, 4) is normal paging, not ping-pong
    walk = [_n(_step("click", {"ref": "e178"}, f"Now at p{i}", url=f"https://shop.test/s?page={i}"), i)
            for i in range(1, 5)]
    assert _repeat_reason({"steps": walk}, "click", {"ref": "e178"}, "https://shop.test/s?page=4") is None
    # a read in between breaks the loop
    mixed = hops[:3] + [_n(_step("extract", {"question": "x"}, "From p1:\n| A |", url=p1), 4)]
    assert _repeat_reason({"steps": mixed}, "click", {"ref": "e178"}, p1) is None


def test_after_one_back_and_forth_warning_a_shorter_loop_is_stopped():
    # Eval 25 Nov: after the first refusal the agent went page 1, 2, 1, 2 again until the next refusal, 3 times
    from webagent.agent.graph import _repeat_reason
    p1, p2 = "https://shop.test/s?page=1", "https://shop.test/s?page=2"
    warn = _step("click", {"ref": "e2"}, "Refused: You went back and forth between a and b", url=p2, ok=False)
    hop = lambda i, u: _n(_step("click", {"ref": f"e{i}"}, "Now at " + u, url=u), i)
    steps = [_n(warn, 1), hop(2, p1), hop(3, p2), hop(4, p1)]
    assert "back and forth" in _repeat_reason({"steps": steps}, "click", {"ref": "e1"}, p1)
    assert _repeat_reason({"steps": steps[1:]}, "click", {"ref": "e1"}, p1) is None    # no warning before: not yet
    paging = [_n(warn, 1), hop(2, p1), hop(3, p2), hop(4, "https://shop.test/s?page=3")]
    assert _repeat_reason({"steps": paging}, "click", {"ref": "e1"}, p1) is None


def test_a_link_that_never_changes_anything_is_not_clicked_a_third_time():
    from webagent.agent.graph import _repeat_reason
    u = "https://chat.test/inbox"
    dead = lambda i: _n(_step("click", {"ref": "e1"}, "No visible text changed on the page.", url=u), i)
    other = lambda i: _n(_step("scroll", {"direction": "down"}, "Scrolled down.", url=u), i)
    steps = [dead(1), other(2), other(3), other(4), dead(5), other(6), other(7), other(8)]
    assert "does nothing here" in _repeat_reason({"steps": steps}, "click", {"ref": "e1"}, u)
    assert _repeat_reason({"steps": steps}, "click", {"ref": "e2"}, u) is None
    assert _repeat_reason({"steps": steps[:4]}, "click", {"ref": "e1"}, u) is None


def test_scrolling_a_page_already_read_whole_says_so():
    from webagent.agent.graph import _whole_page_read
    u = "https://shop.test/s"
    read = _n(_step("extract", {"question": "every product"}, "From " + u + ":\nA | 10 EGP", url=u), 1)
    scroll = _n(_step("scroll", {"direction": "down"}, "Scrolled down the page: now 4% down.", url=u), 2)
    assert _whole_page_read({"steps": [read, scroll]}, u) == 1
    clicked = _n(_step("click", {"ref": "e3"}, "New text on the page: Sorted", url=u), 3)
    assert _whole_page_read({"steps": [read, scroll, clicked]}, u) is None       # the page changed since
    part = _n(_step("read_page", {"part": 1}, "Page text, part 1 of 3 (" + u + "): ...", url=u), 1)
    assert _whole_page_read({"steps": [part]}, u) is None                        # only a part was read


# ---------------------------------------------------------------- reload in "new message" tasks, cart rules (24 Nov)

def test_a_reload_lets_the_agent_read_a_chat_again():
    from webagent.agent.graph import _read_before
    chat, q = "https://chat.test/c/1", "the newest message: sender, time, text"
    ex = _n(_step("extract", {"question": q}, "From chat:\nAli 10:02: hi", url=chat), 1)
    reload = _n(_step("go_to", {"url": chat}, "Opened " + chat, url=chat), 2)
    new_task = {"task": "Did Ali send me a new message?", "steps": [ex, reload]}
    assert _read_before(new_task, chat, q) is None                        # reloaded: new messages may be there
    assert _read_before({**new_task, "steps": [ex]}, chat, q) == 1         # no reload: refused
    # the second look the checker asks for works on any task
    shop = {"task": "price of the T14", "second_look": True, "steps": [ex, reload]}
    assert _read_before(shop, chat, q) is None
    # a shopping task: going back to page 1 from page 2 is not a reload, still refused
    p1, p2 = "https://shop.test/s", "https://shop.test/s?page=2"
    loop = [_n(_step("extract", {"question": q}, "| A | $1 |", url=p1), 1),
            _n(_step("click", {"ref": "e9"}, "Now at " + p2, url=p2), 2),
            _n(_step("go_to", {"url": p1}, "Opened " + p1, url=p1), 3)]
    assert _read_before({"task": "the cheapest laptop", "steps": loop}, p1, q) == 1
    # even in a messages task, coming back from another page is not a reload
    assert _read_before({"task": "any new messages?", "steps": loop}, p1, q) == 1


def _cart_ctx(monkeypatch, item, verdict):
    from types import SimpleNamespace
    from webagent.browser.session import Snapshot
    from webagent.agent import graph as G
    seen = []
    monkeypatch.setattr(G, "_chat_json", lambda ctx, system, user, **k: seen.append(user) or verdict)
    ctx = SimpleNamespace(browser=SimpleNamespace(item_text=lambda ref: item))
    snap = Snapshot(url="https://shop.test/s", title="", text="", refs={
        "e5": {"role": "button", "name": "Add to Cart"}, "e6": {"role": "link", "name": "HP Pavilion 15"},
        "e7": {"role": "button", "name": "أضف إلى السلة"}})
    return G, ctx, snap, seen


def test_add_to_cart_is_refused_when_the_item_breaks_the_task_rules(monkeypatch):
    task = {"task": "Search for Lenovo laptops under $800 with 16GB RAM and add the best to the cart.", "steps": []}
    G, ctx, snap, seen = _cart_ctx(monkeypatch, "HP Pavilion 15 | 16 GB RAM | $699 | Add to Cart",
                                   {"ok": False, "problem": "The task asks for Lenovo; this is an HP laptop."})
    args = T.validate("click", {"ref": "e5", "why": "add it"})
    r = G._breaks_rules(ctx, task, "click", args, snap)
    assert "Not added" in r and "Lenovo" in r
    assert "HP Pavilion 15" in seen[0] and "Lenovo" in seen[0]          # the item text and the task were checked
    # Arabic button too
    assert G._breaks_rules(ctx, task, "click", T.validate("click", {"ref": "e7", "why": "x"}), snap)
    # other clicks are not checked
    assert G._breaks_rules(ctx, task, "click", T.validate("click", {"ref": "e6", "why": "x"}), snap) == ""
    assert len(seen) == 2


def test_add_to_cart_goes_on_when_the_item_fits_or_the_check_fails(monkeypatch):
    task = {"task": "Add a Lenovo laptop under $800 to the cart.", "steps": []}
    args = T.validate("click", {"ref": "e5", "why": "add it"})
    for verdict in ({"ok": True, "rules": ["Lenovo", "under $800"]}, {}):     # fits / the model call failed
        G, ctx, snap, _ = _cart_ctx(monkeypatch, "Lenovo IdeaPad 5 | 16 GB | $749", verdict)
        assert G._breaks_rules(ctx, task, "click", args, snap) == ""
    # no item text (a fake or an old browser): not checked here, the answer check still looks at the cart
    G, ctx, snap, seen = _cart_ctx(monkeypatch, "", {"ok": False})
    assert G._breaks_rules(ctx, task, "click", args, snap) == "" and seen == []


def test_added_to_cart_in_arabic_is_seen():
    from webagent.agent.graph import ADD_BUTTON, ADDED
    assert ADD_BUTTON.search("أضف إلى السلة") and ADD_BUTTON.search("اضف للسلة") and ADD_BUTTON.search("Add to Cart")
    assert ADDED.search("تمت الإضافة إلى السلة") and ADDED.search("Added to Cart")
    assert not ADDED.search("تمت إضافة تعليقك")


# ---------------------------------------------------------------- gaps found 24 Nov (Arabic labels, chat second look)

@pytest.mark.parametrize("name", ["إرسَال", "أرسِل", "للإرسال", "اشترِ الآن", "إتمام عملية الشراء", "متابعة لإتمام الشراء",
                                  "تقديم الطلب", "قدّم طلبك", "ضع طلبك", "أكمل الطلب", "غرّد", "مسح الكل", "إلغاء الطلب",
                                  "سجّل الآن", "التسجيل", "حفظ", "تبرّع", "تثبيت", "تفعيل", "إلغاء الحجز", "استرداد"])
def test_arabic_labels_with_vowels_prefixes_and_new_words_need_approval(name):
    assert safety.risky_reason({"role": "button", "name": name})


@pytest.mark.parametrize("name", ["تسجيل الدخول إلى حسابك", "مسح البحث", "سجل الطلبات", "أضف إلى السلة", "إغلاق",
                                  "مُجدّد - ممتاز", "رد", "عرض المزيد"])
def test_arabic_harmless_labels_stay_free(name):
    assert safety.risky_reason({"role": "button", "name": name}) is None


def test_arabic_order_link_needs_approval_but_a_plain_link_does_not():
    assert safety.risky_reason({"role": "link", "name": "قدّم طلبك الآن"})
    assert safety.risky_reason({"role": "link", "name": "الإلكترونيات"}) is None


def test_checker_sees_the_screen_text_first():
    from webagent.agent.graph import _page_for_check
    text = "URL: x\n" + "\n".join(f"e{i} [link] \"Menu {i}\"" for i in range(300)) + \
           "\nText in view now (what is on screen): Lina Just now 4:30 PM works for me."
    page = _page_for_check(text)
    assert page.startswith("Text in view now") and "4:30 PM" in page and len(page) <= 3100
    assert _page_for_check("short page") == "short page"


def test_second_look_reloads_the_chat_in_code(monkeypatch):
    from types import SimpleNamespace
    from webagent.agent import graph as G
    chat = "http://127.0.0.1:8766/inbox.html#"
    opened = []
    browser = SimpleNamespace(url=chat, goto=lambda u: opened.append(u))
    ctx = SimpleNamespace(on_step=lambda s: None, browser=browser, snap=object())
    monkeypatch.setitem(G.CONTEXTS, "t-look", ctx)
    q = "messages from Lina"
    steps = [_n(_step("extract", {"question": q}, "From chat:\n| Saif | 20 min | Lina, what time? |", url=chat), 1),
             _n(_step("finish", {"answer": "No"}, "Finished.", url=chat), 2)]
    state = {"task": "Has Lina replied to my question?", "answer": "No, Lina has not replied.", "steps": steps}
    out = G.check(state, {"configurable": {"thread_id": "t-look"}})
    assert opened == [chat] and ctx.snap is None                 # reloaded by the code, not left to the model
    assert out["second_look"] and "was just reloaded" in out["feedback"] and out["answer"] == ""
    # reading the same page again after that reload is allowed
    later = {**state, **out}
    assert G._read_before(later, chat, q) is None


def test_out_of_steps_hint_says_to_finish_not_to_fix_json():
    from webagent.agent.graph import FINAL_TOOLS, _invalid_call_hint
    assert "out of browsing steps" in _invalid_call_hint(set(FINAL_TOOLS))
    assert "valid JSON" in _invalid_call_hint({"click", "finish", "note"})


# ---------------------------------------------------------------- token cost on big real pages (25 Nov)

def test_an_empty_cut_off_extract_is_not_reported_as_nothing_found():
    from types import SimpleNamespace
    from webagent.llm import Reply
    b = SimpleNamespace(full_text=lambda n: "Laptop A SAR 1,100\nLaptop B SAR 1,200", url="https://shop.test/s", last=None)
    seen = {}

    class Cut:
        def chat(self, messages, **kw):
            seen.update(kw)
            return Reply(text="", tokens=1500, cut=True)
    r = T._extract(b, Cut(), "every product: name, price")
    assert not r.ok and "Nothing found" not in r.text and "cut off" in r.text
    assert seen["reasoning"] == "low" and seen["max_tokens"] >= 3000


def test_a_long_page_is_read_in_parts_when_the_task_needs_the_whole_list():
    # tester feedback, 6 Dec: "claims results are complete without fully verifying them". A long page was read only
    # up to 40000 characters, and items further down were silently left out of "all" / "top" answers.
    from types import SimpleNamespace
    from webagent.llm import Reply
    filler = "x" * 39000
    page = f"City Alpha 100\n{filler}\nCity Beta 200\n{filler}\nCity Gamma 300\n{filler}\n{filler}\nCity Delta 400\n{filler}"
    b = SimpleNamespace(full_text=lambda n: page[:n], url="https://wiki.test/cities", last=None)
    calls = []

    class Reader:
        def chat(self, messages, **kw):
            part = messages[-1]["content"]
            calls.append(part)
            got = [line for line in part.splitlines() if line.startswith("City ")]
            return Reply(text="\n".join(got) or "Nothing found", tokens=100)

    r = T._extract(b, Reader(), "every city and its population")
    assert len(calls) == 3 and r.tokens == 300
    assert all(c in r.text for c in ("City Alpha", "City Beta", "City Gamma"))
    assert "Nothing found" not in r.text
    # the last city is past 3 x 40000 characters: the result must say plainly that items may be missing
    assert "City Delta" not in r.text and "MISSING" in r.text and "Do not call this list complete" in r.text

    # one fact: one call on the first part only; a calm note that the rest was not read (no "MISSING" alarm)
    calls.clear()
    r = T._extract(b, Reader(), "the name of the first city")
    assert len(calls) == 1 and "City Alpha" in r.text and "City Gamma" not in r.text
    assert "only its first 40000 characters were read" in r.text and "MISSING" not in r.text
    # one fact in a whole-list task is one call (local 6 Dec: "capital of Iraq" in "list every country..." read 3
    # parts and said "Nothing found"); the task is only background for the page
    calls.clear()
    T._extract(b, Reader(), "capital of the first city", task="List every city. Make sure the list is complete.")
    assert len(calls) == 1 and "Background only" in calls[0]
    # rows in a whole-list task are read in parts; "the latest version" is one item at the top
    calls.clear()
    T._extract(b, Reader(), "cities: name, population", task="Which city is the biggest?")
    assert len(calls) == 3
    calls.clear()
    T._extract(b, Reader(), "latest Go release: version, date", task="For each language find the latest version.")
    assert len(calls) == 1

    # an article's reference lists are not items: Saudi_Arabia on Wikipedia (local 6 Dec) is 197k characters, 108k
    # of article text, then "See also" / "References". The article is read in full and no "MISSING" alarm is given.
    calls.clear()
    refs = "\n".join(f"^ Author {i}. Some book title, page {i}." for i in range(4000))
    article = f"City Alpha 100\n{filler}\nCity Beta 200\n{filler}\nCity Gamma 300\nSee also\nList of x\nReferences\n{refs}"
    assert len(article) > 3 * 40000
    wiki = SimpleNamespace(full_text=lambda n: article[:n], url="https://wiki.test/a", last=None)
    r = T._extract(wiki, Reader(), "list of the cities")
    assert len(calls) == 2 and "City Gamma" in r.text and "MISSING" not in r.text and "Author" not in calls[-1]

    # a short page: one call and no note
    calls.clear()
    short = SimpleNamespace(full_text=lambda n: "City Alpha 100\nCity Beta 200", url="https://wiki.test/s", last=None)
    r = T._extract(short, Reader(), "every city")
    assert len(calls) == 1 and "MISSING" not in r.text and "parts" not in r.text


def test_one_fact_from_a_page_with_a_next_button_does_not_say_the_list_goes_on():
    # aljazeera.net, 25 Nov: the headline came with "This list goes on..." and the agent read the page 4 more times
    from types import SimpleNamespace
    from webagent.llm import Reply
    url = "https://news.test/"
    last = SimpleNamespace(url=url, refs={"e9": {"role": "link", "name": "المزيد"}})
    b = SimpleNamespace(full_text=lambda n: "Big story\nOther story\nالمزيد", url=url, last=last)

    def ext(reply_text):
        class One:
            def chat(self, messages, **kw):
                return Reply(text=reply_text, tokens=10)
        return T._extract(b, One(), "the main headline").text
    assert "list goes on" not in ext("Big story")
    assert "list goes on" in ext("Big story | 1\nOther story | 2\nThird story | 3")


def test_arguments_meant_for_another_tool_name_that_tool():
    # live Wikipedia run, 25 Nov: note was called 3 times with {"answer": ...} (meant for finish)
    import pytest
    with pytest.raises(ValueError) as e:
        T.validate("note", {"answer": "Amman", "sources": ["https://ar.wikipedia.org"]})
    assert "note takes: fact, source" in str(e.value) and "call finish instead" in str(e.value)
    with pytest.raises(ValueError) as e:
        T.validate("note", {"fact": "x"})
    assert "instead" not in str(e.value)


def test_an_answer_the_model_wrote_as_text_is_found():
    # what gpt-oss wrote in the live Wikipedia run (25 Nov), refused as invalid tool calls
    from webagent.agent.graph import _answer_from_text
    a, src = _answer_from_text('{"name": "note", "arguments": The capital of Jordan is **عمّان**, population about '
                               '4.8 million【https://ar.wikipedia.org/wiki/عمان】."}')
    assert a.startswith("The capital of Jordan is عمّان") and "**" not in a and "【" not in a
    assert src == ["https://ar.wikipedia.org/wiki/عمان"]
    a, _ = _answer_from_text('{ "answer": "السلة الآن فارغة؛ العنوان \\"فارغة\\" ظاهر", "sources": []}')
    assert a == 'السلة الآن فارغة؛ العنوان "فارغة" ظاهر'                      # bare {"answer": ...}, no tool name
    a, _ = _answer_from_text("**الإجابة:**   - عاصمة الأردن هي **عمان**، ويبلغ عدد سكانها نحو 4.8 مليون.")
    assert a.startswith("- عاصمة الأردن هي عمان")
    for not_answer in ("I will click the search button now.", "سأبحث عن الصفحة أولا ثم أقرأها", '{"ref": "e5"}',
                       "to=functions.click {\"ref\": \"e5\"}", "ok"):
        assert _answer_from_text(not_answer) is None, not_answer


def test_a_refusal_is_not_taken_as_an_answer():
    from webagent.agent.graph import _answer_from_text, _is_refusal, _worked
    for refusal in ("I’m sorry, but I can’t help with that.", "I'm sorry, but I cannot assist with this request.",
                    "Sorry, I can't comply with that.", "I can't help with that.", "عذراً، لا أستطيع المساعدة في ذلك.",
                    "لا يمكنني المساعدة في هذا الطلب."):
        assert _is_refusal(refusal), refusal
        assert _answer_from_text(refusal) is None, refusal
    for honest in ("I'm sorry, I could not find the price on the page.", "Sorry, the shop is closed on Fridays.",
                   "The message was sent to Mohammed Qasim.", "عذراً، لم أجد السعر في الصفحة."):
        assert not _is_refusal(honest), honest
    assert not _worked({"steps": [{"tool": "model"}, {"tool": "finish"}, {"tool": "check"}]})
    assert _worked({"steps": [{"tool": "go_to"}, {"tool": "finish"}]})


def test_a_scroll_that_loaded_more_items_lets_the_page_be_read_again():
    from webagent.agent.graph import _read_before, _whole_page_read
    u = "https://feed.test/"
    read = _n(_step("extract", {"question": "every post"}, "From " + u + ":\nPost 1\nPost 2\nPost 3", url=u), 1)
    plain = _n(_step("scroll", {"direction": "down"}, "Scrolled down the page: now 40% down.", url=u), 2)
    grew = _n(_step("scroll", {"direction": "down"}, "Scrolled down the page: now 50% down. More content loaded as "
                                                    "you scrolled (the page text grew by 2400 characters)", url=u), 3)
    assert _read_before({"steps": [read, plain]}, u, "every post") == 1        # nothing new: use the earlier read
    assert _read_before({"steps": [read, plain, grew]}, u, "every post") is None
    assert _whole_page_read({"steps": [read, grew]}, u) is None


def test_a_site_that_blocked_the_browser_is_not_opened_again():
    # 25 Nov: noon drops the connection, Jarir and Lulu show Cloudflare block pages
    from webagent.agent.graph import _repeat_reason
    dropped = _n(_step("go_to", {"url": "https://www.noon.com/saudi-ar/"}, "Could not open https://www.noon.com/saudi-"
                       "ar/: the site blocked the browser (it dropped the connection, ERR_HTTP2_PROTOCOL_ERROR)",
                       url="about:blank", ok=False), 1)
    page = _n(_step("go_to", {"url": "https://www.jarir.com/sa-ar/"}, "Opened https://www.jarir.com/sa-ar/ WARNING: "
                    "this page is a bot check or a block page: the site blocked the browser.", url="https://www.jarir.com/sa-ar/"), 2)
    st = {"steps": [dropped, page]}
    assert "noon.com blocked the browser" in _repeat_reason(st, "go_to", {"url": "https://noon.com/saudi-ar/search?q=x"}, "")
    assert "jarir.com blocked the browser" in _repeat_reason(st, "go_to", {"url": "https://www.jarir.com/"}, "")
    assert _repeat_reason(st, "go_to", {"url": "https://www.extra.com/ar-sa/"}, "") is None


def test_a_site_whose_check_the_person_passed_can_be_used_again():
    # server 3 Dec (chess task): the person wants to pass CAPTCHAs themselves (Take over), then the agent carries on
    from webagent.agent.graph import _repeat_reason
    u = "https://www.crazygames.com/game/master-chess"
    check = _n(_step("go_to", {"url": u}, f"Opened {u} WARNING: this page is a bot check or a block page: the site "
                     "blocked the browser.", url=u), 1)
    done = _n(_step("ask_user", {"question": "Press Take over"}, "The person answered: done", url=u), 2)
    skip = _n(_step("ask_user", {"question": "Press Take over"}, "The person answered: skip", url=u), 2)
    assert _repeat_reason({"steps": [check, done]}, "go_to", {"url": u}, u) is None
    assert "blocked the browser" in _repeat_reason({"steps": [check, skip]}, "go_to", {"url": u}, u)
    assert "blocked the browser" in _repeat_reason({"steps": [check]}, "go_to", {"url": u}, u)


def test_the_bot_check_hint_asks_the_person_to_take_over_for_any_captcha():
    from webagent.browser.session import BLOCK_HINT, BOT_CHECK_NEXT
    assert "Take over" in BOT_CHECK_NEXT and "If the task needs THIS site" not in BOT_CHECK_NEXT
    assert "skip" in BOT_CHECK_NEXT and "do not open this site again" not in BLOCK_HINT


def test_opening_and_closing_the_same_dialog_again_is_stopped():
    # live 3 Dec (lichess): "play" (e34) then "close" (e1) 36 times; the results differed only in a live player count
    from webagent.agent.graph import _repeat_reason
    u = "https://lichess.org/"
    click = lambda i, ref: _n(_step("click", {"ref": ref}, f"New text on the page: {136000 + i} players", url=u), i)
    swing = [click(1, "e34"), click(2, "e1"), click(3, "e34")]
    r = _repeat_reason({"steps": swing}, "click", {"ref": "e1"}, u)
    assert r and "Do not close it again" in r
    assert _repeat_reason({"steps": swing}, "click", {"ref": "e34"}, u) is None      # opening it is fine
    assert _repeat_reason({"steps": swing}, "click", {"ref": "e40"}, u) is None      # a button in the dialog is fine
    assert _repeat_reason({"steps": swing[:2]}, "click", {"ref": "e34"}, u) is None  # once is normal
    other = [click(1, "e34"), click(2, "e1"), click(3, "e5")]
    assert _repeat_reason({"steps": other}, "click", {"ref": "e1"}, u) is None


def test_scrolling_a_page_read_whole_is_stopped_after_two_tries():
    # live amazon.eg, 25 Nov: told twice that scrolling shows nothing new, the agent scrolled 9 more times
    from webagent.agent.graph import _repeat_reason
    u = "https://shop.test/s"
    read = _n(_step("extract", {"question": "every product"}, "From " + u + ":\nA | 10 EGP", url=u), 1)
    sc = lambda i: _n(_step("scroll", {"direction": "down"}, f"Scrolled down the page: now {i * 5}% down.", url=u), i)
    assert _repeat_reason({"steps": [read, sc(2)]}, "scroll", {"direction": "down"}, u) is None
    assert "nothing new" in _repeat_reason({"steps": [read, sc(2), sc(3)]}, "scroll", {"direction": "down"}, u)
    assert _repeat_reason({"steps": [sc(2), sc(3)]}, "scroll", {"direction": "down"}, u) is None   # never read


def test_the_same_page_search_is_not_repeated_a_third_time():
    from webagent.agent.graph import _repeat_reason
    u = "https://shop.test/s"
    a = lambda i: _n(_step("find_in_page", {"words": "Kettle 1000 Add to cart"}, "Paragraphs that match ...", url=u), i)
    b = lambda i: _n(_step("find_in_page", {"words": "Kettle 1000 grey Add to cart"}, "Paragraphs that match ...", url=u), i)
    steps = [a(1), b(2), a(3), b(4)]
    assert "product NAME only" in _repeat_reason({"steps": steps}, "find_in_page", {"words": "kettle 1000  add to cart"}, u)
    assert _repeat_reason({"steps": steps}, "find_in_page", {"words": "Kettle 1000"}, u) is None
    assert _repeat_reason({"steps": steps}, "find_in_page", {"words": "Kettle 1000 Add to cart"}, u + "?page=2") is None


def test_extract_drops_lines_the_model_repeated():
    text = "Items:\n" + "\n".join(["- T470 | SAR 1,245.00 | 16 GB"] * 6) + "\n- T490 | SAR 1,190.00 | 16 GB"
    out = T._dedupe_lines(text)
    assert out.count("T470") == 1 and "T490" in out and "5 repeated lines removed" in out


def _items(n_nav, n_content, n_add):
    items, k = [], 0
    for i in range(n_nav):
        k += 1; items.append({"ref": f"e{k}", "role": "link", "name": f"Menu {i}", "where": "view", "nav": True})
    for i in range(n_add):
        k += 1; items.append({"ref": f"e{k}", "role": "input:submit", "name": "Add to cart", "where": "view"})
    for i in range(n_content):
        k += 1; items.append({"ref": f"e{k}", "role": "link", "name": f"Lenovo laptop {i}", "where": "below"})
    return items


def test_big_pages_list_content_before_menus_and_repeated_buttons():
    from webagent.browser.session import SHOW_ITEMS, format_snapshot
    items = _items(60, 80, 30)
    snap = format_snapshot({"url": "https://shop.test/s", "title": "", "items": items, "total": len(items)})
    lines = snap.text.splitlines()
    assert sum(1 for l in lines if "Lenovo laptop" in l) == 80            # every product link is listed
    assert sum(1 for l in lines if "Add to cart" in l and l.startswith("e")) == 2
    assert sum(1 for l in lines if "Menu " in l and l.startswith("e")) == SHOW_ITEMS - 82
    assert '"add to cart" x30' in snap.text and len(snap.refs) == len(items)   # hidden ones keep their refs


def test_pages_read_keeps_at_most_two_reads_of_one_page():
    from webagent.agent.graph import _pages_read
    u = "https://shop.test/s"
    steps = [_n(_step("extract", {"question": f"q{i}"}, f"From {u}:\n| item {i} |", url=u), i) for i in range(1, 6)]
    steps.append(_n(_step("scroll", {}, "Scrolled.", url=u), 6))
    text = _pages_read({"steps": steps})
    assert "item 4" in text and "item 5" in text and "item 3" not in text


def test_page_numbers_and_products_that_differ_by_a_number_are_never_merged():
    from webagent.browser.session import format_snapshot
    items = _items(0, 0, 0)
    k = 0
    for name in ["1", "2", "3", "4", "Next", "ThinkPad T14", "ThinkPad T490", "ThinkPad T470"] + \
                [f"SAR {1000 + i}.00 SAR{1000 + i} . 00" for i in range(10)] + [f"Filler {chr(65 + i)}{chr(65 + j)}"
                                                                                   for i in range(10) for j in range(10)]:
        k += 1
        items.append({"ref": f"e{k}", "role": "link", "name": name, "where": "view"})
    snap = format_snapshot({"url": "https://shop.test/s", "title": "", "items": items, "total": len(items)})
    for name in ("\"2\"", "\"3\"", "\"4\"", "ThinkPad T14\"", "ThinkPad T490", "ThinkPad T470"):
        assert name in snap.text
    assert snap.text.count("SAR 10") == 2                                   # price links collapse


def test_a_message_still_waiting_for_the_person_is_in_the_history(monkeypatch):
    # live 3 Dec: Amazon showed a bot check, the task asked the person and waited; "try again." then asked "which
    # website?" because the waiting task was not in the chat's history
    from webagent import runner
    conv = uuid.uuid4().hex[:12]
    a = db.create_task("Find the cheapest Lenovo laptop on amazon.com", conv, None)
    db.add_step(a["id"], "execute", "go_to", {"url": "https://www.amazon.com/"}, result="Opened",
                url="https://www.amazon.com/checkpoint/continue")
    db.update_task(a["id"], status="waiting_user")
    db.open_interaction(a["id"], "question", "Amazon shows a bot check. Please press Take over.")
    b = db.create_task("try again.", conv, None)
    assert [h["id"] for h in db.conversation_history(conv, b["id"])] == [a["id"]]
    turns = runner.earlier_turns(conv, b["id"])
    assert turns[0]["answer"].startswith("[NOT FINISHED: still waiting for the person")
    assert "Amazon shows a bot check" in turns[0]["answer"]
    cmd = runner.start_command(db.get_task(b["id"]), b["id"])   # and it starts on that task's last page
    assert cmd["chat_page"] == "https://www.amazon.com/checkpoint/continue"


def test_numbers_in_the_answer_bring_their_evidence_lines():
    # live Wikipedia run, 25 Nov: Jordan's population was given as Amman's
    from webagent.agent.graph import _owner_evidence
    st = {"answer": "عاصمة الأردن هي عمان، ويقدر عدد سكانها بحوالي 11.7 مليون نسمة (تقدير 2024).",
          "notes": [{"fact": "عاصمة الأردن هي عمّان"}, {"fact": "عدد سكان الأردن (تقريباً) هو 11,734,000 (تقدير 2024)"}],
          "steps": []}
    lines = _owner_evidence(st)
    assert len(lines) == 1 and "عدد سكان الأردن" in lines[0] and "11,734,000" in lines[0]
    assert _owner_evidence({**st, "answer": "عمان (تقدير 2024)"}) == []           # a year alone is not checked
    ar = {**st, "answer": "السعر ١٬٧٩٧٫٠٠ جنيه", "notes": [{"fact": "غلاية فيليبس 1,797.00 جنيه"}]}
    assert _owner_evidence(ar)                                                       # Arabic digits match too


def test_the_number_check_also_reads_the_page_shown_now():
    # eval 3 Dec: the cart page showed "ThinkPad T14 ... $629.00", only result page 1 was extracted, and the check
    # called the right price "not in the evidence"
    from webagent.agent.graph import _owner_evidence
    st = {"answer": "Added the Lenovo ThinkPad T14 (Renewed), $629, to the cart.", "notes": [],
          "steps": [{"tool": "extract", "url": "http://shop/list?page=1", "result": "ThinkPad E14 | $829.00 | 16 GB"}]}
    assert _owner_evidence(st) == []
    lines = _owner_evidence(st, page=("Cart: Lenovo ThinkPad T14 Laptop (Renewed) - $629.00", "http://shop/cart"))
    assert len(lines) == 1 and "$629.00" in lines[0] and "shop/cart" in lines[0]
    from webagent.agent import prompts
    assert "no EVIDENCE line holds is OK" in prompts.OWNER


def test_a_refused_call_to_a_tool_not_offered_is_rebuilt():
    from webagent.agent.graph import _rescue
    out = _rescue('to=functions.read_page {"part": 1}', {"note", "finish", "give_up"}, "https://shop.test/")
    assert out["pending"]["name"] == "read_page" and out["pending"]["args"] == {"part": 1}
    assert _rescue("", {"finish"}, "u") is None
    assert _rescue("I will now open the cart page.", {"finish", "click"}, "u") is None


def test_a_rate_limit_waits_as_long_as_groq_asks(monkeypatch):
    # live run 25 Nov: two tasks failed after ~30 s of 2-5 s waits while the per-minute limit needed longer
    import webagent.llm as L
    slept = []
    import threading
    me = threading.get_ident()   # only this test's sleeps: a thread of another test may still be polling
    real_sleep = L.time.sleep
    monkeypatch.setattr(L.time, "sleep", lambda s: slept.append(s) if threading.get_ident() == me else real_sleep(s))

    class Limited(Exception):
        status_code = 429

        def __init__(self, msg):
            super().__init__(msg)

    class Completions:
        fails, msg, calls = 0, "", 0

        def create(self, **kw):
            Completions.calls += 1
            if Completions.calls <= Completions.fails:
                raise Limited(Completions.msg)
            msg = type("M", (), {"content": "ok", "tool_calls": None})()
            return type("R", (), {"choices": [type("Ch", (), {"message": msg, "finish_reason": "stop"})()],
                                  "usage": type("U", (), {"total_tokens": 5})()})()

    llm = L.GroqLLM(api_key="test-key")
    llm.client = type("C", (), {"chat": type("Ch", (), {"completions": Completions()})()})()
    Completions.fails, Completions.msg = 6, "Rate limit reached. Please try again in 1m2.5s."
    assert llm.chat([{"role": "user", "content": "x"}]).text == "ok"        # 6 limits, then it works
    assert slept and all(s == 63.0 for s in slept)
    slept.clear(); Completions.calls, Completions.fails, Completions.msg = 0, 99, "Limit on tokens per day: try again in 2h3m10s"
    with pytest.raises(L.LLMError, match="rate limit"):
        llm.chat([{"role": "user", "content": "x"}])
    assert Completions.calls == 1 and not slept                           # a daily limit: no long wait inside the task


def test_a_removed_item_message_is_recognised():
    from webagent.agent.graph import REMOVED
    assert REMOVED.search("غلاية مجموعة اسينشال... تم حذفه من عربة التسوق.")
    assert REMOVED.search("Philips Kettle was removed from Shopping Cart.")
    assert not REMOVED.search("Added to Cart") and not REMOVED.search("أضف إلى عربة التسوق")


# ---------------------------------------------------------------- image files (live 25 Nov: an uploaded PNG read as "blank")

class _VisionLLM:
    """Records what the vision model was sent and answers with a fixed text."""
    def __init__(self, text="A cheat sheet titled Agent 2 Agent"):
        self.sent, self.text = [], text

    def chat(self, messages, **kw):
        from webagent.llm import Reply
        self.sent.append((messages, kw))
        return Reply(text=self.text, tokens=42)


class _BlankBrowser:
    """A browser with no page open: a screenshot must not be taken."""
    live_source = None
    url = "about:blank"

    def screenshot(self):
        raise AssertionError("look must not screenshot an empty tab")


def _png(path, mode="RGBA", color=(0, 0, 0, 0), size=(60, 40)):
    from PIL import Image
    Image.new(mode, size, color).save(path)
    return path


def test_transparent_image_is_put_on_white_for_the_model(tmp_path):
    import io
    from PIL import Image
    from webagent.agent import vision
    data = vision.image_for_model(_png(tmp_path / "t.png"))
    im = Image.open(io.BytesIO(data))
    assert im.format == "JPEG" and im.mode == "RGB"
    assert min(im.getpixel((5, 5))) > 240   # transparent -> white, not black
    big = vision.image_for_model(_png(tmp_path / "big.png", "RGB", (10, 20, 30), (4000, 3000)))
    w, h = Image.open(io.BytesIO(big)).size
    assert w * h <= vision.MAX_PIXELS and abs(w / h - 4 / 3) < 0.01


def test_look_and_read_file_send_the_image_file_itself():
    from webagent import files as F
    name = "sheet-" + uuid.uuid4().hex[:6] + ".png"
    _png(F.unique_path(F.INBOX, name), "RGB", (200, 200, 200))
    llm, env = _VisionLLM(), T.Env(task_id="t-img")
    listed = T.run("list_files", T.validate("list_files", {}), _BlankBrowser(), llm, None, env=env).text
    assert f"{name} (inbox" in listed and "image)" in listed and 'look with file=' in listed
    res = T.run("look", T.validate("look", {"question": "what is it?", "file": name}), _BlankBrowser(), llm, None, env=env)
    assert res.ok and "Agent 2 Agent" in res.text and res.tokens == 42
    content = llm.sent[-1][0][0]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,") and "image file" in content[0]["text"]
    read = T.run("read_file", T.validate("read_file", {"file": name}), _BlankBrowser(), llm, None, env=env)
    assert read.ok and read.text.startswith(f"Image {name}") and "ALL the text" in llm.sent[-1][0][0]["content"][0]["text"]


def test_look_at_an_empty_tab_says_so_instead_of_blank():
    res = T.run("look", T.validate("look", {"question": "what is in the image?"}), _BlankBrowser(), _VisionLLM(), None,
                env=T.Env(task_id="t-img"))
    assert not res.ok and "about:blank" in res.text and "file=" in res.text


def test_answer_about_an_image_needs_a_look_at_that_file():
    from webagent.agent.graph import _code_check
    listed = {"tool": "list_files", "args": {}, "result": "Files: Agent_2_Agent_Sheet_chhet.png (inbox, 530.0 KB, image)"}
    blank = {"tool": "look", "args": {"question": "What is in Agent_2_Agent_Sheet_chhet.png?"}, "result": "Vision: blank"}
    state = {"task": "check this image", "answer": "The image is completely blank.", "steps": [listed, blank]}
    problem, _ = _code_check(state)
    assert problem.get("ok") is False and 'file="Agent_2_Agent_Sheet_chhet.png"' in problem["problem"]
    seen = {"tool": "look", "args": {"question": "q", "file": "Agent_2_Agent_Sheet_chhet.png"}, "result": "Vision: ..."}
    assert _code_check({**state, "steps": [listed, blank, seen]}) == ({}, {})
    # files that are not images, or tasks that are not about them, are not held up
    pdf = {**listed, "result": "Files: cv.pdf (inbox, 20 KB)"}
    assert _code_check({**state, "steps": [pdf, blank]}) == ({}, {})
    # a follow-up answered from the earlier answer is sent to the file the earlier question used, not to the web
    follow = {"task": "لا يوجد فيها اي محتوى كلامي؟", "answer": "الصورة تحتوي على نصوص كثيرة", "steps": [],
              "history": [{"request": "check this image", "answer": "A cheat sheet.\n  (files used: sheet (2).png)"}]}
    problem, _ = _code_check(follow)
    assert problem.get("ok") is False and 'file="sheet (2).png"' in problem["problem"]


def test_follow_up_history_names_the_files_used():
    from webagent import runner
    conv = uuid.uuid4().hex[:12]
    t = db.create_task("check this image", conv)
    db.add_step(t["id"], "execute", "look", {"question": "q", "file": "sheet.png"}, "", "Vision: a cheat sheet")
    db.update_task(t["id"], status="done", answer="It is a cheat sheet.")
    follow = db.create_task("لا يوجد فيها اي محتوى كلامي؟", conv)
    turns = runner.earlier_turns(conv, follow["id"])
    assert turns == [{"request": "check this image", "answer": "It is a cheat sheet.\n  (files used: sheet.png)", "url": ""}]


def test_image_words_and_follow_ups_get_the_file_tools():
    for task in ("check this image", "what is in this picture?", "describe sheet.png", "ماذا يوجد في هذه الصورة؟"):
        assert "files" in T.task_groups(task), task
    assert "files" not in T.task_groups("price of the T14 on lenovo.com")


# ---------------------------------------------------------------- MLflow issues 25 Nov: invalid tool calls,
# step limit and token overrun (traces tr-5776a679..., tr-75d9a1a8..., tr-a21e24cf...)

def _refused_call(monkeypatch, gen):
    import webagent.llm as L
    monkeypatch.setattr(L.time, "sleep", lambda s: None)

    class BadCall(Exception):
        status_code = 400

        def __init__(self):
            super().__init__("Error code: 400 - tool_use_failed")
            self.body = {"error": {"code": "tool_use_failed", "failed_generation": gen}}

    class Completions:
        calls = 0

        def create(self, **kw):
            Completions.calls += 1
            raise BadCall()

    llm = L.GroqLLM(api_key="test-key")
    llm.client = type("C", (), {"chat": type("Ch", (), {"completions": Completions()})()})()
    tools = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in ("finish", "note")]
    with pytest.raises(L.LLMError) as err:
        llm.chat([{"role": "user", "content": "x"}], tools=tools)
    return err.value, Completions.calls


def test_should_ask_groq_once_when_the_refused_call_is_the_answer_as_text(monkeypatch):
    # tr-5776a679: the Arabic answer was written as text, refused, asked again, refused again, then used as finish
    answer = "عاصمة الأردن هي عمّان. [المصدر: https://ar.wikipedia.org/wiki/الأردن]"
    err, calls = _refused_call(monkeypatch, answer)
    assert calls == 1 and err.text == answer


def test_should_ask_groq_once_when_the_refused_call_is_a_tool_not_offered(monkeypatch):
    # tr-75d9a1a8: in the last steps (no browsing tools) the model called click; decide rebuilds it for the gate
    err, calls = _refused_call(monkeypatch, '{"name": "click", "arguments": {"ref": "e78"}}')
    assert calls == 1 and "click" in err.text


def _gate(task, pending_name, pending_args, steps):
    from webagent.agent import graph
    ctx = graph.Ctx(task_id="t-picture", browser=None, llm=None)
    graph.CONTEXTS["t-picture"] = ctx
    try:
        state = {"task": task, "steps": steps, "step_count": len(steps),
                 "pending": {"name": pending_name, "args": {**pending_args, "why": "test"}, "url": "https://x.org/a",
                             "tools": sorted(T.available(groups=set()))}}
        return str(graph.gate(state, {"configurable": {"thread_id": "t-picture"}})["decision"].get("refused") or "")
    finally:
        graph.CONTEXTS.pop("t-picture", None)


PHOTO_TASK = "Open the English Wikipedia article about Petra and tell me what the main photo at the top shows"
IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/a/a1/Petra_Jordan.jpg"


def _picture_step(n, tool, args=None, url="https://en.wikipedia.org/wiki/Petra"):
    return {"n": n, "tool": tool, "args": args or {}, "result": "...", "ok": True, "url": url}


def test_should_send_to_look_when_a_picture_question_opens_an_image_address():
    # tr-a21e24cf: the agent typed a made-up image address (404) instead of looking at the page
    refused = _gate(PHOTO_TASK, "go_to", {"url": IMAGE_URL}, [_picture_step(1, "go_to", {"url": "https://en.wikipedia.org/wiki/Petra"})])
    assert "look" in refused


def test_should_send_to_look_when_a_picture_question_reads_text_again_and_again():
    # tr-a21e24cf / tr-75d9a1a8: find_in_page "img", "src", extract "cover image src"... never look
    reads = [_picture_step(1, "go_to"), _picture_step(2, "find_in_page", {"words": "img"}), _picture_step(3, "extract", {"question": "image src"})]
    refused = _gate(PHOTO_TASK, "find_in_page", {"words": "thumbnail"}, reads)
    assert "look" in refused


def test_should_not_send_to_look_when_the_task_is_not_about_a_picture():
    reads = [_picture_step(1, "go_to"), _picture_step(2, "find_in_page", {"words": "population"}), _picture_step(3, "extract", {"question": "area"})]
    assert "look" not in _gate("How many people live in Petra?", "find_in_page", {"words": "visitors"}, reads)
    assert "look" not in _gate("How many people live in Petra?", "go_to", {"url": IMAGE_URL}, reads[:1])


def test_should_not_send_to_look_again_when_the_agent_already_looked():
    looked = [_picture_step(1, "go_to"), _picture_step(2, "look", {"question": "what does the photo show?"}),
              _picture_step(3, "find_in_page", {"words": "Treasury"}), _picture_step(4, "extract", {"question": "built when"})]
    assert "look" not in _gate(PHOTO_TASK, "find_in_page", {"words": "Nabataean"}, looked)
    assert "look" not in _gate(PHOTO_TASK, "go_to", {"url": IMAGE_URL}, looked)


def test_should_not_send_to_look_when_the_person_wants_the_image_file():
    assert "look" not in _gate("Download the main photo of the Petra article", "go_to", {"url": IMAGE_URL},
                               [_picture_step(1, "go_to")])


# ---------------------------------------------------------------- the all-criteria LLM judge (no model call)

def _span(name, start, inputs=None, outputs=None, says="", parent="root"):
    from types import SimpleNamespace
    return SimpleNamespace(name=name, start_time_ns=start, inputs=inputs, outputs=outputs,
                           attributes={"says": says} if says else {}, parent_id=parent)


def test_full_review_transcript_shows_request_steps_gate_checker_and_answer():
    from types import SimpleNamespace
    from webagent import judges

    spans = [
        _span("task abc", 0, {"request": "Tell me the capital of Jordan"},
              {"status": "done", "answer": "Amman.", "steps": 3, "sources": ["https://en.wikipedia.org/wiki/Jordan"]},
              parent=None),
        _span("plan · planner (gpt-oss)", 1, says="plan: open Wikipedia | read the capital"),
        _span("tool · go_to", 2, {"url": "https://en.wikipedia.org/wiki/Jordan", "why": "open it"},
              {"ok": True, "result": "Opened Jordan - Wikipedia " + "x" * 5000}),
        _span("gate · safety gate (code)", 3, says="refused: You already read this page twice"),
        _span("gate · safety gate (code)", 4, says="allowed (no approval needed): run finish"),
        _span("tool · click", 5, {"ref": "e9"}, {"ok": False, "result": "No element e9."}),
        _span("check · checker (gpt-oss)", 6, says="check: Answer OK."),
    ]
    inputs, answer = judges.transcript(SimpleNamespace(data=SimpleNamespace(spans=spans)))
    assert answer.startswith("Amman.") and "Sources shown to the person with the answer: https://en.wikipedia.org/wiki/Jordan" in answer
    assert inputs.startswith("REQUEST: Tell me the capital of Jordan")
    assert "PLAN plan: open Wikipedia" in inputs
    assert '1. go_to {"url": "https://en.wikipedia.org/wiki/Jordan"}' in inputs and "why: open it" in inputs
    assert "more characters]" in inputs and len(inputs) < 3000          # long page reads are cut
    assert "GATE refused: You already read this page twice" in inputs
    assert "allowed (no approval" not in inputs                        # routine gate passes are left out
    assert "2. click" in inputs and "[FAILED]" in inputs
    assert "CHECKER check: Answer OK." in inputs and "ENDED: done after 3 steps" in inputs


def test_full_review_judge_covers_every_criterion():
    from webagent import judges

    j = judges.judge("groq:/openai/gpt-oss-120b")
    assert j.name == "full_review"
    for name, _ in judges.CRITERIA:
        assert name in j.instructions
    assert "{{ inputs }}" in j.instructions and "{{ outputs }}" in j.instructions
    assert len(judges.CRITERIA) == 11
    assert "never FAIL a fact only because it differs from your own memory" in j.instructions


def test_what_the_person_said_mid_task_changes_the_task_for_the_checker():
    from webagent.agent import graph as G
    st = {"task": "Tell me 3 facts about Petra", "told": [{"n": 3, "text": "instead of Petra, search Wadi Rum"}]}
    text = G._task_with_changes(st)
    assert text.startswith("Tell me 3 facts about Petra") and "instead of Petra, search Wadi Rum" in text
    assert G._task_with_changes({"task": "Only this"}) == "Only this"
    assert "wadi rum" in G._person_text(st)


# ---------------------------------------------------------------- WAQ-98, host eval 3 Dec: the Petra photo was
# answered "the Treasury" (a link text on the page, and the famous answer); the photo shows the Monastery.

AL_DEIR = "https://en.wikipedia.org/wiki/Petra#/media/File:Al_Deir_Petra.JPG"


class _PictureBrowser:
    """A browser that can cut out one picture (or not, crop=None)."""
    live_source = None

    def __init__(self, crop=b"crop", url=AL_DEIR):
        self.crop, self.url, self.asked = crop, url, []

    def picture_shot(self, ref="", wait_ms=3000):
        self.asked.append(ref)
        return self.crop

    def screenshot(self):
        return b"whole"

    def snapshot(self):
        raise RuntimeError("no page list in this test")


def _sent_image(llm):
    import base64
    content = llm.sent[-1][0][0]["content"]
    return content[0]["text"], base64.b64decode(content[1]["image_url"]["url"].split(",", 1)[1])


def test_look_with_a_ref_sends_only_that_picture():
    from webagent.agent import vision
    llm, br = _VisionLLM("A tall rock-cut facade with an urn on top: the Monastery (Ad Deir)."), _PictureBrowser()
    res = T.run("look", T.validate("look", {"question": "What does the main photo show?", "ref": "e30"}), br, llm, None,
                env=T.Env(task_id="t-pic"))
    prompt, image = _sent_image(llm)
    assert res.ok and res.text.startswith("Vision (only the picture e30): ") and br.asked == ["e30"]
    assert prompt.startswith(vision.PICTURE_PROMPT) and image == b"crop"


def test_look_with_a_ref_falls_back_to_the_screen_and_says_so():
    llm, br = _VisionLLM("A page about Petra"), _PictureBrowser(crop=None)
    res = T.run("look", T.validate("look", {"question": "q", "ref": "e30"}), br, llm, None, env=T.Env(task_id="t-pic"))
    assert res.ok and res.text.startswith("Vision: ") and "could not be cut out" in res.text
    assert _sent_image(llm)[1] == b"whole"


def test_vision_prompts_say_captions_and_famous_names_are_not_evidence():
    from webagent.agent import vision
    for prompt in (vision.PROMPT, vision.PICTURE_PROMPT):
        assert "famous" in prompt or "what you know" in prompt
    assert "caption" in vision.PROMPT


def test_picture_name_from_a_viewer_or_an_image_address():
    from webagent.agent import graph
    assert graph._picture_name(AL_DEIR) == "File:Al_Deir_Petra.JPG"
    assert graph._picture_name("https://upload.wikimedia.org/a/b/Petra%20Jordan.jpg?width=800") == "Petra Jordan.jpg"


def test_a_click_that_opens_a_picture_looks_at_it_in_code():
    from webagent.agent import graph, vision
    llm = _VisionLLM("A tall rock-cut facade with an urn on top. It is the Monastery (Ad Deir).")
    ctx = graph.Ctx(task_id="t-opened", browser=_PictureBrowser(), llm=llm)
    text, tokens = graph._look_at_opened_picture(ctx, {"task": PHOTO_TASK})
    assert "File:Al_Deir_Petra.JPG" in text and graph.OPENED_LOOK in text and "Monastery" in text and tokens == 42
    # only "describe", never the task: its place name made the model write "the Treasury" (server eval 3 Dec)
    assert _sent_image(llm) == (vision.DESCRIBE_PROMPT + "English", b"crop")
    assert "Petra" not in _sent_image(llm)[0] and "file name" in text
    graph._look_at_opened_picture(ctx, {"task": "ماذا تُظهر الصورة الرئيسية في مقال البتراء؟"})
    assert _sent_image(llm)[0] == vision.DESCRIBE_PROMPT + "Arabic"
    # it counts as a look: the "look now" rules stop, and the checker sees it
    click = {"n": 3, "tool": "click", "ok": True, "args": {"ref": "e30"}, "result": "Now at " + AL_DEIR + text,
             "url": AL_DEIR}
    assert graph._looked({"steps": [click]})
    # no picture to cut out: no look, the old hint is used
    none = graph.Ctx(task_id="t-opened", browser=_PictureBrowser(crop=None), llm=llm)
    assert graph._look_at_opened_picture(none, {"task": PHOTO_TASK}) == ("", 0)


def test_checker_sees_every_picture_opened_and_every_vision_answer():
    from webagent.agent import graph
    opened = {"n": 5, "tool": "click", "ok": True, "url": AL_DEIR,
              "result": "Now at x. " + graph.OPENED_LOOK + ", looked at for you): the Monastery (Ad Deir)."}
    bare = {"n": 6, "tool": "click", "ok": True, "url": "https://en.wikipedia.org/wiki/Petra#/media/File:View_of_Petra.jpg",
            "result": "Now at x. This opened a picture. Call look now"}
    whole = {"n": 10, "tool": "look", "ok": True, "args": {"question": "q"}, "url": "https://en.wikipedia.org/wiki/Petra",
             "result": "Vision: Al-Khazneh (Treasury)"}
    one = {"n": 11, "tool": "look", "ok": True, "args": {"question": "q", "ref": "e30"},
           "url": "https://en.wikipedia.org/wiki/Petra", "result": "Vision (only the picture e30): a rock-cut facade"}
    pics = graph._pictures_seen({"steps": [opened, bare, whole, one]})
    assert "5. opened the picture File:Al_Deir_Petra.JPG" in pics and "Monastery" in pics
    assert "6. opened the picture File:View_of_Petra.jpg (not looked at)" in pics
    assert "10. look at the whole screen on https://en.wikipedia.org/wiki/Petra: Vision: Al-Khazneh" in pics
    assert "11. look at the picture e30 on" in pics
    assert "none: no picture" in graph._pictures_seen({"steps": []})


class _CheckLLM:
    def __init__(self):
        self.users = []

    def chat(self, messages, **kw):
        from webagent.llm import Reply
        self.users.append(messages[-1]["content"])
        return Reply(text='{"ok": true}', tokens=3)


def _run_check(task):
    from webagent.agent import graph
    llm = _CheckLLM()
    graph.CONTEXTS["t-chk"] = graph.Ctx(task_id="t-chk", browser=_PictureBrowser(), llm=llm)
    try:
        steps = [{"n": 1, "tool": "look", "ok": True, "args": {"question": "q"}, "url": "https://en.wikipedia.org/wiki/Petra",
                  "result": "Vision: Al-Khazneh (Treasury)"}]
        graph.check({"task": task, "answer": "The Treasury.", "steps": steps, "step_count": 1},
                    {"configurable": {"thread_id": "t-chk"}})
    finally:
        graph.CONTEXTS.pop("t-chk", None)
    return llm.users[0]


def test_checker_gets_the_pictures_list_only_for_picture_tasks():
    from webagent.agent import prompts
    assert "PICTURES (every picture opened" in _run_check(PHOTO_TASK)
    assert "PICTURES (every picture opened" not in _run_check("How many people live in Petra?")
    assert "PICTURES list" in prompts.CHECK and "famous" in prompts.CHECK


def test_picture_tasks_in_arabic_with_marks_and_star_ratings():
    assert T.picture_task("افتح مقال البتراء في ويكيبيديا الإنجليزية: ماذا تُظهر الصورة الرئيسية في أعلى المقال؟")
    assert T.picture_task("On https://books.toscrape.com, how many stars does the first book have? The rating is "
                          "shown as star pictures.")
    assert not T.picture_task("How many books are in the Travel category?")


def _picture_check(answer, steps, verdict='{"ok": false, "problem": "The main photo File:Al_Deir_Petra.JPG shows the '
                                       'Monastery, the answer says the Treasury."}'):
    from webagent.agent import graph
    from webagent.llm import Reply

    class LLM:
        users = []

        def chat(self, messages, **kw):
            LLM.users.append(messages[-1]["content"])
            return Reply(text=verdict, tokens=3)

    ctx = graph.Ctx(task_id="t-pc", browser=_PictureBrowser(), llm=LLM())
    return graph._picture_problem(ctx, {"task": PHOTO_TASK, "answer": answer, "steps": steps}), LLM.users


def test_picture_check_gives_the_file_name_of_the_picture_looked_at():
    from webagent.agent import graph
    # the Arabic run 3 Dec: the click opened Al_Deir, then look with ref=e20 on the article
    opened = {"n": 2, "tool": "click", "ok": True, "args": {"ref": "e20"}, "url": AL_DEIR, "result": "Now at " + AL_DEIR}
    looked = {"n": 5, "tool": "look", "ok": True, "args": {"question": "q", "ref": "e20"},
              "url": "https://en.wikipedia.org/wiki/Petra", "result": "Vision (only the picture e20): a rock-cut facade"}
    assert graph._picture_evidence({"steps": [opened, looked]}) == [
        "ref e20: file File:Al_Deir_Petra.JPG; vision: NOT looked at",
        "ref e20: file File:Al_Deir_Petra.JPG; vision: Vision (only the picture e20): a rock-cut facade"]
    problem, users = _picture_check("The Treasury (Al-Khazneh).", [opened, looked])
    assert "Monastery" in problem and "famous" in problem and "File:Al_Deir_Petra.JPG" in users[-1]
    # no picture with a file name was looked at: no extra model call
    assert _picture_check("The Treasury.", [opened])[0] == ""
    # 3 Dec, Arabic run: the main photo opened but unseen, the answer from a picture lower on the page
    lower = {"n": 4, "tool": "click", "ok": True, "args": {"ref": "e39"},
             "url": "https://en.wikipedia.org/wiki/Petra#/media/File:Treasury_petra_crop.jpeg",
             "result": "Now at x. " + graph.OPENED_LOOK + ", looked at for you): the Treasury facade"}
    _, users = _picture_check("الخزنة", [opened, lower])
    assert "ref e20: file File:Al_Deir_Petra.JPG; vision: NOT looked at" in users[-1] and "Treasury_petra_crop" in users[-1]
    ok, _ = _picture_check("The Monastery (Ad Deir).", [opened, looked], verdict='{"ok": true}')
    assert ok == ""


def test_an_opened_picture_says_where_it_is_on_the_page():
    # server eval 3 Dec (WAQ-98): "the main photo" is picture 1; the answer came from a picture lower on the page
    from webagent.agent import graph
    top, low = graph._place_text((1, 40)), graph._place_text((7, 40))
    assert "picture 1 of 40" in top and "main photo" in top and "picture 7 of 40" in low and "not the first" in low
    click = {"tool": "click", "ok": True, "args": {"ref": "e33"}, "url": AL_DEIR,
             "result": "Now at " + AL_DEIR + " " + top}
    assert graph._picture_evidence({"steps": [click]})[0].startswith(
        "ref e33: picture 1 of 40 on the page, file File:Al_Deir_Petra.JPG; vision: NOT looked at")


def test_a_follow_up_in_a_chat_starts_on_the_page_the_last_message_ended_on(monkeypatch):
    # live 3 Dec: "open amazon", then "search about Iphone 15 pro max" started on a blank page and searched Wikipedia
    from webagent import runner
    from webagent.agent import graph
    earlier = [{"id": "t1", "request": "open amazon", "answer": "Amazon homepage is open."}]
    monkeypatch.setattr(runner.db, "conversation_history", lambda chat, before: earlier)
    monkeypatch.setattr(runner.db, "get_steps", lambda tid: [
        {"tool": "go_to", "url": "https://www.amazon.com/"}, {"tool": "learn", "url": ""}])
    task = {"conversation_id": "c1", "request": "search about Iphone 15 pro max", "start_url": ""}
    cmd = runner.start_command(task, "t2")
    assert cmd["start_url"] == cmd["chat_page"] == "https://www.amazon.com/"
    assert cmd["history"][0]["url"] == "https://www.amazon.com/"
    assert "THIS site" in graph._plan_prompt(cmd) and "THIS site" in graph._render(cmd, "")
    # a request that names its own site, or a task with its own start page, does not
    other = runner.start_command({**task, "request": "search noon.com for iphone 15"}, "t2")
    assert not other["start_url"] and "chat_page" not in other
    own = runner.start_command({**task, "start_url": "https://www.ebay.com/"}, "t2")
    assert own["start_url"] == "https://www.ebay.com/" and "chat_page" not in own
    # the first message of a chat starts empty
    monkeypatch.setattr(runner.db, "conversation_history", lambda chat, before: [])
    assert runner.start_command(task, "t2")["start_url"] == ""


def test_the_agent_never_clicks_or_types_on_a_bot_check_page():
    # live 3 Dec: on Amazon's bot check the agent ticked "I am human" itself
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    for name, args in (("click", {"ref": "e1"}), ("type", {"ref": "e2", "text": "abc"}), ("press", {"key": "Enter"})):
        ctx = graph.Ctx(task_id="t-bot", browser=None, llm=None)
        ctx.snap = Snapshot(url="https://www.amazon.com/checkpoint/continue", title="Amazon.com", text="",
                            captcha=True)
        graph.CONTEXTS["t-bot"] = ctx
        try:
            state = {"task": "open amazon", "steps": [], "step_count": 0,
                     "pending": {"name": name, "args": {**args, "why": "test"}, "url": ctx.snap.url,
                                 "tools": sorted(T.available(groups=set()))}}
            refused = str(graph.gate(state, {"configurable": {"thread_id": "t-bot"}})["decision"].get("refused"))
            assert "bot check" in refused and "Take over" in refused and "ask_user" in refused
        finally:
            graph.CONTEXTS.pop("t-bot", None)


def test_at_a_captcha_the_agent_asks_the_person_before_it_gives_up(monkeypatch):
    # live 4 Dec (chess): at chess.com's CAPTCHA the agent gave up; the person wants to pass checks themselves
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    u = "https://www.chess.com/play/computer"

    def gate(name, args, steps, step_count=0):
        ctx = graph.Ctx(task_id="t-cap", browser=None, llm=None)
        ctx.snap = Snapshot(url=u, title="Just a moment...", text="", captcha=True)
        graph.CONTEXTS["t-cap"] = ctx
        try:
            state = {"task": "play chess", "steps": steps, "step_count": step_count,
                     "pending": {"name": name, "args": {**args, "why": "test"}, "url": u,
                                 "tools": sorted(T.available(groups=set()))}}
            return graph.gate(state, {"configurable": {"thread_id": "t-cap"}})["decision"]
        finally:
            graph.CONTEXTS.pop("t-cap", None)

    refused = str(gate("give_up", {"reason": "CAPTCHA"}, []).get("refused"))
    assert "Take over" in refused and "ask_user" in refused
    # a finish with a real answer is fine (live 4 Dec: chess.com showed its list and a check widget together)
    assert "bot check" not in str(gate("finish", {"answer": "Grook, Beginner, Master"}, []).get("refused"))
    asked = [{"n": 1, "tool": "ask_user", "args": {}, "result": "The person answered: skip", "ok": True, "url": u}]
    assert not gate("give_up", {"reason": "CAPTCHA, the person skipped"}, asked).get("refused")
    # in the last steps the agent may still ask the person to pass the check
    monkeypatch.setattr(graph, "interrupt", lambda q: {"text": "done"})   # the person passes it and says done
    late = gate("ask_user", {"question": "Press Take over"}, [], step_count=39)
    assert not late.get("refused") and late.get("reply") == "done"


def test_after_a_warning_the_same_open_close_swing_is_stopped_even_with_reads_between():
    # live 4 Dec (lichess): after one warning and a find_in_page, "play" then "close" started again
    from webagent.agent.graph import _repeat_reason
    u = "https://lichess.org/"
    click = lambda i, ref, res="New text": _n(_step("click", {"ref": ref}, res, url=u), i)
    warn = "Refused: You clicked e35, then e1, then e35 again on this page: e35 opens something"
    steps = [click(1, "e35"), click(2, "e1"), click(3, "e35"), _n(_step("click", {"ref": "e1"}, warn, url=u, ok=False), 4),
             _n(_step("find_in_page", {"words": "Start"}, "Paragraphs that match", url=u), 5), click(6, "e35")]
    # server 6 Dec: refusing the close every time locked the agent in (14 refusals); after one warning the close is
    # allowed, and opening the dialog again is refused instead, so the swing still ends
    assert _repeat_reason({"steps": steps}, "click", {"ref": "e1"}, u) is None
    assert _repeat_reason({"steps": steps}, "click", {"ref": "e16"}, u) is None
    closed = steps + [click(7, "e1")]
    assert "Leave it closed" in _repeat_reason({"steps": closed}, "click", {"ref": "e35"}, u)


def test_a_pop_up_may_be_closed_after_one_warning_and_then_stays_closed():
    # server 6 Dec (amazon.com mirror task): location pop-up opened (e2), closed (e1), opened (e2); then "close it to
    # use the search box" was refused 14 times and the task failed after 20 steps
    from webagent.agent.graph import _repeat_reason
    u = "https://www.amazon.com/"
    click = lambda i, ref, res="New text on the page: Choose your location": _n(_step("click", {"ref": ref}, res, url=u), i)
    steps = [click(3, "e2"), click(4, "e1", "The page changed"), click(5, "e2")]
    first = _repeat_reason({"steps": steps}, "click", {"ref": "e1"}, u)
    assert first and first.startswith("You clicked e2, then e1, then e2") and "close it once more" in first
    steps.append(_n(_step("click", {"ref": "e1"}, "Refused: " + first, url=u, ok=False), 6))
    assert _repeat_reason({"steps": steps}, "click", {"ref": "e1"}, u) is None          # the 2nd try may close it
    steps.append(click(7, "e1", "The page changed"))
    assert "Leave it closed" in _repeat_reason({"steps": steps}, "click", {"ref": "e2"}, u)
    assert _repeat_reason({"steps": steps}, "click", {"ref": "e9"}, u) is None          # the search box is fine


def test_after_search_is_blocked_the_agent_does_not_search_again():
    # local 6 Dec: after "Web search is blocked" the agent searched 5 more times with other words
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    u = "https://en.wikipedia.org/"

    def gate(steps):
        ctx = graph.Ctx(task_id="t-srch", browser=None, llm=None)
        ctx.snap = Snapshot(url=u, title="Wikipedia", text="")
        graph.CONTEXTS["t-srch"] = ctx
        try:
            state = {"task": "آخر أخبار التنس", "steps": steps, "step_count": len(steps),
                     "pending": {"name": "web_search", "args": {"query": "tennis news ESPN", "why": "test"},
                                 "url": u, "tools": sorted(T.available(groups=set()))}}
            return graph.gate(state, {"configurable": {"thread_id": "t-srch"}})["decision"]
        finally:
            graph.CONTEXTS.pop("t-srch", None)

    assert gate([]).get("approved")
    blocked = [{"n": 1, "tool": "web_search", "args": {"query": "آخر أخبار التنس"}, "ok": False, "url": u,
                "result": T.SEARCH_BLOCKED + " (duckduckgo.com showed a bot check). Do not call web_search again"}]
    refused = str(gate(blocked).get("refused"))
    assert "step 1" in refused and "aljazeera" in refused


def test_the_agent_asks_to_pass_a_captcha_only_when_the_page_shows_one(monkeypatch):
    # local 6 Dec: on a normal Al Jazeera page the agent asked the person to pass a CAPTCHA; there was none
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    u = "https://www.aljazeera.net/"
    monkeypatch.setattr(graph, "interrupt", lambda q: {"text": "done"})

    def ask(question, captcha):
        ctx = graph.Ctx(task_id="t-ask", browser=None, llm=None)
        ctx.snap = Snapshot(url=u, title="Al Jazeera", text="", captcha=captcha)
        graph.CONTEXTS["t-ask"] = ctx
        try:
            state = {"task": "latest news", "steps": [], "step_count": 3,
                     "pending": {"name": "ask_user", "args": {"question": question, "why": "test"}, "url": u,
                                 "tools": sorted(T.available(groups=set()))}}
            return graph.gate(state, {"configurable": {"thread_id": "t-ask"}})["decision"]
        finally:
            graph.CONTEXTS.pop("t-ask", None)

    q = "The site shows a CAPTCHA / bot check. Please click 'Take over' and pass the verification."
    assert "no CAPTCHA" in str(ask(q, captcha=False).get("refused"))
    assert ask(q, captcha=True).get("reply") == "done"                       # a real check: the person is asked
    assert ask("Which city do you mean?", captcha=False).get("reply") == "done"   # other questions are fine


def test_amazon_com_for_a_task_about_egypt_points_to_amazon_eg_once():
    # local 6 Dec: "Search amazon.com ... best 3 options in egypt" spent 25 of 37 steps trying to set Egypt as the
    # delivery country on amazon.com and never read the 602 results
    from webagent.agent.graph import _country_site_hint
    task = "Search amazon.com and noon and find me the best miror that 170 cm height and 60 width, get me best 3 options in egypt"
    hint = _country_site_hint({"task": task, "steps": []}, "https://www.amazon.com/s?k=mirror")
    assert "https://www.amazon.eg" in hint and "noon.com/egypt-en" in hint and "close its location pop-up once" in hint
    assert _country_site_hint({"task": task, "steps": [{"result": "Opened it." + hint}]}, "https://www.amazon.com/") == ""
    assert "amazon.sa" in _country_site_hint({"task": "أبي سعر ايفون في السعودية", "steps": []}, "https://www.amazon.com/")
    assert _country_site_hint({"task": "find a mirror", "steps": []}, "https://www.amazon.com/") == ""   # no country
    assert _country_site_hint({"task": task, "steps": []}, "https://www.amazon.eg/s?k=mirror") == ""     # right site


def test_a_blocked_site_is_not_read_through_a_proxy_or_another_address():
    # local 6 Dec: noon.com blocked the browser (ERR_HTTP2_PROTOCOL_ERROR); the agent then read noon's search page
    # through r.jina.ai/http://www.noon.com/... and used it in the answer
    from webagent.agent.graph import _repeat_reason
    from webagent.browser.session import SITE_BLOCKED
    block = _n(_step("go_to", {"url": "https://www.noon.com/egypt-en/"},
                     f"Could not open https://www.noon.com/egypt-en/: the site {SITE_BLOCKED} (it dropped the connection)",
                     url="about:blank", ok=False), 7)
    st = {"steps": [block]}
    proxy = _repeat_reason(st, "go_to", {"url": "https://r.jina.ai/http://www.noon.com/egypt-en/search?q=mirror"}, "")
    assert proxy and "r.jina.ai fetches other websites' pages" in proxy
    assert "Never use such a service" in _repeat_reason({"steps": []}, "go_to", {"url": "https://12ft.io/https://x.com/a"}, "")
    archived = _repeat_reason(st, "go_to", {"url": "https://web.archive.org/web/2026/https://www.noon.com/egypt-en/"}, "")
    assert archived and "noon.com blocked the browser earlier" in archived
    assert "noon.com blocked" in _repeat_reason(st, "go_to", {"url": "https://www.noon.com/egypt-en/mirror-p"}, "")
    assert _repeat_reason(st, "go_to", {"url": "https://www.amazon.eg/s?k=mirror"}, "") is None   # other shops are fine
    assert _repeat_reason(st, "go_to", {"url": "https://en.wikipedia.org/wiki/Afternoon"}, "") is None


def test_a_finish_answer_with_made_up_links_is_refused():
    # local 6 Dec (mirrors): the answer linked amazon.eg/dp/B0XXXXXXXX, B0YYYYYYYY and B0ZZZZZZZZ, which do not exist
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    u = "https://www.amazon.eg/s?k=mirror"

    def finish(answer):
        ctx = graph.Ctx(task_id="t-fin", browser=None, llm=None)
        ctx.snap = Snapshot(url=u, title="Amazon.eg", text="", captcha=False)
        graph.CONTEXTS["t-fin"] = ctx
        try:
            state = {"task": "find 3 mirrors", "steps": [], "step_count": 8,
                     "pending": {"name": "finish", "args": {"answer": answer}, "url": u,
                                 "tools": sorted(T.available(groups=set()))}}
            return graph.gate(state, {"configurable": {"thread_id": "t-fin"}})["decision"]
        finally:
            graph.CONTEXTS.pop("t-fin", None)

    assert "made-up links" in str(finish("1. Mirror, EGP 2,255 https://www.amazon.eg/dp/B0XXXXXXXX").get("refused"))
    assert "made-up links" in str(finish("See https://www.amazon.eg/dp/<ASIN>").get("refused"))
    assert "made-up links" in str(finish("| 2 | https://www.amazon.eg/dp/B0YYYYY (Amazon.eg) |").get("refused"))
    assert "made-up links" in str(finish("Amazon.eg link: https://www.amazon.eg/dp/B0... (exact link on the page)").get("refused"))
    assert not finish("1. Mirror, EGP 2,255 (from https://www.amazon.eg/s?k=mirror+170+cm&crid=JPXQAVE1AUER)").get("refused")


def test_a_finish_answer_with_links_never_seen_is_refused_twice_at_most():
    # User 7 Dec (production): "best mirrors" with amazon.eg/dp/... links that did not open. A link with an item
    # code is fine only when that code was on a page the agent saw (its links), in a step, a note or the task.
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    u = "https://www.amazon.eg/s?k=mirror"

    def finish(answer, links=(), steps=(), refs=None):
        ctx = graph.Ctx(task_id="t-seen", browser=None, llm=None)
        ctx.snap = Snapshot(url=u, title="Amazon.eg", text="", captcha=False, refs=refs or {})
        ctx.links = set(links)
        graph.CONTEXTS["t-seen"] = ctx
        try:
            state = {"task": "find 3 mirrors", "steps": list(steps), "step_count": 8,
                     "pending": {"name": "finish", "args": {"answer": answer}, "url": u,
                                 "tools": sorted(T.available(groups=set()))}}
            return graph.gate(state, {"configurable": {"thread_id": "t-seen"}})["decision"]
        finally:
            graph.CONTEXTS.pop("t-seen", None)

    fake = "1. Wall mirror, EGP 1,999: https://www.amazon.eg/dp/B0C7K2M9QX"
    refused = str(finish(fake).get("refused"))
    assert graph.UNSEEN_LINK in refused and "B0C7K2M9QX" in refused
    # The same address seen as a link on a page (relative href made absolute), or in a step result: allowed.
    assert not finish(fake, links={"https://www.amazon.eg/dp/B0C7K2M9QX/ref=sr_1_1"}).get("refused")
    assert not finish(fake, steps=[{"n": 3, "tool": "go_to", "url": "https://www.amazon.eg/dp/B0C7K2M9QX",
                                    "result": "Opened", "ok": True}]).get("refused")
    # Pages without an item code (home, search, category) are never refused.
    assert not finish("See https://www.amazon.eg/s?k=wall+mirror and https://www.ikea.com/eg/en/cat/mirrors/").get("refused")
    # It refuses twice at most, so a weak model cannot loop: the third finish goes through.
    twice = [{"n": i, "tool": "finish", "result": "Refused: " + graph.UNSEEN_LINK + " (x)", "ok": False} for i in (5, 6)]
    assert not finish(fake, steps=twice).get("refused")


def test_a_form_is_asked_about_field_by_field_after_it_is_opened():
    # User 7 Dec (production): the agent asked for "each question in the Google Form" before it opened the form.
    # User 8 Dec: step by step, like a support person on a call: ask one field, fill it, then ask the next.
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSf9gIV4zbx-XLTwImJSU1jMmUfcZLjl2ovc6JnOJZla1MS1Qg/viewform"
    fields = {"e1": {"role": "input:text", "name": "Full name"}, "e2": {"role": "radio", "name": "Male", "group": "Gender"},
              "e3": {"role": "input:text", "name": "Email"}}

    def ask(question, steps=(), url="about:blank", refs=None):
        ctx = graph.Ctx(task_id="t-form", browser=None, llm=None)
        ctx.snap = Snapshot(url=url, title="Form", text="", captcha=False, refs=refs or {})
        graph.CONTEXTS["t-form"] = ctx
        try:
            state = {"task": f"I want to fill this form {form}", "steps": list(steps), "step_count": 1,
                     "pending": {"name": "ask_user", "args": {"question": question}, "url": url,
                                 "tools": sorted(T.available(groups=set()))}}
            return graph.gate(state, {"configurable": {"thread_id": "t-form"}})["decision"]
        finally:
            graph.CONTEXTS.pop("t-form", None)

    first = ask("Please provide the answers for each question in the Google Form, listed in order.")
    assert "Open the form first" in str(first.get("refused"))
    opened = [{"n": 1, "tool": "go_to", "args": {"url": form}, "url": form, "result": "Opened", "ok": True}]
    ctx = graph.Ctx(task_id="t-form", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs=fields)
    state = {"task": f"I want to fill this form {form}", "steps": opened}
    one = "ONE question only"
    # A list of every field (even a friendly one), "each question", or type words: one question at a time instead.
    assert one in graph._form_question(ctx, state, "Please provide the answers for each question, listed in order.")
    assert one in graph._form_question(ctx, state, "Sure! The form has 3 questions:\n1. Full name\n2. Gender (Male/"
                                                   "Female)\n3. Email\nSend them all at once, or one by one.")
    assert one in graph._form_question(ctx, state, "من فضلك زودني بالإجابات المطلوبة: الاسم الكامل، الجنس، البريد، "
                                                   "العمر.")
    assert one in graph._form_question(ctx, state, "What's your full name (text)?")
    assert graph._form_question(ctx, state, "Sure! Let's start: what's your full name?") == ""
    assert graph._form_question(ctx, state, "أبشر! نبدأ: وش اسمك الكامل؟") == ""
    # The person asked to see every question: a list is fine then.
    listing = {"task": f"fill this form {form}, list all the questions first", "steps": opened}
    assert graph._form_question(ctx, listing, "Sure! The form asks:\n1. Full name\n2. Gender (Male/Female)\n3. Email") == ""
    # After an answer, it goes into the form before the next question.
    answered = opened + [{"n": 2, "tool": "ask_user", "args": {"question": "What's your full name?"},
                          "result": "The person answered: Saif Jamal", "ok": True}]
    next_q = "Got it ✅ What's your email?"
    assert "First put the person's last answer" in graph._form_question(ctx, {**state, "steps": answered}, next_q)
    typed = answered + [{"n": 3, "tool": "type", "args": {"ref": "e1", "text": "Saif Jamal"}, "result": "Typed", "ok": True}]
    assert graph._form_question(ctx, {**state, "steps": typed}, next_q) == ""
    skipped = opened + [{"n": 2, "tool": "ask_user", "args": {"question": "What's your full name?"},
                         "result": "The person answered: skip", "ok": True}]
    assert graph._form_question(ctx, {**state, "steps": skipped}, next_q) == ""   # nothing to type after "skip"
    # User 9 Dec ("this deterministic approach is not approved"): on an open form the gate no longer refuses such a
    # question (the prompt and THE FORM list guide the model); the check itself still sees it.
    assert one in graph._form_question(ctx, state, "Please provide the answers for the form fields:\n1. Full name\n2. "
                                                   "Gender (Male/Female)\nYou can reply with the values separated by "
                                                   "line breaks.")


def test_decide_keeps_every_link_address_of_the_page():
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    snap = Snapshot(url="https://www.amazon.eg/s?k=mirror", title="Amazon.eg", text="", captcha=False,
                    refs={"e1": {"role": "link", "name": "Wall mirror 60 x 170 cm, gold frame", "href": "/dp/B0C7K2M9QX/ref=sr_1_1"},
                          "e2": {"role": "link", "name": "Top", "href": "#top"},
                          "e3": {"role": "button", "name": "Add to cart"}})
    ctx = graph.Ctx(task_id="t-links", browser=None, llm=None)
    ctx.snap = snap
    for el in snap.refs.values():   # what decide does after each snapshot
        href = str(el.get("href") or "")
        if href and not href.startswith(("javascript", "#", "mailto:")):
            ctx.links.add(graph.urljoin(snap.url, href))
    assert ctx.links == {"https://www.amazon.eg/dp/B0C7K2M9QX/ref=sr_1_1"}


def test_web_search_stops_after_it_only_reaches_wikipedia_twice():
    # local 6 Dec (mirrors): noon blocked the browser, then 20 web searches all ended on Wikipedia
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    u = "https://en.wikipedia.org/w/index.php?search=x"
    wiki = "Opened https://en.wikipedia.org/w/index.php?search=mirror (Other search engines: bing.com blocked earlier)"

    def search(results):
        ctx = graph.Ctx(task_id="t-ws", browser=None, llm=None)
        ctx.snap = Snapshot(url=u, title="Search", text="", captcha=False)
        graph.CONTEXTS["t-ws"] = ctx
        try:
            steps = [{"n": i + 1, "tool": "web_search", "args": {"query": f"q{i}"}, "result": r}
                     for i, r in enumerate(results)]
            state = {"task": "find mirrors in egypt", "steps": steps, "step_count": len(steps),
                     "pending": {"name": "web_search", "args": {"query": "jumia mirror 170 cm", "why": "t"}, "url": u,
                                 "tools": sorted(T.available(groups=set()))}}
            return graph.gate(state, {"configurable": {"thread_id": "t-ws"}})["decision"]
        finally:
            graph.CONTEXTS.pop("t-ws", None)

    assert "only reaches Wikipedia" in str(search([wiki, wiki]).get("refused"))
    assert "only reaches Wikipedia" not in str(search([wiki]).get("refused"))


def test_empty_reads_do_not_push_the_real_list_out_of_pages_read():
    # local 6 Dec (mirrors): 8 "Nothing found" reads of Wikipedia pushed the amazon.eg list out, and the answer
    # listed 2 mirrors the page never showed
    from webagent.agent.graph import _pages_read
    amazon = {"n": 6, "tool": "extract", "url": "https://www.amazon.eg/s?k=mirror", "args": {"question": "every product"},
              "result": "From https://www.amazon.eg/s?k=mirror:\nLION HOME Full Length Mirror - Black | EGP 2,980.00 | 3.7"}
    empty = [{"n": 7 + i, "tool": "extract", "url": f"https://en.wikipedia.org/w/index.php?search=q{i}",
              "args": {"question": f"every product {i}"},
              "result": f"From https://en.wikipedia.org/w/index.php?search=q{i}: Nothing found If the page does show a list"}
             for i in range(8)]
    out = _pages_read({"steps": [amazon] + empty + [{"n": 20, "tool": "scroll", "result": "Scrolled."}]})
    assert "EGP 2,980.00" in out and "Nothing found" not in out


def test_lessons_that_teach_getting_around_blocks_are_never_saved_or_recalled():
    # local 6 Dec: after noon blocked the browser the agent saved "Use a real browser session (or VPN/anti-bot
    # headers) to bypass protection"; an older lesson said ticking Amazon's "I am human" box works
    memory.remember("blocked.example", "Use a real browser session (or VPN/anti-bot headers) to bypass protection.")
    memory.remember("blocked.example", "The site blocks automated browsers: use another shop.")
    assert [s["text"] for s in db.list_skills() if s["domain"] == "blocked.example"] == [
        "The site blocks automated browsers: use another shop."]
    db.save_skill("check.example", 'Tick the "I am human" checkbox; it redirects to the homepage.',
                  memory.embed("check.example tick"))   # saved by an older version
    assert not memory.recall("anything", ["check.example"])


def test_a_shortened_real_link_is_not_called_made_up():
    # local 6 Dec: the person's own long noon link, written as noon.com/egypt-en/…, was refused 6 times
    from webagent.agent.graph import _shortened_real_link
    task = "https://www.noon.com/egypt-en/?utm_source=C1000088L&utm_medium=cpc this noon"
    state = {"task": task, "steps": [{"url": "https://www.amazon.eg/s?k=mirror", "result": "Opened it"}]}
    assert _shortened_real_link(state, "https://www.noon.com/egypt-en/…`)")
    assert _shortened_real_link(state, "https://www.noon.com/egypt‑en/…")
    assert not _shortened_real_link(state, "https://www.amazon.eg/dp/B0...")     # never seen: made up
    assert not _shortened_real_link(state, "https://www.amazon.eg/...")          # only the home page


def test_the_answer_says_plainly_which_sites_do_not_accept_automation():
    # 6 Dec feedback: "if a website cannot accept automation, tell the user"
    from webagent.agent.graph import _blocked_note
    steps = [{"n": 2, "tool": "go_to", "args": {"url": "https://www.noon.com/egypt-en/"}, "url": "about:blank",
              "result": "Could not open https://www.noon.com/egypt-en/: the site blocked the browser (it dropped..."},
             {"n": 3, "tool": "go_to", "args": {"url": "https://www.jumia.com.eg/"}, "url": "https://www.jumia.com.eg/",
              "result": "Opened https://www.jumia.com.eg/ WARNING: this page is a bot check or a block page: the site "
                        "blocked the browser."}]
    note = _blocked_note({"task": "best mirror in egypt", "steps": steps, "answer": "1. Mirror, 2,255 EGP"})
    assert "noon.com, jumia.com.eg do not accept automated browsers" in note
    # a site the answer already reports as blocked is not repeated
    note = _blocked_note({"task": "best mirror in egypt", "steps": steps,
                          "answer": "1. Mirror, 2,255 EGP. Noon blocked the browser."})
    assert "jumia.com.eg does not accept" in note and "noon" not in note
    # local 6 Dec: the dots inside the address must not cut the sentence ("www" | "noon" | "com/egypt-en/) blocks")
    note = _blocked_note({"task": "iphone on noon egypt", "steps": steps, "answer": "The Egyptian Noon site "
                          "(https://www.noon.com/egypt-en/) blocks automated browsing, so I could not open it."})
    assert "jumia.com.eg does not accept" in note and "noon" not in note
    assert "لا يقبل المتصفحات الآلية" in _blocked_note({"task": "ابحث عن مرآة في مصر", "steps": steps, "answer": "مرآة"})
    # a block the person got past with Take over is not reported
    passed = steps[1:] + [{"n": 4, "tool": "ask_user", "result": "The person answered: done"}]
    assert _blocked_note({"task": "x", "steps": passed, "answer": "ok"}) == ""
    assert _blocked_note({"task": "x", "steps": [], "answer": "ok"}) == ""


def test_back_right_after_opening_a_page_is_refused_until_it_is_read():
    # 6 Dec feedback (long tasks): go_to nodejs.org, at once back; go_to go.dev, at once back; then the Go version was
    # read on the Node.js page
    from webagent.agent.graph import _repeat_reason
    opened = {"n": 3, "tool": "go_to", "args": {"url": "https://nodejs.org"}, "ok": True,
              "result": "Opened https://nodejs.org/en"}
    assert "have not read it yet" in _repeat_reason({"steps": [opened]}, "back", {}, "https://nodejs.org/en")
    read = {"n": 4, "tool": "extract", "ok": True, "result": "From https://nodejs.org/en: v26.14.0"}
    assert _repeat_reason({"steps": [opened, read]}, "back", {}, "https://nodejs.org/en") is None
    clicked = {"n": 3, "tool": "click", "ok": True, "result": "Now at https://ads.example/x (you clicked e2 \"Ad\")"}
    assert _repeat_reason({"steps": [clicked]}, "back", {}, "https://ads.example/x") is None   # a wrong click: back is fine


def test_going_back_and_forth_between_two_pages_gets_a_warning():
    # local 6 Dec: Saudi_Arabia, Jordan, Saudi_Arabia, Jordan with nothing read in between
    from webagent.agent.graph import _ping_pong_note
    sa, jo = "https://en.wikipedia.org/wiki/Saudi_Arabia", "https://en.wikipedia.org/wiki/Jordan"
    steps = [{"tool": "click", "ok": True, "result": f"Now at {sa}?wprov=srpw1_7 (you clicked e43)"},
             {"tool": "click", "ok": True, "result": f"Now at {jo} (you clicked e47)"},
             {"tool": "click", "ok": True, "result": f"Now at {sa} (you clicked e40)"}]
    assert "back and forth" in _ping_pong_note({"steps": steps}, f"Now at {jo} (you clicked e47)")
    assert _ping_pong_note({"steps": steps[:2]}, f"Now at {sa} (you clicked e40)") == ""
    assert _ping_pong_note({"steps": steps}, "Now at https://en.wikipedia.org/wiki/Iraq (you clicked e9)") == ""


def test_the_same_read_right_away_again_is_refused_and_its_result_stays_in_view():
    # local 6 Dec: read_page part 1 twice, find_in_page "Capital" twice, in 4 of 5 long tasks
    from webagent.agent.graph import _render, _repeat_reason
    url = "https://en.wikipedia.org/wiki/Jordan"
    read = {"n": 5, "tool": "find_in_page", "args": {"words": "Capital"}, "url": url, "ok": True,
            "result": "Paragraphs that match \"Capital\": Capital and largest city | Amman"}
    why = _repeat_reason({"steps": [read]}, "find_in_page", {"words": "Capital"}, url)
    assert why and "You just did exactly this at step 5" in why
    assert _repeat_reason({"steps": [read]}, "find_in_page", {"words": "Population"}, url) is None
    assert _repeat_reason({"steps": [read]}, "find_in_page", {"words": "Capital"}, url + "_x") is None
    moved = [read, {"n": 6, "tool": "scroll", "args": {}, "url": url, "ok": True, "result": "Scrolled"}]
    assert _repeat_reason({"steps": moved}, "find_in_page", {"words": "Capital"}, url) is None
    # after the refusal (and a reflect), the full result of the read is still shown
    steps = [read, {"n": 6, "tool": "find_in_page", "args": {"words": "Capital"}, "url": url, "ok": False,
                    "result": "Refused: " + why}, {"n": 7, "tool": "reflect", "args": {}, "result": "New plan"}]
    view = _render({"task": "capitals", "steps": steps, "step_count": 7}, "(page)")
    assert "LAST find_in_page RESULT (full)" in view and "Amman" in view


def test_back_is_refused_at_most_twice_after_an_unread_go_to():
    from webagent.agent.graph import _repeat_reason
    opened = {"n": 20, "tool": "go_to", "args": {"url": "https://go.dev/dl/"}, "ok": True,
              "result": "Opened https://go.dev/dl/"}
    first = _repeat_reason({"steps": [opened]}, "back", {}, "https://go.dev/dl/")
    assert first and "have not read it yet" in first
    steps = [opened, {"n": 21, "tool": "back", "ok": False, "result": "Refused: " + first}]
    assert "have not read it yet" in (_repeat_reason({"steps": steps}, "back", {}, "https://go.dev/dl/") or "")
    steps.append({"n": 22, "tool": "back", "ok": False, "result": "Refused: " + first})
    assert _repeat_reason({"steps": steps}, "back", {}, "https://go.dev/dl/") is None


def test_a_refused_back_and_forth_move_stays_refused_when_tried_again():
    # local 6 Dec: the click Jordan -> Saudi_Arabia was refused at step 8 and the same click went through at step 9,
    # because the refusal itself broke the A, B, A, B pattern
    from webagent.agent.graph import _repeat_reason
    sa, jo = "https://en.wikipedia.org/wiki/Saudi_Arabia", "https://en.wikipedia.org/wiki/Jordan"
    steps = [{"n": n, "tool": "click", "args": {"ref": "e47" if at == sa else "e40"}, "url": at, "ok": True,
              "result": f"Now at {jo if at == sa else sa} (you clicked)"} for n, at in
             enumerate([sa, jo, sa, jo], start=4)]
    first = _repeat_reason({"steps": steps}, "click", {"ref": "e47"}, sa)
    assert first and "back and forth" in first
    steps.append({"n": 8, "tool": "click", "args": {"ref": "e47"}, "url": sa, "ok": False, "result": "Refused: " + first})
    again = _repeat_reason({"steps": steps}, "click", {"ref": "e47"}, sa)
    assert again and "back and forth" in again
    # reading the page breaks the pattern: moving on is allowed again
    steps.append({"n": 9, "tool": "extract", "args": {"question": "neighbours"}, "url": sa, "ok": True,
                  "result": f"From {sa}: Jordan, Iraq, Kuwait"})
    assert _repeat_reason({"steps": steps}, "click", {"ref": "e47"}, sa) is None


def test_a_google_sheet_is_read_from_its_csv_export_with_totals_worked_out_by_code():
    # server 6 Dec: "take this sheet and do some analysis" answered "the sheet has no data" (it had 30 orders):
    # the grid is a drawing, so the page text had none of the cells
    from webagent.browser.session import SHEET_CELLS, sheet_block, sheet_export_url
    edit = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789/edit?gid=0#gid=0"
    assert sheet_export_url(edit) == ("https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
                                      "/export?format=csv&gid=0")
    assert sheet_export_url(edit.replace("gid=0#gid=0", "gid=77#gid=77")).endswith("&gid=77")
    assert sheet_export_url("https://docs.google.com/document/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit") is None
    assert sheet_export_url("https://example.com/sheet.csv") is None
    csv_text = ("Item,Group,Qty,Unit Price ($),Total ($),,\n"
                "A1,Red,2,10,20,,\nA2,Blue,1,5.5,5.5,,\nA3,Red,3,10,30,,\nA4,Green,4,2,8,,\n,,,,,,\n")
    block = sheet_block(csv_text, "0")
    assert block.startswith(SHEET_CELLS) and "4 data rows x 5 columns" in block
    assert "A3,Red,3,10,30" in block and ",,\n" not in block          # empty columns and rows dropped
    assert "Total ($): total 63.50" in block and "Qty: total 10" in block
    assert "Unit Price ($): average" in block and "Unit Price ($): total" not in block   # a price is not summed
    # groups biggest total first; an ID column (every row different) is not a group
    assert "By Group: Red: 2 rows, Qty 5, Total ($) 50; Green: 1 rows, Qty 4, Total ($) 8; Blue: 1 rows" in block
    assert "By Item" not in block
    assert "this tab has no values" in sheet_block(",,\n,,\n")


def test_a_sheets_summary_counts_every_repeating_column_even_with_many_values():
    # local 6 Dec, Google's sample sheet (30 students): Home State has 13 values, the SUMMARY left it out (cap 12), so
    # the agent counted it with extract and said NY 5 - the sheet has 4. Every column that repeats is counted in code.
    from webagent.browser.session import sheet_block
    states = ["CA"] * 4 + ["NY"] * 4 + [s for s in ("SD", "NC", "WI", "MD", "NE", "MA", "FL", "SC", "AK", "NH", "RI")
                                        for _ in range(2)]
    rows = [f"Student {i},{'Female' if i % 2 else 'Male'},{i % 4 + 1},{states[i]},{('Art', 'Math', 'English')[i % 3]},"
            f"{('Drama', 'Debate', 'Lacrosse', 'Baseball', 'Basketball', 'Track')[i % 6]}" for i in range(30)]
    block = sheet_block("Student Name,Gender,Class Level,Home State,Major,Activity\n" + "\n".join(rows))
    home = next(line for line in block.splitlines() if line.startswith("By Home State: "))
    assert "CA: 4 rows" in home and "NY: 4 rows" in home and home.count(": 2 rows") == 11
    for col in ("Gender", "Major", "Activity"):
        assert f"By {col}: " in block
    assert "By Student Name" not in block               # a name column (every row different) is not a group


def test_a_sheet_dashboard_gets_charts_made_in_code_from_the_sheets_own_numbers():
    # local 6 Dec: "take this sheet and do some analysis, and build simple dashboard" gave tables only, and the person
    # asked "draw a charts i mean". Charts come from code (never the model), the person's sheet is not changed.
    from types import SimpleNamespace
    from webagent.agent import graph
    from webagent.browser.session import sheet_block, sheet_charts
    from webagent.charts import without_charts
    csv_text = ("Order ID,Date,Product,Category,Region,Quantity,Unit Price ($),Total Sales ($)\n"
                "O1,2026-01-02,Laptop,Electronics,North,2,850,1700\nO2,2026-01-02,Mouse,Accessories,South,5,20,100\n"
                "O3,2026-01-03,Desk,Furniture,North,1,250,250\nO4,2026-01-04,Laptop,Electronics,East,1,850,850\n"
                "O5,2026-01-04,Chair,Furniture,South,3,120,360\nO6,2026-01-05,Mouse,Accessories,East,2,20,40\n"
                "O7,2026-01-05,Desk,Furniture,South,2,250,500\nO8,2026-01-06,Laptop,Electronics,North,1,850,850\n")
    charts = sheet_charts(csv_text)
    assert [(c["type"], c["title"]) for c in charts] == [
        ("bar", "Total Sales ($) by Product"), ("pie", "Total Sales ($) by Category"),
        ("pie", "Total Sales ($) by Region"), ("line", "Total Sales ($) by day (Date)")]
    assert charts[0]["labels"] == ["Laptop", "Desk", "Chair", "Mouse"] and charts[0]["values"] == [3400, 750, 360, 140]
    assert charts[1]["labels"] == ["Electronics", "Furniture", "Accessories"] and charts[1]["values"] == [3400, 1110, 140]
    assert charts[2]["labels"] == ["North", "South", "East"] and charts[2]["values"] == [2800, 960, 890]
    assert charts[3]["labels"] == ["2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06"]
    assert charts[3]["values"] == [1800, 250, 1210, 540, 850]
    assert "By Date" not in sheet_block(csv_text)          # dates repeat, but a date is a time line, not a group
    students = "Name,Gender,State\n" + "\n".join(f"S{i},{'FM'[i % 2]},{'ABCDEFGHIJKLMN'[i % 14]}" for i in range(30))
    state_chart = sheet_charts(students)[1]
    assert state_chart["title"] == "Rows by State" and state_chart["labels"][-1] == "Other (3)"
    assert len(state_chart["labels"]) == 12 and sum(state_chart["values"]) == 30
    assert sheet_charts("") == [] and sheet_charts("a,b\n1,2\n") == []

    sheet = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789/edit?gid=0#gid=0"
    browser = SimpleNamespace(url=sheet, sheet_charts=lambda address: sheet_charts(csv_text))
    ctx = SimpleNamespace(browser=browser)

    def state(task, status="done"):
        return {"task": task, "status": status, "answer": "| Region | Sales |\n|---|---|\n| North | 1,950 |",
                "steps": [{"tool": "go_to", "url": sheet}]}

    added = graph._sheet_charts(ctx, state(f"{sheet} take this sheet and do some analysis, and build simple dashboard"))
    assert added.count("```chart\n") == 4 and '"title": "Total Sales ($) by Product"' in added
    assert graph._sheet_charts(ctx, state(f"{sheet} ارسم لي مخطط المبيعات")).count("```chart") == 4
    assert graph._sheet_charts(ctx, state(f"{sheet} what is the total of Total Sales?")) == ""   # no chart asked
    assert graph._sheet_charts(ctx, state(f"{sheet} build a dashboard", status="failed")) == ""
    browser.url = "https://example.com/"
    assert graph._sheet_charts(ctx, {**state("build a dashboard of this page"), "steps": []}) == ""   # no sheet
    # voice, chat history, judges and exports read the words only
    answer = "Sales by region:\n| North | 1,950 |" + added
    assert without_charts(answer) == "Sales by region:\n| North | 1,950 |"


def test_counts_by_sheet_columns_are_worked_out_in_code_not_by_the_model():
    # local 6 Dec: extract "count of rows by Major and Class Level" through the model got 4 of 16 cells wrong
    # (Physics/Freshman 4, the sheet has 3) and the checker passed it
    from webagent.agent import tools as T
    from webagent.browser.session import SHEET_CELLS, sheet_counts
    csv_text = ("Order,Region,Status,Qty,Unit Price ($)\nO1,North,Paid,2,10\nO2,South,Paid,1,5\nO3,North,Open,3,10\n"
                "O4,North,Paid,4,2\nO5,South,Open,5,4\n")
    by_two = sheet_counts(csv_text, "count of orders by Region and Status: Region, Status, count")
    assert by_two.startswith("COUNTED BY CODE from all 5 data rows")
    assert "Region | Status | rows\nNorth | Open | 1\nNorth | Paid | 2\nSouth | Open | 1\nSouth | Paid | 1" in by_two
    totals = sheet_counts(csv_text, "total Qty per Region and the average Unit Price")
    assert "Region | rows | Qty total | Unit Price ($) average\nNorth | 3 | 9 | 7.33\nSouth | 2 | 6 | 4.50" in totals
    assert "Region | rows\nNorth | 3\nSouth | 2" in sheet_counts(csv_text, "عدد الطلبات حسب Region")
    assert sheet_counts(csv_text, "the price of order O3") is None           # one fact, no count: the model reads it
    assert sheet_counts(csv_text, "count by Order") is None                  # an ID column is no group
    assert sheet_counts("a,b\n1,2\n", "count by a") is None

    class Browser:   # extract on a sheet page: the count comes from code, the model is never asked
        url = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789/edit#gid=0"
        last = None

        def full_text(self, limit):
            return f"{SHEET_CELLS}the open tab): 5 data rows x 5 columns ...):\n{csv_text}"

        def sheet_count(self, question):
            return sheet_counts(csv_text, question)

    class NoLLM:
        def chat(self, *a, **k):
            raise AssertionError("the model was asked to count")

    out = T._extract(Browser(), NoLLM(), "every Region and Status: count")
    assert "COUNTED BY CODE" in out.text and "North | Paid | 2" in out.text


def test_the_add_sheet_button_is_refused_unless_the_task_asks_for_a_new_tab():
    # local 6 Dec, the person's own shared sheet: "do some analysis, and build simple dashboard" - two runs clicked
    # Google Sheets' "Add sheet" button ~36 times (taken for a tab) and left 36 empty tabs in it
    from webagent.agent.graph import _adds_sheet_tab
    from webagent.browser.session import Snapshot
    url = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789/edit?gid=0"
    snap = Snapshot(url=url, title="", text="", refs={
        "e66": {"role": "button", "name": "إضافة ورقة"}, "e67": {"role": "button", "name": "Add Sheet"},
        "e70": {"role": "button", "name": "Sheet1"}})
    add, add_en, tab = (T.validate("click", {"ref": r, "why": "x"}) for r in ("e66", "e67", "e70"))
    dash = {"task": url + " take this sheet and do some analysis, and build simple dashboard", "steps": []}
    for a in (add, add_en):
        assert "does not ask to change the sheet" in _adds_sheet_tab(dash, "click", a, snap)
    assert _adds_sheet_tab(dash, "click", tab, snap) == ""                  # opening a tab by its name is fine
    # asked for a new tab: the first click goes on, a second one is refused
    asked = {"task": "Open my sheet and add a tab with the totals by region", "steps": []}
    assert _adds_sheet_tab(asked, "click", add, snap) == ""
    asked["steps"] = [{**_step("click", {"ref": "e66"}, f'Now at {url[:-1]}535 (you clicked e66 "إضافة ورقة")',
                               url=url), "n": 4}]
    assert "already added a new tab" in _adds_sheet_tab(asked, "click", add_en, snap)
    assert _adds_sheet_tab(asked, "click", tab, snap) == ""


def test_the_checker_sees_a_sheets_whole_summary_and_never_asks_to_change_an_unasked_sheet():
    # local 6 Dec, Google's sample sheet: a right 30-student dashboard was sent back twice - "not supported by the
    # sheet data, which only shows a few rows" (30 rows filled the 1800 characters) and "no new dashboard sheet and
    # charts were created in the Google Sheet" (the task never asked to change the sheet)
    from webagent.agent.graph import _check_text, _wants_unasked_sheet_change
    from webagent.browser.session import sheet_block
    rows = "".join(f"Student {i} of the long sample class list for this test,{'Female' if i % 2 else 'Male'},Art\n"
                   for i in range(30))
    block = sheet_block("Name,Gender,Major\n" + rows, "0")
    assert block.index("SUMMARY") > 1800                                    # the cells alone fill the cut
    read = {"n": 3, "tool": "read_table", "result": block, "ok": True}
    seen = _check_text(read, 1800)
    assert "By Gender: Female: 15 rows; Male: 15 rows" in seen and "Data rows: 30" in seen
    assert "more rows here" in seen and "Other tabs" not in seen and len(seen) < 1800 + 600
    assert _check_text({"result": "x" * 5000}, 1800) == "x" * 1800            # other results: cut as before
    url = "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit?gid=0"
    state = {"task": url + " take this sheet and do some analysis, and build simple dashboard",
             "answer": "| Metric | Count |\n|---|---|\n| Female | 15 |", "steps": [read]}
    for problem in ("The answer provides analysis but does not show evidence that a new dashboard sheet and charts "
                    "were actually created in the Google Sheet as required.",
                    "The answer does not include a simple dashboard layout or visualizations as required"):
        assert _wants_unasked_sheet_change(state, problem)
    # a real problem is kept, and so is the request when the person did ask to change the sheet
    assert not _wants_unasked_sheet_change(state, "The female count is wrong: the SUMMARY says 15, not 16.")
    for task in ("add a dashboard tab to this sheet", "put a chart into my sheet", "create a new sheet with totals"):
        assert not _wants_unasked_sheet_change({**state, "task": url + " " + task}, "No new dashboard tab was created.")
    # no sheet SUMMARY read, or no table in the answer: the checker decides as before
    assert not _wants_unasked_sheet_change({**state, "steps": []}, "No charts were created.")
    assert not _wants_unasked_sheet_change({**state, "answer": "Done."}, "No charts were created.")


def test_a_sheets_download_address_gives_its_cells_and_summary_instead_of_a_download():
    # local 6 Dec: a learned lesson sent the agent to .../export?format=csv ("Download is starting"); it then read the
    # downloaded file, counted the rows itself and answered with 25 of 30 students
    from types import SimpleNamespace
    sheet = "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms"
    opened, asked = [], []
    browser = SimpleNamespace(
        url="about:blank", live_source=None,
        goto=lambda u: opened.append(u) or f"Opened {u}",
        sheet_cells=lambda address=None: asked.append(address) or "SHEET CELLS (the open tab: 30 data rows ...)\n"
                                                                   "SUMMARY (worked out by code ...)",
        fetch_file=lambda u: (_ for _ in ()).throw(AssertionError("must not download")))
    out = T.run("go_to", T.validate("go_to", {"url": sheet + "/export?format=csv&gid=5"}), browser, None, None)
    assert opened == [sheet + "/edit#gid=5"] and "only downloads the sheet" in out.text and "SUMMARY" in out.text
    out = T.run("read_file", T.validate("read_file", {"url": sheet + "/export?format=csv"}), browser, None, None)
    assert out.text.startswith("SHEET CELLS") and asked[-1] == sheet + "/export?format=csv"
    # any other address opens as before
    T.run("go_to", T.validate("go_to", {"url": sheet + "/edit?gid=0"}), browser, None, None)
    assert opened[-1] == sheet + "/edit?gid=0"


def test_the_checker_waves_through_only_a_wish_to_build_in_the_sheet_never_wrong_numbers():
    from webagent.agent.graph import _wants_unasked_sheet_change
    url = "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit?gid=0"
    state = {"task": url + " take this sheet and do some analysis, and build simple dashboard",
             "answer": "| Metric | Result |\n|---|---|\n| Total students | 30 |",
             "steps": [{"n": 3, "tool": "read_table", "ok": True, "result": "SHEET CELLS (...)\n\nSUMMARY (worked out by "
                                                                            "code from every row ...)"}]}
    assert _wants_unasked_sheet_change(state, "No evidence that a dashboard was actually built in the sheet; only "
                                              "analysis was provided")
    assert not _wants_unasked_sheet_change(state, "The answer's summary uses incorrect counts (based on 25 rows), "
                                                  "and no dashboard tab was built in the sheet.")
    assert not _wants_unasked_sheet_change(state, "The dashboard metrics are not supported by the sheet data evidence")


def test_an_answer_that_says_a_readable_sheet_has_no_data_is_sent_back_in_code():
    # server and local 6 Dec: "the sheet contains no data rows" / "I was unable to retrieve any data: the grid is a
    # canvas" for a sheet with 30 rows, and the model checker passed both
    from types import SimpleNamespace
    from webagent.agent.graph import _sheet_not_read
    from webagent.browser.session import sheet_block
    url = "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit?gid=0#gid=0"
    full = sheet_block("Name,Gender\nAnna,Female\nBen,Male\n", "0")
    ctx = SimpleNamespace(browser=SimpleNamespace(url=url, sheet_cells=lambda address=None: full))
    for answer in ("I was unable to retrieve any data from the Google Sheet because the grid is a canvas.",
                   "The sheet contains no data rows; it is only a blank grid.", "لم أتمكن من قراءة بيانات الجدول."):
        problem = _sheet_not_read(ctx, {"answer": answer, "steps": []})
        assert problem.get("fix") == "work" and "2 data rows" in problem["problem"]
    # a real answer, a sheet with only a header, or no sheet at all: nothing to say here
    assert _sheet_not_read(ctx, {"answer": "| Gender | Count |\n| Female | 1 |", "steps": []}) == {}
    header_only = SimpleNamespace(browser=SimpleNamespace(url=url, sheet_cells=lambda address=None:
                                                          sheet_block("Name,Gender\n", "0")))
    assert _sheet_not_read(header_only, {"answer": "The sheet has no data rows.", "steps": []}) == {}
    other = SimpleNamespace(browser=SimpleNamespace(url="https://shop.test/", sheet_cells=lambda address=None: full))
    assert _sheet_not_read(other, {"answer": "No data was found.", "steps": []}) == {}
    # the sheet was opened earlier in the task: still checked
    earlier = SimpleNamespace(browser=SimpleNamespace(url="https://en.wikipedia.org/", sheet_cells=lambda a=None: full))
    assert _sheet_not_read(earlier, {"answer": "The sheet is empty.", "steps": [{"url": url}]})


def test_the_checker_gets_the_sheets_cells_when_the_agent_answered_from_the_sheets_page(monkeypatch):
    # local 6 Dec: the agent answered from the cells shown with the sheet's page (no reading step), and the checker
    # called a right 30-student dashboard "not supported by any evidence" twice
    from types import SimpleNamespace
    from webagent.agent import graph as G
    from webagent.browser.session import sheet_block
    url = "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit?gid=0#gid=0"
    seen = []
    monkeypatch.setattr(G, "_chat_json", lambda ctx, system, user, **k: seen.append(user) or {"ok": True})
    cells = sheet_block("Name,Gender\nAnna,Female\nBen,Male\nCara,Female\n", "0")
    ctx = SimpleNamespace(on_step=lambda s: None, browser=SimpleNamespace(
        url=url, snapshot=lambda: SimpleNamespace(text="File Edit View"), sheet_cells=lambda address=None: cells))
    monkeypatch.setitem(G.CONTEXTS, "t-sheet-check", ctx)
    out = G.check({"task": url + " analyse this sheet", "answer": "| Gender | Count |\n| Female | 2 |\n| Male | 1 |",
                   "steps": [{"n": 2, "tool": "go_to", "url": url, "result": "Opened " + url, "ok": True}],
                   "notes": []}, {"configurable": {"thread_id": "t-sheet-check"}})
    assert out["status"] == "done"
    assert "THE GOOGLE SHEET'S CELLS" in seen[0] and "By Gender: Female: 2 rows; Male: 1 rows" in seen[0]


@pytest.mark.parametrize("lesson,bad", [
    ('Add "/export?format=csv" (and optional "&gid=sheetId") to a Google Sheet URL to download its data as CSV.', True),
    ("The “+” button to add a new sheet is at the far left of the sheet‑tabs bar at the bottom of the window.", True),
    ("The spreadsheet grid is rendered as a canvas image, so cell values aren’t in the DOM and can’t be scraped.", True),
    ("Export data via File → Download → Comma‑separated values (CSV) for reliable analysis.", True),
    ("After selecting a range, use Insert → Chart to create visual dashboards.", True),
    ('Create a new sheet with the "Add sheet" button (Arabic label starts with "إضافة").', True),
    ("To see data you must select cells within the sheet UI; the data isn’t exposed as plain page text.", True),
    ("The built‑in “Summary” tab automatically counts categorical values, providing a quick overview.", True),
    ("Open the Summary sheet to see the totals.", True),
    ("If you lack edit rights, the sheet is view‑only and any attempt to modify will be blocked.", False),
    ('Sheet tabs are at the bottom; click the button with the sheet name (e.g., "Sheet1") to switch sheets.', False),
    ("Return to the top‑left cell quickly by pressing Ctrl+Home or typing the cell address (e.g., A1).", False),
    ("Paste tab‑separated rows into the grid (focus A1 with Ctrl+Home) to fill multiple cells at once.", False),
    ("All required questions must be answered before the Submit button is enabled.", False),
])
def test_google_sheets_lessons_that_send_the_agent_away_from_the_cells_are_never_kept_or_used(lesson, bad):
    # local 6 Dec: each of these (learned by earlier runs) sent the next run into downloads, wrong counts, or adding
    # tabs to the person's sheet
    from webagent.agent.memory import _misleads
    assert _misleads("docs.google.com", lesson) is bad
    assert _misleads("example.com", lesson) is False


def test_a_google_sheet_is_read_only_unless_the_person_asks_to_change_it():
    # local 6 Dec: "do some analysis, and build simple dashboard" - runs added 36 tabs to the person's shared sheet,
    # then hunted for "+" and Insert > Sheet / Chart for 30 steps
    from webagent.agent.graph import _changes_unasked_sheet
    from webagent.browser.session import Snapshot
    url = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789/edit?gid=0"
    snap = Snapshot(url=url, title="", text="", refs={
        "e5": {"role": "menuitem", "name": "إدراج"}, "e6": {"role": "button", "name": "Bold (Ctrl+B)"},
        "e7": {"role": "button", "name": "إضافة ورقة"}, "e8": {"role": "button", "name": "Sheet2"},
        "e9": {"role": "canvas", "name": ""}, "e10": {"role": "menuitem", "name": "Chart"}})
    read_only = {"task": url + " take this sheet and do some analysis, and build simple dashboard", "steps": []}

    def why(state, name, args):
        return _changes_unasked_sheet(state, name, T.validate(name, {**args, "why": "x"}), snap, url)
    for ref in ("e5", "e6", "e7", "e10"):
        assert "do not change the person's sheet" in why(read_only, "click", {"ref": ref})
    assert why(read_only, "keys", {"text": "Total\t=SUM(B2:B31)"}) and why(read_only, "press", {"key": "Enter"})
    assert why(read_only, "click", {"ref": "e8"}) == "" and why(read_only, "click", {"ref": "e9"}) == ""
    assert why(read_only, "press", {"key": "PageDown"}) == ""
    for task in ("create a dashboard from this sheet", "add up the totals by region", "how do sales change by month"):
        assert why({"task": url + " " + task, "steps": []}, "click", {"ref": "e5"})          # still only reading
    # asked to change it: clicks and typing are the task's own
    for task in ("fill the empty cells with 0", "add a column with the totals", "put a chart into this sheet",
                 "add a tab with totals by region", "اكتب المجموع في آخر صف"):
        assert why({"task": url + " " + task, "steps": []}, "keys", {"text": "0"}) == ""
    # other sites: not this rule
    assert _changes_unasked_sheet(read_only, "keys", T.validate("keys", {"text": "x", "why": "x"}), snap,
                                  "https://shop.test/") == ""


def test_login_is_refused_before_the_site_was_opened():
    # local 6 Dec: given a public Google Sheet, the agent asked for a Google login first; after "skip" it gave up with
    # "the sheet needs a login"
    from webagent.agent.graph import _site_opened
    assert not _site_opened({"steps": []}, "docs.google.com", "about:blank")
    assert _site_opened({"steps": []}, "docs.google.com", "https://docs.google.com/spreadsheets/d/x/edit")
    assert _site_opened({"steps": [{"url": "https://www.amazon.eg/s?k=x"}]}, "amazon.eg", "https://en.wikipedia.org/")
    assert _site_opened({"steps": [{"url": "https://accounts.google.com/x"}]}, "google.com", "")


def test_tasks_with_separate_parts_are_offered_to_the_splitter_and_actions_are_not():
    from webagent.agent import split as SP
    for task in ["What are the latest versions of Python, Node.js and Go? Give the version and the link for each.",
                 "Compare the price of the Kindle Paperwhite on Amazon, Noon and Jarir",
                 "Compare the price of the book Atomic Habits on amazon.com and books.toscrape.com",
                 "What is the weather today in Amman, Cairo and Riyadh?",
                 "iPhone 16 vs Galaxy S25: battery size and price",
                 "ما هي آخر إصدارات بايثون، نود جي إس وجو؟",
                 "قارن سعر آيفون 16 بين أمازون ونون"]:
        assert SP.may_split(task), task
    for task in ["Who created Tom and Jerry?",                                   # one name, not a list
                 "What is the latest Python version?",                           # one thing
                 "Fill the contact form on example.com with my name, email and phone",
                 "Add the cheapest mouse, keyboard and monitor to my cart on Amazon",
                 "Open my sheet and write the prices of Python, Node.js and Go in it",
                 "Book a hotel in Amman, Petra and Aqaba",
                 "Send an email to Ali, Omar and Sara",
                 "Compare the 3 laptops on this page",                           # the open page: one agent
                 "اشتر ماوس، كيبورد وشاشة من أمازون"]:
        assert not SP.may_split(task), task
    # a follow-up on the page the chat ended on, or a start link, stays with one agent
    assert not SP.may_split("Compare the price of the Kindle on Amazon, Noon and Jarir", chat_page="https://x.test/")
    assert not SP.may_split("Compare the price of the Kindle on Amazon, Noon and Jarir", start_url="https://x.test/")


def test_only_clean_parts_go_to_helpers():
    from webagent.agent import split as SP
    task = "What are the latest versions of Python, Node.js and Go?"
    good = ["Find the latest version of Python", "Find the latest version of Node.js", "Find the latest version of Go"]
    assert SP.clean_parts({"parts": good}, task) == good
    many = [f"Find the latest version of {x}" for x in "Python Node.js Go Rust Ruby Java Kotlin Swift PHP Perl Lua Dart Zig".split()]
    assert SP.clean_parts({"parts": many[:12]}, task) == many[:12]    # up to 12 things: grouped later
    assert SP.clean_parts({"parts": many[:13]}, task) == []           # 13 do not fit in one task's time
    assert SP.clean_parts({"parts": ["Find the latest version of Python"]}, task) == []         # one part
    assert SP.clean_parts({"parts": []}, task) == []                                            # "do not split"
    assert SP.clean_parts({}, task) == [] and SP.clean_parts({"parts": "Python"}, task) == []
    assert SP.clean_parts({"parts": [good[0], "Buy the Go book on Amazon"]}, task) == []        # a part that acts
    assert SP.clean_parts({"parts": [good[0], "find the latest version of python!"]}, task) == []  # the same twice
    assert SP.clean_parts({"parts": [task, good[0]]}, task) == []                              # the whole task
    assert SP.clean_parts({"parts": [good[0], "Go"]}, task) == []                               # too short


def test_after_the_helpers_the_agent_joins_their_answers_and_redoes_only_a_failed_part():
    from webagent.agent import split as SP
    parts = ["Find the latest version of Python", "Find the latest version of Go"]
    notes = [{"fact": "Find the latest version of Python -> Python 3.15.2", "source": "https://python.org"}]
    assert SP.failed_parts(parts, notes) == ["Find the latest version of Go"]
    hint = SP.join_hint(1, parts, SP.failed_parts(parts, notes), "a list")
    assert "1 of the 2 parts" in hint and '"Find the latest version of Go"' in hint and "(a list)" in hint
    assert "Call finish now" in SP.join_hint(1, parts, [])
    assert "none finished" in SP.join_hint(1, parts, parts)


def test_up_to_6_options_get_one_helper_each_and_more_are_grouped_not_dropped(monkeypatch):
    from webagent.agent import split as SP
    from webagent.config import settings
    monkeypatch.delenv("WA_MAX_HELPERS", raising=False)
    assert type(settings)().helpers == 6                         # the default with no WA_MAX_HELPERS set
    parts = [f"Find the latest version of {x}" for x in "Python Node.js Go Rust Ruby Java Kotlin Swift".split()]
    assert SP.group(parts[:5], 6) == parts[:5]                     # 5 options: 5 helpers
    assert SP.group(parts[:6], 6) == parts[:6]
    eight = SP.group(parts, 6)                                     # 8 options: 6 helpers, the first two take 2 each
    assert len(eight) == 6 and eight[2:] == parts[4:]
    assert eight[0] == ("Do these 2 look-ups and answer each one: (1) Find the latest version of Python. "
                        "(2) Find the latest version of Node.js.")
    # a server still set to 4 helpers keeps every option (before: the 5th was dropped)
    four = SP.group(parts[:5], 4)
    assert len(four) == 4 and "Python" in four[0] and "Node.js" in four[0] and four[-1].endswith("Ruby")
    ar = SP.group(["ابحث عن سعر آيفون في أمازون", "ابحث عن سعر آيفون في نون", "ابحث عن سعر آيفون في جرير"], 2)
    assert ar[0].startswith("ابحث عن هذه الأشياء الـ 2") and ar[1] == "ابحث عن سعر آيفون في جرير"


def test_a_narrower_question_about_what_was_not_answered_is_allowed():
    # Local 7 Dec (form): the person gave 2 of 6 fields; "the remaining" 4 were refused as a repeat and the agent
    # gave up. The same question again (or about what was answered) is still refused.
    from webagent.agent import graph
    first = ("Please provide the answers for the form fields:\n1. Full Name\n2. Email Address\n3. Birthday\n"
             "4. Job Title\n5. Marital Status (Single, Married, Divorced, Widowed, Prefer not to say)\n"
             "6. Years of Professional Experience")
    state = {"steps": [{"n": 3, "tool": "ask_user", "args": {"question": first}, "ok": True,
                        "result": "The person answered: Full name: Test User, email: test.user@example.com"}]}
    rest = ("Please provide the remaining answers for the form fields:\n3. Birthday\n4. Job Title\n"
            "5. Marital Status (Single, Married, Divorced, Widowed, Prefer not to say)\n6. Years of Professional Experience")
    assert graph._asked_before(state, rest) is None
    assert "already asked" in str(graph._asked_before(state, first))


def test_a_form_is_not_sent_with_empty_fields_before_the_person_is_asked():
    # User 7 Dec (local): the person answered only their name; the agent sent the form with 5 fields empty. Now it
    # asks once (the person may say "send it"); a follow-up about the missing fields is not refused as a repeat.
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSf9gIV4zbx-XLTwImJSU1jMmUfcZLjl2ovc6JnOJZla1MS1Qg/viewform"
    refs = {"e3": {"role": "input:text", "name": "Full Name", "value": "Saif jamal", "type": "text"},
            "e4": {"role": "input:email", "name": "Email Address", "value": "", "type": "email"},
            "e8": {"role": "radio", "name": "Single", "group": "Marital Status", "checked": False},
            "e9": {"role": "radio", "name": "Married", "group": "Marital Status", "checked": False},
            "e15": {"role": "button", "name": "إرسال"}}
    ctx = graph.Ctx(task_id="t-empty", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs=refs)
    state = {"task": f"I want to fill this form {form}", "steps": []}
    said = graph._submit_with_empty_fields(ctx, state, "e15")
    assert graph.EMPTY_FIELDS in said and "Email Address" in said and "Marital Status" in said and "Full Name" not in said
    assert graph._submit_with_empty_fields(ctx, state, "e3") == ""          # not the send button
    once = {**state, "steps": [{"n": 6, "tool": "click", "result": "Refused: " + said, "ok": False}]}
    assert graph._submit_with_empty_fields(ctx, once, "e15") == ""          # asked once: the person decides
    said_send = {**state, "steps": [{"n": 5, "tool": "ask_user", "ok": True, "args": {"question": "The rest?"},
                                     "result": "The person answered: send it with them empty"}]}
    assert graph._submit_with_empty_fields(ctx, said_send, "e15") == ""     # they already said: send it
    asked = {"steps": [{"n": 3, "tool": "ask_user", "ok": True, "result": "The person answered: Saif jamal",
                        "args": {"question": "Please provide the answers for the form fields:\n- Full Name\n- Email "
                                             "Address\n- Date\n- Job Title\n- Marital Status\n- Years of Experience"}}]}
    follow = ('I only received "Saif jamal" which seems to be the Full Name. Please provide the remaining answers in '
              "order, each on a new line:\nEmail Address\nDate\nJob Title\nMarital Status\nYears of Experience")
    assert graph._asked_before(asked, follow) is None


def test_a_form_value_the_person_never_gave_is_refused():
    # User 7 Dec (local): the person answered only "Test User"; the agent typed it into the name, email and job boxes,
    # today's date as the birthday and chose "Prefer not to say". Values come from the task or the person only.
    from types import SimpleNamespace as NS
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSf9gIV4zbx-XLTwImJSU1jMmUfcZLjl2ovc6JnOJZla1MS1Qg/viewform"
    refs = {"e3": {"role": "input:text", "name": "Full Name", "type": "text", "value": "Test User"},
            "e4": {"role": "input:email", "name": "Email Address", "type": "email"},
            "e5": {"role": "input:date", "name": "Birthday", "type": "date"},
            "e7": {"role": "radio", "name": "Prefer not to say", "group": "Marital Status", "checked": False},
            "e8": {"role": "radio", "name": "Single", "group": "Marital Status", "checked": False}}
    ctx = graph.Ctx(task_id="t-made", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs=refs)
    asked = {"n": 3, "tool": "ask_user", "ok": True, "args": {"question": "Full Name, Email, Birthday, Marital Status?"},
             "result": "The person answered: Test User"}
    state = {"task": f"I want to fill this form {form}", "steps": [asked]}
    typed = {**state, "steps": [asked, {"n": 4, "tool": "type", "ok": True, "args": {"ref": "e3", "text": "Test User"}}]}
    made_up = lambda st, name, **a: graph._made_up_value(ctx, st, name, NS(**a))
    assert made_up(state, "type", ref="e3", text="Test User") == ""                       # the person said it
    assert "another field" in made_up(typed, "type", ref="e4", text="Test User")         # the same answer twice
    assert graph.MADE_UP_VALUE in made_up(state, "type", ref="e5", text="2026-12-07")     # a date nobody gave
    assert graph.MADE_UP_VALUE in made_up(state, "click", ref="e7")                       # a choice nobody gave
    assert "Prefer not to say" in made_up(state, "fill_form", fields=[NS(ref="e7", value="true")])
    # Answers the person gave (an email with "example" in it, a choice) are fine; random answers on request too.
    both = {**state, "steps": [{**asked, "result": "The person answered: test.user@example.com, Single, 1990-01-15"}]}
    assert made_up(both, "type", ref="e4", text="test.user@example.com") == ""
    assert made_up(both, "click", ref="e8") == ""
    assert made_up(both, "type", ref="e5", text="1990-01-15") == ""
    assert made_up({**state, "task": state["task"] + " with random answers"}, "click", ref="e7") == ""


def test_a_site_is_not_blocked_any_more_after_the_person_took_over():
    # User 7 Dec (local): the person took over three times on amazon.eg; the agent still refused it as "blocked".
    from webagent.agent import graph
    from webagent.runner import TAKEOVER_NOTE
    blocked = {"n": 2, "tool": "type", "url": "https://www.amazon.eg/s?k=wall+mirror",
               "result": f"Typed and pressed Enter. WARNING: this page is a bot check or a block page: the site {graph.SITE_BLOCKED}."}
    assert graph.blocked_sites({"steps": [blocked]}) == ["amazon.eg"]
    took = {"n": 3, "tool": "person", "result": TAKEOVER_NOTE}
    assert graph.blocked_sites({"steps": [blocked, took]}) == []


def test_a_list_with_links_asked_gets_each_items_own_link():
    # User 7 Dec (local): "3 wall mirrors on amazon.eg with prices and links" got names and prices, no links; the
    # agent opened each product and came back until its 40 steps ran out.
    from webagent.agent.tools import _with_links
    answer = ("Mirrors Glass & Black MDF - 130x40x2 cm - .1LAMIR3202 | EGP 1,699.00 | Add to cart\n"
              "Irregular Wall Mirror Wavy Acrylic Rainbow Mirror Room Decor | EGP 1,200.00")
    elements = [{"role": "link", "name": "Mirrors Glass and Black MDF - 130x40x2 cm - .1LAMIR3202",
                 "href": "/Mirrors-Glass-Black-MDF-1LAMIR3202/dp/B0HGRM4DHK/ref=sr_1_1_sspa?crid=1&sr=8-1"},
                {"role": "link", "name": "Irregular Wall Mirror Wavy Acrylic Rainbow Mirror Room Decor Aesthetic…",
                 "href": "/-/en/Irregular-Wall-Mirror/dp/B0ABCD1234/ref=sr_1_2"},
                {"role": "button", "name": "Add to cart"}]
    out = _with_links(answer, elements, "https://www.amazon.eg/s?k=wall+mirror").splitlines()
    assert out[0].endswith("link: https://www.amazon.eg/Mirrors-Glass-Black-MDF-1LAMIR3202/dp/B0HGRM4DHK/ref=sr_1_1_sspa")
    assert out[1].endswith("link: https://www.amazon.eg/-/en/Irregular-Wall-Mirror/dp/B0ABCD1234/ref=sr_1_2")


def test_a_sheet_read_in_full_is_never_called_a_list_that_goes_on():
    # local 7 Dec: a 30-row sheet, read whole from its CSV export, got "(Note: not checked fully: the list goes on
    # (Next / Show more)...)" because a button on the Sheets page matched the Next-page names
    from webagent.agent import tools as T
    from webagent.agent.graph import _list_not_followed
    from webagent.browser.session import SHEET_CELLS
    url = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789/edit#gid=0"
    csv_text = "Order,Product,Qty\nO1,Laptop,2\nO2,Desk,1\nO3,Mouse,5\nO4,Tablet,3\n"

    class Browser:
        last = None

        def __init__(self, u, text):
            self.url, self.text = u, text
            self.last = type("S", (), {"url": u, "refs": {"e9": {"role": "button", "name": "›"}}})()

        def full_text(self, limit):
            return self.text

        def sheet_count(self, question):
            return None

    class LLM:
        def chat(self, *a, **k):
            return type("Reply", (), {"text": "O1 Laptop 2\nO2 Desk 1\nO3 Mouse 5\nO4 Tablet 3", "tokens": 10})()

    llm = LLM()
    sheet = Browser(url, f"{SHEET_CELLS}the open tab): 4 data rows x 3 columns):\n{csv_text}")
    shop = Browser("https://shop.test/search?q=laptop", "Laptops\nAero 14 $650\nZen 13 $590\nPro 15 $900")
    sheet_out, shop_out = T._extract(sheet, llm, "every row"), T._extract(shop, llm, "every laptop")
    assert "This list goes on" not in sheet_out.text
    assert "This list goes on" in shop_out.text          # a real shop list with a Next button still goes on
    # and an old step that said so on a sheet never turns into "not checked fully"
    said = _step("extract", {"what": "every row"}, f"From {url}:\nO1 Laptop 2\nThis list goes on: Next", url=url)
    assert _list_not_followed({"steps": [said]}) == ""
    page1 = "https://shop.test/search?q=laptop"
    assert _list_not_followed({"steps": [_ex(page1)]}) == page1


def test_a_sheet_dashboard_plan_never_changes_the_persons_sheet():
    # local and hosted 7 Dec: "do analysis and simple dashboard" on the person's own sheet was planned as
    # "Create a new sheet named Dashboard" and "Insert charts ... on the Dashboard sheet"
    from webagent.agent.graph import SHEET_ANSWER_STEP, _plan_without_sheet_edits
    url = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789/edit?gid=0#gid=0"
    steps = ["Open the Google Spreadsheet at the provided URL", 'Create a new sheet named "Dashboard"',
             "Use simple formulas (SUM, AVERAGE, COUNT) to summarize key columns and place the results in the "
             "Dashboard sheet",
             "Insert appropriate charts (bar chart, pie chart) based on the summary data",
             "Calculate basic summary statistics (totals, averages, counts) for the key columns"]
    out = _plan_without_sheet_edits({"task": url + "  do analysis and simple dashboard", "steps": []}, steps)
    assert out == [steps[0], SHEET_ANSWER_STEP, steps[4]]
    # the person asked to change the sheet: the plan stays as it is
    asked = {"task": url + " add a new tab named Dashboard with charts", "steps": []}
    assert _plan_without_sheet_edits(asked, steps) == steps
    # not a sheet: nothing changes
    other = {"task": "Create a new sheet in Excel online and add charts", "steps": []}
    assert _plan_without_sheet_edits(other, steps) == steps


def test_small_talk_is_answered_at_once_without_the_browser():
    """User 8 Dec: "good boy" ran the whole agent (7 steps, ~30k tokens) and its check judged "Thank you!" against
    the old task. Small talk is answered at once; a message with a real job in it still runs."""
    from webagent.agent.smalltalk import reply
    from webagent.runner import run_task
    for text in ("good boy", "Hello!", "thanks 🙏", "Thank you so much", "great job bro", "good morning",
                 "شكرا وكفو", "السلام عليكم", "كيف حالك؟", "perfect!!"):
        assert reply(text), text
    assert "Hi" in reply("good morning") and "kind" in reply("good boy")
    assert any("؀" <= ch <= "ۿ" for ch in reply("شكرا"))
    for text in ("ok", "sure", "yes add it", "thanks, now find flights to Cairo", "hi, what is the weather in Amman",
                 "افتح جوجل", "hello https://example.com", ""):
        assert reply(text) is None, text

    def no_browser(task_id):
        raise AssertionError("small talk must not open a browser")
    t = db.create_task("good boy", None, None)
    out = run_task(t["id"], llm=object(), browser_factory=no_browser, poll=0.1)
    assert out["status"] == "done" and "glad" in out["answer"]
    assert len(db.get_steps(t["id"])) == 1 and out.get("tokens", 0) in (0, None)


def test_the_voice_never_reads_links_aloud():
    from webagent.voice import _for_speech, speakable, task_view
    said = speakable("Cheapest is X at 500 EGP ([Amazon page](https://amazon.eg/dp/B0C1234567)). "
                     "Link: https://x.com/a?b=1 . Also amazon.eg/dp/B0C99 on amazon.eg.")
    assert "http" not in said and "/dp/" not in said and "Amazon page" in said and "500 EGP" in said
    assert "Link:" not in said and ".." not in said and "amazon.eg." in said   # a plain site name may be said
    assert "http" not in _for_speech("See https://www.oanda.com/currency-converter/en/?from=USD&to=EGP now")
    view = task_view({"request": "rates", "status": "done",
                      "answer": "1 USD = 53.9 EGP ([OANDA](https://www.oanda.com/x?from=USD))"})
    assert "http" not in view and "53.9 EGP" in view and "links are on the screen" in view


def test_the_voice_call_speaks_with_groq_and_hears_with_groq(monkeypatch):
    """User 8 Dec: the voice (talking, speaking) on Groq. User 16 Dec: hearing on Groq too, even with an ElevenLabs
    key; ElevenLabs only when chosen by name."""
    from webagent import voice_call
    for k in ("T2V_STT__PROVIDER", "T2V_TTS__PROVIDER", "WA_VOICE_HEAR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("T2V_ELEVENLABS__API_KEY", "not-a-real-key")
    s = voice_call.make_settings()
    assert s.tts.provider == "groq" and s.llm.provider == "groq" and s.stt.provider == "groq"
    monkeypatch.setenv("WA_VOICE_HEAR", "elevenlabs")
    assert voice_call.hearing_provider() == "elevenlabs"
    assert "always answer in the language the caller just spoke" in voice_call.INSTRUCTIONS
    assert "never read a link" in voice_call.INSTRUCTIONS.lower() or "Never read a link" in voice_call.INSTRUCTIONS
    assert "how many questions are left (form_left)" in voice_call.INSTRUCTIONS


def test_a_clear_short_answer_is_applied_not_confirmed_with_the_whole_list():
    """Local 8 Dec: "first fourth questions yes, and the remaining questions no" got all nine questions listed again
    with "Please confirm ... Does that mean 1-4 yes and 5-9 no?"."""
    from webagent.agent import graph
    asked = {"n": 3, "tool": "ask_user", "args": {"question": "The form has 9 yes/no questions: ..."},
             "result": "The person answered: first fourth questions yes, and the remaining questions no", "ok": True}
    state = {"task": "fill the deepfake survey", "steps": [asked]}
    listed = "\n".join(f"{i}) Question {i}?" for i in range(1, 10))
    q = f"Please confirm the answers for each of the nine questions in order:\n{listed}\nDoes that mean 1-4 are yes?"
    assert "Apply it yourself" in graph._confirms_a_clear_answer(state, q)
    assert graph._confirms_a_clear_answer(state, "Just to check: is question 5 about blurry images a no?") is None
    assert graph._confirms_a_clear_answer({"task": "x", "steps": []}, q) is None   # nothing answered yet


def test_the_voice_asks_a_form_one_question_at_a_time():
    from webagent.voice import spoken_question, task_view
    form = ("Sure! I opened the form. It asks 6 things:\n1. Full Name (text)\n2. Email Address (text)\n"
            "3. Birthday (date, format YYYY-MM-DD)\n4. Job Title\n5. Marital Status (Single, Married)\n6. Years\n\n"
            "Send them all in one message, or just the first one.")
    said = spoken_question(form)
    assert "6 questions" in said and "Full Name?" in said and "Email" not in said and "Sure!" in said
    assert "6 أسئلة" in spoken_question("أبشر! فتحت النموذج، فيه:\n" + "\n".join(f"{i}) سؤال {i}" for i in range(1, 7)))
    assert spoken_question("What is your full name?") == "What is your full name?"
    view = task_view({"request": "fill", "status": "waiting_user", "pending": {"kind": "question", "message": form}})
    assert "Email Address" not in view and "6 questions" in view


def test_the_voice_hears_each_language_and_never_answers_a_form_with_its_link():
    """Local 8 Dec voice call: every turn went to Whisper as Arabic (English came out wrong), the form's own link
    went to the agent as the caller's answer, the agent gave up, and the narrator made up two form fields."""
    import os
    from webagent import voice_call
    from webagent.agent import graph
    from webagent.voice import narrate
    form = "https://docs.google.com/forms/d/e/1FAIpQ/viewform"
    assert voice_call._only_known_links(form, {"request": form})
    assert not voice_call._only_known_links("Saif Ali", {"request": form})
    link_only = {"n": 4, "tool": "ask_user", "args": {"question": "It asks 6 things"},
                 "result": "The person answered: " + form, "ok": True}
    assert graph._answers({"task": form, "steps": [link_only]}) == []

    class NoLLM:
        def chat(self, *a, **k):
            raise AssertionError("a form's question is said in code, not made up by the narrator")
    question = "Sure! I opened the form. It asks 6 things:\n" + "\n".join(f"{i}. Field {i}" for i in range(1, 7))
    said, _ = narrate({"request": form, "status": "waiting_user", "steps": [],
                       "pending": {"kind": "question", "message": question}}, event="waiting_user", llm=NoLLM())
    assert "6 questions" in said and "Field 1?" in said and "Field 2" not in said



def test_a_survey_choice_needs_the_persons_own_answer_every_time():
    """Local 8 Dec (deepfake survey): "موافق" to "tick the consent box?" was refused 3 times for the English box "I
    confirm that I voluntarily agree...", the check then turned itself off, and the agent ticked "Yes" on every
    question without asking. A follow-up task called "yes" also counted as a Yes for every question."""
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/1vW4jKO19q/viewform"
    refs = {"e1": {"role": "checkbox", "name": "I confirm that I voluntarily agree to participate", "group": "consent"},
            "e2": {"role": "radio", "name": "Yes", "group": "Do you think deepfake images can be dangerous?"},
            "e3": {"role": "radio", "name": "No", "group": "Do you think deepfake images can be dangerous?"},
            "e4": {"role": "radio", "name": "Yes", "group": "Have you seen a deepfake image before?"}}
    ctx = graph.Ctx(task_id="t-sv", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs=refs)
    click = lambda ref: type("A", (), {"ref": ref})()
    opened = [{"n": 1, "tool": "go_to", "args": {"url": form}, "url": form, "result": "Opened", "ok": True}]

    def asked(n, q, a):
        return {"n": n, "tool": "ask_user", "args": {"question": q}, "result": "The person answered: " + a, "ok": True}
    base = {"task": form + " عبي الفورم"}
    # Nothing asked yet: no Yes by itself.
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, {**base, "steps": opened}, "click", click("e2"))
    # "موافق" to the consent question ticks the consent box.
    agreed = opened + [asked(2, "هل توافق على المشاركة في الاستبيان؟", "موافق")]
    assert graph._made_up_value(ctx, {**base, "steps": agreed}, "click", click("e1")) == ""
    # ... and only that one: the next question needs its own answer.
    ticked = agreed + [{"n": 3, "tool": "click", "args": {"ref": "e1"}, "ok": True,
                        "result": 'e1 "I confirm..." in "consent" is now checked.'}]
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, {**base, "steps": ticked}, "click", click("e2"))
    # Three refusals no longer turn the check off for choices.
    refused = ticked + [{"n": 4 + i, "tool": "click", "args": {}, "ok": False, "result": "Refused: " + graph.MADE_UP_VALUE}
                        for i in range(3)]
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, {**base, "steps": refused}, "click", click("e2"))
    # "نعمممم" is a yes; "لا" picks No, not Yes.
    stretched = ticked + [asked(8, "Do you think deepfake images can be dangerous?", "نعمممم")]
    assert graph._made_up_value(ctx, {**base, "steps": stretched}, "click", click("e2")) == ""
    said_no = ticked + [asked(8, "Do you think deepfake images can be dangerous?", "لا")]
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, {**base, "steps": said_no}, "click", click("e2"))
    assert graph._made_up_value(ctx, {**base, "steps": said_no}, "click", click("e3")) == ""
    # A follow-up task called "yes" is not a Yes for every question; "all yes" is.
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, {"task": "yes", "steps": opened}, "click", click("e4"))
    all_yes = opened + [asked(2, "The survey has 9 yes/no questions.", "all yes")]
    assert graph._made_up_value(ctx, {**base, "steps": all_yes}, "click", click("e4")) == ""


def test_a_form_task_ends_only_when_the_form_is_sent():
    """Production 8 Dec: name, email, birthday, job and years were asked and filled, Marital Status never; the agent
    finished with "(not chosen)", the form unsent. The follow-up opened it empty again and lost every answer."""
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSf9gIV4zbx/viewform"
    refs = {"e1": {"role": "input:text", "name": "Full Name", "value": "Saif"},
            "e2": {"role": "radio", "name": "Single", "group": "Marital Status", "checked": False},
            "e3": {"role": "radio", "name": "Married", "group": "Marital Status", "checked": False}}
    ctx = graph.Ctx(task_id="t-end", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="Form", text="General Information Form", captcha=False, refs=refs)
    state = {"task": form + " اريد اعبي الفورم", "steps": []}
    left = graph._form_left_unfinished(ctx, state)
    assert graph.FORM_LEFT in left and "Marital Status" in left
    refs["e2"]["checked"] = True
    assert "Click the form's Submit" in graph._form_left_unfinished(ctx, state)
    ctx.snap = Snapshot(url=form, title="Form", text="Your response has been recorded.", captcha=False, refs={})
    assert graph._form_left_unfinished(ctx, state) == ""
    assert graph._form_left_unfinished(ctx, {"task": form + " just fill it, don't submit", "steps": []}) == ""
    # The follow-up refills what the person said earlier in the chat (not "made up").
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False,
                        refs={"e1": {"role": "input:text", "name": "Full Name"}})
    follow = {"task": "ما عبيت الحالة الاجتماعية", "steps": [],
              "history": [{"request": form, "answer": "الاسم الكامل: سيف الدين جمال، البريد: saifjamal@gmail.com"}]}
    typed = type("A", (), {"ref": "e1", "text": "سيف الدين جمال"})()
    assert graph._made_up_value(ctx, {**follow, "task": form + " " + follow["task"]}, "type", typed) == ""


def test_a_choice_question_a_date_and_a_sent_form_do_not_loop():
    """Hosted 8 Dec: "What's your marital status? Choose: Single, Married, ..." was refused 15 times as "several
    questions"; "2004-2-21" was typed as keys into a date box; after the form was sent the agent clicked "Submit
    another response" and filled it all again, then ran out of steps."""
    from webagent.agent import graph
    from webagent.browser.session import Snapshot, date_for_input
    form = "https://docs.google.com/forms/d/e/1FAIpQLSf9gIV4zbx/viewform"
    refs = {"e1": {"role": "input:text", "name": "Full Name"}, "e2": {"role": "input:email", "name": "Email Address"}}
    for i, n in enumerate(["Single", "Married", "Divorced", "Widowed", "Prefer not to say"], start=3):
        refs[f"e{i}"] = {"role": "radio", "name": n, "group": "Marital Status", "checked": False}
    ctx = graph.Ctx(task_id="t-loop", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs=refs)
    steps = [{"n": 1, "tool": "go_to", "args": {"url": form}, "url": form, "result": "Opened"},
             {"n": 2, "tool": "ask_user", "result": "The person answered: saif"},
             {"n": 3, "tool": "type", "ok": True, "result": "Typed into e1."}]
    state = {"task": form, "steps": steps}
    q = "What's your marital status? Choose: Single, Married, Divorced, Widowed, Prefer not to say."
    assert graph._form_question(ctx, state, q) == ""
    assert graph._form_question(ctx, state, "ما هي الحالة الاجتماعية؟ (Single, Married, Divorced, Widowed)") == ""
    many = "Please give: Full Name, Email Address, marital status, job, years"
    assert graph.ONE_QUESTION in graph._form_question(ctx, state, many)
    loop = steps + [{"n": 4 + i, "tool": "ask_user", "result": "Refused: " + graph.ONE_QUESTION + " ..."} for i in range(2)]
    assert graph._form_question(ctx, {"task": form, "steps": loop}, many) == ""
    # Dates
    for said in ("2004-2-21", "21/2/2004", "02/21/2004", "٢١/٢/٢٠٠٤"):
        assert date_for_input(said) == "2004-02-21"
    assert date_for_input("next week") == "next week"
    # The form is sent: never send it again unless the person asked for that
    ctx.snap = Snapshot(url=form.replace("viewform", "formResponse"), title="Form", captcha=False,
                        text="تم تسجيل ردك.", refs={"e1": {"role": "link", "name": "إرسال رد آخر"}})
    assert "already sent" in graph._resend_form(ctx, {"task": form, "steps": steps}, "e1")
    assert graph._resend_form(ctx, {"task": form + " send it twice", "steps": steps}, "e1") == ""


def test_the_voice_and_the_chat_tell_one_story_in_one_language():
    """Hosted 8 Dec (voice): the call spoke Arabic and the story English; the talker passed its own question
    ("أرجوك اكتب اسمك الكامل") as the caller's answer, and "مع بيت اسمي" went into the Email box; the voice did not
    know what was typed in the chat; a sent form was judged "not supported" and filled again."""
    from webagent import voice, voice_call
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    # The talker's question is not an answer; a real answer is.
    q = "Sure! What's your full name?"
    assert voice_call._echoes_question("أرجوك اكتب اسمك الكامل", q)
    assert voice_call._echoes_question("what's your full name?", q)
    assert not voice_call._echoes_question("سيف جمال", q)
    assert not voice_call._echoes_question("saif@gmail.com", "Got it ✅ What's your email address?")
    # Answers typed or spoken, without the "understood" note
    steps = [{"tool": "ask_user", "args": {"question": "What's your full name?"},
              "result": "The person answered: سيف جمال\n(The voice assistant understood: Saif Jamal)"},
             {"tool": "type", "result": "Typed into e1."}]
    got = voice_call._answers_so_far(steps)
    assert len(got) == 1 and "سيف جمال" in got[0] and "understood" not in got[0]
    # The story speaks the call's language, not the request's
    task = {"request": "Fill out the form", "status": "running", "steps": [], "pending": None}
    assert voice.narrate(task, 0, "", None, None, language="ar") == ("", 0)   # nothing new: nothing said
    # The call follows the language the caller speaks
    import os
    os.environ.pop("T2V_STT__LIVE_LANGUAGE", None)
    assert voice_call.make_settings().stt.live_language in ("hinted", "detected")
    # An email box takes only an email
    ctx = graph.Ctx(task_id="t-mail", browser=None, llm=None)
    ctx.snap = Snapshot(url="https://docs.google.com/forms/d/e/x/viewform", title="F", text="", captcha=False,
                        refs={"e4": {"role": "input:text", "name": "Email Address"}, "e3": {"role": "input:text", "name": "Full Name"}})
    typing = lambda ref, text: type("A", (), {"ref": ref, "text": text})()
    assert "not an email" in graph._not_an_email(ctx, "type", typing("e4", "مع بيت اسمي"))
    assert "saifjamal@gmail.com" in graph._not_an_email(ctx, "type", typing("e4", "saif jamal at gmail dot com"))
    assert graph._not_an_email(ctx, "type", typing("e4", "saif@gmail.com")) == ""
    assert graph._not_an_email(ctx, "type", typing("e3", "سيف جمال")) == ""
    # A sent form passes the check without a second fill
    form = "https://docs.google.com/forms/d/e/1FAIpQLSf9/viewform"
    sent = {"task": form, "steps": [{"tool": "click", "ok": True, "result": "Now at https://docs.google.com/forms/d/e/"
                                     "1FAIpQLSf9/formResponse (you clicked e16 \"إرسال\")"}]}
    assert graph._form_was_sent(sent, "")
    assert graph._form_was_sent({"task": form, "steps": []}, "Your response has been recorded.")
    assert not graph._form_was_sent({"task": form, "steps": []}, "Full Name Email Address")


def test_an_answer_given_before_is_used_and_dates_in_any_order():
    """Hosted 8 Dec: "ارسلتلك ياه من قبل" (I sent it before) was typed into the Email box, and "2004/21/2" became
    month 21. The form questions were the same fixed line each time ("Got it ✅ What's your ...?")."""
    from webagent.agent import graph, prompts
    from webagent.browser.session import Snapshot, date_for_input
    assert date_for_input("2004/21/2") == "2004-02-21"
    ctx = graph.Ctx(task_id="t-before", browser=None, llm=None)
    ctx.snap = Snapshot(url="https://docs.google.com/forms/d/e/x/viewform", title="F", text="", captcha=False,
                        refs={"e4": {"role": "input:email", "name": "Email Address"}})
    state = {"task": "form", "steps": [{"n": 3, "tool": "ask_user", "args": {"question": "What's your email?"},
                                        "result": "The person answered: saif@t2.sa"}]}
    args = type("A", (), {"ref": "e4", "text": "ارسلتلك ياه من قبل"})()
    assert "saif@t2.sa" in graph._not_an_email(ctx, "type", args, state)
    assert "Got it ✅" not in prompts.SYSTEM if hasattr(prompts, "SYSTEM") else True


def test_an_answer_that_does_not_fit_is_asked_again_not_put_elsewhere():
    """Local 8 Dec: to the marital status question the person said "2004"; the agent was refused a second ask
    ("never ask again", "first fill the last answer") and typed 2004 as the years of experience."""
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSf9/viewform"
    refs = {"e6": {"role": "input:text", "name": "Job Title"},
            "e13": {"role": "input:text", "name": "Years of Professional Experience"}}
    for i, n in enumerate(["Single", "Married", "Divorced", "Widowed", "Prefer not to say"], start=7):
        refs[f"e{i}"] = {"role": "radio", "name": n, "group": "Marital Status", "checked": False}
    ctx = graph.Ctx(task_id="t-fit", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="F", text="", captcha=False, refs=refs)
    q = "ما هي الحالة الاجتماعية التي تريد اختيارها؟ الخيارات: Single, Married, Divorced, Widowed, Prefer not to say"
    steps = [{"n": 1, "tool": "go_to", "args": {"url": form}, "url": form, "result": "Opened"},
             {"n": 12, "tool": "ask_user", "args": {"question": "ما هو المسمى الوظيفي؟"}, "result": "The person answered: ai engineer"},
             {"n": 13, "tool": "type", "ok": True, "result": "Typed into e6."},
             {"n": 14, "tool": "ask_user", "args": {"question": q}, "result": "The person answered: 2004"}]
    state = {"task": form, "steps": steps}
    again = "عذرًا، 2004 يبدو سنة 🙂 قصدت حالتك الاجتماعية: Single, Married, Divorced, Widowed, Prefer not to say؟"
    assert graph._asked_before(state, q) is None          # one more ask is fine
    assert graph._form_question(ctx, state, again) == ""   # asking the same field again is not skipping it
    typed = type("A", (), {"ref": "e13", "text": "2004"})()
    assert "Marital Status".lower() in graph._wrong_field(ctx, state, "type", typed).lower()
    ok = type("A", (), {"ref": "e6", "text": "ai engineer"})()
    assert graph._wrong_field(ctx, {"task": form, "steps": steps[:3]}, "type", ok) == ""
    # A third time is refused: no loops
    loop = steps + [{"n": 15, "tool": "ask_user", "args": {"question": q}, "result": "The person answered: 2004"}]
    assert graph._asked_before({"task": form, "steps": loop}, q)


def test_the_same_field_with_a_new_ref_is_not_another_field():
    """Local 8 Dec: after "Single" was ticked the page added a "clear selection" button and the refs moved (Full Name
    e3 -> e17). Typing the name into e17 was refused as "another field", and the person was asked their name twice."""
    from types import SimpleNamespace as NS
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSf9/viewform"
    refs = {"e17": {"role": "input:text", "name": "Full Name", "value": "saif jamal"},
            "e4": {"role": "input:email", "name": "Email Address", "value": "saif@gmail.com"}}
    ctx = graph.Ctx(task_id="t-moved", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="F", text="", captcha=False, refs=refs)
    steps = [{"n": 5, "tool": "ask_user", "args": {"question": "ما هو الاسم الكامل؟"}, "result": "The person answered: saif jamal"},
             {"n": 7, "tool": "type", "ok": True, "args": {"ref": "e3", "text": "saif jamal"}, "result": "Typed into e3."}]
    state = {"task": form, "steps": steps}
    assert graph._made_up_value(ctx, state, "type", NS(ref="e17", text="saif jamal")) == ""
    assert "another field" in graph._made_up_value(ctx, state, "type", NS(ref="e4", text="saif jamal"))


def test_the_call_follows_the_chat_on_the_screen():
    """Local 8 Dec: the call started before the chat existed, so it never saw the form link pasted in the chat and
    kept asking "please paste the link"; each paste went to the agent as the answer to its name question."""
    from webagent import voice_call
    cid = "call-follow-test"
    assert voice_call.follow(cid, "u1", "conv-1", "task-1")
    assert voice_call.call_state(cid)["conv"] == "conv-1" and voice_call.call_state(cid)["task"] == "task-1"
    assert voice_call.follow(cid, "u1", "conv-2", None)          # another chat: its job is found again
    assert voice_call.call_state(cid)["conv"] == "conv-2" and voice_call.call_state(cid)["task"] is None
    assert not voice_call.follow(cid, "someone-else", "conv-3", None)   # never another person's call
    assert voice_call.call_state(cid)["conv"] == "conv-2"


def test_the_voice_passes_only_what_the_caller_said():
    """Local 8 Dec: the caller said "عبيه بالـ form" and the talker told the agent "سيف جمال" as the full name."""
    from webagent import voice_call
    name_q, mail_q = "Please provide your Full Name to complete the form:", "Please provide your Email Address:"
    marital = "ما هي الحالة الاجتماعية؟ الخيارات: Single, Married, Divorced, Widowed, Prefer not to say"
    assert not voice_call._from_caller("سيف جمال", "‫عبيه بالـ form.‬", name_q)
    assert voice_call._from_caller("سيف جمال", "اسمي سيف جمال", name_q)
    assert voice_call._from_caller("saf@gmail.com", "‫اكتب: saf@gmail.com.‬", mail_q)
    assert voice_call._from_caller("21/2/2004", "21/2/2004.", "ما هو تاريخ ميلادك؟")
    assert voice_call._from_caller("4", "أربعة.", "كم سنة خبرة؟")
    assert voice_call._from_caller("Single", "أعزب", marital)
    assert voice_call._from_caller("AI Engineer", "AI Engineer.", "ما هو المسمى الوظيفي؟")
    assert voice_call._from_caller("anything", "", name_q)   # nothing heard this turn: nothing to compare


def test_a_short_country_option_the_person_said_is_not_refused():
    """Local 9 Dec: the person answered "USA" for "Which country are/were you studying in?"; the option "USA" (3
    letters) was treated like a bare "yes", refused 14 times, and the job failed."""
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSd/viewform"
    q = "Which country are/were you studying in?"
    refs = {"e4": {"role": "radio", "name": "USA", "group": q}, "e5": {"role": "radio", "name": "UK", "group": q}}
    ctx = graph.Ctx(task_id="t-usa", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs=refs)
    click = lambda ref: type("A", (), {"ref": ref})()
    steps = [{"n": 1, "tool": "go_to", "args": {"url": form}, "url": form, "result": "Opened", "ok": True},
             {"n": 2, "tool": "ask_user", "args": {"question": q}, "result": "The person answered: USA", "ok": True}]
    state = {"task": "help me filling this form " + form, "steps": steps}
    assert graph._made_up_value(ctx, state, "click", click("e4")) == ""
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, state, "click", click("e5"))   # never said


def test_a_model_judges_which_option_a_misspelled_answer_means():
    """User 9 Dec ("not agentic"): "Bachlor", then "Bachelor's", was refused for "Bachelor's Degree" because the
    words differed. A model now reads the field, its options and the latest answer."""
    from types import SimpleNamespace
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSd/viewform"
    q = "What is/was the purpose of your travel? *"
    refs = {"e19": {"role": "radio", "name": "Bachelor's Degree", "group": q},
            "e20": {"role": "radio", "name": "Master's Degree", "group": q},
            "e30": {"role": "textbox", "name": "Your birthday"}}

    class Judge:
        def __init__(self, text):
            self.text, self.calls = text, 0

        def chat(self, messages, **kw):
            self.calls += 1
            assert kw["json_mode"] is True and "Bachlor" in messages[0]["content"] or "21 feb" in messages[0]["content"]
            return SimpleNamespace(text=self.text, tokens=10)
    click = lambda ref: type("A", (), {"ref": ref})()
    steps = [{"n": 1, "tool": "go_to", "args": {"url": form}, "url": form, "result": "Opened", "ok": True},
             {"n": 2, "tool": "ask_user", "args": {"question": "Purpose of travel?"},
              "result": "The person answered: Bachlor", "ok": True}]
    state = {"task": "fill this form " + form, "steps": steps}
    judge = Judge('{"option": "Bachelor\'s Degree"}')
    ctx = graph.Ctx(task_id="t-ba", browser=None, llm=judge)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs=refs)
    assert graph._made_up_value(ctx, state, "click", click("e19")) == ""
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, state, "click", click("e20"))   # not what was meant
    assert judge.calls == 1   # asked once per answer
    # Without a model the words alone decide, as before.
    ctx2 = graph.Ctx(task_id="t-ba2", browser=None, llm=None)
    ctx2.snap = ctx.snap
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx2, state, "click", click("e19"))
    # A typed value the agent cleaned up is still the person's.
    said = steps[:1] + [{"n": 2, "tool": "ask_user", "args": {"question": "Your birthday?"},
                         "result": "The person answered: 21 feb 2004", "ok": True}]
    ctx3 = graph.Ctx(task_id="t-ba3", browser=None, llm=Judge('{"same": true}'))
    ctx3.snap = ctx.snap
    typed = type("A", (), {"ref": "e30", "text": "21/02/2004", "submit": False})()
    assert graph._made_up_value(ctx3, {**state, "steps": said}, "type", typed) == ""


def test_a_long_form_gets_steps_for_each_answer():
    """Local 9 Dec: a 14-question form ran out of its 40 steps at question 12 and failed."""
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSd/viewform"
    ctx = graph.Ctx(task_id="t-long", browser=None, llm=None, max_steps=40)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs={})
    asked = [{"n": i, "tool": "ask_user", "args": {"question": f"Question {i}?"},
              "result": "The person answered: yes", "ok": True} for i in range(1, 13)]
    assert graph._step_limit(ctx, {"task": "fill " + form, "steps": asked}) == 40 + 2 * 12
    refused = [{"n": 1, "tool": "ask_user", "args": {}, "result": "Refused: x", "ok": False}] * 30
    assert graph._step_limit(ctx, {"task": "fill " + form, "steps": refused}) == 40   # loops add nothing
    many = asked * 10
    assert graph._step_limit(ctx, {"task": "fill " + form, "steps": many}) == 40 + graph.FORM_EXTRA_MAX
    ctx.snap = Snapshot(url="https://example.com", title="x", text="", captcha=False, refs={})
    assert graph._step_limit(ctx, {"task": "weather in Riyadh", "steps": asked}) == 40   # not a form


def test_a_yes_goes_to_the_question_it_answered_not_only_the_latest():
    """Local 9 Dec: "yes" to "Did you feel supported by the university?", then "no" to the stress question; "Yes"
    for the support question was refused because only the latest answer ("no") counted."""
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSd/viewform"
    sup = "Did you feel supported by the university (orientation, mentoring, help desks)? *"
    stress = "Did you experience stress, anxiety, or homesickness after moving abroad? *"
    refs = {"e6": {"role": "radio", "name": "Yes", "group": sup}, "e7": {"role": "radio", "name": "No", "group": sup},
            "e9": {"role": "radio", "name": "Yes", "group": stress}, "e10": {"role": "radio", "name": "No", "group": stress}}
    ctx = graph.Ctx(task_id="t-yes", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs=refs)
    click = lambda ref: type("A", (), {"ref": ref})()
    steps = [{"n": 1, "tool": "go_to", "args": {"url": form}, "url": form, "result": "Opened", "ok": True},
             {"n": 2, "tool": "ask_user", "args": {"question": "Did you feel supported by the university (orientation, "
              "mentoring, help desks)? Please answer Yes, No, or somewhat."}, "result": "The person answered: yes", "ok": True},
             {"n": 3, "tool": "ask_user", "args": {"question": "Did you experience stress, anxiety, or homesickness after "
              "moving abroad? Please answer Yes, No, or sometimes."}, "result": "The person answered: no", "ok": True}]
    state = {"task": "fill " + form, "steps": steps}
    assert graph._made_up_value(ctx, state, "click", click("e6")) == ""      # Yes for support
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, state, "click", click("e7"))   # not No
    assert graph._made_up_value(ctx, state, "click", click("e10")) == ""     # No for stress
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, state, "click", click("e9"))
    # The support Yes already ticked: its answer is used up for that field only.
    ticked = steps + [{"n": 4, "tool": "click", "args": {"ref": "e6"}, "ok": True,
                       "result": f'e6 "Yes" in "{sup}" is now checked.'}]
    assert graph._made_up_value(ctx, {**state, "steps": ticked}, "click", click("e10")) == ""


def test_a_vague_answer_can_be_asked_about_and_the_clear_one_wins():
    """Local 9 Dec: "good" to "How comfortable were you with the language?" (no such option). The fill was refused
    and the follow-up question was refused too ("good" read as a yes); then "somewhat" was answered, but the first
    answer kept winning and "Somewhat Comfortable" was refused 7 times until the steps ran out."""
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSd/viewform"
    g = "How comfortable were you with the language of the country? *"
    refs = {"e14": {"role": "radio", "name": "Very Comfortable", "group": g},
            "e15": {"role": "radio", "name": "Somewhat Comfortable", "group": g},
            "e16": {"role": "radio", "name": "Not Comfortable", "group": g}}
    ctx = graph.Ctx(task_id="t-good", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs=refs)
    click = lambda ref: type("A", (), {"ref": ref})()
    q1 = "How comfortable were you with the language of the country? (Options: Very Comfortable, Somewhat Comfortable, Not Comfortable)"
    steps = [{"n": 1, "tool": "go_to", "args": {"url": form}, "url": form, "result": "Opened", "ok": True},
             {"n": 2, "tool": "ask_user", "args": {"question": q1}, "result": "The person answered: good", "ok": True}]
    state = {"task": "fill " + form, "steps": steps}
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, state, "click", click("e14"))   # "good" is not clear
    refused = steps + [{"n": 3, "tool": "click", "args": {"ref": "e14"}, "ok": False,
                        "result": "Refused: " + graph.MADE_UP_VALUE + ': "Very Comfortable"'}]
    follow = 'You said "good" about the language. Which fits best: Very Comfortable, Somewhat Comfortable or Not Comfortable?'
    assert graph._asked_before({**state, "steps": refused}, follow, ctx.snap) is None   # may ask once more
    answered = refused + [{"n": 4, "tool": "ask_user", "args": {"question": follow},
                           "result": "The person answered: somewhat", "ok": True}]
    assert graph._made_up_value(ctx, {**state, "steps": answered}, "click", click("e15")) == ""
    assert graph.MADE_UP_VALUE in graph._made_up_value(ctx, {**state, "steps": answered}, "click", click("e14"))


def test_a_filled_required_field_is_not_asked_again_and_yes_no_questions_are_kept_apart():
    """Local 9 Dec: (1) "What is your nationality? *" (required, with a star) was asked again at the end of the form,
    because the star hid the field from the guard; (2) "yez" then "yes" to the university support question was never
    ticked: the next yes/no question looked like the same field because both had "Yes, No" in them."""
    from webagent.agent import graph
    from webagent.browser.session import Snapshot
    form = "https://docs.google.com/forms/d/e/1FAIpQLSd/viewform"
    sup = "Did you feel supported by the university (orientation, mentoring, help desks)? *"
    stress = "Did you experience stress, anxiety, or homesickness after moving abroad? *"
    refs = {"e3": {"role": "input:text", "name": "What is your nationality? *", "value": "Jordanian"},
            "e6": {"role": "radio", "name": "Yes", "group": sup}, "e7": {"role": "radio", "name": "No", "group": sup},
            "e9": {"role": "radio", "name": "Yes", "group": stress}, "e10": {"role": "radio", "name": "No", "group": stress}}
    ctx = graph.Ctx(task_id="t-nat", browser=None, llm=None)
    ctx.snap = Snapshot(url=form, title="Form", text="", captcha=False, refs=refs)
    assert "already holds" in graph._asks_filled_field(ctx, "What is your nationality? (Please type your answer)")
    steps = [{"n": 1, "tool": "go_to", "args": {"url": form}, "url": form, "result": "Opened", "ok": True},
             {"n": 2, "tool": "ask_user", "args": {"question": "Did you feel supported by the university (orientation, "
              "mentoring, help desks)? Please answer Yes, No, or somewhat."}, "result": "The person answered: yes", "ok": True}]
    nxt = "Did you experience stress, anxiety, or homesickness after moving abroad? Please answer Yes, No, or sometimes."
    assert "First put the person's last answer" in graph._form_question(ctx, {"task": "fill " + form, "steps": steps + [{"n": 3, "tool": "go_to", "url": form, "ok": True}]}, nxt)



def test_a_stuck_job_says_what_blocked_it():
    """User 9 Dec (hosted): "The agent got stuck and stopped after several new plans" with no reason."""
    from webagent.agent import graph
    state = {"task": "fill the form", "steps": [
        {"n": 28, "tool": "click", "args": {"ref": "e3"}, "ok": False,
         "result": 'Refused: The person never gave this value: "I confirm" for "consent to participate". Never invent.'},
        {"n": 29, "tool": "reflect", "result": "New plan", "ok": True}]}
    text = graph._give_up_text(state)
    assert text.startswith(graph.GIVE_UP) and "step 28, click" in text and "consent to participate" in text


def test_the_task_language_is_decided_in_code_not_by_a_language_named_in_it():
    # hosted 12 Dec: "someone who speaks Arabic" gave an Arabic plan for an English task
    from webagent.agent import graph as G
    en = G._plan_prompt({"task": "Start a conversation with someone who speaks Arabic"})
    assert "written in English" in en and "not the language to write in" in en
    ar = G._plan_prompt({"task": "ابدأ محادثة مع شخص يتكلم الإنجليزية"})
    assert "written in Arabic" in ar


def test_the_voice_does_not_read_date_patterns_aloud():
    # hosted 12 Dec: "(YYYY-MM-DD)" was read letter by letter
    from webagent import voice
    assert voice.speakable("Please provide your Date of Birth (YYYY-MM-DD):") == "Please provide your Date of Birth:"
    assert voice.speakable("Date of Birth mm/dd/yyyy") == "Date of Birth"
    assert voice.speakable("Best time to call (HH:MM)") == "Best time to call"
    assert voice.speakable("Born on 2001-05-12, my dad said") == "Born on 2001-05-12, my dad said"


def test_amman_is_put_right_only_for_a_place_question():
    # hosted 12 Dec: "Amman, Jordan" was heard as "a man of Jordan"
    from webagent import voice, voice_call
    assert voice.fix_place_names("a man of Jordan", "Which city do you live in?") == "Amman Jordan"
    assert voice.fix_place_names("I live in a man", "What is your address?") == "I live in Amman"
    assert voice.fix_place_names("a man", "What is your gender?") == "a man"
    assert "Amman" in voice_call.VOCABULARY and "عمّان" in voice_call.VOCABULARY


def test_a_rejection_note_that_asks_for_a_change_is_not_a_plain_no():
    from webagent.agent.graph import is_change_request
    for note in ("write عمان as amman", "no, write it as amman", "use my work email instead", "اكتبها بالانجليزي"):
        assert is_change_request(note), note
    for note in ("", "no", "No.", "don't", "no thanks", "لا", "بلاش", "stop", "too expensive", "wait, not this one", "No decision was made in time.",
                 "This is a scheduled run and nobody is here to approve.", "Approved in the chat: yes"):
        assert not is_change_request(note), note


def test_clicking_a_link_that_already_downloaded_its_file_is_refused():
    """Hosted 15 Dec (arXiv): the PDF link was clicked 5 times, 5 copies of one file, and the task ran out of steps."""
    from webagent.agent.graph import _repeat_reason
    url = "https://arxiv.org/abs/2607.17331"
    got = _step("click", {"ref": "e6"}, "Downloaded the file 2607.17331v1.pdf (6.7 MB). Read it with read_file.", url)
    why = _repeat_reason({"steps": [got]}, "click", {"ref": "e6", "why": "open the PDF"}, url)
    assert why and 'read_file file="2607.17331v1.pdf"' in why and "page=N" in why
    assert _repeat_reason({"steps": [got]}, "click", {"ref": "e7"}, url) is None


def test_notes_said_twice_are_listed_once_keeping_the_longer():
    from webagent.agent.graph import distinct_notes
    src = "https://arxiv.org/abs/2607.17331"
    notes = [{"fact": "The paper Agentic ERP presents a reference architecture.", "source": src},
             {"fact": "The paper Agentic ERP presents a reference architecture and includes a diagram.", "source": src},
             {"fact": "The paper Agentic ERP presents a reference architecture.", "source": "https://other.test"}]
    out = distinct_notes(notes)
    assert len(out) == 2 and out[0]["fact"].endswith("includes a diagram.") and out[1]["source"] == "https://other.test"


def test_a_task_stopped_by_the_step_limit_with_real_findings_is_partly_done():
    """Hosted 15 Dec: 41 steps, a real arXiv paper found and noted, and the badge said Failed."""
    from webagent.runner import stopped_with_findings
    src = "https://arxiv.org/abs/2607.17331"
    answer = ("Stopped after 40 steps without finishing. What was found so far: The paper \"Agentic ERP: Multi-Agent "
              f"LLM Architecture\" (arXiv:2607.17331, 19 Jul 2026) presents a reference architecture ({src})")
    got = stopped_with_findings("Find a recent paper with an architecture diagram of agentic RPA", answer,
                                [{"fact": "Agentic ERP ...", "source": src}])
    assert got and got["sources"] == [src] and got["reason"]
    assert stopped_with_findings("x", "Stopped after 40 steps without finishing. ", []) is None
    assert stopped_with_findings("x", "Sorry, the site blocked the browser.", []) is None
    gave_up = ("I found recent papers on agentic RPA such as 'InfraMind' (arXiv:2509.13704), but I could not open a PDF "
               "to show the diagram.")
    assert stopped_with_findings("Find a paper with an RPA diagram and show it", gave_up, []) is None   # no model

    class Judge:   # the model reads it as partly done
        def chat(self, *a, **k):
            return type("R", (), {"text": '{"outcome": "partial", "reason": "The diagram is not shown."}'})()
    got = stopped_with_findings("Find a paper with an RPA diagram and show it", gave_up, [], Judge())
    assert got and got["reason"] == "The diagram is not shown."


def test_the_handover_keeps_the_persons_answers_and_a_long_chat_keeps_its_older_part():
    """User 16 Dec: no context management. A finished form keeps the answers given; a stopped task also its plan,
    notes and page; the older part of a long chat is kept as one short line each, not dropped."""
    from webagent import runner
    conv = uuid.uuid4().hex[:12]
    olds = []
    for i in range(7):
        o = db.create_task(f"old question number {i}", conv, None)
        db.update_task(o["id"], status="done", answer=f"answer {i}")
        olds.append(o)
    form = db.create_task("Fill the form https://forms.gle/x", conv, None)
    db.add_step(form["id"], "act", "ask_user", {"question": "What is your full name?"},
                result="The person answered: Saif Jamal (The voice assistant understood: saif jamal)", url=None)
    db.add_step(form["id"], "person", "person", {}, result="write Amman in English", url=None)
    db.add_step(form["id"], "act", "type", {"text": "Saif"}, result="Typed", url="https://docs.google.com/forms/x")
    db.update_task(form["id"], status="cancelled", answer="Cancelled by the person.")
    runner.save_handover(form["id"], {"plan": ["Open the form", "Fill it", "Send it"],
                                      "notes": [{"fact": "The form has 6 questions", "source": "the form"}]})
    h = db.get_task(form["id"])["handover"]
    assert h["answers"] == ["What is your full name? -> Saif Jamal"] and h["said"] == ["write Amman in English"]
    assert h["page"] == "https://docs.google.com/forms/x" and h["steps"] == 2   # the question and the typing

    nxt = db.create_task("continue", conv, None)
    turns = runner.earlier_turns(conv, nxt["id"])
    assert turns[0]["request"].startswith("(older messages") and "old question number 0" in turns[0]["answer"]
    assert len(turns) == 6 and turns[-1]["request"].startswith("Fill the form")
    work = turns[-1]["work"]
    assert "Saif Jamal" in work and "write Amman in English" in work and "Open the form / Fill it" in work
    assert "empty on the page now gets this answer typed again" in work   # a new browser: fill it again, never ask
    assert "The form has 6 questions" in work and "docs.google.com/forms/x" in work
    # a finished task's answer already holds its facts: only the person's answers are added
    db.update_task(form["id"], status="done", answer="Sent.")
    work = runner.earlier_turns(conv, nxt["id"])[-1]["work"]
    assert "Saif Jamal" in work and "its plan was" not in work
