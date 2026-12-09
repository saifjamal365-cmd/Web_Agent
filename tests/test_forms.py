"""The form as questions, and the answer tool (user 9 Dec: agentic form filling, not word-matching rules)."""
from webagent.agent import forms
from webagent.browser.session import Snapshot

COUNTRY = "Which country are/were you studying in? *"
PURPOSE = "What is/was the purpose of your travel? *"
CAUSE = "If yes, what was the main cause of your stress? (you can choose more than one) *"


def page(checked=(), other=""):
    refs = {"e1": {"role": "input:text", "name": "What is your nationality? *", "value": "Jordanian", "y": 100}}
    y = 200
    for i, c in enumerate(["USA", "CANADA", "UK", "رد آخر:"]):
        refs[f"c{i}"] = {"role": "radio", "name": c, "group": COUNTRY, "checked": c in checked, "y": y + i}
    refs["c9"] = {"role": "input:text", "name": "رد آخر", "in_group": COUNTRY, "value": other, "y": y + 5}
    for i, c in enumerate(["Bachelor's Degree", "Master's Degree", "Language Course"]):
        refs[f"p{i}"] = {"role": "radio", "name": c, "group": PURPOSE, "checked": c in checked, "y": 300 + i}
    for i, c in enumerate(["Cultural differences", "Loneliness", "Language barrier"]):
        refs[f"s{i}"] = {"role": "checkbox", "name": c, "group": CAUSE, "checked": c in checked, "y": 400 + i}
    return Snapshot(url="https://docs.google.com/forms/d/e/x/viewform", title="Form", text="", captcha=False, refs=refs)


class FakeBrowser:
    def __init__(self):
        self.checked, self.other, self.done = set(), "", []

    def snapshot(self):
        return page(self.checked, self.other)

    def click(self, ref):
        el = page().refs[ref]
        self.done.append(("click", ref))
        if el["role"] == "radio":
            group = [e["name"] for e in page().refs.values() if e.get("group") == el["group"]]
            self.checked -= set(group)
            self.checked.add(el["name"])
        else:
            self.checked ^= {el["name"]}
        return "clicked"

    def fill_form(self, fields):
        for f in fields:
            self.done.append(("fill", f["ref"], f["value"]))
            if f["ref"] == "c9":
                self.other = f["value"]
        return "filled"


def test_the_form_is_shown_as_questions_with_the_other_box_inside_its_question():
    qs = forms.questions(page({"CANADA"}))
    assert [q["q"] for q in qs] == ["What is your nationality? *", COUNTRY, PURPOSE, CAUSE]
    country = qs[1]
    assert country["kind"] == "one" and country["answer"] == ["CANADA"] and country["other_ref"] == "c9"
    text = forms.render(qs)
    # Local 9 Dec: "رد آخر" (the Other box) looked like a required question and was asked about three times.
    assert "2. " + COUNTRY in text and "= CANADA" in text and "Other: <their words>" in text
    assert "1. What is your nationality? * [text] = Jordanian" in text
    assert "رد آخر" not in text   # shown as "Other: <their words>" in question 2, never as its own question


def test_the_answer_tool_ticks_what_the_model_says_the_person_meant():
    b = FakeBrowser()
    out = forms.answer(b, "3", "Master's Degree")
    assert "It now holds: Master's Degree" in out
    # several choices: the model gives the options it understood from "first and second option"
    out = forms.answer(b, CAUSE, "Cultural differences; Loneliness")
    assert "It now holds: Cultural differences; Loneliness" in out
    out = forms.answer(b, "4", "Loneliness")        # a change: the other one is unticked
    assert "It now holds: Loneliness" in out
    assert "It now holds: (empty)" in forms.answer(b, "4", "none")


def test_an_answer_that_is_not_an_option_comes_back_to_the_model_with_the_options():
    b = FakeBrowser()
    out = forms.answer(b, "3", "master")
    assert "is not an option" in out and "Master's Degree" in out and b.done == []


def test_other_writes_in_the_other_box_and_keeps_the_question_answered():
    b = FakeBrowser()
    out = forms.answer(b, "2", "Other: Jordan")
    assert ("fill", "c9", "Jordan") in b.done and "It now holds: Other: Jordan" in out


def test_a_question_is_found_by_its_number_or_words():
    qs = forms.questions(page())
    assert forms.find(qs, "2")["q"] == COUNTRY
    assert forms.find(qs, "purpose of your travel")["q"] == PURPOSE
    assert forms.find(qs, "What's your favourite colour?") is None


def test_an_answer_already_given_shows_in_the_form_list_so_it_is_not_asked_again():
    """Local 9 Dec (job 4c5ce7707a0b): the agent asked 5 questions before ticking any; the list still showed them
    empty, so it asked "Did you feel supported…" and the stress question again (3 times)."""
    qs = forms.questions(page({"CANADA"}))
    said = [("Which country are/were you studying in? (Choose one from the list: USA, CANDA, UK)", "USA"),
            ("What is/was the purpose of your travel? (Choose one: Bachelor's Degree, Master's Degree)", "Master")]
    text = forms.render(qs, said)
    assert 'the person already answered "Master": put it in now, do not ask again' in text
    assert "= CANADA" in text   # a question that holds an answer shows what it holds


def test_the_other_box_is_not_an_empty_required_field():
    """Local 9 Dec: before sending, the agent was told "رد آخر" (the Other box) was an empty required field."""
    from webagent.agent import graph
    snap = page({"CANADA", "Master's Degree", "Loneliness"})
    assert "رد آخر" not in " ".join(graph._empty_fields(snap))
    assert not any(s["field"] == "رد آخر" for s in graph.form_slots(snap))


def test_the_answer_tool_is_offered_on_a_form_page():
    from webagent.agent import tools as T
    assert "forms" in T.page_groups(page())
    assert "answer" in T.available(groups=T.page_groups(page()))


def test_a_long_text_box_named_your_answer_takes_its_question_title():
    """Local 9 Dec: a long-text question showed as "إجابتك" (Your answer), and the agent asked about that word."""
    e = {"role": "textarea", "name": "إجابتك", "in_item": "What challenges do you expect in adopting AI technology?", "y": 900}
    snap = Snapshot(url="https://docs.google.com/forms/d/e/x/viewform", title="Form", text="", captcha=False,
                    refs={**page().refs, "t1": e})
    qs = forms.questions(snap)
    assert qs[-1]["q"] == "What challenges do you expect in adopting AI technology?" and qs[-1]["kind"] == "long text"
    assert forms.label_of(e) == e["in_item"]


def test_a_task_with_a_part_filled_form_keeps_its_browser_while_it_waits():
    """Local 9 Dec (job 76fc42b51b06): each answer that took over 30 s parked the task; the form reopened EMPTY."""
    from webagent import runner

    class Ctx:
        def __init__(self, snap):
            self.browser = type("B", (), {"snapshot": lambda _self: snap})()
    assert runner._filling(Ctx(page({"CANADA"}))) is True   # a Google Forms address
    empty = page()
    empty.refs["e1"]["value"] = ""
    assert runner._filling(Ctx(empty)) is False      # nothing filled yet: parking loses nothing


def test_an_option_with_commas_inside_is_not_cut():
    """Local 9 Dec (job 9bc5f2f14dad): "Networking Hardware (e.g., routers, switches)" was cut at its commas and
    refused twice, so the agent stopped using the answer tool and hunted refs for 17 steps."""
    q = "What types of equipment are most prone to unexpected failure? *"
    opts = ["Networking Hardware (e.g., routers, switches)", "Servers and Data Storage", "Power Supply Systems"]
    refs = {f"o{i}": {"role": "checkbox", "name": o, "group": q, "checked": False, "y": i} for i, o in enumerate(opts)}
    refs["x"] = {"role": "input:text", "name": "Other question *", "value": "", "y": 10}
    snap = Snapshot(url="https://docs.google.com/forms/d/e/x/viewform", title="Form", text="", captcha=False, refs=refs)
    clicked = []

    class B:
        def snapshot(self):
            return snap
        def click(self, ref):
            clicked.append(ref); snap.refs[ref]["checked"] = not snap.refs[ref]["checked"]; return "ok"
    for value in ("Networking Hardware (e.g., routers, switches)", "Networking Hardware (e.g.; routers; switches)",
                  "Networking Hardware (e.g., routers, switches); Servers and Data Storage"):
        for r in refs:
            refs[r]["checked"] = False if r != "x" else None
        out = forms.answer(B(), q, value)
        assert "not an option" not in out and "Networking Hardware" in out.split("It now holds:")[1], (value, out)
    assert "Servers and Data Storage" in out.split("It now holds:")[1]
    assert 'routers only" is not an option' in forms.answer(B(), q, "Routers only").lower()


def test_a_long_form_gets_steps_for_its_size():
    from webagent.agent import graph
    ctx = graph.Ctx(task_id="t-size", browser=None, llm=None)
    ctx.snap = page()
    state = {"task": "fill https://docs.google.com/forms/d/e/x/viewform", "steps": []}
    assert graph._step_limit(ctx, state) >= ctx.max_steps + 3 * len(forms.questions(ctx.snap))


def test_a_shop_or_wiki_page_with_filters_is_not_a_form():
    """Local 9 Dec: Amazon's price filters and Wikipedia's map buttons were taken as a form, so the form list and the
    form rules changed how a shopping task was handled (a regression of PR #27)."""
    refs = {"e1": {"role": "input:range", "name": "Minimum price", "y": 1},
            "e2": {"role": "input:range", "name": "Maximum price", "y": 2},
            "e3": {"role": "checkbox", "name": "Apple", "group": "Brand", "checked": False, "y": 3}}
    shop = Snapshot(url="https://www.amazon.com/s?k=iPhone+15", title="Amazon", text="", captcha=False, refs=refs)
    qs = forms.questions(shop)
    assert not forms.is_form(qs, shop.url, "open amazon and give me iphone 15 with good price with their link")
    assert forms.is_form(qs, shop.url, "fill the sign up form on this page")
    assert forms.is_form(forms.questions(page()), "https://docs.google.com/forms/d/e/x/viewform", "")
