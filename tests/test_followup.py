"""Fix 1 (user 16 Dec): code decides whether a message is for the running job or a new job, the same way for the
chat box and the voice call. A change keeps the job's plan and browser; only a clearly new job replaces it; when it
is not clear the person is asked and nothing is stopped."""
import pytest
from fastapi.testclient import TestClient

from webagent import followup
from webagent.api import main
from webagent.store import db

FORM = "Fill the form https://forms.gle/abc123 with my details"
WEATHER = "حالة الطقس في الرياض الحين"
SHOP = "open amazon.sa and find iPhone 15 prices"


@pytest.mark.parametrize("running, text, kind", [
    # words for the running job: it keeps its plan and its browser
    (FORM, "write عمان as amman", "change"),
    (FORM, "اكتب عمان بالانجليزي", "change"),
    (FORM, "my name is Saif Jamal Alrashadeh", "change"),
    (FORM, "اسمي سيف جمال الرشادة", "change"),
    (FORM, "saif@gmail.com", "change"),                 # an email is a detail, not another site
    (FORM, "go back to the previous page", "change"),
    (WEATHER, "طيب، وجدة؟", "change"),
    (WEATHER, "and Jeddah?", "change"),
    (WEATHER, "حالة الطقس في جدة الحين", "change"),     # shares its words with the running job
    (SHOP, "the cheaper one", "change"),
    (SHOP, "use noon.com instead", "change"),
    (SHOP, "show me more details about the second one", "change"),
    # clearly a new job
    (SHOP, "open noon.com and find a Samsung TV", "new"),
    (WEATHER, "كم عدد سكان مدينة الدمام", "new"),
    (WEATHER, "وزارة الصحة السعودية مواعيد الدوام", "new"),   # "و" inside a word is not "and"
    (WEATHER, "new task: translate hello to French", "new"),
    (WEATHER, "مهمة جديدة: ابحث عن سعر الذهب", "new"),
    ("", "find the weather", "new"),                       # nothing runs
    # not clear: ask, stop nothing
    (FORM, "find the cheapest flight from Riyadh to Dubai next week", "unclear"),
    (FORM, "what is the weather in Riyadh now please", "unclear"),
    (FORM, "سعر الذهب اليوم", "unclear"),
    (FORM, "   ", "unclear"),
])
def test_change_or_new_job_is_decided_in_code(running, text, kind):
    assert followup.classify(text, running) == kind


def test_the_question_names_the_running_job_in_the_persons_language():
    assert "add this to it" in followup.ask_text(False, SHOP).lower()
    assert "مهمة جديدة" in followup.ask_text(True, WEATHER)


# ---------------------------------------------------------------- the chat box

@pytest.fixture()
def client(monkeypatch):
    sent = []
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: sent.append(task_id))
    with TestClient(main.app) as c:
        c.sent = sent
        yield c


def _running(client, request):
    t = client.post("/api/tasks", json={"request": request}).json()
    db.update_task(t["id"], status="running")
    return t


def test_a_change_typed_while_the_job_runs_goes_to_it_and_starts_nothing(client):
    t = _running(client, FORM)
    n = len(client.sent)
    r = client.post("/api/chat/send", json={"text": "write عمان as amman", "conversation_id": t["conversation_id"]})
    assert r.status_code == 200 and r.json()["as"] == "instruction" and r.json()["task"]["id"] == t["id"]
    assert len(client.sent) == n                                   # no new task, no new browser
    assert db.take_instructions(t["id"]) == ["write عمان as amman"]
    assert not db.cancel_requested(t["id"])
    assert len(db.list_tasks(t["conversation_id"])) == 1


def test_an_unclear_message_asks_first_and_the_choice_decides(client):
    t = _running(client, FORM)
    conv = t["conversation_id"]
    text = "what is the weather in Riyadh now please"
    r = client.post("/api/chat/send", json={"text": text, "conversation_id": conv}).json()
    assert r["as"] == "ask" and "Add this to it" in r["question"]
    assert len(db.list_tasks(conv)) == 1 and not db.has_instructions(t["id"]) and not db.cancel_requested(t["id"])
    # "Add to it"
    r = client.post("/api/chat/send", json={"text": text, "conversation_id": conv, "choice": "add"}).json()
    # it goes to the job as a second part of it, never as a new task that replaces the first (user 16 Dec)
    assert r["as"] == "instruction" and db.take_instructions(t["id"]) == [followup.ADD_PREFIX + text]
    # "New job": the running one stops, a new one starts in the same chat
    r = client.post("/api/chat/send", json={"text": text, "conversation_id": conv, "choice": "new"}).json()
    assert r["as"] == "task" and r["task"]["id"] != t["id"] and r["task"]["conversation_id"] == conv
    assert db.cancel_requested(t["id"])


def test_a_clearly_new_job_starts_beside_the_running_one(client):
    t = _running(client, SHOP)
    r = client.post("/api/chat/send", json={"text": "open noon.com and find a Samsung TV",
                                            "conversation_id": t["conversation_id"]}).json()
    assert r["as"] == "task" and r["task"]["id"] != t["id"]
    assert not db.cancel_requested(t["id"])                        # typed jobs may run side by side, as before


def test_with_nothing_running_a_message_is_a_new_task(client):
    r = client.post("/api/chat/send", json={"text": "find the weather in Riyadh"})
    assert r.status_code == 200 and r.json()["as"] == "task" and r.json()["task"]["status"] == "queued"
    assert client.post("/api/chat/send", json={"text": "ok"}).status_code == 422   # too short for a task


def test_hi_can_be_sent_and_never_goes_into_a_running_job(client):
    """User 16 Dec: "I can't send hi". A greeting is a quick friendly reply of its own, also while a job runs."""
    r = client.post("/api/chat/send", json={"text": "hi"})
    assert r.status_code == 200 and r.json()["as"] == "task" and r.json()["task"]["request"] == "hi"
    t = _running(client, FORM)
    r = client.post("/api/chat/send", json={"text": "مرحبا", "conversation_id": t["conversation_id"]}).json()
    assert r["as"] == "task" and r["task"]["id"] != t["id"] and not db.has_instructions(t["id"])
    # the next words are for the real job, not for the greeting still in the queue (live 16 Dec)
    r = client.post("/api/chat/send", json={"text": "write عمان as amman", "conversation_id": t["conversation_id"]}).json()
    assert r["as"] == "instruction" and r["task"]["id"] == t["id"]
    html = client.get("/").text
    assert "request.length < 3" not in html


def test_and_jeddah_typed_in_arabic_is_not_the_city_oujda(client):
    """User 16 Dec: "طيب، وجدة؟" typed while the Riyadh job ran; the agent opened the city Oujda."""
    t = _running(client, "Open en.wikipedia.org/wiki/Riyadh and tell me the population of Riyadh")
    r = client.post("/api/chat/send", json={"text": "طيب، وجدة؟", "conversation_id": t["conversation_id"]}).json()
    assert r["as"] == "instruction"
    said = db.take_instructions(t["id"])[0]
    assert said.startswith("طيب، وجدة؟") and 'so it is "جدة"' in said
    assert followup.and_hint("وزارة الصحة السعودية مواعيد الدوام") == ""   # a long request: no hint


def test_a_finished_job_does_not_take_new_words(client):
    t = client.post("/api/tasks", json={"request": FORM}).json()
    db.update_task(t["id"], status="done")
    r = client.post("/api/chat/send", json={"text": "write عمان as amman", "conversation_id": t["conversation_id"]})
    assert r.json()["as"] == "task" and r.json()["task"]["id"] != t["id"]


def test_the_dashboard_sends_through_the_deciding_route_and_shows_the_question(client):
    html = client.get("/").text
    assert 'api("api/chat/send"' in html and 'id="followask"' in html
    assert 'data-c="add"' in html and 'data-c="new"' in html


def test_an_added_part_is_a_second_part_for_the_check_and_the_reflection():
    """User 16 Dec: "Add to it" put the gold price into the Jeddah job; the check then said the answer gave Jeddah
    "instead of the gold price, which is the current request", and the reflection called the search unrelated."""
    from webagent.agent import graph, prompts
    state = {"task": "Open en.wikipedia.org/wiki/Jeddah and tell me its population",
             "told": [{"n": 2, "text": followup.as_addition("what is the gold price today")}]}
    task = graph._task_with_changes(state)
    assert "Jeddah" in task and "ALSO DO (as well as the task, not instead of it): what is the gold price" in task
    assert "must cover the task AND that part" in task
    assert 'Words that start with "ALSO DO" add a part' in prompts.CHECK and "never \"instead of\"" in prompts.CHECK
    assert followup.as_addition(followup.as_addition("x")) == followup.ADD_PREFIX + "x"   # never marked twice
    import inspect
    assert "_task_with_changes(state)" in inspect.getsource(graph.reflect)   # the reflection sees the person's words


def test_the_last_check_knows_what_they_changed_meanwhile():
    """Live 17 Dec: the cheapest book "only with at least four stars" was found, then called partly done for an
    "unnecessary rating filter": the check had only the first words."""
    from webagent.runner import TAKEOVER_NOTE, said_meanwhile
    asked = said_meanwhile(["Only with four stars.\n(The voice assistant understood: At least four stars)",
                            followup.as_addition("the gold price too"), TAKEOVER_NOTE])
    assert "Also asked during the task: the gold price too" in asked
    assert asked.endswith("(this changes what was asked; the newest wins): Only with four stars.")
    assert said_meanwhile([]) == said_meanwhile([TAKEOVER_NOTE]) == ""


def test_the_steps_show_the_persons_own_words_without_the_mark():
    """User 16 Dec: the chat showed "ALSO DO (as well as the task, not instead of it): ..." as their message."""
    assert followup.plain(followup.as_addition("translate hello to French")) == "translate hello to French"
    assert followup.plain("go back") == "go back"
    assert followup.plain("طيب، وجدة؟" + followup.and_hint("طيب، وجدة؟")) == "طيب، وجدة؟"   # the hint is for the agent only
    import inspect
    from webagent.agent import graph
    assert '"result": plain(t)' in inspect.getsource(graph._take_words)


def test_a_refused_short_message_shows_in_the_page_not_a_popup(client):
    """User 16 Dec: "ok" opened a browser pop-up "Could not start the task"."""
    html = client.get("/").text
    assert "function chatNote" in html and 'alert("Could not start the task' not in html


@pytest.mark.parametrize("text", ["أبيك توقف وتدور على Lenovo laptops على Amazon وأعطيني أحسن خيار.",
                                  "أبيك توقف المهمة وتدور على Lenovo laptops على Amazon.",
                                  "stop that and find Lenovo laptops on Amazon"])
def test_stop_it_and_search_for_something_else_is_a_new_job(text):
    """User 16 Dec call: this was asked "add or new?" again and again."""
    assert followup.classify(text, "أبي أعرف وش عدد سكان الرياض.") == "new"


@pytest.mark.parametrize("text", ["stop", "وقف", "وقف وكمل بعدين", "and also its area"])
def test_a_plain_stop_or_pause_is_not_a_new_job(text):
    assert followup.classify(text, "population of Riyadh") != "new"


def test_a_long_message_reaches_the_running_job_whole(client):
    """Words for a running job were cut at 1,000 characters, so a link at the end was lost with nobody told."""
    t = _running(client, SHOP)
    text = "also compare " + "this laptop and " * 90 + "https://example.com/the-last-link"
    r = client.post("/api/chat/send", json={"text": text, "conversation_id": t["conversation_id"], "choice": "add"})
    assert r.status_code == 200 and r.json()["as"] == "instruction"
    assert "https://example.com/the-last-link" in db.take_instructions(t["id"])[0]
