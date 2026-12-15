"""The HTTP API (FastAPI), with the worker replaced by a recorder."""
import pytest
from fastapi.testclient import TestClient

from webagent.api import main
from webagent.store import db


@pytest.fixture()
def client(monkeypatch):
    sent = []
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: sent.append(task_id))
    with TestClient(main.app) as c:
        c.sent = sent
        yield c


def test_dashboard_and_health(client):
    r = client.get("/")
    assert r.status_code == 200 and "Web Agent" in r.text
    h = client.get("/api/health").json()
    assert h["database"] == "ok" and h["model"] == "openai/gpt-oss-120b"
    assert "chars" in h["groq_key"] and "test-key" not in str(h)


def test_create_list_get(client):
    r = client.post("/api/tasks", json={"request": "  Find the price of a laptop  "})
    assert r.status_code == 201
    t = r.json()
    assert t["request"] == "Find the price of a laptop" and t["status"] == "queued"
    assert client.sent[-1] == t["id"]
    listed = client.get(f"/api/tasks?conversation_id={t['conversation_id']}").json()
    assert [x["id"] for x in listed] == [t["id"]]
    d = client.get(f"/api/tasks/{t['id']}").json()
    assert d["steps"] == [] and d["pending"] is None


def test_validation(client):
    assert client.post("/api/tasks", json={"request": "  "}).status_code == 422
    assert client.post("/api/tasks", json={"request": "ok task", "start_url": "file:///c:/x"}).status_code == 422
    assert client.get("/api/tasks/nope").status_code == 404


def test_approve_and_reply_need_an_open_question(client):
    t = client.post("/api/tasks", json={"request": "Buy a mouse"}).json()
    assert client.post(f"/api/tasks/{t['id']}/approve", json={"approved": True}).status_code == 409
    db.open_interaction(t["id"], "approval", "Buy now?", {"what": "Click Buy now"})
    assert client.get(f"/api/tasks/{t['id']}").json()["pending"]["kind"] == "approval"
    assert client.post(f"/api/tasks/{t['id']}/approve", json={"approved": False, "note": "no"}).status_code == 200
    assert client.post(f"/api/tasks/{t['id']}/reply", json={"text": "hi"}).status_code == 409


def test_cancel_queued_task(client):
    t = client.post("/api/tasks", json={"request": "Long task"}).json()
    assert client.post(f"/api/tasks/{t['id']}/cancel").json()["ok"]
    assert client.get(f"/api/tasks/{t['id']}").json()["status"] == "cancelled"


def test_screen_is_empty_before_the_task_runs(client):
    t = client.post("/api/tasks", json={"request": "Anything"}).json()
    assert client.get(f"/api/tasks/{t['id']}/screen").status_code == 204


def test_screen_sends_a_changed_picture_only(client):
    # 7 Dec: the page asks for the live picture about 3 times a second; an unchanged one is not sent again
    from pathlib import Path
    from webagent import files
    t = client.post("/api/tasks", json={"request": "Anything"}).json()
    folder = Path(main.settings.live_dir) / files.safe_name(t["id"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "latest.jpg").write_bytes(b"jpeg picture one")
    (folder / "latest.size").write_text("1280x860", encoding="utf-8")
    r = client.get(f"/api/tasks/{t['id']}/screen")
    assert r.status_code == 200 and r.content == b"jpeg picture one" and r.headers["x-page-size"] == "1280x860"
    tag = r.headers["etag"]
    assert client.get(f"/api/tasks/{t['id']}/screen", headers={"If-None-Match": tag}).status_code == 304
    (folder / "latest.jpg").write_bytes(b"jpeg picture number two")
    r = client.get(f"/api/tasks/{t['id']}/screen", headers={"If-None-Match": tag})
    assert r.status_code == 200 and r.content == b"jpeg picture number two"


def test_the_api_is_open_without_a_key(client):
    assert client.get("/api/tasks").status_code == 200
    assert client.get("/api/tasks", headers={"X-API-Key": "anything"}).status_code == 200
    assert "api_key_required" not in client.get("/api/health").json()


def test_answer_to_a_parked_task_queues_it_again_and_stop_ends_it(client):
    t = client.post("/api/tasks", json={"request": "Check my account"}).json()
    client.sent.clear()
    iid = db.open_interaction(t["id"], "question", "Log in?", {"tool": "login", "site": "example.com"})
    db.update_task(t["id"], status="waiting_user")
    assert db.park_interaction(iid)
    assert client.post(f"/api/tasks/{t['id']}/reply", json={"text": "done"}).status_code == 200
    assert client.sent == [t["id"]] and client.get(f"/api/tasks/{t['id']}").json()["status"] == "queued"
    # a parked task that nobody answered is stopped at once (no worker holds it)
    t2 = client.post("/api/tasks", json={"request": "Check my orders"}).json()
    iid2 = db.open_interaction(t2["id"], "question", "Log in?", {})
    db.update_task(t2["id"], status="waiting_user")
    db.park_interaction(iid2)
    assert client.post(f"/api/tasks/{t2['id']}/cancel").json()["ok"]
    assert client.get(f"/api/tasks/{t2['id']}").json()["status"] == "cancelled"
    # an answer that came before parking: the waiting worker keeps it, nothing is queued again
    t3 = client.post("/api/tasks", json={"request": "Buy"}).json()
    client.sent.clear()
    iid3 = db.open_interaction(t3["id"], "approval", "Buy?", {})
    assert client.post(f"/api/tasks/{t3['id']}/approve", json={"approved": True}).status_code == 200
    assert not db.park_interaction(iid3) and client.sent == []


def test_say_while_running_is_an_instruction_and_ends_a_pause(client):
    t = client.post("/api/tasks", json={"request": "Find laptops"}).json()
    assert client.post(f"/api/tasks/{t['id']}/pause").json()["ok"]
    assert client.get(f"/api/tasks/{t['id']}").json()["paused"] is True
    r = client.post(f"/api/tasks/{t['id']}/say", json={"text": "  only Lenovo  "}).json()
    assert r == {"ok": True, "as": "instruction"}
    assert client.get(f"/api/tasks/{t['id']}").json()["paused"] is False
    assert db.take_instructions(t["id"]) == ["only Lenovo"]
    assert client.post(f"/api/tasks/{t['id']}/pause").json()["ok"]
    assert client.post(f"/api/tasks/{t['id']}/resume").json()["ok"]
    assert client.get(f"/api/tasks/{t['id']}").json()["paused"] is False


def test_say_answers_a_waiting_question_or_says_no_to_an_approval(client):
    t = client.post("/api/tasks", json={"request": "Buy something"}).json()
    db.open_interaction(t["id"], "question", "Which colour?")
    assert client.post(f"/api/tasks/{t['id']}/say", json={"text": "blue"}).json()["as"] == "reply"
    assert db.last_interaction(t["id"])["answer"] == {"text": "blue"}
    db.open_interaction(t["id"], "approval", "Buy it?")
    assert client.post(f"/api/tasks/{t['id']}/say", json={"text": "wait, not this one"}).json()["as"] == "rejection"
    assert db.last_interaction(t["id"])["answer"] == {"approved": False, "note": "wait, not this one"}
    assert not db.has_instructions(t["id"])


def test_typed_answer_to_an_approval_yes_approves_and_a_change_is_a_no_with_words(client):
    """User 13 Dec: "write عمان as amman" typed while the agent waited for an OK started a new task instead."""
    t = client.post("/api/tasks", json={"request": "fill this form"}).json()
    db.open_interaction(t["id"], "approval", "Type into City?", {"tool": "type", "what": 'type "عمان" into City'})
    assert client.post(f"/api/tasks/{t['id']}/say", json={"text": "write عمان as amman"}).json()["as"] == "rejection"
    assert db.last_interaction(t["id"])["answer"]["note"] == "write عمان as amman"
    db.open_interaction(t["id"], "approval", "Send the form?", {"tool": "click", "what": "click Submit"})
    assert client.post(f"/api/tasks/{t['id']}/say", json={"text": "yes"}).json()["as"] == "approval"
    assert db.last_interaction(t["id"])["answer"]["approved"] is True
    db.open_interaction(t["id"], "approval", "Pay?", {"tool": "click", "what": "click Pay now"})
    assert client.post(f"/api/tasks/{t['id']}/say", json={"text": "yes"}).status_code == 409   # payments: the button


def test_the_chat_box_sends_text_to_a_task_that_waits_for_an_ok(client):
    html = client.get("/").text
    assert 'const WAITS = new Set(["waiting_user", "waiting_approval"])' in html
    assert '${ok_ ? "say" : "reply"}' in html


def test_say_and_pause_refuse_a_finished_task(client):
    t = client.post("/api/tasks", json={"request": "Anything"}).json()
    db.update_task(t["id"], status="done")
    assert client.post(f"/api/tasks/{t['id']}/say", json={"text": "more"}).status_code == 409
    assert client.post(f"/api/tasks/{t['id']}/pause").status_code == 409


def test_display_size_is_kept_and_can_change_while_the_task_runs(client):
    t = client.post("/api/tasks", json={"request": "Open the shop", "display": "1080p"}).json()
    assert t["display"] == "1080p"
    assert client.post("/api/tasks", json={"request": "Open the shop", "display": "4k"}).status_code == 422
    assert client.post("/api/tasks", json={"request": "Open the shop"}).json()["display"] is None
    r = client.post(f"/api/tasks/{t['id']}/display", json={"size": "900p"})
    assert r.status_code == 200 and r.json()["display"] == "900p"
    assert client.get(f"/api/tasks/{t['id']}").json()["display"] == "900p"
    assert client.post(f"/api/tasks/{t['id']}/display", json={"size": "800x600"}).status_code == 422
    db.update_task(t["id"], status="done")
    assert client.post(f"/api/tasks/{t['id']}/display", json={"size": "720p"}).status_code == 409
    assert client.post("/api/tasks/nope/display", json={"size": "720p"}).status_code == 404
