"""Chats: the list of conversations, rename, pin, search, delete, export; one message: edit, retry, delete."""
import time

import pytest
from fastapi.testclient import TestClient

from webagent import files
from webagent.api import main
from webagent.store import db


@pytest.fixture()
def client(monkeypatch):
    sent = []
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: sent.append(task_id))
    with TestClient(main.app) as c:
        c.sent = sent
        yield c


def _ask(client, text, conv=None):
    r = client.post("/api/tasks", json={"request": text, "conversation_id": conv})
    assert r.status_code == 201, r.text
    return r.json()


def _chat(client, conv, q=""):
    rows = [c for c in client.get("/api/chats", params={"q": q}).json() if c["id"] == conv]
    return rows[0] if rows else None


def _finish(task_id, answer="It is 42."):
    db.update_task(task_id, status="done", answer=answer)


def test_a_new_message_makes_a_chat_named_after_it(client):
    t = _ask(client, "Find the weather in Amman today")
    c = _chat(client, t["conversation_id"])
    assert c["name"] == "Find the weather in Amman today" and c["title"] is None
    assert c["messages"] == 1 and c["running"] == 1 and not c["pinned"]
    _ask(client, "and in Jeddah?", t["conversation_id"])
    c = _chat(client, t["conversation_id"])
    assert c["messages"] == 2 and c["name"] == "Find the weather in Amman today"   # the first message names it


def test_a_chat_started_by_voice_is_named_without_the_voice_notes(client):
    t = _ask(client, "population of Amman instead.\n(The voice assistant understood: the population of Amman)")
    assert _chat(client, t["conversation_id"])["name"] == "the population of Amman"
    f = _ask(client, "طيب، وجدة؟\n(A short follow-up to the earlier job in this chat: in \"وجدة\" the \"و\" ...)")
    assert _chat(client, f["conversation_id"])["name"] == "طيب، وجدة؟"


def test_eval_runs_are_not_in_the_chat_list(client):
    r = client.post("/api/tasks", json={"request": "Eval: find a book price", "source": "eval"})
    assert r.status_code == 201 and _chat(client, r.json()["conversation_id"]) is None


def test_rename_pin_and_the_order_of_the_list(client):
    a = _ask(client, "First chat about books")
    time.sleep(0.03)   # Windows' clock can give two quick messages the same time
    b = _ask(client, "Second chat about laptops")
    ids = [c["id"] for c in client.get("/api/chats").json()]
    assert ids.index(b["conversation_id"]) < ids.index(a["conversation_id"])   # the newest first
    r = client.patch(f"/api/chats/{a['conversation_id']}", json={"title": "  My   books  ", "pinned": True})
    assert r.status_code == 200 and r.json() == {"id": a["conversation_id"], "title": "My books", "pinned": True}
    top = client.get("/api/chats").json()[0]
    assert top["id"] == a["conversation_id"] and top["name"] == "My books" and top["pinned"]   # pinned first
    client.patch(f"/api/chats/{a['conversation_id']}", json={"title": "", "pinned": False})
    c = _chat(client, a["conversation_id"])
    assert c["name"] == "First chat about books" and not c["pinned"]   # an empty name goes back to the first message
    assert c["updated_at"] == a["created_at"].replace("+00:00", "")[:len(c["updated_at"])]   # renaming is not new activity
    ids = [c["id"] for c in client.get("/api/chats").json()]
    assert ids.index(b["conversation_id"]) < ids.index(a["conversation_id"])
    assert client.patch(f"/api/chats/{a['conversation_id']}", json={}).status_code == 400
    assert client.patch("/api/chats/nochat123", json={"title": "x"}).status_code == 404


def test_search_finds_names_requests_and_answers_in_any_case(client):
    t = _ask(client, "Price of a Lenovo laptop")
    _finish(t["id"], "The ThinkPad E14 costs 799 USD.")
    other = _ask(client, "Weather in Riyadh")
    for q in ("lenovo", "THINKPAD", "799 usd"):
        found = [c["id"] for c in client.get("/api/chats", params={"q": q}).json()]
        assert t["conversation_id"] in found and other["conversation_id"] not in found, q
    client.patch(f"/api/chats/{other['conversation_id']}", json={"title": "Trip plans"})
    assert _chat(client, other["conversation_id"], q="trip") is not None


def test_delete_a_chat_removes_its_messages_and_watches_but_not_while_a_job_runs(client):
    t = _ask(client, "Find the price of Petra tickets")
    conv = t["conversation_id"]
    _ask(client, "and for children?", conv)
    db.create_watch("Watch the ticket price", 60, conv)
    r = client.delete(f"/api/chats/{conv}")
    assert r.status_code == 409 and "still running" in r.json()["detail"]
    for row in db.list_tasks(conversation_id=conv):
        _finish(row["id"])
    db.add_step(t["id"], "act", "go_to", {"url": "https://example.com"}, "open", "ok")
    folder = files.downloads_dir(t["id"])
    (folder / "ticket.pdf").write_bytes(b"%PDF-1.4")
    r = client.delete(f"/api/chats/{conv}")
    assert r.status_code == 200 and r.json()["deleted_messages"] == 2
    assert db.list_tasks(conversation_id=conv) == [] and db.get_steps(t["id"]) == []
    assert not [w for w in db.list_watches(active_only=False) if w["conversation_id"] == conv]
    assert _chat(client, conv) is None and not folder.exists()
    assert client.get(f"/api/tasks/{t['id']}").status_code == 404
    assert client.delete(f"/api/chats/{conv}").status_code == 404


def test_edit_a_message_asks_again_with_the_new_words(client):
    t = _ask(client, "Find the price of a Dell laptop")
    assert client.post(f"/api/tasks/{t['id']}/edit", json={"request": "Find the price of an HP laptop"}).status_code == 409
    _finish(t["id"])
    r = client.post(f"/api/tasks/{t['id']}/edit", json={"request": "  Find the price of an HP laptop "})
    assert r.status_code == 201
    new = r.json()
    assert new["request"] == "Find the price of an HP laptop" and new["conversation_id"] == t["conversation_id"]
    assert client.sent[-1] == new["id"]                                    # the agent works on the new words
    assert client.get(f"/api/tasks/{t['id']}").status_code == 404          # the old message is gone
    assert [x["id"] for x in db.list_tasks(conversation_id=t["conversation_id"])] == [new["id"]]
    assert client.post(f"/api/tasks/{new['id']}/edit", json={"request": "x"}).status_code == 422


def test_retry_keeps_the_old_answer_and_delete_removes_one_message(client):
    t = _ask(client, "Top 3 Wikipedia facts about Petra")
    _finish(t["id"])
    r = client.post(f"/api/tasks/{t['id']}/retry")
    assert r.status_code == 201
    again = r.json()
    assert again["request"] == t["request"] and again["conversation_id"] == t["conversation_id"]
    assert len(db.list_tasks(conversation_id=t["conversation_id"])) == 2
    assert client.delete(f"/api/tasks/{again['id']}").status_code == 409   # still running
    assert client.delete(f"/api/tasks/{t['id']}").status_code == 200
    assert [x["id"] for x in db.list_tasks(conversation_id=t["conversation_id"])] == [again["id"]]
    assert client.delete(f"/api/tasks/{t['id']}").status_code == 404


def test_a_deleted_message_is_not_used_as_earlier_context(client):
    a = _ask(client, "Find the price of a Dell laptop")
    _finish(a["id"], "Dell costs 700.")
    b = _ask(client, "and the HP one?", a["conversation_id"])
    assert [h["id"] for h in db.conversation_history(a["conversation_id"], b["id"])] == [a["id"]]
    client.post(f"/api/tasks/{b['id']}/cancel")
    client.delete(f"/api/tasks/{a['id']}")
    assert db.conversation_history(a["conversation_id"], b["id"]) == []


def test_export_a_chat_as_markdown(client):
    t = _ask(client, "سعر تذكرة البتراء")
    db.update_task(t["id"], status="done", answer="50 دينار", sources=["https://visitpetra.jo"])
    r = client.get(f"/api/chats/{t['conversation_id']}/export")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/markdown")
    assert "filename*=UTF-8''" in r.headers["content-disposition"]
    body = r.text
    assert body.startswith("# سعر تذكرة البتراء") and "50 دينار" in body and "- https://visitpetra.jo" in body
