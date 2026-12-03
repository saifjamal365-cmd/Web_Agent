"""The dashboard page (web/index.html) in a real browser, with a fake API: no server, no model."""
import json
import time
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from webagent.config import settings

PAGE = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
CHAT = "chat-old"
TASK = {"id": "task-old", "conversation_id": CHAT, "request": "open amazon", "status": "done",
        "answer": "Amazon is open.", "steps": [{"n": 1, "tool": "go_to", "why": "open it", "args": {},
                                                 "result": "Opened https://www.amazon.com/", "ok": True,
                                                 "url": "https://www.amazon.com/"}],
        "plan": ["Open Amazon"], "created_at": "2026-12-03T12:00:00", "updated_at": "2026-12-03T12:00:00",
        "current_url": "https://www.amazon.eg/"}
CHAT_B = "chat-b"
TASK_B = {**TASK, "id": "task-b", "conversation_id": CHAT_B, "request": "what is the issue",
          "current_url": "https://www.merriam-webster.com/"}


def fake_api(route):
    url = route.request.url
    if url.rstrip("/").endswith("dash.test"):
        return route.fulfill(body=PAGE, content_type="text/html")
    path = url.split("dash.test/", 1)[1]
    if path.startswith("api/tasks?conversation_id="):
        time.sleep(0.8)   # a slow server: "New chat" is pressed while this answer is on its way
        body = [TASK] if CHAT in path else [TASK_B] if CHAT_B in path else []
    elif path.startswith("api/tasks/"):
        if path.endswith("/screen") or "/screen?" in path:
            return route.fulfill(status=404, body="")
        body = TASK_B if path.startswith("api/tasks/task-b") else TASK
    elif path.startswith("api/tasks") or path.startswith("api/watches") or path.startswith("api/files"):
        body = []
    elif path.startswith("api/chats"):
        body = [{"id": CHAT, "name": "open amazon", "title": "", "auto_title": "open amazon", "pinned": False,
                 "messages": 1, "status": "done", "created_at": TASK["created_at"], "updated_at": TASK["updated_at"]}]
    elif path.startswith("api/auth/me"):
        body = {"accounts": False, "user": None}
    elif path.startswith("api/health"):
        body = {"ok": True, "model": "fake", "agent_edge": False}
    else:
        body = {}
    route.fulfill(body=json.dumps(body), content_type="application/json")


@pytest.fixture(scope="module")
def page():
    with sync_playwright() as p:
        b = p.chromium.launch(channel=settings.browser_channel or None, headless=True)
        pg = b.new_page()
        pg.route("http://dash.test/**", fake_api)
        pg.goto("http://dash.test/")
        pg.wait_for_timeout(1500)
        yield pg
        b.close()


def test_new_chat_stays_empty_while_an_old_refresh_comes_back(page):
    # live 3 Dec: pressing "New chat" during a slow refresh brought the old chat's task back on the right
    for _ in range(4):
        page.evaluate(f"openChat('{CHAT}')")
        page.wait_for_timeout(300)
        page.click("#newchat")
        page.wait_for_timeout(2500)
        state = page.evaluate("({conv, selected, steps: document.querySelector('#steps').innerText.trim()})")
        assert state == {"conv": "", "selected": None, "steps": ""}


def test_the_live_view_shows_only_the_open_tasks_address(page):
    # live 3 Dec: a finished Merriam-Webster task showed "amazon.eg", the address of another task
    page.evaluate(f"openChat('{CHAT}')")
    page.wait_for_timeout(2500)
    assert page.inner_text("#url") == "https://www.amazon.eg/"
    page.evaluate(f"openChat('{CHAT_B}')")
    page.wait_for_timeout(2500)
    assert page.inner_text("#url") == "https://www.merriam-webster.com/"
    page.click("#newchat")
    page.wait_for_timeout(1500)
    assert page.locator("#url").is_hidden()
