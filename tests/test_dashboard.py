"""The dashboard page (web/index.html) in a real browser, with a fake API: no server, no model."""
import io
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


POSTS = []   # (path, body) of every POST the page sends
SHOTS = []   # the If-None-Match of every live picture asked for (task-live)


def _jpeg(width: int, height: int) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (width, height), (40, 120, 80)).save(out, "JPEG")
    return out.getvalue()


LIVE_JPEG = _jpeg(300, 200)   # drawn sharper than its page (200x100 page pixels)


def fake_api(route):
    url = route.request.url
    if route.request.method == "POST":
        POSTS.append((url.split("dash.test/", 1)[1], json.loads(route.request.post_data or "null")))
    if url.rstrip("/").endswith("dash.test"):
        return route.fulfill(body=PAGE, content_type="text/html")
    path = url.split("dash.test/", 1)[1]
    if path.startswith("api/tasks?conversation_id="):
        time.sleep(0.8)   # a slow server: "New chat" is pressed while this answer is on its way
        body = [TASK] if CHAT in path else [TASK_B] if CHAT_B in path else [TASK_W] if CHAT_W in path else []
    elif path.startswith("api/tasks/"):
        if path.startswith("api/tasks/task-live/screen"):
            tag = route.request.headers.get("if-none-match")
            SHOTS.append(tag)
            headers = {"ETag": '"v1"', "X-Page-Size": "200x100", "Cache-Control": "no-store"}
            if tag == '"v1"':
                return route.fulfill(status=304, headers=headers, body="")
            return route.fulfill(status=200, headers=headers, body=LIVE_JPEG, content_type="image/jpeg")
        if path.endswith("/screen") or "/screen?" in path:
            return route.fulfill(status=404, body="")
        body = TASK_B if path.startswith("api/tasks/task-b") else TASK_W if path.startswith("api/tasks/task-w") else TASK
    elif path.startswith("api/tasks") or path.startswith("api/watches") or path.startswith("api/files"):
        body = []
    elif path == "api/chat/send":
        body = {"as": "instruction", "task": TASK_W}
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


def test_the_live_picture_is_asked_for_often_and_only_sent_when_new(page):
    # 7 Dec: the live picture changed once per agent step (every few seconds) and looked like a slideshow
    page.click("#newchat")
    page.wait_for_timeout(500)
    assert page.locator("#sizebar").count() == 0   # the display sizes made the page smaller, not bigger: removed
    SHOTS.clear()
    page.evaluate("shotFor = 'task-live'; shotTag = ''; shotActive = true")
    page.wait_for_timeout(1500)
    assert SHOTS[0] is None and len(SHOTS) >= 3 and set(SHOTS[1:]) == {'"v1"'}   # unchanged: 304, nothing sent
    assert page.evaluate("[$('#shot').hidden, $('#shot').naturalWidth, $('#shot').dataset.page]") == [False, 300, "200x100"]
    # a click on the middle of the sharper picture is the middle of the page
    point = page.evaluate("""(() => { const r = $('#shot').getBoundingClientRect();
                                       return pagePoint({clientX: r.left + r.width / 2, clientY: r.top + r.height / 2}); })()""")
    assert abs(point["x"] - 100) <= 1 and abs(point["y"] - 50) <= 1
    page.evaluate("shotActive = false")


def test_the_live_browser_can_be_enlarged_and_closed_with_esc(page):
    page.evaluate("shotFor = 'task-live'; shotTag = ''; loadShot('task-live')")
    page.wait_for_timeout(500)
    assert page.is_visible("#grow")
    page.click("#grow")
    box = page.locator("#screen").bounding_box()
    assert "big" in page.get_attribute("#screen", "class") and box["width"] > page.viewport_size["width"] - 40
    page.keyboard.press("Escape")
    assert "big" not in page.get_attribute("#screen", "class")
    page.click("#grow")
    page.evaluate("$('#newchat').click()")   # another chat (the enlarged view covers the header): normal size, no button
    page.wait_for_timeout(300)
    assert "big" not in page.get_attribute("#screen", "class") and page.is_hidden("#grow")


def test_an_answer_with_a_table_is_drawn_as_a_table(page):
    # local 6 Dec: Al Jazeera headlines came as a Markdown table and showed as raw "| 1 | ..." lines
    answer = ("أحدث العناوين على موقع الجزيرة نت:\n\n| رقم | العنوان |\n|-----|----------|\n"
              "| 1 | تغطية مباشرة: منتدى الدوحة |\n| 2 | **إيران** <script>x</script> |\n\n"
              "- first point\nالمصدر: https://www.aljazeera.net/")
    html = page.evaluate("t => richText(t)", answer)
    assert "<table" in html and html.count("<tr>") == 3 and "<th>رقم</th>" in html
    assert "<b>إيران</b>" in html and "<script>" not in html and "&lt;script&gt;" in html
    assert "• first point" in html and 'href="https://www.aljazeera.net/"' in html
    assert "| 1 |" not in html


CHAT_W = "chat-working"
TASK_W = {**TASK, "id": "task-w", "conversation_id": CHAT_W, "request": "find a laptop", "status": "running",
          "answer": None, "current_url": ""}


def test_words_sent_to_a_working_job_show_at_once_and_only_once(page):
    """They were nowhere on the page until the agent had read them, which can take a minute."""
    TASK_W.update(status="running", steps=[])
    page.evaluate(f"openChat('{CHAT_W}')")
    page.wait_for_timeout(2500)
    page.fill("#q", "only Lenovo")
    page.click("#send")
    page.wait_for_timeout(1500)
    assert ("api/chat/send", {"text": "only Lenovo", "conversation_id": CHAT_W, "choice": "auto"}) in POSTS
    chat = page.inner_text("#chat")
    assert "only Lenovo" in chat and "before its next step" in chat
    TASK_W["steps"] = [{"n": 1, "tool": "person", "why": "", "args": {}, "result": "only Lenovo", "ok": True, "url": ""}]
    page.wait_for_timeout(2500)
    assert page.locator("#chat .msg.user", has_text="only Lenovo").count() == 1
    assert "before its next step" not in page.inner_text("#chat")
