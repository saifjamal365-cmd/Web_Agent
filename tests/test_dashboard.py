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
ASKED = []   # (method, path) of every request, and what went wrong on the page
ERRORS = []

# The voice library's browser client, faked: no microphone and no WebRTC. A test speaks for the call through
# `fake.emit(event, value)`; `fakeFail` makes the next call refuse, `fakeHold` keeps it from connecting.
CLIENT = """
export class VoiceClient {
  pushToTalk = false; closed = false; stops = 0; callId = "call-1";
  static async start(options) {
    const call = new VoiceClient(); call.options = options; window.fake = call;
    if (window.fakeFail) { const f = window.fakeFail; window.fakeFail = null; throw Object.assign(new Error(f.message), f); }
    call.token = await options.getToken();
    if (window.fakeHold) return call;
    setTimeout(() => { call.emit("connection", {state: "connected"}); call.emit("state", {state: "listening"}); }, 0);
    return call;
  }
  emit(name, value) { if (this.options.on[name]) this.options.on[name](value); }
  stop() { this.stops++; }
  hangup() { if (!this.closed) { this.closed = true; this.emit("ended", {reason: "hangup"}); } }
}
"""
CALL = {"conversation_id": None, "task_id": None, "next_up": None}   # what the server says of the call
GONE = []   # something in it: the call has ended for the server (409)


def _jpeg(width: int, height: int) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (width, height), (40, 120, 80)).save(out, "JPEG")
    return out.getvalue()


LIVE_JPEG = _jpeg(300, 200)   # drawn sharper than its page (200x100 page pixels)


def fake_api(route):
    url = route.request.url
    if "dash.test/" in url:
        ASKED.append((route.request.method, url.split("dash.test/", 1)[1]))
    if route.request.method == "POST":
        POSTS.append((url.split("dash.test/", 1)[1], json.loads(route.request.post_data or "null")))
    if url.rstrip("/").endswith("dash.test"):
        return route.fulfill(body=PAGE, content_type="text/html")
    path = url.split("dash.test/", 1)[1]
    if path == "voice/client/1/t2v-client.js":
        return route.fulfill(body=CLIENT, content_type="text/javascript")
    if path.startswith("api/voice/call/"):
        if path.endswith("/token"):
            body = {"token": "t", "conversation_id": json.loads(route.request.post_data)["conversation_id"] or CHAT_N}
        elif path.endswith("/typed") and GONE:
            return route.fulfill(status=409, body='{"detail": "The call has ended."}', content_type="application/json")
        else:
            if path.endswith("/drop_next"):
                CALL["next_up"] = None
            body = {"ok": True} if route.request.method == "POST" else CALL
    elif path.startswith("api/tasks?conversation_id="):
        time.sleep(0.8)   # a slow server: "New chat" is pressed while this answer is on its way
        body = [TASK] if CHAT in path else [TASK_B] if CHAT_B in path else [TASK_W] if CHAT_W in path else \
            NEW_JOBS if CHAT_N in path else []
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
        body = TASK_B if path.startswith("api/tasks/task-b") else TASK_W if path.startswith("api/tasks/task-w") else \
            NEW_JOBS[0] if path.startswith("api/tasks/task-n") and NEW_JOBS else TASK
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
        body = {"ok": True, "model": "fake", "agent_edge": False, "voice_call": True}
    else:
        body = {}
    route.fulfill(body=json.dumps(body), content_type="application/json")


@pytest.fixture(scope="module")
def page():
    with sync_playwright() as p:
        b = p.chromium.launch(channel=settings.browser_channel or None, headless=True)
        pg = b.new_page()
        pg.on("pageerror", lambda e: ERRORS.append(str(e)))
        pg.on("dialog", lambda d: (ERRORS.append("a pop-up: " + d.message), d.dismiss()))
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


# ---------------------------------------------------------------- the voice call

CHAT_N = "chat-new"   # the chat a call makes when none is open
TASK_N = {**TASK, "id": "task-n", "conversation_id": CHAT_N, "request": "find a clinic", "status": "running",
          "answer": None, "steps": [], "current_url": "", "call_lines": []}
NEW_JOBS = []
QUESTION = {"id": 7, "kind": "question", "message": "Which city?", "action": {}}


@pytest.fixture
def call(page):
    """`call(chat)` opens a chat ("" for a new one) and starts a call in it; the call is over after the test."""
    def start(chat: str, *, connected: bool = True) -> None:
        page.evaluate(f"openChat('{chat}')")
        page.wait_for_timeout(1300)
        POSTS.clear()
        page.click("#mic")
        page.wait_for_function("CALL && CALL.up" if connected else "CALL")
    CALL.update(conversation_id=None, task_id=None, next_up=None)
    GONE.clear()
    NEW_JOBS.clear()
    TASK_W.update(status="running", steps=[], pending=None, call_lines=[])
    page.evaluate("sessionStorage.clear(); localStorage.removeItem('wa_spoke'); TYPED.length = 0; $('#q').value = ''; begun = null")
    yield start
    page.evaluate("if (CALL) callOver(CALL, 'hangup'); callNote = ''; renderCall(); window.fakeHold = false; $('#every').value = '0'")


def emit(page, name: str, **value) -> None:
    page.evaluate("([n, v]) => fake.emit(n, v)", [name, value])


def heard(page, text: str, turn: int = 1) -> None:
    emit(page, "caption", speaker="caller", text=text, final=True, turn_id=turn, reply_id=None, clause=None, cut=False)


def said(page, text: str, reply: int = 1, clause: int = 0, cut: bool = False) -> None:
    emit(page, "caption", speaker="agent", text=text, final=True, turn_id=1, reply_id=reply, clause=clause, cut=cut)


def posted(path: str) -> list:
    return [body for where, body in POSTS if where == path]


def test_one_button_starts_and_ends_the_call(page, call):
    assert page.is_hidden("#voicebar") and page.inner_text("#micl") == "Voice"
    call(CHAT)
    assert posted("api/voice/call/token") == [{"conversation_id": CHAT, "language": "en"}]
    assert posted("api/voice/call/call-1/begin") == [{"conversation_id": CHAT}]
    assert page.inner_text("#micl") == "End call" and page.is_visible("#voicebar")
    page.click("#mic")
    assert page.evaluate("fake.closed") and page.is_hidden("#voicebar") and page.inner_text("#micl") == "Voice"


def test_the_call_says_what_it_is_doing(page, call):
    page.evaluate("window.fakeHold = true")
    call(CHAT, connected=False)
    state = lambda: page.evaluate("$('#vstate').textContent")  # noqa: E731
    assert state() == "Connecting…" and page.inner_text("#micl") == "Calling…"
    page.wait_for_function("CALL.client")
    emit(page, "connection", state="connected")
    assert state() == "Listening…"
    emit(page, "state", state="thinking")
    assert state() == "Thinking…"
    emit(page, "state", state="speaking")
    assert state() == "Speaking…"
    emit(page, "duck", level=0.25)
    assert state() == "Hearing you…" and "hearing" in page.get_attribute("#mic", "class")
    emit(page, "unduck")
    assert state() == "Speaking…"
    page.click("#vstop")
    assert page.evaluate("fake.stops") == 1 and page.evaluate("fake.options.escape") is None   # Esc is the client's own
    emit(page, "state", state="listening")
    page.keyboard.press("Space")
    assert page.evaluate("fake.pushToTalk") is True and "Mic paused" in state()
    page.click("#q")
    page.keyboard.press("Space")   # in the box it is a space
    assert page.evaluate("fake.pushToTalk") is True and page.input_value("#q") == " "
    page.click("#vpause")
    assert page.evaluate("fake.pushToTalk") is False and state() == "Listening…"


def test_both_sides_are_captioned_in_their_own_direction(page, call):
    call(CHAT)
    heard(page, "ابحث لي عن <b>عيادة</b> قريبة")
    said(page, "أبشر،", clause=0)
    said(page, "أدور لك الحين.", clause=1)
    assert page.inner_text("#vyou").endswith("ابحث لي عن <b>عيادة</b> قريبة")   # as text, never as HTML
    assert page.inner_text("#vagent").endswith("أبشر، أدور لك الحين.")
    assert page.evaluate("[getComputedStyle($('#vyou')).direction, getComputedStyle($('#vagent')).direction]") == ["rtl", "rtl"]
    said(page, "أدور لك الحين.", clause=1, cut=True)
    assert page.inner_text("#vagent").endswith("أبشر، أدور لك الحين. …")
    heard(page, "in English please", turn=2)
    assert page.evaluate("getComputedStyle($('#vyou')).direction") == "ltr" and page.is_hidden("#vagent")


def test_the_language_button_calls_again_in_the_same_chat(page, call):
    call(CHAT)
    assert page.inner_text("#vlang") == "عربي"
    page.evaluate(f"openChat('{CHAT_B}')")
    page.click("#vlang")
    page.wait_for_function("CALL && CALL.up")
    assert posted("api/voice/call/token")[-1] == {"conversation_id": CHAT, "language": "ar"}
    assert page.evaluate("fake.options.language") == "ar-SA" and page.inner_text("#vlang") == "English"


def test_typed_words_go_to_the_call_and_to_the_job_once_it_ended(page, call):
    call(CHAT_W)
    page.fill("#q", "only Lenovo")
    page.click("#send")
    page.wait_for_timeout(300)
    assert posted("api/voice/call/call-1/typed") == [{"text": "only Lenovo", "question_id": None}]
    assert not posted("api/chat/send") and page.input_value("#q") == ""
    line = page.locator("#chat .callline.you", has_text="only Lenovo")
    assert line.count() == 1
    heard(page, "Only Lenovo.")   # they come back as a caption: they are in the chat already
    assert page.is_hidden("#vyou")
    TASK_W["call_lines"] = [{"who": "typed", "text": "only Lenovo", "at": "2026-12-03T12:00:01"},
                            {"who": "voice", "text": "Sure, only Lenovo.", "at": "2026-12-03T12:00:02"}]
    page.wait_for_timeout(2600)
    assert line.count() == 1 and page.evaluate("TYPED.length") == 0 and "You (typed)" in line.inner_text()
    GONE.append(True)   # the server's call ended first: the words go to the job as with no call
    page.fill("#q", "under 900 dollars")
    page.click("#send")
    page.wait_for_timeout(600)
    assert posted("api/chat/send") == [{"text": "under 900 dollars", "conversation_id": CHAT_W, "choice": "auto"}]
    assert page.evaluate("$('#chat').innerText").count("under 900 dollars") == 1


def test_a_repeating_task_is_not_said_to_the_call(page, call):
    call(CHAT)
    page.select_option("#every", "60")
    page.fill("#q", "tell me the gold price")
    page.click("#send")
    page.wait_for_timeout(300)
    assert len(posted("api/watches")) == 1 and not posted("api/voice/call/call-1/typed")
    page.evaluate(f"openChat('{CHAT}')")


def test_an_answer_carries_the_question_that_was_there_when_typing_began(page, call):
    TASK_W.update(status="waiting_user", pending=QUESTION)
    call(CHAT_W)
    page.wait_for_timeout(1300)
    assert page.evaluate("document.activeElement.id") != "q"   # on a call Space stays the microphone's
    page.click("#q")
    page.keyboard.type("Ri")
    TASK_W["pending"] = {**QUESTION, "id": 8, "message": "Which day?"}
    page.wait_for_timeout(2600)
    assert page.evaluate("detail.pending.id") == 8
    page.keyboard.type("yadh")
    page.keyboard.press("Enter")
    page.wait_for_timeout(300)
    page.keyboard.type("Friday")
    page.keyboard.press("Enter")
    page.wait_for_timeout(300)
    assert posted("api/voice/call/call-1/typed") == [{"text": "Riyadh", "question_id": 7}, {"text": "Friday", "question_id": 8}]
    assert not any(path.endswith("/reply") for path, _ in POSTS)


def test_an_answer_on_the_call_shows_once(page, call):
    call(CHAT_W)
    TASK_W["call_lines"] = [{"who": "voice", "text": "Which city, please?", "at": "2026-12-03T12:00:01"},
                            {"who": "caller", "text": "Riyadh.", "at": "2026-12-03T12:00:02"},
                            {"who": "caller", "text": "And be quick", "at": "2026-12-03T12:00:09"}]
    TASK_W["steps"] = [{"n": 1, "tool": "ask_user", "why": "", "args": {"question": "Which city?"}, "ok": True, "url": "",
                        "result": "The person answered: Riyadh (The talker understood: the city is Riyadh)",
                        "at": "2026-12-03T12:00:05"}]
    page.wait_for_timeout(2600)
    chat = page.inner_text("#chat")
    assert chat.count("Riyadh") == 1 and "understood" not in chat
    assert "Which city, please?" in chat and "And be quick" in chat
    sent = "only black\nLinks the person gave: https://shop.example/a\n(The voice assistant understood: black ones)"
    assert page.evaluate("s => spokenOnly(s)", sent) == "only black"   # what code adds for the agent is not theirs


def test_another_chat_does_not_move_the_call(page, call):
    call(CHAT)
    page.evaluate(f"openChat('{CHAT_W}')")
    page.wait_for_timeout(2300)
    assert page.evaluate("!fake.closed && CALL.conv") == CHAT
    assert "open amazon" in page.inner_text("#vwhere")
    page.fill("#q", "only Lenovo")   # this chat has no call: as always
    page.click("#send")
    page.wait_for_timeout(300)
    assert len(posted("api/chat/send")) == 1 and not posted("api/voice/call/call-1/typed")
    CALL.update(task_id="task-old-2")   # a job of the call's chat does not pull the page away
    page.wait_for_timeout(1300)
    assert page.evaluate("conv") == CHAT_W
    page.click("#vback")
    assert page.evaluate("conv") == CHAT and page.is_hidden("#vwhere")
    assert len(posted("api/voice/call/call-1/begin")) == 1


def test_a_call_with_no_chat_makes_one_and_shows_the_job_it_starts(page, call):
    call("")
    assert posted("api/voice/call/token")[0]["conversation_id"] is None and page.evaluate("conv") == CHAT_N
    page.fill("#q", "find a clinic")
    page.click("#send")
    page.wait_for_timeout(300)
    assert page.locator("#chat .callline.you", has_text="find a clinic").count() == 1
    NEW_JOBS.append({**TASK_N, "call_lines": [{"who": "caller", "text": "good morning", "at": "2026-12-03T12:00:00"},
                                             {"who": "typed", "text": "find a clinic", "at": "2026-12-03T12:00:01"}]})
    CALL.update(task_id="task-n", next_up="book a hotel in Jeddah")
    page.wait_for_timeout(3200)
    assert page.evaluate("selected") == "task-n" and page.is_visible("#cancel")
    assert page.inner_text("#chat").count("find a clinic") == 1   # typed, a line of the call and the request: one
    assert "Starts after it: book a hotel in Jeddah" in page.inner_text("#vnext")
    page.click("#vdrop")
    page.wait_for_timeout(200)
    assert len(posted("api/voice/call/call-1/drop_next")) == 1 and page.is_hidden("#vnext")


def test_what_goes_wrong_with_a_call_is_said_on_the_page(page, call):
    note = lambda: page.inner_text("#vnote")  # noqa: E731
    page.evaluate("window.fakeFail = {code: 'microphone_refused', message: 'The browser refused this page the microphone.'}")
    page.click("#mic")
    page.wait_for_timeout(200)
    assert "microphone is blocked" in note() and page.is_hidden("#vbar") and page.inner_text("#micl") == "Voice"
    page.click("#vok")
    assert page.is_hidden("#voicebar")
    page.evaluate("window.fakeFail = {code: 'network', message: 'The voice server could not be reached.'}")
    page.click("#mic")
    page.wait_for_timeout(200)
    assert "could not connect" in note() and "chat box still works" in note()
    page.evaluate("window.fakeHold = true; callWaitMs = 300")   # a network that says nothing at all
    page.click("#mic")
    page.wait_for_timeout(800)
    assert "could not connect" in note() and page.evaluate("fake.closed")
    page.evaluate("window.fakeHold = false; callWaitMs = 20000")
    call(CHAT)
    emit(page, "ended", reason="transport")
    assert "connection was lost" in note() and page.inner_text("#micl") == "Voice"
    page.evaluate("serverInfo.voice_call = false")
    page.click("#mic")
    assert "not running on this server" in note() and page.evaluate("CALL") is None
    page.evaluate("serverInfo.voice_call = true")


def test_the_page_asks_for_nothing_that_is_gone_and_breaks_nowhere(page):
    """Last: it looks at everything the tests above made the page do."""
    voice = {path for _, path in ASKED if path.startswith("api/voice")}
    calls = "api/voice/call/"
    assert voice <= {calls + "token", calls + "call-1", *(calls + "call-1/" + p for p in ("begin", "typed", "drop_next"))}
    assert ("GET", calls + "call-1") in ASKED
    for gone in ("api/voice/turn", "narrate", "api/voice/speak", "api/voice/said", "/heard", "/follow"):
        assert gone not in PAGE
    assert ERRORS == []
