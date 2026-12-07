"""User accounts (WA_ACCOUNTS=1) and take over (the person drives the live browser to sign in)."""
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from conftest import FakeLLM
from webagent import auth, control, files
from webagent.api import main
from webagent.runner import TAKEOVER_NOTE, run_task
from webagent.store import db


# ---------------------------------------------------------------- accounts

@pytest.fixture()
def accounts(monkeypatch):
    """Accounts on, the worker replaced by a recorder. Returns a function that makes a signed-in client."""
    monkeypatch.setattr(auth, "enabled", lambda: True)
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: None)
    auth._FAILS.clear()
    made = []

    def client(email=None, password="correct horse 1", name="Test"):
        c = TestClient(main.app)
        c.__enter__()
        made.append(c)
        if email:
            r = c.post("/api/auth/signup", json={"email": email, "password": password, "name": name})
            assert r.status_code == 201, r.text
        return c

    yield client
    for c in made:
        c.__exit__(None, None, None)


def _email(tag: str) -> str:
    return f"{tag}-{time.time_ns()}@t2.sa"


def test_with_accounts_on_the_api_needs_a_sign_in(accounts):
    c = accounts()
    assert c.get("/api/tasks").status_code == 401
    assert c.post("/api/tasks", json={"request": "Find a laptop"}).status_code == 401
    assert c.get("/api/health").status_code == 200          # open: the page shows the server state
    assert c.get("/").status_code == 200                    # the page itself (it shows the sign-in)
    me = c.get("/api/auth/me").json()
    assert me["accounts"] is True and me["user"] is None


def test_sign_up_sign_in_and_sign_out(accounts):
    email = _email("amal")
    c = accounts(email, name="Amal")
    me = c.get("/api/auth/me").json()["user"]
    assert me["email"] == email and me["name"] == "Amal"
    cookie = c.cookies.get(auth.COOKIE)
    assert cookie and len(cookie) > 30
    assert c.get("/api/tasks").status_code == 200
    # the database keeps only a hash of the cookie and of the password
    with db.session() as s:
        from sqlalchemy import select
        assert s.get(db.AuthSession, cookie) is None and s.get(db.AuthSession, auth.token_hash(cookie)) is not None
        u = s.scalars(select(db.User).where(db.User.email == email)).first()
        assert "correct horse" not in u.password_hash and u.password_hash.startswith("pbkdf2_sha256$")
    assert c.post("/api/auth/logout").json()["ok"] is True
    assert c.get("/api/tasks").status_code == 401
    # a stolen copy of the old cookie no longer works
    c2 = accounts()
    c2.cookies.set(auth.COOKIE, cookie)
    assert c2.get("/api/tasks").status_code == 401
    # sign in again
    r = c.post("/api/auth/login", json={"email": email.upper(), "password": "correct horse 1"})
    assert r.status_code == 200 and c.get("/api/tasks").status_code == 200


def rule(monkeypatch, domains):
    """Who may have an account, for this test (the settings are frozen: auth gets a changed copy)."""
    import dataclasses
    monkeypatch.setattr(auth, "settings", dataclasses.replace(auth.settings, signup_domains=domains))


def test_only_allowed_emails_get_an_account(accounts, monkeypatch):
    rule(monkeypatch, ("t2.sa",))
    c = accounts()
    assert c.get("/api/auth/me").json()["who_may_sign_up"] == "@t2.sa"
    for bad in (f"x{time.time_ns()}@gmail.com", "One.Person@Gmail.com", f"x{time.time_ns()}@t2.sa.evil.com", f"x{time.time_ns()}@not-t2.sa"):
        r = c.post("/api/auth/signup", json={"email": bad, "password": "long enough 1"})
        assert r.status_code == 403 and r.json()["detail"] == "Web Agent accounts are only for @t2.sa emails.", bad
    for good in (_email("staff"), f"dev{time.time_ns()}@ds.t2.sa", f"Caps{time.time_ns()}@T2.SA"):
        r = accounts().post("/api/auth/signup", json={"email": good, "password": "long enough 1"})
        assert r.status_code == 201, (good, r.text)
    # The rule becomes stricter later: that person can no longer sign in, and their open session stops working.
    outside = f"later{time.time_ns()}@partner.com"
    rule(monkeypatch, ("t2.sa", "partner.com"))
    c2 = accounts(outside, password="long enough 1")
    assert c2.get("/api/chats").status_code == 200
    rule(monkeypatch, ("t2.sa",))
    assert c2.get("/api/chats").status_code == 401
    r = accounts().post("/api/auth/login", json={"email": outside, "password": "long enough 1"})
    assert r.status_code == 403


def test_email_rule_details(monkeypatch):
    from webagent import auth
    from webagent.config import _csv
    assert _csv(" @T2.sa , ds.t2.sa,, ") == ("t2.sa", "ds.t2.sa")
    rule(monkeypatch, ("t2.sa",))
    assert not auth.email_allowed("anyone@anywhere.org") and not auth.email_allowed("x@t2.sa.evil.com")
    rule(monkeypatch, ("*",))   # "*" is not "anyone": there are no exceptions
    assert not auth.email_allowed("anyone@anywhere.org")
    assert not auth.email_allowed("no-at-sign") and not auth.email_allowed("x@")


def test_email_only_test_mode(accounts, monkeypatch):
    """WA_EMAIL_ONLY=1 (testing): an allowed email alone signs in; the first time makes the account."""
    import dataclasses
    rule(monkeypatch, ("t2.sa",))
    c = accounts()
    assert c.post("/api/auth/email", json={"email": _email("x")}).status_code == 404   # off by default
    assert c.get("/api/auth/me").json()["email_only"] is False
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, email_only=True))
    assert c.get("/api/auth/me").json()["email_only"] is True
    r = c.post("/api/auth/email", json={"email": f"x{time.time_ns()}@gmail.com"})
    assert r.status_code == 403 and r.json()["detail"] == "Web Agent accounts are only for @t2.sa emails."
    assert c.post("/api/auth/email", json={"email": "not an email"}).status_code == 422
    email = _email("noor")
    r = c.post("/api/auth/email", json={"email": email.upper()})
    assert r.status_code == 200 and r.json()["user"]["email"] == email
    first = r.json()["user"]["id"]
    assert c.get("/api/chats").status_code == 200
    c2 = accounts()                                      # again, from another browser: the same account
    assert c2.post("/api/auth/email", json={"email": email}).json()["user"]["id"] == first
    # Its random password is unknown, so with email-only off it can not sign in by password.
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, email_only=False))
    assert accounts().post("/api/auth/login", json={"email": email, "password": "x"}).status_code == 401


def test_accounts_turn_off_the_shared_edge_window(monkeypatch):
    from webagent.config import Settings
    monkeypatch.setenv("WA_ACCOUNTS", "1")
    monkeypatch.setenv("WA_AGENT_EDGE", "1")
    s = Settings()
    assert s.agent_edge is False and "agent_edge_off" in s.describe()
    monkeypatch.setenv("WA_ACCOUNTS", "0")
    s = Settings()
    assert s.agent_edge is True and "agent_edge_off" not in s.describe()


def test_sign_up_rules(accounts):
    c = accounts()
    email = _email("rules")
    assert c.post("/api/auth/signup", json={"email": email, "password": "short"}).status_code == 422
    assert c.post("/api/auth/signup", json={"email": "not-an-email", "password": "long enough"}).status_code == 422
    assert c.post("/api/auth/signup", json={"email": email, "password": "long enough"}).status_code == 201
    again = accounts().post("/api/auth/signup", json={"email": email, "password": "long enough"})
    assert again.status_code == 409


def test_wrong_passwords_are_refused_then_slowed_down(accounts):
    email = _email("brute")
    accounts(email)
    c = accounts()
    for _ in range(auth.FAIL_MAX):
        assert c.post("/api/auth/login", json={"email": email, "password": "wrong"}).status_code == 401
    r = c.post("/api/auth/login", json={"email": email, "password": "correct horse 1"})
    assert r.status_code == 429
    # an unknown email gets the same answer as a wrong password
    assert c.post("/api/auth/login", json={"email": _email("nobody"), "password": "x"}).status_code == 401


def test_each_account_sees_only_its_own_tasks_chats_files_and_logins(accounts):
    a, b = accounts(_email("a")), accounts(_email("b"))
    t = a.post("/api/tasks", json={"request": "Find the price of a laptop"}).json()
    assert t["user_id"]
    # B cannot see, read, steer or take over A's task, nor add to A's chat
    assert all(x["id"] != t["id"] for x in b.get("/api/tasks?limit=200").json())
    for method, path in (("get", f"/api/tasks/{t['id']}"), ("get", f"/api/tasks/{t['id']}/screen"),
                         ("post", f"/api/tasks/{t['id']}/cancel"), ("post", f"/api/tasks/{t['id']}/pause"),
                         ("post", f"/api/tasks/{t['id']}/takeover"), ("get", f"/api/files?task_id={t['id']}")):
        assert getattr(b, method)(path).status_code == 404, path
    r = b.post("/api/tasks", json={"request": "Read this chat", "conversation_id": t["conversation_id"]})
    assert r.status_code == 404
    assert b.get(f"/api/tasks?conversation_id={t['conversation_id']}").json() == []
    # A still sees and continues its own chat
    assert a.get(f"/api/tasks/{t['id']}").status_code == 200
    assert a.post("/api/tasks", json={"request": "And the mouse?", "conversation_id": t["conversation_id"]}).status_code == 201
    # files: each account has its own inbox
    assert a.post("/api/files?name=cv.pdf", content=b"%PDF-1.4 test").status_code == 201
    assert [f["name"] for f in a.get("/api/files").json()] == ["cv.pdf"]
    assert b.get("/api/files").json() == []
    assert b.get("/api/files/inbox/cv.pdf").status_code == 404
    # watches
    w = a.post("/api/watches", json={"request": "Is the laptop in stock?", "every_minutes": 60}).json()
    assert all(x["id"] != w["id"] for x in b.get("/api/watches").json())
    assert b.delete(f"/api/watches/{w['id']}").status_code == 404
    assert a.delete(f"/api/watches/{w['id']}").status_code == 200
    # saved logins live in each account's own folder
    uid = a.get("/api/auth/me").json()["user"]["id"]
    folder = files.sessions_dir(uid)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "shop.example.json").write_text('{"cookies": [], "origins": []}', encoding="utf-8")
    assert [x["site"] for x in a.get("/api/logins").json()] == ["shop.example"]
    assert b.get("/api/logins").json() == []
    assert b.delete("/api/logins/shop.example").status_code == 404


def test_accounts_off_changes_nothing(monkeypatch):
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: None)
    with TestClient(main.app) as c:
        assert c.get("/api/auth/me").json() == {"accounts": False, "user": None}
        assert c.get("/api/tasks").status_code == 200
        assert c.post("/api/auth/signup", json={"email": "x@example.com", "password": "long enough"}).status_code == 404


def test_password_hash():
    h = auth.hash_password("pässwörd 123")
    assert auth.check_password("pässwörd 123", h) and not auth.check_password("password 123", h)
    assert h != auth.hash_password("pässwörd 123")          # salted
    assert not auth.check_password("x", "garbage") and not auth.check_password("x", "md5$1$a$b")


# ---------------------------------------------------------------- take over

def test_only_well_formed_events_are_played():
    got = control.clean([
        {"type": "click", "x": 10, "y": "20"}, {"type": "text", "text": "a" * 900}, {"type": "key", "key": "Enter"},
        {"type": "key", "key": "Control+a"}, {"type": "key", "key": "Shift+Tab"}, {"type": "key", "key": "F12"},
        {"type": "key", "key": "Control+Alt+Delete; rm"}, {"type": "eval", "js": "alert(1)"}, {"type": "click"},
        {"type": "scroll", "x": 1, "y": 2, "dy": 99999}, "junk",
    ])
    assert got == [{"type": "click", "x": 10.0, "y": 20.0}, {"type": "text", "text": "a" * control.MAX_TEXT},
                   {"type": "key", "key": "Enter"}, {"type": "key", "key": "Control+a"},
                   {"type": "key", "key": "Shift+Tab"}, {"type": "scroll", "x": 1.0, "y": 2.0, "dy": 3000.0}]


def test_take_over_routes(monkeypatch):
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: None)
    with TestClient(main.app) as c:
        t = db.create_task("Check my orders on the test shop", None, None)
        assert c.post(f"/api/tasks/{t['id']}/takeover").status_code == 409        # queued: no browser yet
        db.update_task(t["id"], status="running")
        assert c.post(f"/api/tasks/{t['id']}/input", json={"events": [{"type": "text", "text": "x"}]}).status_code == 409
        assert c.post(f"/api/tasks/{t['id']}/takeover").json()["takeover"] == "requested"
        got = db.get_task(t["id"])
        assert got["takeover"] == "requested" and got["paused"] is True          # the agent stops at its next step
        assert c.post(f"/api/tasks/{t['id']}/input", json={"events": [{"type": "text", "text": "hi"}]}).status_code == 204
        assert control.pop(t["id"]) == [{"type": "text", "text": "hi"}]
        # waiting for a login: "Cancel" before control came is not "done"...
        iid = db.open_interaction(t["id"], "question", "The task needs your login", {"tool": "login", "site": "shop"})
        assert c.delete(f"/api/tasks/{t['id']}/takeover").json()["ok"] is True
        assert db.interaction_answer(iid) is None
        # ...but giving back control after using it answers "done", so the agent uses the new sign-in
        db.update_task(t["id"], takeover="active")
        assert c.delete(f"/api/tasks/{t['id']}/takeover").json()["ok"] is True
        got = db.get_task(t["id"])
        assert got["takeover"] is None and got["paused"] is False
        assert db.interaction_answer(iid) == {"text": "done"}
        # a CAPTCHA question: giving back control after using it says "done, go on" too (user 7 Dec)
        iid = db.open_interaction(t["id"], "question", "The page shows a CAPTCHA. Take over and pass it.", {"tool": "ask_user"})
        db.update_task(t["id"], takeover="active")
        assert c.delete(f"/api/tasks/{t['id']}/takeover").json()["ok"] is True
        assert "Done: I did it myself" in db.interaction_answer(iid)["text"]


def test_take_over_sign_in_end_to_end(site_url):
    """The agent needs a login, the person takes over, types their own username and password into the live view
    (keys only, like a person would), gives control back; the agent goes on signed in, and the next task too."""
    for f in files.sessions_dir(None).glob("127.0.0.1.json"):
        f.unlink()

    def account_answer(page):
        return {"answer": "Membership level: Gold" if "Gold" in page else "Not signed in.",
                "sources": [site_url + "/account.html"]}

    llm = FakeLLM([
        ("go_to", {"url": site_url + "/signin.html"}),
        ("login", {"site": "127.0.0.1"}),
        ("go_to", {"url": site_url + "/account.html"}),
        ("finish", account_answer),
    ])
    t = db.create_task("What is my membership level on the test shop?", None, None)

    def person():
        end = time.time() + 60
        while time.time() < end and not ((db.pending_interaction(t["id"]) or {}).get("action") or {}).get("tool") == "login":
            time.sleep(0.1)
        main.take_over(t["id"])
        while time.time() < end and db.takeover_state(t["id"]) != "active":
            time.sleep(0.05)
        control.push(t["id"], control.clean([
            {"type": "key", "key": "Tab"}, {"type": "text", "text": "alice"},
            {"type": "key", "key": "Tab"}, {"type": "text", "text": "s3cret pass"}, {"type": "key", "key": "Enter"}]))
        time.sleep(1.5)                     # the page signs in and opens the account page
        main.give_back(t["id"])

    threading.Thread(target=person, daemon=True).start()
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done", out
    assert "Gold" in out["answer"], out["answer"]
    assert out["takeover"] is None
    saved = json.loads((files.sessions_dir(None) / "127.0.0.1.json").read_text(encoding="utf-8"))
    assert any(c["name"] == "shop_session" for c in saved["cookies"])
    steps = db.get_steps(t["id"])
    login = next(s for s in steps if s["tool"] == "login")
    assert login["ok"] and "saved login" in login["result"], login
    # nothing the person typed is kept anywhere in the task
    blob = json.dumps({"task": db.get_task(t["id"]), "steps": steps})
    assert "s3cret" not in blob and control.pop(t["id"]) == []

    # a new task (a new browser) is signed in from the saved login
    llm2 = FakeLLM([("go_to", {"url": site_url + "/account.html"}), ("finish", account_answer)])
    t2 = db.create_task("What is my membership level on the test shop?", None, None)
    out2 = run_task(t2["id"], llm=llm2, poll=0.1)
    assert out2["status"] == "done" and "Gold" in out2["answer"], out2


class _FakeBrowser:
    url = "https://shop.example/account"

    def __init__(self):
        self.played, self.saved_for, self.shots = [], [], 0

    def play(self, events):
        self.played += events
        return len(events)

    def save_live(self):
        self.shots += 1

    def save_login(self, sites):
        self.saved_for = sites
        return [s for s in sites if s]


def test_take_over_while_paused_tells_the_agent_to_look_again():
    from webagent import runner
    t = db.create_task("Compare two laptops", None, None)
    db.update_task(t["id"], status="paused", pause_requested=True, takeover="requested")
    b = _FakeBrowser()
    take = runner.Takeover(t["id"], b)
    control.push(t["id"], [{"type": "click", "x": 5, "y": 6}])
    assert take.tick() is True
    assert db.takeover_state(t["id"]) == "active" and b.played == [{"type": "click", "x": 5, "y": 6}] and b.shots
    db.update_task(t["id"], takeover=None)
    assert take.tick() is False                       # given back: sign-in saved, the agent told to look again
    assert b.saved_for == ["shop.example", ""]
    assert db.take_instructions(t["id"]) == [TAKEOVER_NOTE]
    assert db.get_task(t["id"])["current_url"] == b.url


def test_take_over_for_a_login_opens_the_sign_in_page_first():
    """The agent asks for the Gmail login before it opens any page: the browser is blank, so the person had
    nothing to click (production, 1 Dec). Take over now opens the site's sign-in page first."""
    from webagent import runner

    class Blank(_FakeBrowser):
        url = "about:blank"
        opened = []

        def goto(self, url):
            self.opened.append(url)
            self.url = "https://accounts.google.com/v3/signin/identifier"
            return "ok"

    t = db.create_task("Open my Gmail inbox", None, None)
    db.update_task(t["id"], status="waiting_user", takeover="requested")
    db.open_interaction(t["id"], "question", "The task needs your login for gmail.com.",
                        {"tool": "login", "site": "gmail.com", "url": "https://gmail.com"})
    b = Blank()
    take = runner.Takeover(t["id"], b)
    assert take.tick() is True
    assert b.opened == ["https://gmail.com"] and take.login_site == "gmail.com"
    assert db.get_task(t["id"])["current_url"].startswith("https://accounts.google.com/")
    take.tick()
    assert b.opened == ["https://gmail.com"]                 # only once, not on every tick
    # Already on the site: nothing is opened.
    t2 = db.create_task("Buy it", None, None)
    db.update_task(t2["id"], status="waiting_user", takeover="requested")
    db.open_interaction(t2["id"], "question", "Log in to shop.example.", {"tool": "login", "site": "shop.example"})
    b2 = _FakeBrowser()
    b2.goto = lambda url: (_ for _ in ()).throw(AssertionError("should not open"))
    assert runner.Takeover(t2["id"], b2).tick() is True


def test_logins_and_inbox_follow_the_task_owner(site_url):
    """A task of account U uses U's saved logins and U's inbox, never the shared ones."""
    uid = "owner-test"
    box = files.inbox(uid)
    box.mkdir(parents=True, exist_ok=True)
    (box / "mine.txt").write_text("only mine", encoding="utf-8")
    files.INBOX.mkdir(parents=True, exist_ok=True)
    (files.INBOX / "shared.txt").write_text("not mine", encoding="utf-8")
    llm = FakeLLM([("list_files", {}), ("finish", {"answer": "listed", "sources": []})])
    t = db.create_task("List my files", None, None, user_id=uid)
    out = run_task(t["id"], llm=llm, poll=0.1)
    assert out["status"] == "done", out
    listed = next(s for s in db.get_steps(t["id"]) if s["tool"] == "list_files")["result"]
    assert "mine.txt" in listed and "shared.txt" not in listed
    from webagent import runner
    assert runner.files.sessions_dir(uid).name == uid


def test_a_new_display_size_is_used_while_the_agent_waits():
    """The person picks 1440p while the agent waits for their answer: the browser changes at once."""
    from webagent import runner

    class Sized(_FakeBrowser):
        def __init__(self):
            super().__init__()
            self.viewport = (1280, 860)

        def set_viewport(self, size):
            changed = tuple(size) != self.viewport
            self.viewport = tuple(size)
            return changed

    t = db.create_task("Compare two laptops", None, None)
    db.update_task(t["id"], status="waiting_user")
    b = Sized()
    assert runner.apply_display(t["id"], b) is False and b.viewport == (1280, 860)   # nothing picked
    db.update_task(t["id"], display="1440p")
    take = runner.Takeover(t["id"], b)
    assert take.tick() is False                       # nobody drives, but the size still changes
    assert b.viewport == (2560, 1440) and b.shots == 1   # and the new picture is shown
    assert runner.apply_display(t["id"], b) is False and b.shots == 1   # the same size: nothing to do
