"""Many calls at once: each person's chat has its own desk, whatever comes first (webagent/talker/desks.py); what was
said is kept with the chat's job; the voice's settings; and the page's routes, with their owner checks."""
import json
import os
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("t2_agentic_voice")

from t2_agentic_voice import BoardContext, CallContext, ToolError  # noqa: E402
from t2_agentic_voice.events import CallEnded, CallStarted, UserTurnEnded  # noqa: E402
from talker_support import (_AT, CHAT, Ask, FakeClock, FakeWorker, Finish, KeptDesks, Step, caller,  # noqa: E402
                            in_a_loop, served, settle)

from webagent import auth  # noqa: E402
from webagent.api import main  # noqa: E402
from webagent.store import db  # noqa: E402
from webagent.talker import calls  # noqa: E402
from webagent.talker import settings as voice_settings  # noqa: E402
from webagent.talker.desks import ELSEWHERE, KEPT_S, LOCAL, Desks  # noqa: E402
from webagent.talker.tools import desk_tools  # noqa: E402

WORK = [Step(f"Reading page {n}", 30) for n in range(1, 8)]


class Phone:
    """Connected calls: the turns of ours and the typed words each one was asked for."""

    def __init__(self, desks: Desks) -> None:
        self.desks, self.open, self.rung, self.words = desks, set(), [], []
        desks.live = lambda call_id: self._live(call_id) if call_id in self.open else None

    def _live(self, call_id):
        from t2_agentic_voice import AppTurnEnd
        phone = self

        class Live:
            async def speak_up(self, *, urgent=False):
                ctx = phone.ctx(call_id, app=True)
                phone.rung.append((call_id, await phone.desks.board(ctx)))
                return AppTurnEnd(how="said", played=1.0, text="Told.")

            async def typed(self, text):
                phone.words.append((call_id, text))
                return AppTurnEnd(how="said", played=1.0, text="Okay.")

            async def withdraw(self):
                return True

        return Live()

    people: dict = {}

    def ctx(self, call_id, heard="", *, app=False, board=True):
        who = caller(*self.people[call_id])
        if app or board:
            return BoardContext(caller=who, call_id=call_id, language="en", heard=heard, app_turn=app)
        return CallContext(caller=who, call_id=call_id, language="en", heard=heard)

    async def connect(self, call_id, owner=LOCAL, conv=CHAT):
        self.people = {**self.people, call_id: (owner, conv)}
        self.open.add(call_id)
        await self.desks.observed(CallStarted(call_id=call_id, at=_AT))
        await settle()

    async def board(self, call_id, heard):
        return await self.desks.board(self.ctx(call_id, heard))

    async def tool(self, call_id, name, heard, **args):
        tools = {each.name: each for each in desk_tools(self.desks, "both")}
        return await tools[name].function(self.ctx(call_id, heard, board=False), **args)

    async def ended(self, call_id, heard, turn_id=0):
        await self.desks.observed(UserTurnEnded(call_id=call_id, turn_id=turn_id, at=_AT, heard=heard))
        await settle()

    async def says(self, call_id, heard, tool, turn_id=0, **args):
        """One turn: the talker reads the note, gives the order, and the turn ends."""
        note = await self.board(call_id, heard)
        await self.tool(call_id, tool, heard, **args)
        await self.ended(call_id, heard, turn_id)
        return note

    async def hang_up(self, call_id):
        self.open.discard(call_id)
        ended = CallEnded.model_construct(call_id=call_id, at=_AT, turn_id=None, report=None)
        await self.desks.observed(ended)
        await settle()


def phone(*jobs):
    """Desks whose every chat plays `jobs`, and a phone to call them with."""
    clock, workers = FakeClock(), {}

    def make(conv, owner):
        worker = workers[owner, conv] = FakeWorker(*[list(moves) for moves in jobs], clock=clock, name=f"{conv}-job")
        return worker

    desks = KeptDesks(make, clock=clock)
    line = Phone(desks)
    line.clock, line.workers = clock, workers
    return line


# ---------------------------------------------------------------- which desk

@in_a_loop
async def test_two_people_at_once_are_never_mixed():
    line = phone(WORK)
    await line.connect("call-a", "sara", "chat-a")
    await line.connect("call-b", "omar", "chat-b")
    note_a = await line.board("call-a", "find a lamp")
    await line.board("call-b", "book a hotel")
    await line.tool("call-b", "start_task", "book a hotel", message="book a hotel", say="Sure.")
    await line.tool("call-a", "start_task", "find a lamp", message="find a lamp", say="Sure.")
    await line.ended("call-b", "book a hotel")
    await line.ended("call-a", "find a lamp")
    assert "No job yet." in note_a
    jobs = {who: worker.snapshot().goal for who, worker in line.workers.items()}
    assert jobs == {("sara", "chat-a"): "find a lamp", ("omar", "chat-b"): "book a hotel"}
    assert '"find a lamp"' in await line.board("call-a", "how is it going")
    note_b = await line.board("call-b", "how is it going")
    assert '"book a hotel"' in note_b and "lamp" not in note_b
    await line.says("call-a", "only black ones", "change_task", 1, message="only black ones", say="Sure.")
    assert "black" not in line.workers["omar", "chat-b"].snapshot().goal
    await line.desks.look()
    assert sorted(line.desks.kept) == [("chat-a-job-1", "caller", "find a lamp"),
                                       ("chat-a-job-1", "caller", "only black ones"),
                                       ("chat-b-job-1", "caller", "book a hotel")]


@in_a_loop
async def test_one_persons_two_chats_have_a_desk_each():
    line = phone(WORK)
    await line.connect("call-1", "sara", "chat-1")
    await line.says("call-1", "find a lamp", "start_task", message="find a lamp", say="Sure.")
    await line.connect("call-2", "sara", "chat-2")
    assert "No job yet." in await line.board("call-2", "hello")


@in_a_loop
async def test_a_call_claimed_late_loses_nothing_that_happened_before():
    line = phone(WORK)
    await line.connect("call-1")
    await line.ended("call-1", "hello there")   # its events came before the page or the talker said whose call it is
    assert line.desks.place("call-1", LOCAL) is None
    assert line.desks.begin("call-1", LOCAL, CHAT)
    await settle()
    desk = line.desks.place("call-1", LOCAL).desk
    assert desk.bell.call_id == "call-1" and [each.text for each in desk.chat.lines] == ["hello there"]


@in_a_loop
async def test_the_talkers_first_note_claims_the_call_and_keeps_its_turn():
    """The order waits for the turn's end, so the claim must not forget the turn the note was read for."""
    line = phone(WORK)
    await line.connect("call-1")
    await line.says("call-1", "find a lamp", "start_task", message="find a lamp", say="Sure.")
    assert line.workers[None, CHAT].snapshot().goal == "find a lamp"
    assert line.desks.place("call-1", LOCAL).worker is line.workers[None, CHAT]


@in_a_loop
async def test_a_call_is_its_own_persons_and_stays_in_the_chat_it_began_in():
    line = phone(WORK)
    await line.connect("call-1", "sara", "chat-1")
    assert line.desks.begin("call-1", "sara", "chat-1") and line.desks.begin("call-1", "sara", "chat-1")
    assert not line.desks.begin("call-1", "sara", "chat-2") and not line.desks.begin("call-1", "omar", "chat-1")
    assert line.desks.place("call-1", "omar") is None
    assert line.desks.place("call-1", "sara").conv == "chat-1"


@in_a_loop
async def test_a_call_claimed_for_the_wrong_person_goes_where_its_token_says():
    line = phone(WORK)
    await line.connect("call-1", "sara", "chat-1")
    assert line.desks.begin("call-1", "omar", "chat-9")
    await line.says("call-1", "find a lamp", "start_task", message="find a lamp", say="Sure.")
    assert line.workers["sara", "chat-1"].snapshot().goal == "find a lamp"
    assert line.workers["omar", "chat-9"].snapshot() is None
    assert line.desks.place("call-1", "omar") is None


@in_a_loop
async def test_the_newest_call_of_a_chat_has_its_desk():
    line = phone(WORK)
    await line.connect("old")
    await line.says("old", "find a lamp", "start_task", message="find a lamp", say="Sure.")
    await line.connect("new")
    assert '"find a lamp"' in await line.board("new", "how is it going")
    assert await line.board("old", "hello") == ELSEWHERE
    with pytest.raises(ToolError, match="newer call"):
        await line.tool("old", "stop_task", "cancel it", they_said="cancel or drop the job", say="Okay.")
    await line.hang_up("old")
    assert line.desks.place("new", LOCAL).desk.bell.call_id == "new"


# ---------------------------------------------------------------- the loop

@in_a_loop
async def test_the_first_look_comes_before_the_first_note():
    line = phone(WORK)
    await line.connect("call-1")
    await line.board("call-1", "hello")
    assert line.workers[None, CHAT].looks == 1


@in_a_loop
async def test_what_goes_wrong_with_one_job_never_stops_the_others():
    line = phone([Ask("Which city?")])
    for call, who in (("call-a", "sara"), ("call-b", "omar")):
        await line.connect(call, who, f"chat-{who}")
        await line.board(call, "hello")
    line.workers["sara", "chat-sara"].fails = OSError("the database is away")
    await line.workers["omar", "chat-omar"].start("book a hotel")
    await line.desks.look()
    await line.desks.look()
    assert [call for call, note in line.rung if "Which city?" in note] == ["call-b"]
    line.workers["sara", "chat-sara"].fails = None
    before = line.workers["sara", "chat-sara"].looks
    await line.desks.look()
    assert line.workers["sara", "chat-sara"].looks == before + 1


@in_a_loop
async def test_only_a_chat_with_something_to_do_is_looked_at_and_an_idle_one_is_let_go():
    line = phone([Step("Looking", 5), Finish("150 riyals.")])
    await line.connect("call-1")
    await line.says("call-1", "find a lamp", "start_task", message="find a lamp", say="Sure.")
    await line.hang_up("call-1")
    worker = line.workers[None, CHAT]
    before = worker.looks
    await line.desks.look()
    assert worker.looks == before + 1   # no call, but the job it began is under way
    await line.clock.advance(10)
    await line.desks.look()
    before = worker.looks
    await line.desks.look()
    assert worker.looks == before and line.desks.place("call-1", LOCAL) is not None
    line.clock.time += KEPT_S
    await line.desks.look()
    assert line.desks.place("call-1", LOCAL) is None


@in_a_loop
async def test_a_person_who_calls_again_is_told_what_came_meanwhile_once():
    line = phone([Step("Looking", 5), Finish("150 riyals.")])
    await line.connect("first")
    await line.says("first", "find a lamp", "start_task", message="find a lamp", say="Sure.")
    await line.hang_up("first")
    await line.clock.advance(10)
    assert line.rung == []
    for call in ("second", "third"):
        await line.connect(call)
        assert line.desks.begin(call, LOCAL, CHAT)
        for _ in range(30):
            await line.clock.advance(1)
            await line.desks.look()
        await line.hang_up(call)
    assert [(call, "150 riyals." in note) for call, note in line.rung] == [("second", True)]


# ---------------------------------------------------------------- what was said, in the chat

@in_a_loop
async def test_lines_from_before_the_first_job_wait_for_it_and_later_ones_go_with_the_job_they_were_about():
    line = phone([Finish("150 riyals.")], WORK)
    await line.connect("call-1")
    line.desks.begin("call-1", LOCAL, CHAT)
    await line.ended("call-1", "\u200fhello   there", 0)
    await line.desks.look()
    assert line.desks.kept == []
    await line.says("call-1", "find a lamp", "start_task", 1, message="find a lamp", say="Sure.")
    await line.desks.look()
    job = f"{CHAT}-job"
    assert line.desks.kept == [(f"{job}-1", "caller", "hello there"), (f"{job}-1", "caller", "find a lamp")]
    await line.says("call-1", "now a hotel", "start_task", 2, message="now a hotel", say="Sure.")
    await line.desks.aclose()   # the last lines are kept too
    assert line.desks.kept[2:] == [(f"{job}-1", "caller", "now a hotel")]


def test_a_line_is_kept_in_the_chat_of_its_job():
    db.init_db()
    task = db.create_task("find a lamp", uuid.uuid4().hex[:12])

    @in_a_loop
    async def keep():
        await Desks(lambda conv, owner: None).keep_line(task["id"], "typed", "only black ones")

    keep()
    assert [(line["who"], line["text"]) for line in db.call_lines(task["id"])] == [("typed", "only black ones")]


# ---------------------------------------------------------------- the settings

@pytest.fixture()
def clean(monkeypatch, tmp_path):
    for name in [name for name in os.environ if name.startswith("T2V_")] + ["WA_VOICE_HEAR"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(voice_settings, "FOLDER", tmp_path / "voice")
    return monkeypatch


def test_the_settings_are_this_apps_unless_the_environment_sets_them(clean, tmp_path):
    ours = voice_settings.load()
    assert (ours.env, ours.stt.provider, ours.tts.provider, ours.llm.provider) == ("dev", "groq", "groq", "groq")
    assert ours.llm.model == voice_settings.settings.model and ours.llm.reasoning_effort == "medium"
    assert ours.stt.live_language == "detected" and ours.words.fixed_register == "saudi"
    assert ours.turns.second_look and ours.interruptions.yes_over_read_back and ours.noise.nearfield
    assert ours.guard.retry_claims and ours.limits.max_call_s == 3600 and "Gmail" in ours.words.vocabulary
    assert ours.storage.var_dir == tmp_path / "voice" and ours.groq.api_key.get_secret_value() == "test-key-not-real"
    made = (tmp_path / "voice" / "join_keys.json").read_text(encoding="utf-8")
    for name, value in {"LIMITS__IDLE_S": "60", "WORDS__SAUDI_FIRST": "false", "LLM__REASONING_EFFORT": "high",
                        "TURNS__SECOND_LOOK": "false"}.items():
        clean.setenv(f"T2V_{name}", value)
    clean.setattr(auth, "enabled", lambda: True)
    theirs = voice_settings.load()
    assert (theirs.env, theirs.limits.idle_s, theirs.limits.max_call_s) == ("prod", 60, 3600)
    assert not theirs.words.saudi_first and theirs.words.fixed_register is None and not theirs.turns.second_look
    assert theirs.llm.reasoning_effort == "high"
    assert (tmp_path / "voice" / "join_keys.json").read_text(encoding="utf-8") == made   # made once


@pytest.mark.parametrize("name", ["WA_VOICE_HEAR", "T2V_STT__PROVIDER"])
def test_elevenlabs_hears_only_when_it_is_chosen_by_name(clean, name):
    clean.setenv("T2V_ELEVENLABS__API_KEY", "made-up-key-for-a-test")
    assert voice_settings.load().stt.provider == "groq"
    clean.setenv(name, "elevenlabs")
    chosen = voice_settings.load()
    assert (chosen.stt.provider, chosen.stt.live_language, chosen.tts.provider) == ("elevenlabs", "detected", "groq")
    assert voice_settings.describe(chosen)["hear"] == "elevenlabs:scribe_v3"


def test_calls_are_off_without_a_key_or_when_turned_off(monkeypatch):
    assert not calls.available()   # WA_VOICE_CALL=0 (conftest.py)
    monkeypatch.setenv("WA_VOICE_CALL", "1")
    assert calls.available()
    monkeypatch.setattr(calls, "settings", SimpleNamespace(groq_api_key=""))
    assert not calls.available()


def test_the_librarys_routes_are_under_voice_and_start_nothing_by_themselves(clean):
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(calls.Calls().router(), prefix="/voice")
    with TestClient(app) as client:   # nothing starts with the routes: the app starts the voice itself (`running`)
        assert client.get("/voice/client/1/t2v-client.js").status_code == 503
        assert client.get("/voice/client/1/no-such-route/here").status_code == 404


# ---------------------------------------------------------------- the page's routes

@pytest.fixture()
def voice(monkeypatch):
    """The voice as it is served, but not started: no model is loaded, and the calls are a `Phone`'s."""
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: None)
    running = calls.Calls(served(), lambda conv, owner: FakeWorker([Step("Looking", 60)], name=f"{conv}-job"))
    running.phone = Phone(running.desks)
    monkeypatch.setattr(main, "CALLS", running)
    with TestClient(main.app) as client:
        client.portal.call(settle)
        monkeypatch.setattr(main, "_voice_started", True)
        monkeypatch.setattr(running.desks, "aclose", settle)
        running.client = client
        yield running


@pytest.fixture(autouse=True)
def not_started(monkeypatch):
    """The voice library's own start loads its models: never in these tests."""
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def nothing(self, app):
        yield

    monkeypatch.setattr(calls.Calls, "running", nothing)


def claims(token):
    import base64
    body = token.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))


def test_without_the_call_its_routes_say_so_and_the_old_ones_are_gone(monkeypatch):
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: None)
    with TestClient(main.app) as client:
        assert client.get("/api/health").json()["voice_call"] is False
        assert client.post("/api/voice/call/token", json={}).status_code == 503
        assert client.get("/api/voice/call/nope").status_code == 503
        for path in ("turn", "narrate", "speak", "said", "call/x/heard", "call/x/follow"):
            assert client.post(f"/api/voice/{path}", json={}).status_code in (404, 405)
        assert client.get("/api/voice").status_code == 404


def test_a_token_is_for_a_chat_and_makes_one_when_there_is_none(voice):
    given = voice.client.post("/api/voice/call/token", json={"language": "ar"}).json()
    assert len(given["conversation_id"]) == 12
    body = json.dumps(claims(given["token"]))
    assert given["conversation_id"] in body and "ar-SA" in body
    again = voice.client.post("/api/voice/call/token", json={"conversation_id": "chat-7"}).json()
    assert again["conversation_id"] == "chat-7"
    health = voice.client.get("/api/health").json()
    assert health["voice_call"] is True and set(health["voice"]) == {"hear", "talk", "speak"}


def test_a_whole_call_through_the_routes(voice):
    line, client, run = voice.phone, voice.client, voice.client.portal.call
    assert client.get("/api/voice/call/call-1").status_code == 404
    run(line.connect, "call-1", LOCAL, "chat-1")
    assert client.post("/api/voice/call/call-1/begin", json={"conversation_id": "chat-1"}).json() == {"ok": True}
    state = client.get("/api/voice/call/call-1").json()
    assert state == {"conversation_id": "chat-1", "task_id": None, "next_up": None}

    async def speak():
        await line.says("call-1", "find a lamp", "start_task", 0, message="Find a lamb", say="Sure.")
        await line.says("call-1", "and after it the weather", "start_task", 1, message="The weather", say="Sure.",
                        beside="after")

    run(speak)
    state = client.get("/api/voice/call/call-1").json()
    assert state == {"conversation_id": "chat-1", "task_id": "chat-1-job-1", "next_up": "and after it the weather"}
    assert client.post("/api/voice/call/call-1/drop_next").json() == {"ok": True}
    assert client.post("/api/voice/call/call-1/drop_next").status_code == 409
    assert client.get("/api/voice/call/call-1").json()["next_up"] is None

    typed = client.post("/api/voice/call/call-1/typed", json={"text": " only black ones ", "question_id": 4})
    assert typed.json() == {"ok": True}
    run(settle)
    assert line.words == [("call-1", "only black ones")]
    assert voice.desks.place("call-1", LOCAL).desk.turns.of("only black ones").question == 4
    assert client.post("/api/voice/call/call-1/typed", json={"text": "  "}).status_code == 422
    assert client.post("/api/voice/call/other/typed", json={"text": "hello"}).status_code == 404
    run(line.hang_up, "call-1")
    assert client.post("/api/voice/call/call-1/typed", json={"text": "hello"}).status_code == 409


def test_with_accounts_a_call_is_its_own_persons_only(voice, monkeypatch):
    db.init_db()
    people = {name: db.create_user(f"{name}-{uuid.uuid4().hex[:6]}@t2.sa", name, "x") for name in ("sara", "omar")}
    monkeypatch.setattr(auth, "enabled", lambda: True)
    now = {"who": "sara"}
    monkeypatch.setattr(auth, "user_for_token", lambda token: people[now["who"]])
    client, line = voice.client, voice.phone
    client.cookies.set(auth.COOKIE, "made-up")
    chat = client.post("/api/voice/call/token", json={}).json()["conversation_id"]
    db.create_task("find a lamp", chat, user_id=people["sara"]["id"])
    client.portal.call(line.connect, "call-1", people["sara"]["id"], chat)
    assert client.post("/api/voice/call/call-1/begin", json={"conversation_id": chat}).json() == {"ok": True}
    assert client.get("/api/voice/call/call-1").json()["conversation_id"] == chat
    now["who"] = "omar"
    assert client.post("/api/voice/call/token", json={"conversation_id": chat}).status_code == 404
    assert client.post("/api/voice/call/call-1/begin", json={"conversation_id": chat}).status_code == 404
    assert client.post("/api/voice/call/call-1/begin", json={"conversation_id": "omars"}).status_code == 404
    assert client.get("/api/voice/call/call-1").status_code == 404
    assert client.post("/api/voice/call/call-1/typed", json={"text": "stop it"}).status_code == 404
    assert client.post("/api/voice/call/call-1/drop_next").status_code == 404
    client.cookies.clear()
    monkeypatch.setattr(auth, "user_for_token", lambda token: None)
    assert client.get("/api/voice/call/call-1").status_code == 401
