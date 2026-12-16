"""Voice v2 (the live call on T2 Agentic Voice): the talker's tools act on the web agent as the caller, with the
same owner checks as the dashboard; approvals are read back from the real waiting step, and payments never pass."""
import uuid
from types import SimpleNamespace

import pytest

pytest.importorskip("t2_agentic_voice")

from t2_agentic_voice import ActionRejected, ToolError  # noqa: E402

from webagent import auth, voice_call  # noqa: E402
from webagent.api import main  # noqa: E402
from webagent.store import db  # noqa: E402


@pytest.fixture(scope="module")
def tools():
    return {t.name: t for t in voice_call.make_agent().tools}


@pytest.fixture(autouse=True)
def no_worker(monkeypatch):
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: None)


def ctx(subject="local", conv=None, heard="", words="yes, go ahead"):
    """What the package hands a tool or an action: the verified caller, the call id, the turn's words."""
    caller = SimpleNamespace(subject=subject, attributes={"conv": conv} if conv else {})
    return SimpleNamespace(caller=caller, call_id="call-" + uuid.uuid4().hex[:8], heard=heard, language="en",
                           consent=SimpleNamespace(words=words))


def run(tool, c, **args):
    return tool.function(c, **args)


def test_agent_declares_the_tools_and_the_approval_action(tools):
    assert set(tools) == {"task_status", "start_task", "tell_agent", "pause_task", "resume_task", "stop_task",
                          "decline_step", "approve_step"}
    assert type(tools["approve_step"]).__name__ == "Action"


def test_start_a_job_then_status_then_stop_it(tools):
    c = ctx(heard="find the cheapest flight from Amman to Riyadh")
    out = run(tools["start_task"], c, request="cheapest flight Amman to Riyadh")
    assert out["started"] is True
    state = voice_call.call_state(c.call_id)
    t = db.get_task(state["task"])
    assert t and t["conversation_id"] == state["conv"]
    assert t["request"].startswith("find the cheapest flight from Amman to Riyadh")   # the person's own words first
    st = run(tools["task_status"], c)
    assert st["status"] == "queued" and "Amman" in st["job"]
    with pytest.raises(ToolError):
        run(tools["start_task"], c, request="something else")
    run(tools["stop_task"], c)
    assert db.get_task(t["id"])["status"] == "cancelled"


def test_tell_agent_answers_the_agents_question(tools):
    c = ctx()
    run(tools["start_task"], c, request="book a table for two")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="waiting_user")
    db.open_interaction(tid, "question", "Which evening?")
    st = run(tools["task_status"], c)
    assert st["waiting_for"] == "question" and st["agent_asks"] == "Which evening?"
    assert run(tools["tell_agent"], c, message="Thursday")["as"] == "reply"
    assert db.pending_interaction(tid) is None


def test_approval_is_read_back_from_the_real_step_and_done_only_by_the_action(tools):
    c = ctx()
    run(tools["start_task"], c, request="send the form on the test site")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="waiting_approval")
    db.open_interaction(tid, "approval", "May I submit the contact form?",
                        {"tool": "click", "what": "Click Submit on the contact form"})
    with pytest.raises(ToolError):   # an approval never goes through tell_agent (it would count as a no)
        run(tools["tell_agent"], c, message="yes")
    action = tools["approve_step"]
    draft = action.draft(step="whatever the model thinks")
    checked = action.validate(c, draft)
    assert checked.step == "Click Submit on the contact form"   # the read-back says what really waits
    assert action.execute(c, checked).approved is True
    assert db.pending_interaction(tid) is None
    assert db.last_interaction(tid)["answer"]["approved"] is True


def test_a_changed_step_is_not_approved(tools):
    c = ctx()
    run(tools["start_task"], c, request="delete the old draft")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="waiting_approval")
    db.open_interaction(tid, "approval", "Delete?", {"what": "Delete draft A"})
    with pytest.raises(ActionRejected):
        tools["approve_step"].execute(c, tools["approve_step"].draft(step="Delete draft B"))
    assert db.pending_interaction(tid) is not None


def test_payments_are_never_approved_by_voice(tools):
    c = ctx()
    run(tools["start_task"], c, request="buy the cheapest charger")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="waiting_approval")
    db.open_interaction(tid, "approval", "Place the order?", {"tool": "click", "what": "Click Buy now and pay"})
    assert run(tools["task_status"], c)["approve_on_screen_only"] is True
    action = tools["approve_step"]
    with pytest.raises(ToolError):
        action.validate(c, action.draft(step="buy"))
    with pytest.raises(ActionRejected):
        action.execute(c, action.draft(step="Click Buy now and pay"))
    assert db.pending_interaction(tid) is not None
    run(tools["decline_step"], c, reason="not now")
    assert db.last_interaction(tid)["answer"]["approved"] is False


def test_with_accounts_a_caller_sees_only_their_own_chat(tools, monkeypatch):
    monkeypatch.setattr(auth, "enabled", lambda: True)
    a = db.create_user(f"a-{uuid.uuid4().hex[:6]}@example.com", "A", auth.hash_password("x" * 10))
    b = db.create_user(f"b-{uuid.uuid4().hex[:6]}@example.com", "B", auth.hash_password("x" * 10))
    ca = ctx(subject=a["id"])
    run(tools["start_task"], ca, request="read the news headlines")
    conv = voice_call.call_state(ca.call_id)["conv"]
    assert db.get_task(voice_call.call_state(ca.call_id)["task"])["user_id"] == a["id"]
    cb = ctx(subject=b["id"], conv=conv)   # B's call claims A's chat: B sees no job there
    assert run(tools["task_status"], cb)["job"] is None
    with pytest.raises(ToolError):
        run(tools["stop_task"], cb)
    with pytest.raises(ToolError):   # an unknown caller is refused
        run(tools["task_status"], ctx(subject="nobody"))


def test_token_route_is_off_without_the_call(monkeypatch):
    from fastapi.testclient import TestClient
    with TestClient(main.app) as client:
        assert client.get("/api/health").json()["voice_call"] is False
        assert client.post("/api/voice/call/token", json={}).status_code == 503
        assert client.get("/api/voice/call/nope").json() == {"conversation_id": None, "task_id": None}


# ---------------------------------------------------------------- the story speaks in the call's voice

def test_parts_cut_long_text_between_sentences():
    text = "One short sentence. " * 30
    parts = voice_call._parts(text.strip(), 100)
    assert all(len(p) <= 100 for p in parts)
    assert " ".join(parts) == text.strip()
    assert voice_call._parts("short", None) == ["short"]


def test_story_line_uses_the_call_voice_and_falls_back_to_groq(monkeypatch):
    import asyncio
    from webagent.api import main

    async def call_voice(text, arabic):
        return b"RIFF-call:" + text.encode()
    monkeypatch.setattr(main, "_voice_started", True)
    monkeypatch.setattr(main.voice_call, "speak", call_voice)
    monkeypatch.setattr(main.voice, "speak", lambda text: b"RIFF-groq")
    assert asyncio.run(main._speak("Hello there.")).startswith(b"RIFF-call:")

    async def broken(text, arabic):
        raise RuntimeError("ElevenLabs is down")
    monkeypatch.setattr(main.voice_call, "speak", broken)
    assert asyncio.run(main._speak("Hello there.")) == b"RIFF-groq"
    monkeypatch.setattr(main, "_voice_started", False)
    monkeypatch.setattr(main.voice_call, "speak", call_voice)
    assert asyncio.run(main._speak("Hello there.")) == b"RIFF-groq"   # no call running: the v1 voice


def test_hearing_strips_direction_marks(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    class Stt:
        async def transcribe(self, clip, *, language, prompt):
            assert clip.sample_rate == 16000 and language is None
            return SimpleNamespace(text="‫افتح موقع example.com‬", confidence=None)
    monkeypatch.setitem(voice_call._speech, "stt", Stt())
    words, confidence = asyncio.run(voice_call.transcribe(voice_call._wav(b"\x00\x00" * 1600, 16000)))
    assert words == "افتح موقع example.com" and confidence == 0.0
    import pytest
    with pytest.raises(ValueError):
        asyncio.run(voice_call.transcribe(b"not a wav"))


def test_story_is_told_by_the_call_chat_model_with_groq_as_backup(monkeypatch):
    import asyncio
    import threading
    from types import SimpleNamespace
    from webagent import voice
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    try:
        async def told(messages, max_tokens, temperature, reasoning):
            assert messages[0]["role"] == "system" and reasoning == "low"
            return '{"say": "I opened the weather page."}'
        monkeypatch.setattr(voice_call, "_tell", told)
        groq = SimpleNamespace(chat=lambda *a, **k: SimpleNamespace(text='{"say": "from groq"}'))
        monkeypatch.setattr(voice, "_talk_llm", lambda: groq)
        chat = voice_call.StoryChat(loop)
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        assert "weather" in chat.chat(msgs, json_mode=True, max_tokens=50, temperature=0.2, reasoning="low").text

        async def broken(*a):
            raise RuntimeError("timeout")
        monkeypatch.setattr(voice_call, "_tell", broken)
        assert chat.chat(msgs, json_mode=True, reasoning="low").text == '{"say": "from groq"}'
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_story_voice_keeps_lines_in_the_clause_cache(monkeypatch, tmp_path):
    import asyncio
    from datetime import datetime
    from t2_agentic_voice.ports import AudioChunk

    class Voice:
        name, asked, data_flow = "fake", [], None
        def max_chars(self, language): return 50
        async def check_language(self, language): return datetime.now()
        async def aclose(self): pass
        async def synthesize(self, text, *, language):
            self.asked.append(text)
            yield AudioChunk(pcm16=b"\x01\x00" * 2400, sample_rate=24000)

    fake = Voice()
    monkeypatch.setattr(voice_call, "STORY_CLAUSES", tmp_path)
    monkeypatch.setattr(voice_call, "_speech", {"tts": fake})

    async def twice():
        first = await voice_call.speak("Okay, the task is cancelled.", False)
        await asyncio.sleep(0.5)   # the cache writes in the background
        second = await voice_call.speak("Okay, the task is cancelled.", False)
        await voice_call.close_speech()
        return first, second
    first, second = asyncio.run(twice())
    assert first.startswith(b"RIFF") and first == second
    assert fake.asked == ["Okay, the task is cancelled."]   # the second time came from the cache


def test_talker_has_room_to_finish_a_longer_answer(monkeypatch):
    monkeypatch.delenv("T2V_LLM__MAX_OUTPUT_TOKENS", raising=False)
    assert voice_call.make_settings().llm.max_output_tokens == 2048   # 1024 cut "what can you do?" in the middle
    monkeypatch.setenv("T2V_LLM__MAX_OUTPUT_TOKENS", "3000")
    assert voice_call.make_settings().llm.max_output_tokens == 3000   # .env still wins


# ---------------------------------------------------------------- a new job only from what the caller said now

def test_a_job_from_earlier_in_the_call_is_not_started_on_words_that_hold_no_job(tools):
    c = ctx(heard="استمر.")
    with pytest.raises(ToolError, match="the caller said only to continue|Ask them"):
        run(tools["start_task"], c, request="أبي أعرف حالة الطقس في الأردن")
    c2 = ctx(heard="Fix the problem and tell me what the problem was and go ahead.")   # words for someone else
    with pytest.raises(ToolError, match="does not ask for this job"):
        run(tools["start_task"], c2, request="Find the current weather in Jordan now")
    assert voice_call.call_state(c2.call_id)["task"] is None


def test_continue_offers_the_chats_last_job_and_a_yes_starts_it(tools):
    first = ctx(heard="أبي أعرف وش حالة الطقس في الرياض وجدة")
    run(tools["start_task"], first, request="أبي أعرف حالة الطقس في الرياض وجدة")
    run(tools["stop_task"], first)
    conv = voice_call.call_state(first.call_id)["conv"]
    c = ctx(conv=conv, heard="استمر")
    with pytest.raises(ToolError, match="start it again"):
        run(tools["start_task"], c, request="أبي أعرف حالة الطقس في الأردن")
    c.heard = "ايه"
    out = run(tools["start_task"], c, request="أبي أعرف وش حالة الطقس في الرياض وجدة")
    assert out["started"] and db.get_task(voice_call.call_state(c.call_id)["task"])["request"] == \
        "أبي أعرف وش حالة الطقس في الرياض وجدة"   # the chat's last job, not a guess


def test_a_job_said_over_two_turns_still_starts(tools):
    c = ctx(heard="under 800 dollars please")
    assert run(tools["start_task"], c, request="Search Amazon for Lenovo laptops under 800 dollars")["started"]


# ---------------------------------------------------------------- the caller moves on to a new job


def test_a_new_job_while_one_runs_stops_the_old_one_and_starts_the_new(tools):
    """Live 1 Dec: the caller asked for a new job and the call only asked "stop the weather job first?"."""
    c = ctx(heard="أبي أعرف وش حالة الطقس في الرياض الحين")
    run(tools["start_task"], c, request="أبي أعرف حالة الطقس في الرياض")
    old = voice_call.call_state(c.call_id)["task"]
    db.update_task(old, status="running")
    c.heard = "أبي أعرف كم عدد سكان مدينة الدمام"
    out = run(tools["start_task"], c, request="كم عدد سكان مدينة الدمام")
    assert out["started"] and "الرياض" in out["stopped_job"]
    new = voice_call.call_state(c.call_id)["task"]
    assert new != old and db.cancel_requested(old)
    assert db.get_task(new)["conversation_id"] == db.get_task(old)["conversation_id"]


def test_the_same_job_or_a_waiting_question_is_not_replaced(tools):
    c = ctx(heard="find the cheapest flight from Amman to Riyadh")
    run(tools["start_task"], c, request="find the cheapest flight from Amman to Riyadh")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="running")
    with pytest.raises(ToolError, match="already doing this job"):
        run(tools["start_task"], c, request="find the cheapest flight from Amman to Riyadh")
    db.update_task(tid, status="waiting_user")
    db.open_interaction(tid, "question", "Which day?")
    c.heard = "find hotels in Riyadh"
    with pytest.raises(ToolError, match="waits for the caller's answer"):
        run(tools["start_task"], c, request="find hotels in Riyadh")
    assert not db.cancel_requested(tid) and voice_call.call_state(c.call_id)["task"] == tid


def test_a_follow_up_word_with_and_joined_still_counts():
    assert voice_call._shared("حالة الطقس في جدة", "طيب، وجدة؟") == 1


def test_a_job_that_already_has_its_answer_is_left_to_finish(tools):
    """Scenario 1 Dec: the Riyadh weather was told, then cancelled during its last check by the next job."""
    c = ctx(heard="أبي أعرف وش حالة الطقس في الرياض الحين")
    run(tools["start_task"], c, request="أبي أعرف حالة الطقس في الرياض")
    old = voice_call.call_state(c.call_id)["task"]
    db.update_task(old, status="running")
    db.add_step(old, node="act", tool="finish", args={"answer": "20 C"}, why="answer", result="ok", ok=True)
    c.heard = "أبي أعرف كم عدد سكان مدينة الدمام"
    out = run(tools["start_task"], c, request="كم عدد سكان مدينة الدمام")
    assert out["started"] and "stopped_job" not in out
    assert not db.cancel_requested(old) and voice_call.call_state(c.call_id)["task"] != old


def test_a_short_follow_up_with_a_joined_and_tells_the_agent():
    assert "جدة" in voice_call._and_hint("طيب، وجدة؟", {"conv": "x"})
    assert voice_call._and_hint("طيب، وجدة؟", {"conv": None}) == ""          # nothing earlier to follow up
    assert voice_call._and_hint("أبي أعرف كم عدد سكان مدينة الدمام ووجدة والرياض", {"conv": "x"}) == ""   # not short


def test_wait_pauses_the_job_and_a_clear_cancel_stops_it(tools):
    """Scenario 1 Dec: "استنى شوي، وقف مؤقت" came out of speech-to-text as "انتظر قليلًا، أوقف، توقف" and was cancelled."""
    c = ctx(heard="أبي أعرف كم عدد سكان مدينة أبها")
    run(tools["start_task"], c, request="كم عدد سكان مدينة أبها")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="running")
    c.heard = "انتظر قليلًا، أوقف، توقف."
    assert run(tools["stop_task"], c)["done"] == "pause"
    assert db.pause_requested(tid) and not db.cancel_requested(tid)
    c.heard = "خلاص ما أبيه، ألغه."
    assert run(tools["stop_task"], c)["done"] == "cancel" and db.cancel_requested(tid)


def test_a_short_and_follow_up_while_a_job_runs_is_added_to_it(tools):
    c = ctx(heard="أبي أعرف وش حالة الطقس في الرياض الحين")
    run(tools["start_task"], c, request="حالة الطقس في الرياض الحين")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="running")
    c.heard = "طيب، وجدة؟"
    out = run(tools["start_task"], c, request="حالة الطقس في جدة الحين")
    assert out["started"] is False and "الرياض" in out["added_to_running_job"]
    assert not db.cancel_requested(tid) and voice_call.call_state(c.call_id)["task"] == tid
    assert any("جدة" in x for x in db.take_instructions(tid))


def test_continue_after_a_filler_word_is_still_continue():
    assert voice_call.CONTINUE.match("تمام، كمل.") and voice_call.CONTINUE.match("ok, go on")
    assert not voice_call.CONTINUE.match("كمل البحث عن رحلات إلى دبي")


def test_story_voice_tries_once_more_when_the_connection_drops(monkeypatch, tmp_path):
    """Scenario 1 Dec: "The connection to the provider was lost" once, and the line went to the other voice."""
    import asyncio
    from datetime import datetime
    from t2_agentic_voice.ports import AudioChunk

    class Voice:
        name, tries, data_flow = "fake", 0, None
        def max_chars(self, language): return 200
        async def check_language(self, language): return datetime.now()
        async def aclose(self): pass
        async def synthesize(self, text, *, language):
            self.tries += 1
            if self.tries == 1:
                raise ConnectionError("The connection to the provider was lost.")
            yield AudioChunk(pcm16=b"\x01\x00" * 2400, sample_rate=24000)

    fake = Voice()
    monkeypatch.setattr(voice_call, "STORY_CLAUSES", tmp_path)
    monkeypatch.setattr(voice_call, "_speech", {"tts": fake})

    async def once():
        try:
            return await voice_call.speak("Still on it, one moment.", False)
        finally:
            await voice_call.close_speech()
    assert asyncio.run(once()).startswith(b"RIFF") and fake.tries == 2


# ---------------------------------------------------------------- step 1: one truth for the chat and the call

def test_the_task_store_knows_the_type_of_the_agents_question():
    from webagent import task_view
    assert task_view.question_type("What is your email address?") == ("email", [])
    assert task_view.question_type("ما هو تاريخ ميلادك؟")[0] == "date"
    assert task_view.question_type("What's your mobile number?")[0] == "phone"
    assert task_view.question_type("Marital status (Single / Married / Divorced)?") == (
        "choice", ["Single", "Married", "Divorced"])
    assert task_view.question_type("Date of birth (dd/mm/yyyy)?")[0] == "date"   # a format, not choices
    assert task_view.question_type("The form asks:\n1. Name\n2. Email\n3. Phone")[0] == "list"
    assert task_view.question_type("What is your full name?")[0] == "text"


def test_an_answer_that_cannot_fit_the_question_is_caught_in_code():
    """Hosted 8 Dec: one unclear word ("باسمي") went to the agent as the caller's email."""
    from webagent import task_view
    email = {"kind": "question", "type": "email"}
    assert task_view.check_answer(email, "باسمي")
    assert not task_view.check_answer(email, "saif at gmail dot com")
    assert not task_view.check_answer(email, "saif@gmail.com")
    assert not task_view.check_answer(email, "skip")            # skipping is always an answer
    date = {"kind": "question", "type": "date"}
    assert task_view.check_answer(date, "yes please") and not task_view.check_answer(date, "21 February 2004")
    assert not task_view.check_answer(date, "واحد وعشرين اثنين ألفين وأربعة")
    assert not task_view.check_answer({"kind": "question", "type": "text"}, "anything")


def test_what_was_typed_in_the_chat_reaches_the_voice_as_news(tools):
    """Local 8 Dec: the voice asked for a link and an answer the caller had already given in the chat."""
    c = ctx(heard="fill the job form for me")
    run(tools["start_task"], c, request="fill the job form for me")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="waiting_user")
    db.open_interaction(tid, "question", "What is your full name?")
    st = run(tools["task_status"], c)
    assert st["state"] == "waiting_for_answer" and st["answer_type"] == "text"
    assert [n for n in st.get("news", []) if "The agent asks" in n["what"]]   # a new question: said now
    # The caller types the answer in the chat box; the agent moves on and asks the next question
    main.say(tid, main.SayIn(text="Saif Ali"))
    db.add_step(tid, "execute", "ask_user", {"question": "What is your full name?"}, result="The person answered: Saif Ali")
    db.open_interaction(tid, "question", "What is your email address?")
    st = run(tools["task_status"], c)
    news = " | ".join(n["what"] for n in st["news"] if n["priority"] == "now")
    assert "typed in the chat" in news and "Saif Ali" in news and "email" in news
    assert st["answer_type"] == "email"
    assert "news" not in run(tools["task_status"], c)   # told once: nothing new now


def test_the_voice_never_passes_an_answer_that_cannot_be_an_email(tools):
    c = ctx(heard="fill the job form")
    run(tools["start_task"], c, request="fill the job form")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="waiting_user")
    db.open_interaction(tid, "question", "What is your email address?")
    bad = ctx(heard="باسمي")
    bad.call_id = c.call_id
    with pytest.raises(ToolError, match="email"):
        run(tools["tell_agent"], bad, message="باسمي")
    assert db.pending_interaction(tid)["kind"] == "question"   # still waiting: nothing wrong was passed
    good = ctx(heard="saif at gmail dot com")
    good.call_id = c.call_id
    out = run(tools["tell_agent"], good, message="saif@gmail.com")
    assert out["told"] is False and out["heard"] == "saif@gmail.com"   # read back first
    yes = ctx(heard="ايوه صح")
    yes.call_id = c.call_id
    assert run(tools["tell_agent"], yes, message="نعم")["told"] is True
    assert db.pending_interaction(tid) is None


def test_finished_is_not_succeeded(tools):
    """A job that ended is not always a job that worked: the voice must not say "sent" for a failed form."""
    c = ctx(heard="send the contact form")
    run(tools["start_task"], c, request="send the contact form")
    tid = voice_call.call_state(c.call_id)["task"]
    run(tools["task_status"], c)
    db.update_task(tid, status="failed", error="The form did not open.")
    st = run(tools["task_status"], c)
    assert st["finished"] is True and st["succeeded"] is False and st["state"] == "failed"
    assert any(n["priority"] == "now" and "failed" in n["what"] for n in st["news"])


def test_a_question_said_aloud_on_screen_is_not_asked_again(tools):
    c = ctx(heard="fill the form")
    run(tools["start_task"], c, request="fill the form")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="waiting_user")
    qid = db.open_interaction(tid, "question", "What is your full name?")
    assert "caller_heard_question" not in run(tools["task_status"], c)
    assert main.voice_said(main.SaidIn(task_id=tid, question_id=qid))["ok"] is True
    assert run(tools["task_status"], c)["caller_heard_question"] is True
    assert main.voice_said(main.SaidIn(task_id=tid, question_id=qid + 99))["ok"] is False   # not the open one


def test_what_is_said_on_the_call_shows_in_the_chat(tools):
    c = ctx(heard="find the weather in Riyadh")
    run(tools["start_task"], c, request="the weather in Riyadh")
    tid = voice_call.call_state(c.call_id)["task"]
    voice_call.save_line(c.call_id, "caller", "‫وش الطقس في الرياض؟‬")
    voice_call.save_line(c.call_id, "voice", "أبشر، أشوف لك الحين.")
    voice_call.save_line(c.call_id, "voice", "   ")   # nothing said: nothing kept
    lines = main.get_task(tid)["call_lines"]
    assert [(x["who"], x["text"]) for x in lines] == [("caller", "وش الطقس في الرياض؟"), ("voice", "أبشر، أشوف لك الحين.")]


def _waiting_form(tools, question="Please provide your Full Name for the form:"):
    link = "https://docs.google.com/forms/d/e/abc123/viewform"
    c = ctx(heard=link)
    run(tools["start_task"], c, request=link)
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="waiting_user")
    db.open_interaction(tid, "question", question)
    return c, tid, link


def test_a_spoken_answer_reaches_the_agent_even_when_the_talker_forgets(tools):
    """Local 8 Dec: the caller said "اسمي سيف جمال"; the talker said "got the name, send me the form" and never
    passed it on. The server now passes spoken answers in code, as the chat box does with typed ones."""
    c, tid, _ = _waiting_form(tools)
    assert voice_call.relay_spoken_answer(c.call_id, "‫اسمي سيف جمال.‬") is True
    assert db.pending_interaction(tid) is None
    with db.session() as s:
        got = s.query(db.Interaction).filter_by(task_id=tid).one().answer
    assert got == {"text": "اسمي سيف جمال."}
    # The talker passes the same words a moment later: not a second time
    again = ctx(heard="اسمي سيف جمال")
    again.call_id = c.call_id
    out = run(tools["tell_agent"], again, message="سيف جمال")
    assert out["told"] is True and "already" in out["note"]
    assert not db.has_instructions(tid)


def test_words_that_are_not_an_answer_are_left_to_the_talker(tools):
    c, tid, link = _waiting_form(tools)
    for words in ("وش قال؟", "انتظر شوي", "كمل", "تمام", link, "can you repeat that"):
        assert voice_call.relay_spoken_answer(c.call_id, words) is False, words
    assert db.pending_interaction(tid)["kind"] == "question"
    c2, tid2, _ = _waiting_form(tools, "What is your email address?")
    assert voice_call.relay_spoken_answer(c2.call_id, "باسمي") is False   # cannot be an email
    assert voice_call.relay_spoken_answer(c2.call_id, "saif at gmail dot com") is True
    c3, tid3, _ = _waiting_form(tools, "Do you agree to the terms? (Yes / No)")
    assert voice_call.relay_spoken_answer(c3.call_id, "yes") is True        # here a yes is the answer


def test_the_jobs_own_link_typed_again_is_not_an_answer(tools):
    """Local 8 Dec: the form's link, pasted again in the chat, became the answer to "What is your full name?"."""
    from fastapi import HTTPException
    _, tid, link = _waiting_form(tools)
    with pytest.raises(HTTPException) as e:
        main.reply(tid, main.ReplyIn(text=link))
    assert e.value.status_code == 409 and "answer its question" in e.value.detail
    with pytest.raises(HTTPException):
        main.say(tid, main.SayIn(text=link + " "))
    assert db.pending_interaction(tid)["kind"] == "question"
    assert main.reply(tid, main.ReplyIn(text="Saif Jamal"))["ok"] is True


def test_the_narrator_asks_only_the_agents_question():
    """Local 8 Dec: asked for the full name, the narrator said "after your email, can you give me your mobile?"."""
    from webagent import voice

    class Says:
        def __init__(self, text):
            self.text = text

        def chat(self, *a, **k):
            return SimpleNamespace(text='{"say": "%s"}' % self.text)

    q = "Please provide your Full Name for the form:"
    assert voice.ask_in_language(q, True, Says("ممكن تعطيني اسمك الكامل؟")) == "ممكن تعطيني اسمك الكامل؟"
    made_up = voice.ask_in_language(q, True, Says("حلو، بعد بريدك الإلكتروني، ممكن تعطيني رقم جوالك؟"))
    assert "جوال" not in made_up and q in made_up                      # refused: the agent's own words are said
    assert voice.ask_in_language("وش اسمك الكامل؟", True, Says("x")) == "وش اسمك الكامل؟"   # same language: no model
    task = {"request": "form", "status": "waiting_user", "steps": [],
            "pending": {"id": 1, "kind": "question", "message": q}}
    text, _ = voice.narrate(task, 0, "waiting_user", [], llm=Says("حلو، بعد بريدك، وش رقم جوالك؟"), language="ar")
    assert "جوال" not in text and "Full Name" in text


# ---------------------------------------------------------------- steps 2-4: read back, screen, language, hearing

def test_spoken_numbers_and_emails_become_the_value_typed():
    from webagent import task_view as tv
    assert tv.spoken_number("أربعة") == "4" and tv.spoken_number("أربعون") == "40"
    assert tv.spoken_number("واحد وعشرين") == "21" and tv.spoken_number("forty two") == "42"
    assert tv.spoken_number("عندي ٤ سنوات") == "4" and tv.spoken_number("ثلاث عشر") == "13"
    assert tv.spoken_number("خمسطعش سنة") == "15" and tv.spoken_number("ما أدري") == ""
    email = {"kind": "question", "type": "email"}
    assert tv.heard_value(email, "Emaily: sfjamal@gmail.com") == "sfjamal@gmail.com"
    assert tv.heard_value(email, "saif jamal at gmail dot com") == "saifjamal@gmail.com"
    assert tv.heard_value({"type": "date"}, "21/2/2004.") == "21/2/2004"
    assert tv.reply_to_read_back("ايوه صح") == "yes" and tv.reply_to_read_back("لا") == "no"
    assert tv.reply_to_read_back("لا، أربعة") == ""   # a correction: the new value counts


def test_a_misheard_number_is_read_back_and_corrected_before_it_is_typed(tools):
    """Local 8 Dec: "أربعة" (4 years) was heard as "أربعون" and typed as 40; the correction was lost."""
    c, tid, _ = _waiting_form(tools, "Please enter your Years of Professional Experience:")
    assert voice_call.relay_spoken_answer(c.call_id, "أربعون.") is True
    assert db.pending_interaction(tid) is not None                 # held: not typed yet
    heard = voice_call.draft_state(c.call_id)
    assert heard["value"] == "40" and heard["tries"] == 0
    assert main.voice_call_state(c.call_id)["heard"]["value"] == "40"   # the screen shows it at once
    assert voice_call.relay_spoken_answer(c.call_id, "لا، أربعة") is True
    assert voice_call.draft_state(c.call_id)["value"] == "4"
    assert voice_call.relay_spoken_answer(c.call_id, "صح") is True
    assert db.pending_interaction(tid) is None and voice_call.draft_state(c.call_id) is None
    with db.session() as s:
        assert s.query(db.Interaction).filter_by(task_id=tid).one().answer == {"text": "4"}


def test_the_screen_yes_and_no_decide_the_heard_value(tools):
    c, tid, _ = _waiting_form(tools, "What is your email address?")
    voice_call.relay_spoken_answer(c.call_id, "saif at gmail dot com")
    d = voice_call.draft_state(c.call_id)
    out = main.voice_call_heard(c.call_id, main.DraftIn(ok=False, id=d["id"]))
    assert out["status"] == "cleared" and voice_call.draft_state(c.call_id) is None
    voice_call.relay_spoken_answer(c.call_id, "saif at hotmail dot com")
    voice_call.relay_spoken_answer(c.call_id, "لا")
    voice_call.relay_spoken_answer(c.call_id, "saif at outlook dot com")
    d = voice_call.draft_state(c.call_id)
    assert d["tries"] == 2 and d["offer"] == "spell"                # second miss: spell it
    assert main.voice_call_heard(c.call_id, main.DraftIn(ok=True, id="old"))["status"] == "gone"
    assert main.voice_call_heard(c.call_id, main.DraftIn(ok=True, id=d["id"]))["status"] == "passed"
    assert db.pending_interaction(tid) is None


def test_a_question_about_sending_is_never_answered_by_a_misheard_word(tools):
    """Local 8 Dec: "أرسل" was heard as "أسفل" and went to the agent as the answer to "send it now?"."""
    c, tid, _ = _waiting_form(tools, "هل تريد إرسال النموذج الآن أم تعديل شيء آخر؟")
    assert voice_call.relay_spoken_answer(c.call_id, "أسفل.") is False
    assert db.pending_interaction(tid)["kind"] == "question"


def test_a_tool_call_written_as_text_is_never_said_or_shown(tools):
    """Local 8 Dec: '<action tool="tell_agent">{...}</action>' was spoken and shown in the chat."""
    s = voice_call.make_settings()
    assert s.guard.drop_stage_notes and s.guard.plain_speech      # the package never says a tag
    assert s.words.fixed_register == "saudi" and "Gmail" in s.words.vocabulary
    c = ctx(heard="the weather in Riyadh")
    run(tools["start_task"], c, request="the weather in Riyadh")
    tid = voice_call.call_state(c.call_id)["task"]
    voice_call.save_line(c.call_id, "voice", r'ثواني. <action tool="start_task">{"request":"x"}<\/action>تم، بدأت.')
    assert main.get_task(tid)["call_lines"][-1]["text"] == "ثواني. تم، بدأت."


# ---------------------------------------------------------------- Siri step 1: form slots with fixed statuses

def _form_snap():
    return SimpleNamespace(url="https://docs.google.com/forms/d/x/viewform", refs={
        "e1": {"role": "input:text", "name": "Full Name", "type": "text", "value": "Saif Ali"},
        "e2": {"role": "input:email", "name": "Email Address", "type": "email", "value": ""},
        "e3": {"role": "input:text", "name": "Date of Birth", "type": "text", "value": ""},
        "e4": {"role": "input:text", "name": "Mobile Number", "type": "text", "value": ""},
        "e5": {"role": "input:radio", "name": "Single", "group": "Marital Status", "checked": False},
        "e6": {"role": "input:radio", "name": "Married", "group": "Marital Status", "checked": False},
        "e7": {"role": "button", "name": "Submit"},
    })


def test_form_slots_have_siri_statuses_and_real_types():
    from webagent.agent.graph import form_slots
    slots = {s["field"]: s for s in form_slots(_form_snap())}
    assert set(slots) == {"Full Name", "Email Address", "Date of Birth", "Mobile Number", "Marital Status"}
    assert slots["Full Name"]["status"] == "success" and slots["Full Name"]["value"] == "Saif Ali"
    assert slots["Email Address"] == {"field": "Email Address", "type": "email", "status": "needs_value"}
    assert slots["Date of Birth"]["type"] == "date"          # 8 Dec: a birthday was taken as a phone number
    assert slots["Mobile Number"]["type"] == "phone"
    assert slots["Marital Status"]["status"] == "needs_choice"
    assert slots["Marital Status"]["choices"] == ["Single", "Married"]


def test_asked_field_names_the_one_field_a_question_is_about():
    from webagent.agent.graph import asked_field, form_slots
    slots = form_slots(_form_snap())
    assert asked_field(slots, "Great! What's your date of birth?") == "Date of Birth"
    assert asked_field(slots, "And your email?") == "Email Address"
    assert asked_field(slots, "Are you single or married?") == "Marital Status"
    assert asked_field(slots, "What do you think of the weather?") == ""


def test_a_filled_field_is_never_asked_again():
    from webagent.agent.graph import _asks_filled_field
    c = SimpleNamespace(snap=_form_snap())
    assert "already holds" in _asks_filled_field(c, "What's your full name?")
    assert _asks_filled_field(c, "Is Saif Ali your full name, or should I change it?") == ""
    assert _asks_filled_field(c, "What's your email address?") == ""


def test_the_question_takes_its_type_from_the_field_not_its_words():
    from webagent import task_view
    from webagent.agent.graph import form_slots
    slots = form_slots(_form_snap())
    pending = {"id": 7, "kind": "question", "message": "What's your mobile birthday date?",
               "action": {"tool": "ask_user", "form": slots, "field": "Date of Birth"}}
    q = task_view.question_of("t-slots", pending)
    assert q["field"] == "Date of Birth" and q["type"] == "date"
    pick = task_view.question_of("t-slots", {**pending, "message": "Single or married?",
                                             "action": {**pending["action"], "field": "Marital Status"}})
    assert pick["type"] == "choice" and pick["choices"] == ["Single", "Married"]
    form = task_view.form_of(pending)
    assert {"field": "Full Name", "status": "success", "value": "Saif Ali", "type": "text"} in form
    assert task_view.form_of({"action": {}}) is None


def test_the_voice_sees_which_fields_are_filled_and_which_are_left(tools):
    from webagent.agent.graph import form_slots
    c = ctx(heard="fill the job form for me")
    run(tools["start_task"], c, request="fill the job form for me")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="waiting_user")
    db.open_interaction(tid, "question", "Nice! When were you born?",
                        {"tool": "ask_user", "form": form_slots(_form_snap()), "field": "Date of Birth"})
    st = run(tools["task_status"], c)
    assert st["asks_for_field"] == "Date of Birth" and st["answer_type"] == "date"
    assert st["form_filled"] == {"Full Name": "Saif Ali"}
    assert st["form_left"] == ["Email Address", "Date of Birth", "Mobile Number", "Marital Status"]


# ---------------------------------------------------------------- Siri step 2: one clear command per turn

MARITAL = {"choices": ["Single", "Married", "Divorced", "Widowed"]}
FORM = [{"field": "Full Name", "status": "success", "type": "text"},
        {"field": "Email Address", "status": "success", "type": "email"},
        {"field": "Mobile Number", "status": "needs_value", "type": "phone"}]
# (what the caller said, the question's choices, the command, its value)
TURNS = [
    ("cancel", None, "cancel", None), ("never mind", None, "cancel", None), ("خلاص", None, "cancel", None),
    ("لا بس", None, "cancel", None), ("ألغها", None, "cancel", None), ("forget it", None, "cancel", None),
    ("wait", None, "wait", None), ("لحظة", None, "wait", None), ("كمل", None, "continue", None),
    ("yes", None, "yes", None), ("ايه", None, "yes", None), ("صح", None, "yes", None),
    ("no", None, "no", None), ("لا", None, "no", None),
    ("لا، أربعة", None, "correction", "أربعة"), ("no, 0781234567", None, "correction", "0781234567"),
    ("I mean Sara", None, "correction", "Sara"), ("أقصد سارة", None, "correction", "سارة"),
    ("actually it's 4", None, "correction", "4"),
    ("the second one", MARITAL, "pick", "Married"), ("الثاني", MARITAL, "pick", "Married"),
    ("the last one", MARITAL, "pick", "Widowed"), ("married", MARITAL, "pick", "Married"),
    ("single please", MARITAL, "pick", "Single"), ("marid", MARITAL, "pick", "Married"),
    ("change my email to a@b.com", None, "change", "a@b.com"), ("غير الايميل إلى a@b.com", None, "change", "a@b.com"),
    ("what?", None, "ask_back", None), ("وش قال؟", None, "ask_back", None),
    ("سيف جمال", None, "answer", "سيف جمال"), ("saif at gmail dot com", None, "answer", "saif at gmail dot com"),
]


@pytest.mark.parametrize("words,question,cmd,value", TURNS)
def test_each_turn_becomes_one_clear_command(words, question, cmd, value):
    from webagent.voice_turns import command
    got = command(words, question, FORM)
    assert got["cmd"] == cmd, got
    if value is not None:
        assert got["value"] == value


def test_a_close_name_is_read_back_and_a_place_is_sure():
    from webagent.voice_turns import pick_choice
    assert pick_choice("marid", MARITAL["choices"]) == ("Married", False)
    assert pick_choice("the third one", MARITAL["choices"]) == ("Divorced", True)
    assert pick_choice("banana", MARITAL["choices"]) == ("", False)


def test_cancel_is_never_written_into_a_field(tools):
    c, tid, _ = _waiting_form(tools)
    for words in ("cancel", "خلاص", "لا بس", "never mind"):
        assert voice_call.relay_spoken_answer(c.call_id, words) is False, words
    assert db.pending_interaction(tid)["kind"] == "question"


def test_the_second_one_goes_to_the_agent_as_the_real_option(tools):
    c, tid, _ = _waiting_form(tools, "What is your marital status? (Single / Married / Divorced)")
    assert voice_call.relay_spoken_answer(c.call_id, "the second one") is True
    with db.session() as s:
        got = s.query(db.Interaction).filter_by(task_id=tid).one().answer
    assert got["text"] == "Married"


def test_a_close_option_waits_for_a_yes(tools):
    c, tid, _ = _waiting_form(tools, "What is your marital status? (Single / Married / Divorced)")
    assert voice_call.relay_spoken_answer(c.call_id, "marid") is True
    assert db.pending_interaction(tid) is not None                       # not passed yet
    assert voice_call.draft_state(c.call_id)["value"] == "Married"       # "Did you mean Married?" on screen too
    assert voice_call.relay_spoken_answer(c.call_id, "yes") is True
    assert db.pending_interaction(tid) is None


# ---------------------------------------------------------------- Siri step 3: the reply's language, in code

def test_the_reply_language_is_chosen_in_code():
    from webagent.voice_turns import reply_language
    assert reply_language("ok", "en") == "en"                              # short: keeps the call's language
    assert reply_language("Saif", "ar") == "ar"
    assert reply_language("I want to fill the job form please", "ar") == "en"
    assert reply_language("ابغى اعبي الفورم وهذا ايميلي saif@gmail.com", "en") == "ar"   # the email does not count


def test_the_talker_is_told_which_language_to_answer_in(tools):
    c, tid, _ = _waiting_form(tools)
    voice_call.relay_spoken_answer(c.call_id, "can you please tell me what it asked")
    st = run(tools["task_status"], c)
    assert st["reply_in"] == "English"
    voice_call.relay_spoken_answer(c.call_id, "طيب وش سأل الوكيل الحين")
    assert run(tools["task_status"], c)["reply_in"] == "Saudi Arabic"


# ---------------------------------------------------------------- Siri step 4: speaking, never leaking

def test_values_are_written_the_way_they_are_said():
    from webagent.voice_turns import say_value
    assert say_value("0791234567", "phone") == "0 7 9, 1 2 3, 4 5 6 7"
    assert say_value("0791234567", "phone", arabic=True).startswith("صفر سبعة تسعة،")
    assert say_value("saif.j@gmail.com") == "saif dot j at gmail dot com"
    assert say_value("SAR 150") == "150 riyals" and say_value("150 ريال", arabic=True) == "150 ريال"
    assert say_value("Riyadh") == "Riyadh"


def test_no_tool_text_reaches_a_person(tools):
    from webagent.voice_turns import for_people
    assert for_people('تم <action tool="tell_agent">{"m":"x"}</action> بدأت.') == "تم بدأت."
    assert for_people("I called task_status() and tell_agent, it is done.") == "I called and, it is done."
    c = ctx(heard="the weather in Riyadh")
    run(tools["start_task"], c, request="the weather in Riyadh")
    tid = voice_call.call_state(c.call_id)["task"]
    voice_call.save_line(c.call_id, "voice", "Let me check with task_status. It is working.")
    assert main.get_task(tid)["call_lines"][-1]["text"] == "Let me check with. It is working."


def test_a_read_back_says_the_phone_digit_by_digit(tools):
    c, tid, _ = _waiting_form(tools, "What is your mobile number?")
    voice_call.relay_spoken_answer(c.call_id, "0791234567")
    st = run(tools["task_status"], c)
    assert st["heard_waiting_for_yes"] == "0791234567"
    assert st["say_it"] == "صفر سبعة تسعة، واحد اثنين ثلاثة، أربعة خمسة ستة سبعة"   # the call is in Arabic


# ---------------------------------------------------------------- local 9 Dec call (birthday, عازب, two voices)

def _bday_snap():
    return SimpleNamespace(url="https://docs.google.com/forms/d/e/x/viewform", refs={
        "e3": {"role": "input:text", "name": "Full Name", "type": "text", "value": "سيف الدين جمال"},
        "e4": {"role": "input:email", "name": "Email Address", "type": "email", "value": "safjamal@gmail.com"},
        "e5": {"role": "input:date", "name": "التاريخ", "group": "Birthday", "type": "date", "value": ""},
        "e6": {"role": "input:text", "name": "Job Title", "type": "text", "value": ""},
    })


def test_the_birthday_question_is_not_a_repeat_of_the_email_question():
    """Local 9 Dec: "Please provide your Birthday ... for the form" was refused 15 times as a repeat of "Please
    provide your Email Address for the form" and the job failed."""
    from webagent.agent import graph
    state = {"task": "https://docs.google.com/forms/d/e/x/viewform", "steps": [
        {"n": 3, "tool": "ask_user", "args": {"question": "Please provide your Full Name for the form:"},
         "result": "The person answered: سيف الدين جمال."},
        {"n": 4, "tool": "ask_user", "args": {"question": "Please provide your Email Address for the form:"},
         "result": "The person answered: safjamal@gmail.com"}]}
    bday = "Please provide your Birthday (date) for the form in YYYY-MM-DD format:"
    assert graph._asked_before(state, bday, _bday_snap()) is None
    assert "already asked" in str(graph._asked_before(state, "Please provide your Email Address for the form:",
                                                       _bday_snap()))


def test_arabic_choice_words_count_as_the_english_option():
    from webagent.voice_turns import pick_choice, same_choice
    choices = ["Single", "Married", "Divorced", "Widowed", "Prefer not to say"]
    assert pick_choice("عازب.", choices) == ("Single", True)
    assert pick_choice("متزوج", choices) == ("Married", True)
    assert same_choice("Single", "أنا أعزب") and not same_choice("Married", "عازب")


def test_the_agent_may_tick_single_when_the_person_said_azib():
    from webagent.agent import graph
    snap = SimpleNamespace(url="https://docs.google.com/forms/d/e/x/viewform", refs={
        "e3": {"role": "input:radio", "name": "Single", "group": "Marital Status", "checked": False},
        "e4": {"role": "input:radio", "name": "Married", "group": "Marital Status", "checked": False}},
        element=lambda ref: snap.refs.get(ref))
    state = {"task": "https://docs.google.com/forms/d/e/x/viewform", "steps": [
        {"n": 32, "tool": "ask_user", "args": {"question": "ما هي حالتك الاجتماعية؟ اختر: Single, Married"},
         "result": "The person answered: عازب."}]}
    c = SimpleNamespace(snap=snap)
    assert graph._made_up_value(c, state, "click", SimpleNamespace(ref="e3")) == ""
    assert graph._made_up_value(c, state, "click", SimpleNamespace(ref="e4"))   # Married was never said


def test_a_date_is_read_back_as_a_date():
    from webagent.voice_turns import say_value
    assert say_value("21/2/2004", "date") == "21 February 2004"
    assert say_value("21/2/2004", "date", arabic=True) == "21 فبراير 2004"
    assert say_value("2004-02-21") == "21 February 2004"


# ---------------------------------------------------------------- local 9 Dec, second call (name not filled)

def test_the_talker_cannot_pass_the_name_again_after_the_email(tools):
    """The caller said "صحيح" to the email read-back; the talker passed the name again and confused the agent."""
    c, tid, _ = _waiting_form(tools)
    db.add_step(tid, "execute", "ask_user", {"question": "Please provide your Full Name for the form:"},
                result="The person answered: سيف جمال.")
    db.update_task(tid, status="running")
    db.answer_interaction(tid, {"text": "سيف جمال."})
    again = ctx(heard="صحيح.")
    again.call_id = c.call_id
    out = run(tools["tell_agent"], again, message="سيف جمال")
    assert out["told"] is True and "already went to the agent earlier" in out["note"]
    assert not db.has_instructions(tid)


def test_after_the_name_went_the_talker_never_asks_for_the_link(tools):
    """The name went to the running form job; the talker then called start_task and asked for the form's link."""
    c, tid, link = _waiting_form(tools)
    assert voice_call.relay_spoken_answer(c.call_id, "سيف جمال.") is True
    again = ctx(heard="سيف جمال.")
    again.call_id = c.call_id
    out = run(tools["start_task"], again, request="أبيك تعبي لي Form")
    assert out["started"] is False and out["told"] is True and "Never ask for its link" in out["note"]
    assert voice_call.call_state(c.call_id)["task"] == tid       # the form job still runs


def test_a_form_does_not_send_the_agent_to_sign_in():
    from webagent.agent import graph
    refs = {"e2": {"role": "link", "name": "Sign in to Google to save your progress"},
            "e3": {"role": "input:text", "name": "Full Name", "type": "text", "value": ""},
            "e4": {"role": "input:email", "name": "Email Address", "type": "email", "value": ""}}
    snap = SimpleNamespace(url="https://docs.google.com/forms/d/e/x/viewform", refs=refs, element=refs.get)
    c = SimpleNamespace(snap=snap)
    state = {"task": "https://docs.google.com/forms/d/e/x/viewform"}
    assert "do not need a sign-in" in graph._sign_in_on_form(c, state, "e2")
    assert graph._sign_in_on_form(c, {"task": "sign in to my Google account"}, "e2") == ""
    assert graph._sign_in_on_form(c, state, "e3") == ""


# ---------------------------------------------------------------- Fix 1 (user 16 Dec): code decides change or new job

def test_a_change_said_while_a_form_job_runs_keeps_the_same_job(tools):
    """User 16 Dec: "write Amman in English" started a new job, the plan was dropped and Edge restarted."""
    link = "Fill the form https://forms.gle/abc123 with my details"
    c = ctx(heard=link)
    run(tools["start_task"], c, request=link)
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="running")
    c.heard = "write Amman in English"
    out = run(tools["start_task"], c, request="write Amman in English")
    assert out["started"] is False and "forms.gle" in out["added_to_running_job"]
    assert voice_call.call_state(c.call_id)["task"] == tid and not db.cancel_requested(tid)
    assert any("Amman" in x for x in db.take_instructions(tid))


def test_an_unclear_request_is_asked_first_and_only_the_callers_new_starts_it(tools):
    link = "Fill the form https://forms.gle/abc123 with my details"
    c = ctx(heard=link)
    run(tools["start_task"], c, request=link)
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="running")
    c.heard = "what is the weather in Riyadh now please"
    with pytest.raises(ToolError, match="add this to the running job, or stop it"):
        run(tools["start_task"], c, request="the weather in Riyadh now")
    assert not db.cancel_requested(tid) and voice_call.call_state(c.call_id)["task"] == tid
    # the caller chooses a new job: only then the old one stops
    c.heard = "a new one"
    out = run(tools["start_task"], c, request="the weather in Riyadh now", replace=True)
    assert out["started"] and db.cancel_requested(tid)
    assert db.get_task(voice_call.call_state(c.call_id)["task"])["request"].startswith("the weather in Riyadh")


def test_replace_without_asking_the_caller_stops_nothing(tools):
    link = "Fill the form https://forms.gle/abc123 with my details"
    c = ctx(heard=link)
    run(tools["start_task"], c, request=link)
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="running")
    c.heard = "write Amman in English"
    out = run(tools["start_task"], c, request="write Amman in English", replace=True)   # the talker guessed
    assert out["started"] is False and not db.cancel_requested(tid)


def test_the_callers_add_it_sends_the_offered_request_as_a_second_part(tools):
    from webagent import followup
    link = "Fill the form https://forms.gle/abc123 with my details"
    c = ctx(heard=link)
    run(tools["start_task"], c, request=link)
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="running")
    c.heard = "what is the weather in Riyadh now please"
    with pytest.raises(ToolError, match="add this to the running job"):
        run(tools["start_task"], c, request="the weather in Riyadh now")
    c.heard = "add it to the same job"
    out = run(tools["tell_agent"], c, message="add it")
    assert out["told"] and not db.cancel_requested(tid)
    assert db.take_instructions(tid) == [followup.ADD_PREFIX + "the weather in Riyadh now"]


def _riyadh_job(tools):
    c = ctx(heard="أبي أعرف كم عدد سكان الرياض.")
    run(tools["start_task"], c, request="أبي أعرف كم عدد سكان الرياض.")
    tid = voice_call.call_state(c.call_id)["task"]
    db.update_task(tid, status="running")
    return c, tid


def test_and_jeddah_sent_with_two_tools_reaches_the_agent_once(tools):
    """User 16 Dec call: the talker called tell_agent AND start_task for "وأبي أعرف كم عدد سكان جدة", so the agent
    read it twice; then the talker asked "add or new?" although it was already added."""
    c, tid = _riyadh_job(tools)
    c.heard = "وأبي أعرف كم عدد سكان جدة."
    run(tools["tell_agent"], c, message="كم عدد سكان جدة")
    out = run(tools["start_task"], c, request="أبي أعرف كم عدد سكان جدة")
    assert out["started"] is False and "never ask" in out["note"]
    assert len(db.take_instructions(tid)) == 1
    # and the other way round: start_task first, then tell_agent
    c.heard = "وكم مساحة جدة؟"
    out = run(tools["start_task"], c, request="كم مساحة جدة")
    assert "Do not ask the caller whether to add" in out["note"]
    run(tools["tell_agent"], c, message="كم مساحة جدة")
    assert len(db.take_instructions(tid)) == 1


def test_add_it_with_nothing_to_choose_never_goes_to_the_agent(tools):
    """User 16 Dec call: "ضيفه" (add it) went to the agent as an instruction; it stopped to ask what it meant."""
    c, tid = _riyadh_job(tools)
    for said in ("ضيفة.", "add it", "نعم"):
        c.heard = said
        out = run(tools["tell_agent"], c, message=said)
        assert out["told"] is False
    assert db.take_instructions(tid) == []


def test_yes_answers_a_yes_no_question_that_has_a_number_word():
    """User 16 Dec call: the agent asked "تحتاج أوقف البحث ... عن عدد سكان جدة؟"; "نعم، صحيح" was refused as
    "this question needs a number" because of the word "عدد"."""
    from webagent import task_view
    q = {"kind": "question", "type": "number", "say": "تحتاج أوقف البحث عن سكان الرياض وأجيبك عن عدد سكان جدة الآن؟"}
    assert task_view.check_answer(q, "نعم، صحيح") == ""
    assert task_view.check_answer(q, "yes") == ""
    q2 = {"kind": "question", "type": "number", "say": "How many years of experience do you have?"}
    assert task_view.check_answer(q2, "yes") != ""   # a real number question still needs a number


def test_the_talker_is_told_one_tool_per_turn():
    assert "ONE tool per caller turn" in voice_call.INSTRUCTIONS
    assert "Never ask that question unless a tool told you to" in voice_call.INSTRUCTIONS


def test_after_stop_task_the_new_request_starts_without_asking(tools):
    """User 16 Dec call: the talker stopped the Riyadh job, then start_task("Lenovo laptops on Amazon") was refused
    with "add or new?" because the stopping job still counted as running."""
    c, tid = _riyadh_job(tools)
    c.heard = "أبيك توقف وتدور على Lenovo laptops على Amazon وأعطيني أحسن خيار."
    run(tools["stop_task"], c)
    out = run(tools["start_task"], c, request="دور على Lenovo laptops على Amazon وأعطيني أحسن خيار")
    assert out["started"] is True and voice_call.call_state(c.call_id)["task"] != tid


def test_the_call_hears_talks_and_speaks_with_groq_and_the_agents_model(monkeypatch):
    """User 16 Dec: "use just Groq for speech to text and text to speech, Groq provider and same LLM"."""
    from webagent.config import settings
    monkeypatch.setenv("T2V_ELEVENLABS__API_KEY", "x" * 30)   # an ElevenLabs key alone never changes it
    for k in ("T2V_STT__PROVIDER", "WA_VOICE_HEAR", "T2V_TTS__PROVIDER", "T2V_LLM__MODEL", "T2V_LLM__PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    s = voice_call.make_settings()
    assert (s.stt.provider, s.tts.provider, s.llm.provider) == ("groq", "groq", "groq")
    assert s.llm.model == settings.model
