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
