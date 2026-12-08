"""Voice: hearing, the talk model's decisions, the safety rules in code, and the API turn (no network, no Groq)."""
import base64
import json

import pytest
from fastapi.testclient import TestClient

from conftest import FakeLLM  # noqa: F401  (keeps the shared test setup)
from webagent import voice as V
from webagent.api import main
from webagent.llm import LLMError, Reply
from webagent.store import db


class TalkLLM:
    def __init__(self, data):
        self.data, self.seen = data, []

    def chat(self, messages, **kw):
        self.seen.append(messages[-1]["content"])
        if isinstance(self.data, Exception):
            raise self.data
        return Reply(text=json.dumps(self.data, ensure_ascii=False), tokens=5)


def test_noise_and_language():
    assert V.is_noise("") and V.is_noise("Thank you.") and V.is_noise("ترجمة نانسي قنقر") and V.is_noise("...")
    assert not V.is_noise("افتح امازون") and not V.is_noise("go back")
    assert V.is_arabic("ارجع للتاب اللي قبل") and not V.is_arabic("go back to the previous tab")


def test_speech_text_is_short_and_has_no_links():
    t = V._for_speech("See https://example.com/x for **details**. " + "word " * 200)
    assert "http" not in t and "*" not in t and len(t) <= 380


def test_a_spoken_yes_never_approves_paying_or_an_unclear_answer():
    buy = {"kind": "approval", "message": "Click 'Buy now'?", "action": {"tool": "click", "what": "Buy now"}}
    send = {"kind": "approval", "message": "Send the message to Omar?", "action": {"tool": "click", "what": "Send"}}
    assert V.voice_approval_problem("yes go ahead", buy) == "money"
    assert V.voice_approval_problem("نعم اشتري", {"kind": "approval", "message": "إتمام الطلب؟", "action": {}}) == "money"
    assert V.voice_approval_problem("maybe later", send) == "not a clear yes"
    assert V.voice_approval_problem("لا استنى", send) == "not a clear yes"
    assert V.voice_approval_problem("نعم ابعثها", send) == ""
    assert V.voice_approval_problem("yes", None) == "nothing is waiting for approval"


def test_think_returns_the_action_and_a_reply_in_the_person_language():
    llm = TalkLLM({"action": "start_task", "args": {"request": "Find Lenovo laptops on Amazon"}, "reply": "تمام، أبشر"})
    turn = V.think("افتح امازون ولاقي افضل اسعار لابتوبات لينوفو", None, llm=llm)
    assert turn.action == "start_task" and turn.args["request"].startswith("Find") and turn.arabic
    assert "No task yet." in llm.seen[0]
    bad = V.think("blah", None, llm=TalkLLM({"action": "hack_the_planet", "reply": ""}))
    assert bad.action == "none" and bad.reply.startswith("Sorry")
    down = V.think("كمل", None, llm=TalkLLM(LLMError("down")))
    assert down.action == "none" and "تعيد" in down.reply


class SeqLLM(TalkLLM):
    """Answers with each item in turn (to test the wrong-language retry)."""
    def chat(self, messages, **kw):
        self.seen.append(messages[-1]["content"])
        return Reply(text=json.dumps(self.data.pop(0), ensure_ascii=False), tokens=5)


def test_arabic_in_arabic_out_and_a_wrong_language_answer_is_retried():
    llm = SeqLLM([{"action": "start_task", "args": {"request": "Search for Lenovo laptops in Jordan"}, "reply": "Sure"},
                  {"action": "start_task", "args": {"request": "ابحث عن لابتوبات لينوفو في الأردن"}, "reply": "تمام، أبشر"}])
    turn = V.think("دورلي على لابتوبات لينوفو بالأردن", None, llm=llm)
    assert turn.args["request"] == "ابحث عن لابتوبات لينوفو في الأردن" and turn.reply == "تمام، أبشر"
    assert "ARABIC" in llm.seen[0] and llm.seen[1].startswith("Wrong language")
    en = SeqLLM([{"action": "pause", "args": {}, "reply": "Okay, I stopped."}])
    assert V.think("stop please", None, llm=en).reply == "Okay, I stopped." and len(en.seen) == 1


def test_the_agents_own_voice_coming_back_through_the_mic_is_an_echo():
    said = ["تمام، أبشر، أبدأ بالبحث عن لابتوبات لينوفو الآن",
            "Please clarify which Lenovo model you mean so I can find the correct one."]
    assert V.is_echo("ابشر ابدأ بالبحث عن لابتوبات لينوفو الان", said)
    assert V.is_echo("please clarify which Lenovo model you mean", said)
    assert not V.is_echo("بس لينوفو 16 جيجا", said) and not V.is_echo("go back to the previous tab", said)
    assert not V.is_echo("كمل", said) and not V.is_echo("anything", [])


def test_whisper_guesses_on_noise_are_dropped():
    assert V.is_noise("جبل جبل جبل") and V.is_noise("the the the the") and not V.is_noise("وقف وقف")
    assert V.confident({"text": "أبيك تدور لي", "avg_logprob": -0.04, "no_speech_prob": 0, "compression_ratio": 0.9})
    assert not V.confident({"text": "and the worldly", "avg_logprob": -1.3, "no_speech_prob": 0.1, "compression_ratio": 1})
    assert not V.confident({"text": "شكرا", "avg_logprob": -0.2, "no_speech_prob": 0.8, "compression_ratio": 1})
    assert not V.confident({"text": "جبل " * 20, "avg_logprob": -0.3, "no_speech_prob": 0, "compression_ratio": 4.0})


def test_half_a_sentence_says_nothing_and_waits_for_the_rest():
    turn = V.think("أبيك", None, llm=TalkLLM({"action": "wait", "args": {}, "reply": "نعم؟"}))
    assert turn.action == "wait" and turn.reply == ""


def test_the_story_tells_what_happened_since_the_last_line_not_a_list():
    task = {"request": "ابحث عن أرخص لابتوب لينوفو في الأردن", "status": "running", "steps": [
        {"n": 1, "tool": "web_search", "why": "أبحث عن متاجر لينوفو في الأردن", "result": "10 results"},
        {"n": 2, "tool": "check", "why": "Check the answer"},
        {"n": 3, "tool": "go_to", "why": "أفتح موقع لينوفو الأردن", "result": "Lenovo JO laptops page"},
        {"n": 4, "tool": "person", "result": "بس 16 جيجا"}]}
    llm = TalkLLM({"say": "فتحت موقع لينوفو الأردن، وهلأ بدور على الأرخص."})
    text, last = V.narrate(task, after_step=1, told=["بدأت أدور على متاجر لينوفو."], llm=llm)
    prompt = llm.seen[0]
    assert text.startswith("فتحت") and last == 4
    assert "أفتح موقع لينوفو الأردن" in prompt and "Check the answer" not in prompt and "أبحث عن متاجر" not in prompt
    assert "بدأت أدور على متاجر لينوفو" in prompt          # it knows what it already said, so it does not repeat
    assert V.narrate(task, after_step=4, llm=TalkLLM({"say": "x"})) == ("", 4)   # nothing new: silence

    done = {**task, "status": "done", "answer": "1. IdeaPad Slim 3 - 420 JOD\n2. ThinkPad E14 - 650 JOD\n3. Legion 5 - 1100 JOD"}
    llm = TalkLLM({"say": "لقيت إنه الأرخص هو IdeaPad Slim 3 بـ 420 دينار، وإذا بدك أقوى في Legion 5."})
    text, _ = V.narrate(done, after_step=4, event="done", llm=llm)
    assert "FINAL RESULT" in llm.seen[0] and "IdeaPad Slim 3 - 420 JOD" in llm.seen[0] and "1." not in text

    asking = {**task, "status": "waiting_user", "pending": {"kind": "question", "message": "Which city?"}}
    text, _ = V.narrate(asking, after_step=4, event="waiting_user", llm=TalkLLM(LLMError("down")))
    assert text.endswith("Which city?")   # a question is always heard, even if the narrator is down


def test_the_story_never_says_a_number_the_agent_did_not_see():
    assert V.unsupported_numbers("الحرارة ٢٨ و17 درجة", "Day | 28° | 17° | Hazy") == []
    assert V.unsupported_numbers("الحرارة 22 و12 درجة", "Day | 28° | 17° | Hazy") == ["12", "22"]
    assert V.unsupported_numbers("1,099.95 dollars", "ThinkPad T14 - $1099.95") == []
    task = {"request": "طقس الرياض بكرا", "status": "running", "steps": [
        {"n": 1, "tool": "click", "why": "فتح صفحة طقس الرياض على AccuWeather", "result": "Now at accuweather.com"}]}
    made_up = SeqLLM([{"say": "الجو مشمس والحرارة 22 درجة."}, {"say": "الجو مشمس و12 بالليل."}])
    text, _ = V.narrate(task, 0, llm=made_up)
    assert text == "فتح صفحة طقس الرياض على AccuWeather"          # both tries invented numbers: the safe line
    assert "not in the results: 22" in made_up.seen[1]
    fixed = SeqLLM([{"say": "الحرارة 22 درجة."}, {"say": "فتحت صفحة طقس الرياض على AccuWeather."}])
    assert V.narrate(task, 0, llm=fixed)[0] == "فتحت صفحة طقس الرياض على AccuWeather."


def test_the_story_does_not_repeat_itself_and_the_end_is_always_said():
    task = {"request": "طقس الرياض بكرا", "status": "running", "steps": [
        {"n": 1, "tool": "extract", "why": "قراءة التوقعات", "result": "Day | 28° | 17° | Hazy"},
        {"n": 2, "tool": "back", "why": "العودة لصفحة الرياض", "result": "Went back"}]}
    again = TalkLLM({"say": "الحرارة 28 نهارًا و17 بالليل."})
    text, _ = V.narrate(task, 1, told=["بكرا بالرياض 28 بالنهار و17 بالليل."], llm=again)
    assert text == "" and len(again.seen) == 1       # said before: not again, and no robotic step note instead
    first, _ = V.narrate(task, 1, told=[], llm=TalkLLM({"say": ""}))
    assert first == "العودة لصفحة الرياض"            # the first line of a job may be the step's own note
    done = {**task, "status": "done", "answer": " ".join(f"Model {i}: {i}00 JOD, {i}6 GB." for i in range(1, 8))}
    long = "، ".join(f"Model {i} بـ {i}00 دينار و{i}6 جيجا" for i in range(1, 8))
    text, _ = V.narrate(done, 2, event="done", llm=TalkLLM({"say": long}))
    assert text and text.startswith("Model 1")                       # too long twice: still said, cut short
    text, _ = V.narrate(done, 2, event="done", llm=TalkLLM(LLMError("down")))
    assert text == "خلصت، والنتيجة على الشاشة."


def test_whisper_gets_the_task_as_context():
    p = V.whisper_prompt({"request": "افتح أمازون وابحث عن لينوفو", "steps": [{"tool": "person", "result": "بس 16 جيجا"}]})
    assert "أمازون" in p and "افتح أمازون وابحث عن لينوفو" in p and "بس 16 جيجا" in p


def test_task_view_shows_what_the_agent_waits_for():
    view = V.task_view({"request": "Buy a laptop", "status": "waiting_approval", "steps": [
        {"tool": "go_to", "why": "Opening the shop"}, {"tool": "person", "result": "only Lenovo"}],
        "pending": {"kind": "approval", "message": "Click Buy now?"}})
    assert "WAITING FOR THE PERSON (approval): Click Buy now?" in view and "person said: only Lenovo" in view


# ---------------------------------------------------------------- the API turn

@pytest.fixture()
def voice_client(monkeypatch):
    sent = []
    monkeypatch.setattr(main.dispatch, "submit", lambda task_id, resume=False: sent.append(task_id))
    monkeypatch.setattr(main.voice, "speak", lambda text, arabic=None: V.silence_wav(50))
    state = {"heard": "", "turn": None}
    monkeypatch.setattr(main.voice, "transcribe", lambda audio, name="speech.wav", prompt="": state["heard"])
    monkeypatch.setattr(main.voice, "think", lambda heard, task, **kw: V.Turn(heard=heard, arabic=V.is_arabic(heard),
                                                                         **state["turn"]))
    with TestClient(main.app) as c:
        c.sent, c.state = sent, state
        yield c


def _turn(c, heard, action, args=None, reply="ok", task_id=None, conv=None):
    c.state["heard"] = heard
    c.state["turn"] = {"action": action, "args": args or {}, "reply": reply}
    q = "&".join(f"{k}={v}" for k, v in (("task_id", task_id), ("conversation_id", conv)) if v)
    r = c.post("/api/voice/turn" + (f"?{q}" if q else ""), content=b"RIFF....fake", headers={"Content-Type": "audio/wav"})
    assert r.status_code == 200, r.text
    return r.json()


def test_speaking_a_new_job_starts_a_task_and_replies_with_audio(voice_client):
    queued_before = list(voice_client.sent)   # start-up may re-queue tasks left by earlier tests
    r = _turn(voice_client, "افتح امازون ولاقي افضل اسعار لابتوبات لينوفو", "start_task",
              {"request": "افتح أمازون وابحث عن أفضل أسعار لابتوبات لينوفو"}, reply="تمام، أبشر")
    assert r["done"] == "start_task" and r["task_id"] and r["conversation_id"]
    assert voice_client.sent == queued_before + [r["task_id"]]
    assert db.get_task(r["task_id"])["request"].startswith("افتح أمازون")
    assert base64.b64decode(r["audio"])[:4] == b"RIFF" and r["reply"] == "تمام، أبشر"


def test_speaking_during_a_task_steers_pauses_and_never_starts_a_second_one(voice_client):
    t = db.create_task("Find laptops", None, None)
    r = _turn(voice_client, "ارجع للتاب اللي قبل", "say", {"text": "Go back to the previous tab"}, task_id=t["id"])
    got = db.take_instructions(t["id"])
    assert r["done"] == "say" and len(got) == 1 and got[0].startswith("ارجع للتاب اللي قبل")   # their words first
    assert "Go back to the previous tab" in got[0]   # and what the voice understood, as a help
    queued_before = list(voice_client.sent)   # start-up may re-queue tasks left by earlier tests
    r = _turn(voice_client, "and find phones too", "start_task", {"request": "find phones"}, task_id=t["id"])
    assert r["done"] == "say" and r["task_id"] == t["id"] and voice_client.sent == queued_before
    assert _turn(voice_client, "وقف", "pause", task_id=t["id"])["done"] == "pause"
    assert db.get_task(t["id"])["paused"] is True
    assert _turn(voice_client, "كمل", "resume", task_id=t["id"])["done"] == "resume"
    assert db.get_task(t["id"])["paused"] is False


def test_a_spoken_yes_cannot_approve_a_purchase(voice_client):
    t = db.create_task("Buy the laptop", None, None)
    db.update_task(t["id"], status="waiting_approval")
    db.open_interaction(t["id"], "approval", "Click 'Buy now' to place the order?", {"tool": "click", "what": "Buy now"})
    r = _turn(voice_client, "yes buy it", "approve", task_id=t["id"])
    assert r["done"] == "none" and r["refused"] == "money" and "screen" in r["reply"]
    assert db.pending_interaction(t["id"]) is not None          # still waiting for a tap


def test_a_clear_spoken_yes_approves_sending_and_no_rejects(voice_client):
    t = db.create_task("Send Omar a message", None, None)
    db.open_interaction(t["id"], "approval", "Send the message to Omar?", {"tool": "click", "what": "Send"})
    assert _turn(voice_client, "ممكن", "approve", task_id=t["id"])["refused"] == "not a clear yes"
    assert _turn(voice_client, "نعم ابعثها", "approve", task_id=t["id"])["done"] == "approve"
    assert db.last_interaction(t["id"])["answer"]["approved"] is True
    db.open_interaction(t["id"], "approval", "Send another one?", {"tool": "click", "what": "Send"})
    assert _turn(voice_client, "no", "reject", task_id=t["id"])["done"] == "reject"
    assert db.last_interaction(t["id"])["answer"] == {"approved": False, "note": "no"}


def test_noise_is_ignored_and_a_finished_task_gets_a_follow_up(voice_client):
    assert _turn(voice_client, "Thank you.", "none").get("ignored") is True
    t = db.create_task("Price of the Aero laptop", None, None)
    db.update_task(t["id"], status="done", answer="999 JOD")
    r = _turn(voice_client, "and the cheapest one?", "say", {"text": "and the cheapest one?"}, task_id=t["id"],
              conv=t["conversation_id"])
    assert r["done"] == "start_task" and r["task_id"] != t["id"] and r["conversation_id"] == t["conversation_id"]


def test_a_new_unrelated_job_during_a_task_is_queued_and_words_are_kept(voice_client):
    t = db.create_task("ابحث عن لابتوبات لينوفو في الأردن", None, None)
    before = list(voice_client.sent)
    r = _turn(voice_client, "وشو الطقس بالأردن بكرا؟", "later_task", {"request": "ابحث عن طقس الأردن بكرا"},
              task_id=t["id"])
    assert r["done"] == "later_task" and r["task_id"] == t["id"] and r["queued_task_id"] != t["id"]
    assert voice_client.sent == before + [r["queued_task_id"]]
    assert db.get_task(r["queued_task_id"])["conversation_id"] == t["conversation_id"]
    # the talk model's short version loses the page name, so the agent also gets the exact words
    _turn(voice_client, "open the where to buy page", "say", {"text": "Open that page"}, task_id=t["id"])
    got = db.take_instructions(t["id"])[0]
    assert got.startswith("open the where to buy page") and "Open that page" in got


def test_the_agents_own_voice_is_ignored(voice_client):
    t = db.create_task("Find laptops", None, None)
    said = '["تمام، أبشر، أبدأ بالبحث عن لابتوبات لينوفو الآن"]'
    from urllib.parse import quote
    voice_client.state.update(heard="ابشر ابدأ بالبحث عن لابتوبات لينوفو الان",
                              turn={"action": "say", "args": {"text": "x"}, "reply": "ok"})
    r = voice_client.post(f"/api/voice/turn?task_id={t['id']}", content=b"RIFF....fake",
                          headers={"Content-Type": "audio/wav", "X-Agent-Said": quote(said)})
    assert r.json().get("echo") is True and not db.has_instructions(t["id"])


def test_a_pause_mid_sentence_is_joined_to_the_rest(voice_client, monkeypatch):
    from urllib.parse import quote
    seen = []

    def think(heard, task, **kw):
        seen.append(heard)
        return V.Turn(heard=heard, arabic=True, **voice_client.state["turn"])
    monkeypatch.setattr(main.voice, "think", think)
    voice_client.state.update(heard="أبيك", turn={"action": "wait", "args": {}, "reply": ""})
    r = voice_client.post("/api/voice/turn", content=b"RIFF....fake", headers={"Content-Type": "audio/wav"}).json()
    assert r["done"] == "wait" and r["hold"] == "أبيك" and r["audio"] == ""
    voice_client.state.update(heard="تدورلي على طقس الأردن بكرا",
                              turn={"action": "start_task", "args": {"request": "ابحث عن طقس الأردن بكرا"}, "reply": "تمام"})
    r = voice_client.post("/api/voice/turn", content=b"RIFF....fake",
                          headers={"Content-Type": "audio/wav", "X-Said-Before": quote("أبيك")}).json()
    assert r["done"] == "start_task" and seen[-1] == "أبيك تدورلي على طقس الأردن بكرا"


def test_narrate_route_returns_the_story_and_audio(voice_client, monkeypatch):
    t = db.create_task("ابحث عن لابتوبات", None, None)
    got = {}
    monkeypatch.setattr(main.voice, "narrate", lambda task, after, event, told, language="": (
        got.update(after=after, event=event, told=told), ("فتحت موقع لينوفو.", 7))[1])
    r = voice_client.post("/api/voice/narrate", json={"task_id": t["id"], "after_step": 3, "event": "",
                                                      "told": ["بدأت"]}).json()
    assert r["text"] == "فتحت موقع لينوفو." and r["last_step"] == 7 and base64.b64decode(r["audio"])[:4] == b"RIFF"
    assert got == {"after": 3, "event": "", "told": ["بدأت"]}
    assert voice_client.post("/api/voice/narrate", json={"task_id": "nope"}).status_code == 404


def test_think_knows_the_chat_how_sure_the_hearing_was_and_what_it_asked():
    llm = TalkLLM({"action": "confirm", "args": {"request": "افتح المحادثات في إنستجرام"},
                   "reply": "تقصد أفتح المحادثات في إنستجرام؟"})
    turn = V.think("افتح الجاتز", None, llm=llm, confidence=-0.8,
                   chat=[{"request": "افتح حساب إنستجرام وتوجه إلى الدردشة", "status": "done", "answer": "فتحت"}])
    assert turn.action == "confirm" and "HEARING: unsure" in llm.seen[0] and "إنستجرام وتوجه إلى الدردشة" in llm.seen[0]
    llm = TalkLLM({"action": "start_task", "args": {"request": "x y z"}, "reply": "تمام"})
    V.think("لا، الرسائل", None, llm=llm, confirming="افتح الرسائل في جيميل")
    assert "YOU JUST ASKED THEM TO CONFIRM THIS JOB: افتح الرسائل في جيميل" in llm.seen[0] and "HEARING: clear" in llm.seen[0]


def test_unsure_hearing_asks_first_and_a_yes_starts_exactly_that_job(voice_client, monkeypatch):
    from urllib.parse import quote
    seen = []

    def think(heard, task, **kw):
        seen.append(kw)
        return V.Turn(heard=heard, arabic=True, **voice_client.state["turn"])
    monkeypatch.setattr(main.voice, "think", think)
    before = list(voice_client.sent)
    r = _turn(voice_client, "افتح الجاتز", "confirm", {"request": "افتح المحادثات في إنستجرام"},
              reply="تقصد أفتح المحادثات في إنستجرام؟")
    assert r["done"] == "confirm" and r["confirm"] == "افتح المحادثات في إنستجرام" and voice_client.sent == before
    voice_client.state.update(heard="ايوه", turn={"action": "none", "args": {}, "reply": "?"})
    r = voice_client.post("/api/voice/turn", content=b"RIFF....fake",
                          headers={"Content-Type": "audio/wav", "X-Confirming": quote("افتح المحادثات في إنستجرام")}).json()
    assert r["done"] == "start_task" and db.get_task(r["task_id"])["request"] == "افتح المحادثات في إنستجرام"
    assert len(seen) == 1                       # the yes was handled in code, not guessed by the model


def test_follow_ups_get_the_earlier_jobs_of_the_chat(voice_client, monkeypatch):
    first = db.create_task("افتح حساب إنستجرام وتوجه إلى الدردشة", None, None)
    db.update_task(first["id"], status="done", answer="فتحت الدردشة")
    seen = []
    monkeypatch.setattr(main.voice, "think", lambda heard, task, **kw: (seen.append(kw), V.Turn(
        heard=heard, arabic=True, action="none", reply="تمام"))[1])
    _turn(voice_client, "افتح الرسائل", "none", task_id=first["id"], conv=first["conversation_id"])
    second = db.create_task("شيء آخر", first["conversation_id"], None)
    _turn(voice_client, "افتح الرسائل", "none", task_id=second["id"], conv=first["conversation_id"])
    assert [c["request"] for c in seen[-1]["chat"]] == ["افتح حساب إنستجرام وتوجه إلى الدردشة"]


def test_words_during_an_approval_are_never_a_silent_no(voice_client):
    t = db.create_task("Send Omar a message", None, None)
    db.open_interaction(t["id"], "approval", "Send the message to Omar?", {"tool": "click", "what": "Send"})
    r = _turn(voice_client, "شو قصدك؟", "say", {"text": "شو قصدك"}, task_id=t["id"])
    assert r["refused"] == "not a clear yes" and db.pending_interaction(t["id"]) is not None
    assert _turn(voice_client, "ايوه ابعتله", "say", {"text": "ابعتله"}, task_id=t["id"])["done"] == "approve"
    assert db.last_interaction(t["id"])["answer"]["approved"] is True
    db.open_interaction(t["id"], "approval", "Send another one?", {"tool": "click", "what": "Send"})
    assert _turn(voice_client, "لا بلاش", "say", {"text": "بلاش"}, task_id=t["id"])["done"] == "reject"


def test_each_turn_is_written_to_the_voice_log(voice_client):
    from pathlib import Path
    from webagent.config import settings
    log_file = Path(settings.voice_log)
    n = len(log_file.read_text(encoding="utf-8").splitlines()) if log_file.exists() else 0
    _turn(voice_client, "وقف", "none", reply="تمام")
    rows = log_file.read_text(encoding="utf-8").splitlines()
    assert len(rows) == n + 1 and json.loads(rows[-1])["heard"] == "وقف" and "ms" in json.loads(rows[-1])


def test_a_reply_is_speech_not_a_list_and_never_a_number_from_memory():
    assert V._spoken("The weather in Riyadh is:\n- Temperature: 18 °C\n- Humidity: 38%") == \
        "The weather in Riyadh is Temperature: 18 °C, Humidity: 38%."
    chat = [{"request": "طقس الرياض", "status": "done", "answer": "الرياض 18 درجة"}]
    ok = TalkLLM({"action": "none", "args": {}, "reply": "آخر مرة لقيت الرياض 18 درجة."})
    assert V.think("قديش كانت حرارة الرياض؟", None, llm=ok, chat=chat).reply == "آخر مرة لقيت الرياض 18 درجة."
    guess = TalkLLM({"action": "none", "args": {}, "reply": "حرارة القاهرة 25 درجة."})
    turn = V.think("قديش حرارة القاهرة؟", None, llm=guess, chat=chat)
    assert turn.action == "start_task" and turn.args["request"] == "قديش حرارة القاهرة؟" and "أتأكد" in turn.reply
    assert "not in TASK NOW" in guess.seen[1]          # it was asked once to fix it


def test_short_lines_are_spoken_once_then_kept(monkeypatch):
    calls = []
    monkeypatch.setattr(V, "_speak", lambda t, ar: (calls.append(t), b"RIFF" + t.encode())[1])
    V._speak_cached.cache_clear()
    assert V.speak("تمام، أبشر.") == V.speak("تمام، أبشر.") and calls == ["تمام، أبشر."]
    long = "كلام طويل " * 20
    V.speak(long), V.speak(long)
    assert len(calls) == 3                             # long lines are not kept
    V._speak_cached.cache_clear()


def test_the_turn_reports_how_long_each_stage_took(voice_client):
    from pathlib import Path
    from webagent.config import settings
    r = _turn(voice_client, "كمل", "none", reply="تمام")
    assert set(r["ms"]) == {"hear", "think", "speak"}
    assert set(json.loads(Path(settings.voice_log).read_text(encoding="utf-8").splitlines()[-1])["stages"]) == \
        {"hear", "think", "speak"}


def test_speak_route_returns_wav(voice_client):
    r = voice_client.post("/api/voice/speak", json={"text": "Opening Amazon"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
    assert voice_client.get("/api/voice").json()["hear"] == "whisper-large-v3-turbo"


def test_the_end_does_not_repeat_a_result_told_a_moment_ago():
    """Scenario 1 Dec: "Amman's population is 4,920,100" was told, and 2 s later told again as the end."""
    done = {"request": "population of Amman", "status": "done", "answer": "About 5 million (4,920,100 in 2024).",
            "steps": [{"n": 1, "tool": "extract", "why": "read the page", "result": "Population 4,920,100 (2024)"}]}
    again = TalkLLM({"say": "Amman has 4,920,100 people (2024)."})
    text, _ = V.narrate(done, 1, event="done", told=["Amman's population is 4,920,100 according to 2024."], llm=again)
    assert text == "That's it, the result is on the screen."
    fresh, _ = V.narrate(done, 1, event="done", told=["I'm opening Wikipedia."],
                         llm=TalkLLM({"say": "Amman has about 5 million people."}))
    assert fresh == "Amman has about 5 million people."
