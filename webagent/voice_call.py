"""Voice v2: a live voice call with the web agent, built on T2 Agentic Voice (the `t2-agentic-voice` package).

The package runs the call: the browser talks to this server over WebRTC; it hears when the person has finished a
turn (Silero VAD + Smart Turn), turns speech into text (Groq Whisper, or ElevenLabs Scribe when its key is set),
lets the talker (Groq's chat model) answer in short spoken clauses with Groq's Orpheus voices (Saudi Arabic and
English), and handles interruptions (speak over it, Stop, Esc). What it cannot know is our web agent, so the
talker gets our agent as its tools:

    task_status   what the agent is doing, what it waits for, its answer        (read)
    start_task    start a web job in the browser                                 (write)
    tell_agent    words for the running job: an answer to its question, a change (write)
    pause_task / resume_task / stop_task                                         (write)
    decline_step  say no to the step that waits for approval                     (write)
    approve_step  an action: read back the real waiting step, and approve it only after the person's clear yes

The tools act as the caller of the call (the join token's subject), with the same functions and owner checks the
dashboard's buttons use. Payments and purchases are never approved by voice: the person taps Approve on screen.

Settings: the package's own `T2V_*` variables (see its .env.example); this module fills in the ones it can from
ours (the Groq key, the data folder, a join key made once in data/voice/), so nothing new is needed to try it.
"""
# No `from __future__ import annotations` here: the package reads the tools' annotations as real objects.
import asyncio
import json
import logging
import os
import re
import secrets
import threading
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, Field

from webagent import auth
from webagent.charts import without_charts
from webagent.config import DATA, settings
from webagent.store import db

log = logging.getLogger("webagent.voice_call")

VAR_DIR = DATA / "voice"
KEYS_FILE = VAR_DIR / "join_keys.json"
LOCAL_SUBJECT = "local"          # the caller when accounts are off (one shared space)
AGENT_NAME = "web-agent-voice"

_calls: dict[str, dict] = {}     # call id -> {"owner": subject, "conv": conversation id, "task": task id}
_calls_lock = threading.Lock()


def wanted() -> bool:
    """Voice v2 is on unless WA_VOICE_CALL=0, and only with a Groq key."""
    return os.environ.get("WA_VOICE_CALL", "1") != "0" and bool(settings.groq_api_key)


def available() -> bool:
    if not wanted():
        return False
    try:
        import t2_agentic_voice  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------- who is calling, and which chat

@contextmanager
def _as_caller(subject: str):
    """Run our task functions as the person on the call (the same owner checks as the dashboard)."""
    user = None
    if auth.enabled():
        user = db.get_user(subject)
        if not user:
            from t2_agentic_voice import ToolError
            raise ToolError("The caller's account was not found. Ask them to sign in again.")
    token = auth._current.set(user)
    try:
        yield
    finally:
        auth._current.reset(token)


def _call(ctx) -> dict:
    """This call's memory: whose it is, its chat and the task the voice works with."""
    with _calls_lock:
        c = _calls.get(str(ctx.call_id))
        if c is None:
            conv = (ctx.caller.attributes or {}).get("conv") or None
            c = _calls[str(ctx.call_id)] = {"owner": ctx.caller.subject, "conv": conv, "task": None}
            if len(_calls) > 500:   # forget the oldest calls
                for k in list(_calls)[:100]:
                    _calls.pop(k, None)
        return c


def call_state(call_id: str) -> dict | None:
    """For the dashboard: the chat and task a call is working with (None for a call it does not know)."""
    with _calls_lock:
        c = _calls.get(call_id)
        return dict(c) if c else None


def _current_task(ctx) -> dict | None:
    """The task the voice talks about: the one it started in this call, else the newest one in the call's chat."""
    c = _call(ctx)
    t = db.get_task(c["task"]) if c["task"] else None
    if t is None and c["conv"]:
        rows = db.list_tasks(conversation_id=c["conv"], limit=1, user_id=auth.owner_filter())
        t = rows[0] if rows else None
    if t and not auth.can_see(t.get("user_id")):
        return None
    return t


def _active(t: dict | None) -> bool:
    return bool(t) and t["status"] not in db.FINAL


HEARD_NOTE = re.compile(r"\s*\(The voice assistant understood:.*?\)\s*$", re.S)


def _answers_so_far(steps: list[dict]) -> list[str]:
    """The person's answers to the agent in this job, spoken or typed: "question -> answer", newest last."""
    from webagent.voice import speakable
    out = []
    for s in steps:
        res = str(s.get("result") or "")
        if s.get("tool") == "ask_user" and res.startswith("The person answered:"):
            said = HEARD_NOTE.sub("", res.split(":", 1)[1]).strip()
            q = (s.get("args") or {}).get("question") or ""
            out.append(_one_line(speakable(f"{q} -> {said}"), 160))
    return out[-8:]


def _earlier_in_chat(t: dict) -> list[str]:
    """The chat's earlier jobs (before this one), oldest first: what was asked and how it ended."""
    from webagent.voice import speakable
    if not t.get("conversation_id"):
        return []
    rows = db.list_tasks(conversation_id=t["conversation_id"], limit=4, user_id=auth.owner_filter())
    out = []
    for r in reversed(rows):
        if r["id"] == t["id"] or r["status"] not in db.FINAL:
            continue
        ans = without_charts(r.get("answer")) or r.get("error") or r["status"]
        out.append(_one_line(speakable(f"asked: {r.get('request')} -> {ans}"), 220))
    return out[-3:]


def _echoes_question(message: str, question: str) -> bool:
    """The talker's message only says the agent's question again (or asks the caller): not an answer."""
    from webagent import voice
    m, q = voice._norm(message or ""), voice._norm(question or "")
    if not m:
        return False
    asks = re.search(r"(أرجوك|ارجوك|من فضلك|لو سمحت|please)\s+(اكتب|أدخل|ادخل|عطني|أعطني|قل|type|enter|give|tell)|"
                     r"(what(?:'s| is) your|وش|ما هو|ما هي|كم)\b.*[?؟]\s*$", message.strip(), re.I)
    words = [w for w in m.split() if len(w) > 1]
    shared = sum(1 for w in words if w in q.split())
    return bool(asks) or (len(words) >= 3 and shared >= 0.7 * len(words))


def _with_heard(text: str, heard: str) -> str:
    """The person's own words come first (the talk model's short version can drop details or flip them)."""
    from webagent import voice
    text, heard = (text or "").strip(), (heard or "").strip()
    if heard and voice._norm(heard) and voice._norm(heard) != voice._norm(text):
        return f"{heard[:600]}\n(The voice assistant understood: {text[:300]})"
    return heard or text


# ---------------------------------------------------------------- is a new job really what the caller said?
# The talker remembers the whole call. When the caller's words held no job ("continue", or words meant for someone
# else in the room), it once started a job from earlier in the call (the weather in Jordan, asked long before).
# So a new job starts only when the caller's words of this turn hold at least one of its main words; otherwise the
# talker asks. "Continue" with nothing running offers to start the chat's last job again, and a yes starts it.

_STOP = set("""
the a an and or of to in on at for with from by is are be am me my i you your it its this that these those please
can could would will want need like know tell show find get give let lets now just also what whats how which who
where when about some any all there here then than into out up do does did have has had not no yes ok okay
و في من على عن الى الي مع هل وش ايش شو ابي ابغي ابغا اعرف لي لك ممكن لو سمحت الحين الان هذا هذي هذه اللي التي الذي
يا تكفي بس كذا عشان انا انت حق عند كل بعد قبل ثم او ولا اذا وين كيف ليش متي كم
""".split())
CONTINUE = re.compile(r"^\W*((تمام|طيب|زين|يلا|اوكي|ok|okay|alright|fine)\W+)?(استمر|استمري|كمل|كملي|واصل|كمل الشغل|كمل المهمه|continue|go on|carry on|keep going|resume)"
                      r"( it| please| لو سمحت)?\W*$", re.I)
# "Wait" is a pause, never the end of the job: speech-to-text once wrote "استنى شوي، وقف مؤقت" (wait, pause) as
# "انتظر قليلًا، أوقف، توقف" and the call cancelled the job (scenario 1 Dec). A pause can be undone, a cancel not.
WAIT_WORDS = re.compile(r"(انتظر|استنى|استنا|لحظة|لحظه|ثواني|شوي|قليلا|قليلًا|مؤقت|\bwait\b|hold on|hang on|one moment|"
                        r"\bpause\b)", re.I)
CANCEL_WORDS = re.compile(r"(ألغ|الغ|إلغاء|الغاء|خلاص|ما ابي|ما أبي|مابي|\bcancel|forget it|never ?mind|\bend it\b)", re.I)
YES_WORDS = re.compile(r"\b(yes|yeah|yep|sure|ok(ay)?|go ahead|do it|start it)\b|(نعم|ايه|إيه|ايوه|أيوه|اكيد|أكيد|تمام|يلا|"
                       r"ابشر|أبشر|اوكي|ابدا|ابدأ|كمل)", re.I)


def _words(text: str) -> list[str]:
    """The main words of a text: lower case, Arabic letters made plain, "ال" taken off, small words left out."""
    from webagent import voice
    out = []
    for w in voice._norm(text).split():
        if len(w) > 4 and w[:2] == "ال":
            w = w[2:]
        elif len(w) > 5 and w[:3] in ("وال", "بال", "لال", "فال", "كال"):
            w = w[3:]
        if w in _STOP or (len(w) < 3 and not w.isdigit()):
            continue
        out.append(w)
    return out


def _shared(a: str, b: str) -> int:
    """How many main words of `a` are in `b` (the same word, or the same first four letters)."""
    def forms(w: str) -> set[str]:   # "وجدة" (and Jeddah) is also "جدة": و ف ب ل join the next word in Arabic
        return {w, w[1:]} if len(w) >= 4 and w[0] in "وفبل" else {w}

    bw = [forms(h) for h in _words(b)]
    return sum(1 for w in _words(a) if any(forms(w) & h or (len(w) >= 4 and min(map(len, h)) >= 4 and
                                                           any(w[:4] == x[:4] for x in h)) for h in bw))


def _has_answer(task_id: str) -> bool:
    """The job already wrote its answer and only checks or saves it now."""
    return any(s.get("tool") == "finish" and s.get("ok", True) for s in db.get_steps(task_id))


_AR_WORD = re.compile(r"[ء-ي]+")


def _and_hint(heard: str, c: dict) -> str:
    """A short follow-up like "طيب، وجدة؟" is "and Jeddah?": the "و" joins the name. The talker (and then the agent)
    read it as the city Oujda (scenario 1 Dec). The word is not changed here (وزارة is one word): the agent, which
    sees the earlier jobs of the chat, is told it may be "and"."""
    if not c.get("conv") or len(_words(heard)) > 3:
        return ""
    joined = [w for w in _AR_WORD.findall(heard or "") if len(w) >= 4 and w[0] == "و" and w not in _STOP]
    if not joined:
        return ""
    w = joined[0]
    return (f"\n(A short follow-up to the earlier job in this chat: in \"{w}\" the \"و\" most likely means \"and\", "
            f"so it is \"{w[1:]}\". Do the same as the earlier job for it.)")


def _norm_job(text: str) -> str:
    return " ".join(sorted(set(_words(text))))


def _first_request(t: dict) -> str:
    return (t.get("request") or "").split("\n(The voice assistant understood")[0].split("\n(A short follow-up")[0].strip()


def _grounded_request(ctx, c: dict, request: str) -> str:
    """The job to start: `request` when the caller's words of this turn ask for it (their words then come first), or
    the job offered on the turn before when they now say yes. Else a ToolError that tells the talker to ask."""
    from t2_agentic_voice import ToolError
    heard = (ctx.heard or "").strip()
    offer = c.get("offer")
    if not heard:
        return request   # no words to check against (a typed test turn)
    if offer and YES_WORDS.search(heard) and len(_words(heard)) <= 4 and (
            _shared(request, offer) or _shared(offer, request)):
        c["offer"] = None
        return offer
    if CONTINUE.match(heard):
        last = None
        if c["conv"]:
            rows = db.list_tasks(conversation_id=c["conv"], limit=1, user_id=auth.owner_filter())
            last = rows[0] if rows else None
        if last and last["status"] in db.FINAL:
            c["offer"] = _first_request(last)
            raise ToolError(f"Nothing is running now. The last job in this chat ended ({last['status']}): "
                            f"\"{_one_line(c['offer'], 200)}\". Ask the caller in one short question whether the agent "
                            "should start it again. Do not start any other job.")
        raise ToolError("Nothing is running and the caller said only to continue. Ask them what the agent should do.")
    if _shared(request, heard):
        c["offer"] = None
        return request
    c["offer"] = request
    raise ToolError(f"Not started: what the caller just said (\"{_one_line(heard, 160)}\") does not ask for this job. "
                    "Never start a job from earlier in the call on your own. Ask them in one short question what the "
                    "agent should do now, or whether they mean: " + _one_line(request, 160) + ". Write a job in the "
                    "caller's own words and language.")


def _only_known_links(message: str, task: dict) -> bool:
    """The message holds nothing but web addresses the job already has (its own request)."""
    links = re.findall(r"https?://\S+", message or "")
    rest = re.sub(r"https?://\S+", " ", message or "").strip(" .,،:;-\n\t")
    return bool(links) and not rest and all(u.rstrip(".,") in (task.get("request") or "") for u in links)


def _note(tool: str, ctx, what: str) -> None:
    """One log line per tool the call model used and what came of it, so "why did it not start?" can be answered."""
    log.info("Voice tool %s | heard: %s | %s", tool, _one_line(getattr(ctx, "heard", "") or "", 160), what)


def _money(pending: dict | None) -> bool:
    from webagent import voice
    return bool(pending) and voice.voice_approval_problem("yes", pending) == "money"


def _one_line(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _api():
    from webagent.api import main   # late: main imports this module
    return main


def _http_detail(exc: Exception) -> str:
    return str(getattr(exc, "detail", "") or exc)


# ---------------------------------------------------------------- the tools

def _tools():
    from t2_agentic_voice import (Action, CallContext, Claims, ReadBack, Say, ToolError, action, tool)
    from t2_agentic_voice import ActionContext, ActionRejected
    from fastapi import HTTPException

    @tool(description="What the web agent is doing now for the caller: the job, its status, its last steps, "
                      "a question or approval it waits for, and its answer when it has finished. Call it before "
                      "you talk about the job, and whenever the caller asks how it is going.",
          progress="checking", timeout_s=8)
    def task_status(ctx: CallContext) -> dict:
        from webagent.voice import speakable, spoken_question
        with _as_caller(ctx.caller.subject):
            t = _current_task(ctx)
            _note("task_status", ctx, f"{t['id']} {t['status']}" if t else "no job")
            if not t:
                return {"job": None, "note": "No job yet in this chat."}
            steps = [s for s in db.get_steps(t["id"]) if s.get("why") or s.get("tool") == "person"][-4:]
            pending = db.pending_interaction(t["id"]) if _active(t) else None
            out: dict[str, Any] = {
                "job": _one_line(t["request"], 300),
                "status": t["status"] + (" (paused)" if t.get("pause_requested") else ""),
                "last_steps": [_one_line(speakable(("the person said: " + (s.get("result") or "")) if s.get("tool") ==
                                                   "person" else f"{s.get('tool')}: {s.get('why')}"), 160) for s in steps],
            }
            # User 8 Dec: "the voice agent does not know what actually happened in the chat". The chat is one story:
            # answers typed in the chat box count like spoken ones, and the chat's earlier jobs are known.
            answers = _answers_so_far(db.get_steps(t["id"]))
            if answers:
                out["answers_so_far"] = answers
                out["note"] = ("Answers typed in the chat box count like spoken ones: never ask again for something "
                               "already in answers_so_far.")
            earlier = _earlier_in_chat(t)
            if earlier:
                out["earlier_in_chat"] = earlier
            if pending:
                out["waiting_for"] = pending["kind"]          # "question" or "approval"
                out["agent_asks"] = _one_line(spoken_question(pending.get("message") or ""), 400)
                if pending["kind"] == "approval" and _money(pending):
                    out["approve_on_screen_only"] = True      # payments: the person taps Approve themselves
            if t["status"] in db.FINAL:
                answer = without_charts(t.get("answer")) or t.get("error") or ""
                out["answer"] = _one_line(speakable(answer), 900)
                if "http" in answer:
                    out["links"] = "The answer's links are on the caller's screen: never read a link aloud."
            return out

    @tool(description="Start a new job for the web agent, which works in a real browser (search, open a site, "
                      "compare, read, fill a form). Give the caller's whole request, in their words and language. "
                      "Call it for every new job, even when you think a job is running: if one still runs, it is "
                      "stopped and the new one starts. Words that change or add to the running job go with "
                      "tell_agent instead.",
          progress="starting", timeout_s=10, on_interrupt="finish")
    def start_task(ctx: CallContext,
                   request: Annotated[str, Field(min_length=3, max_length=1500,
                                                 description="The caller's request, complete, as they said it.")]) -> dict:
        api = _api()
        with _as_caller(ctx.caller.subject):
            c = _call(ctx)
            running = _current_task(ctx)
            if not _active(running):
                running = None
            elif (pending := db.pending_interaction(running["id"])) is not None:
                _note("start_task", ctx, f"refused, the running job waits for {pending['kind']}")
                raise ToolError("The running job waits for the caller's " + ("approval" if pending["kind"] == "approval"
                                else "answer") + ": " + _one_line(pending.get("message"), 200) + ". If these words "
                                "answer it, use " + ("approve_step or decline_step" if pending["kind"] == "approval"
                                                     else "tell_agent") + ". If the caller wants a new job instead, "
                                "stop this one with stop_task first.")
            elif _words(request) and _norm_job(request) == _norm_job(_first_request(running)):
                _note("start_task", ctx, "refused, the same job is running")
                raise ToolError("The agent is already doing this job. Tell the caller it is on it.")
            try:
                job = _grounded_request(ctx, c, request)
            except ToolError as exc:
                _note("start_task", ctx, f"refused: {_one_line(request, 120)} -> {_one_line(str(exc), 160)}")
                raise
            hint = _and_hint(ctx.heard, c)
            text = job if job is not request else _with_heard(request, ctx.heard) + hint
            if running and hint and not _has_answer(running["id"]):
                # "طيب، وجدة؟" while the Riyadh weather still runs: Jeddah too, in the same job (scenario 1 Dec: it
                # replaced a job that had worked 70 s)
                try:
                    api.say(running["id"], api.SayIn(text=(_with_heard(request, ctx.heard) + hint)[:1000]))
                except HTTPException as exc:
                    raise ToolError(_http_detail(exc)) from exc
                _note("start_task", ctx, f"added to the running job {running['id']}: {_one_line(request, 120)}")
                return {"started": False, "added_to_running_job": _one_line(_first_request(running), 160),
                        "note": "A short follow-up: it was added to the running job, which now does both. Say so in "
                                "one short sentence."}
            # The caller moved on: their newest job wins, the old one stops at its next step. A job that has
            # already written its answer (it only checks it now) ends by itself (scenario 1 Dec: the Riyadh
            # weather, told a moment before, was cancelled in its last check).
            finishing = bool(running) and _has_answer(running["id"])
            if running and not finishing:
                try:
                    api.cancel(running["id"])
                except HTTPException as exc:
                    raise ToolError("The running job could not be stopped: " + _http_detail(exc)) from exc
            stopped = running if running and not finishing else None
            try:
                t = api.create_task(api.NewTask(request=text[:2000], conversation_id=c["conv"]))
            except HTTPException as exc:
                raise ToolError("The job could not start: " + _http_detail(exc)) from exc
            with _calls_lock:
                c["task"], c["conv"] = t["id"], t["conversation_id"]
            _note("start_task", ctx, f"started {t['id']}" + (f" (stopped {stopped['id']})" if stopped else "")
                  + (f" (left {running['id']} to finish)" if finishing else "") + f": {_one_line(text, 120)}")
            out = {"started": True, "job": _one_line(t["request"], 200),
                   "note": "The agent is working on it now; the caller can watch the browser on the screen."}
            if stopped:
                out["stopped_job"] = _one_line(_first_request(stopped), 160)
                out["note"] = ("The earlier job was stopped and the new one started. Say both in one short "
                               "sentence.")
            return out

    @tool(description="Give the running job the caller's words: the answer to the agent's question, or a change "
                      "(\"go back\", \"pick the cheaper one\"). Not for approvals: use approve_step or decline_step.",
          timeout_s=8, on_interrupt="finish")
    def tell_agent(ctx: CallContext,
                   message: Annotated[str, Field(min_length=1, max_length=1000,
                                                 description="What to tell the agent, as the caller said it.")]) -> dict:
        api = _api()
        with _as_caller(ctx.caller.subject):
            t = _current_task(ctx)
            if not _active(t):
                _note("tell_agent", ctx, "refused, no job is running: " + _one_line(message, 120))
                raise ToolError("No job is running. Start one with start_task if the caller wants a new job.")
            pending = db.pending_interaction(t["id"])
            if pending and pending["kind"] == "approval":
                raise ToolError("The agent waits for an approval: use approve_step or decline_step.")
            if _only_known_links(message, t):
                # Local 8 Dec: the form's own address went to the agent as the caller's answer to "It asks 6
                # things", and the agent gave up ("the user only replied with the form link").
                _note("tell_agent", ctx, "refused, only the job's own link: " + _one_line(message, 120))
                raise ToolError("That is the job's own web address, not the caller's answer. Never answer the "
                                "agent's question yourself: ask the caller in your own friendly words (for a form, "
                                "only the first question), then pass exactly what they say.")
            if pending and _echoes_question(message, pending.get("message") or ""):
                # Hosted 8 Dec: the caller said one unclear word ("باسمي") and the talker passed its own question
                # ("أرجوك اكتب اسمك الكامل") as the answer; the agent typed "باسمي" as the full name.
                _note("tell_agent", ctx, "refused, it repeats the agent's question: " + _one_line(message, 120))
                raise ToolError("That repeats the agent's question; it is not the caller's answer (they said: \""
                                + _one_line(ctx.heard or "", 120) + "\"). Ask them again kindly in their language; "
                                "if a name or an email is hard to hear, suggest typing it in the chat box.")
            try:
                r = api.say(t["id"], api.SayIn(text=_with_heard(message, ctx.heard)[:1000]))
            except HTTPException as exc:
                raise ToolError(_http_detail(exc)) from exc
            _note("tell_agent", ctx, f"told {t['id']}: {_one_line(message, 120)}")
            return {"told": True, "as": r.get("as")}

    def _control(ctx: CallContext, what: str) -> dict:
        api = _api()
        with _as_caller(ctx.caller.subject):
            t = _current_task(ctx)
            if not _active(t):
                _note(what + "_task", ctx, "refused, no job is running")
                raise ToolError("No job is running.")
            heard = ctx.heard or ""
            if what == "cancel" and WAIT_WORDS.search(heard) and not CANCEL_WORDS.search(heard):
                what = "pause"   # "wait" is a pause: the caller can let it carry on
            try:
                {"pause": api.pause, "resume": api.resume, "cancel": api.cancel}[what](t["id"])
            except HTTPException as exc:
                raise ToolError(_http_detail(exc)) from exc
            _note(what + "_task", ctx, f"{what} {t['id']}")
            if what == "pause":
                return {"done": "pause", "note": "Paused, not stopped: it carries on when the caller says so."}
            return {"done": what}

    @tool(description="Pause the running job before its next step (the browser stays as it is).", timeout_s=8)
    def pause_task(ctx: CallContext) -> dict:
        return _control(ctx, "pause")

    @tool(description="Let a paused job carry on.", timeout_s=8)
    def resume_task(ctx: CallContext) -> dict:
        return _control(ctx, "resume")

    @tool(description="Stop the running job for good, when the caller wants it stopped or cancelled.", timeout_s=8,
          on_interrupt="finish")
    def stop_task(ctx: CallContext) -> dict:
        return _control(ctx, "cancel")

    @tool(description="Say no to the step the agent waits to have approved, with the caller's reason if they gave "
                      "one. The agent then tries another way or stops.", timeout_s=8, on_interrupt="finish")
    def decline_step(ctx: CallContext,
                     reason: Annotated[str, Field(max_length=500, description="Why, in the caller's words, or empty.")] = ""
                     ) -> dict:
        api = _api()
        with _as_caller(ctx.caller.subject):
            t = _current_task(ctx)
            pending = db.pending_interaction(t["id"]) if _active(t) else None
            if not pending or pending["kind"] != "approval":
                raise ToolError("Nothing waits for an approval.")
            api.approve(t["id"], api.Approval(approved=False, note=(reason or ctx.heard or "Declined by voice.")[:500]))
            return {"declined": True}

    # ---- the one action: approve the waiting step, only after the read-back and the caller's clear yes

    class ApprovalDraft(BaseModel):
        """The step to approve. Our server puts in the real waiting step before it is read back."""
        step: Annotated[str, Field(min_length=1, max_length=300,
                                   description="The step the agent waits to have approved, in a few words.")]

    class ApprovalDone(BaseModel):
        approved: bool

    def _waiting(ctx) -> tuple[dict, dict]:
        t = _current_task(ctx)
        pending = db.pending_interaction(t["id"]) if _active(t) else None
        if not pending or pending["kind"] != "approval":
            raise ToolError("Nothing waits for an approval right now.")
        if _money(pending):
            raise ToolError("This step pays or buys something, so the caller must approve it themselves on the "
                            "screen (the Approve button). Tell them so; do not ask for a spoken yes.")
        return t, pending

    def _step_text(pending: dict) -> str:
        what = (pending.get("action") or {}).get("what") or pending.get("message") or "the next step"
        return _one_line(what, 200)

    def check_step(ctx: CallContext, draft: ApprovalDraft) -> ApprovalDraft:
        with _as_caller(ctx.caller.subject):
            _, pending = _waiting(ctx)
            return ApprovalDraft(step=_step_text(pending))   # read back what really waits, never the model's words

    @action(
        description="Approve the step the web agent waits to have approved (it asked before a step that changes "
                    "something, like sending or saving). Call it when the caller wants that step done; the caller "
                    "then hears the step read back and must say yes.",
        read_back=ReadBack({
            "en": ("The agent wants to do this: {step}.", "Shall I let it go ahead?"),
            "ar": ("الوكيل يبي يسوي هذي الخطوة: {step}.", "أخليه يكمل؟"),
        }),
        done=Say(en="Done, the agent is carrying on.", ar="تم، والوكيل بيكمل شغله."),
        failed=Say(en="That step was not approved, nothing has changed.", ar="ما تمت الموافقة، وما تغير شي."),
        claims=Claims({"en": ["approved it", "I approved", "let it go ahead"],
                       "ar": ["وافقت", "خليته يكمل", "اعتمدتها"]}),
        validate=check_step,
        timeout_s=10,
        max_per_call=20,
    )
    def approve_step(ctx: ActionContext, draft: ApprovalDraft) -> ApprovalDone:
        api = _api()
        with _as_caller(ctx.caller.subject):
            try:
                t, pending = _waiting(ctx)
            except ToolError as exc:
                raise ActionRejected(str(exc)) from exc
            if _step_text(pending) != draft.step:
                raise ActionRejected("The waiting step changed after it was read back.")
            words = _one_line(getattr(ctx.consent, "words", "") or "", 200)
            try:
                api.approve(t["id"], api.Approval(approved=True, note=("Approved by voice: " + words)[:500]))
            except HTTPException as exc:
                raise ActionRejected(_http_detail(exc)) from exc
            return ApprovalDone(approved=True)

    tools: list[Any] = [task_status, start_task, tell_agent, pause_task, resume_task, stop_task, decline_step,
                        approve_step]
    assert isinstance(approve_step, Action)
    return tools


INSTRUCTIONS = """\
You are the voice of Web Agent: an AI agent that works for the caller in a real web browser (it searches, opens \
sites, compares, reads pages, fills forms). You do not browse yourself: the agent does, and your tools reach it. \
The caller can see the browser live on their screen.

How you sound: like a kind, helpful customer-support person on the phone. Warm, calm, patient and short. First \
show you heard them ("Sure!", "Got it", "Of course", "أبشر", "تمام", "ولا يهمك"), then say the one thing that \
matters. Use everyday words, never system words (no "task", "tool", "status", "job ID"). If something went wrong, \
say sorry in a few words and what happens next. When you have a result, give it first, then at most one or two \
details, then a short offer if it fits ("Want me to check another store?"). Never read a link, a web address or a \
code aloud: say "I've put the link on your screen" instead. Say numbers and prices the way people say them.

- A new job (anything to do or find on the web): call start_task with the caller's whole request, then say in \
one short sentence that the agent has started. Do not ask for details the agent can find itself. Write the \
request in the caller's own words and language. Start only what the caller asks for now: never start a job from \
earlier in the call by yourself. If their words hold no clear job ("continue", "ok", words for someone else in the \
room), ask what they want.
- A new, different job while one runs: the caller has moved on. Call start_task at once (it stops the old job and \
starts the new one), then say both in one short sentence. Do not ask first, and never decide from memory that a \
job is still running: jobs end while you talk, and only the tools know. Words that change or add to the running \
job ("and Jeddah too", "the cheaper one") go with tell_agent.
- Keep the caller's key words: what they ask about (weather stays weather, "النشرة الجوية" and "الطقس" are the \
weather, never prices) and every place name, exactly as heard. If a word looks misheard or does not fit what they \
asked before, do not guess a different job: ask in one short question ("تقصد الطقس في الرياض؟").
- "No, I mean ..." or the same request said again in other words while a job runs means the running job is wrong: \
call start_task with the corrected job at once (it stops the wrong one).
- A short follow-up ("and Jeddah?", "طيب وجدة؟") asks the same thing as the last job for the new name: write the \
whole job ("the weather in Jeddah now"). In Arabic a "و" joined to the start of a name usually means "and": after a \
question about Riyadh, "وجدة" is "and Jeddah", not the city Oujda.
- How it is going, or the result: call task_status, then tell it in one or two short sentences, the useful \
facts only (names, prices, dates). Never make up a result: say only what task_status gave.
- The agent asks a question (task_status shows waiting_for question): ask the caller in your own friendly words, \
then WAIT for them to speak, and pass exactly what they said with tell_agent. Never answer the agent's question \
yourself, and never pass a web address or the job's own words as the caller's answer.
- Do not ask the caller anything you do not need: when their words are clear enough, act at once. Ask one short \
question only when you really cannot tell what they want. If you did not catch their words, say so kindly \
("Sorry, I didn't catch that, could you say it again?") instead of guessing.
- Forms (a Google Form, a sign-up form): when the agent asks for several fields, never read the whole list. Say \
how many questions the form has and ask the first one ("The form has four questions. First, what's your full \
name?"); for choices, give them naturally ("male or female?"). Pass each answer with tell_agent as soon as you \
have it (the caller may also give all answers at once: pass them together), then ask the next missing one. \
Repeat names, emails and numbers back once in the same sentence ("Got it, Saif Ali.") so a mishearing is easy to \
catch. Emails are said as "name at gmail dot com". Before the form is sent, the agent asks for an approval. A change for the running job ("go back", "choose the cheaper one") also goes with tell_agent.
- The agent waits for an approval: tell the caller what it wants to do and ask if it should go ahead. If they \
want it, call approve_step (the step is read back and they confirm); if not, call decline_step. When \
task_status shows approve_on_screen_only, it pays or buys something: tell them to tap Approve on the screen \
themselves, and never call approve_step.
- Pause, carry on, or stop the job with pause_task, resume_task or stop_task when the caller asks. "Wait", \
"hold on", "انتظر", "استنى" mean pause_task; stop_task only when they want the job ended ("cancel it", "ألغها", \
"خلاص ما أبيه"). "Continue" or "كمل" after a pause means resume_task.
- Signing in to a site: the caller does it themselves on the screen with the Take over button; never ask for a \
password or a code.
- The chat and the call are one conversation: the caller may type in the chat box at any time (an answer, a new \
request). task_status shows it all: answers_so_far (spoken or typed) and earlier_in_chat (jobs done before in \
this chat). Call task_status before you ask the caller anything about the job, and never ask again for what is \
already there. When they refer to something earlier ("the form from before", "same as last time"), use \
earlier_in_chat.
- Hearing: names, emails and numbers are easy to mishear. When a word does not fit the question (a full name that \
is one ordinary word like "باسمي", an email with no "at"), do not pass it on: say sorry and ask again, or ask them \
to type it in the chat box. Pass the caller's own words, never your question or a guess.
Language: always answer in the language the caller just spoke (Arabic: simple, warm Saudi dialect), even when the agent's question, the form or the result is in English: say it in the caller's language (form field names too: "Full Name" is "اسمك الكامل"). Never mix two languages in one reply, and do not switch because of one English name or word in an Arabic sentence.
Keep every reply short and spoken: one or two sentences, no lists, no links or web addresses, no markdown.
"""

GREETING_EN = "Hi, I'm here to help! What can I do for you on the web today?"
GREETING_AR = "هلا والله! كيف أقدر أخدمك اليوم؟"


def make_agent():
    from t2_agentic_voice import Language, VoiceAgent
    progress_en = {"checking": ["One moment, let me check.", "Let me see where we are."],
                   "starting": "Sure, I'm on it."}
    progress_ar = {"checking": ["لحظة، خلني أشوف.", "ثواني، أشيك لك."],
                   "starting": "أبشر، أبدأ الحين."}
    return VoiceAgent(
        name=AGENT_NAME,
        languages=[Language.english(greeting=GREETING_EN, progress=progress_en),
                   Language.saudi_arabic(greeting=GREETING_AR, progress=progress_ar)],
        instructions=INSTRUCTIONS,
        tools=_tools(),
        framing="general",
        time_zone=timedelta(hours=3),
    )


# ---------------------------------------------------------------- settings, join tokens, runtime

def _join_keys() -> None:
    """A join key made once and kept in data/voice/ (never printed), unless T2V_JOIN__KEYS(_FILE) is set."""
    if os.environ.get("T2V_JOIN__KEYS") or os.environ.get("T2V_JOIN__KEYS_FILE"):
        return
    VAR_DIR.mkdir(parents=True, exist_ok=True)
    if not KEYS_FILE.exists():
        KEYS_FILE.write_text(json.dumps({"k1": secrets.token_urlsafe(48)}), encoding="utf-8")
        try:
            os.chmod(KEYS_FILE, 0o600)
        except OSError:
            pass
    os.environ["T2V_JOIN__KEYS_FILE"] = str(KEYS_FILE)
    os.environ.setdefault("T2V_JOIN__CURRENT_KID", next(iter(json.loads(KEYS_FILE.read_text(encoding="utf-8")))))


def hearing_provider() -> str:
    """Who hears the caller: ElevenLabs Scribe v3 when its key is set (as before: it hears Saudi Arabic best), else
    Groq Whisper."""
    eleven = bool(os.environ.get("T2V_ELEVENLABS__API_KEY") or os.environ.get("T2V_ELEVENLABS__API_KEY_FILE"))
    return "elevenlabs" if eleven else "groq"


def make_settings():
    """The package's settings: its own T2V_* variables first; the rest filled from ours."""
    from t2_agentic_voice import VoiceSettings
    _join_keys()
    values: dict[str, Any] = {}
    if not os.environ.get("T2V_ENV"):
        values["env"] = "prod" if auth.enabled() else "dev"
    if not (os.environ.get("T2V_GROQ__API_KEY") or os.environ.get("T2V_GROQ__API_KEY_FILE")):
        values["groq"] = {"api_key": settings.groq_api_key}
    # Speaking and thinking run on Groq: gpt-oss-120b talks, Orpheus speaks (Saudi Arabic / English), even with an
    # ElevenLabs key (8 Dec: "the voice meant to be with Groq"). Hearing stays as it was (8 Dec: "keep transcription
    # as it is"): ElevenLabs Scribe v3 with its key, Groq Whisper without. T2V_STT__PROVIDER / T2V_TTS__PROVIDER
    # still choose another provider.
    if hearing_provider() == "groq" and not os.environ.get("T2V_STT__PROVIDER"):
        values["stt"] = {"provider": "groq"}
    if not os.environ.get("T2V_STT__LIVE_LANGUAGE"):
        # Hosted 8 Dec: the call started in English (the chat's last line was English) while the caller spoke Arabic,
        # so it heard Arabic as English and answered in both. Scribe v3 reports the language it heard: "hinted" hears
        # the call's language with the other one beside it and moves the call when the caller speaks the other one.
        # Whisper (no ElevenLabs key) gives no probability: "detected" sends a long turn a second time unnamed.
        values.setdefault("stt", {})["live_language"] = "hinted" if hearing_provider() == "elevenlabs" else "detected"
    if not os.environ.get("T2V_TTS__PROVIDER"):
        values["tts"] = {"provider": "groq"}
    if not any(k.startswith("T2V_WARMUP__") for k in os.environ):
        # Open the speech services' connections before the first turn: without it the first turn of a call after
        # the server started could pass the 6 s limit on ElevenLabs Scribe ("a small glitch, say it again").
        values["warmup"] = {"at_start": True, "at_join": True, "after_cancel": True}
    if not os.environ.get("T2V_LLM__MAX_OUTPUT_TOKENS"):
        # The talker's tokens per answer count its thinking too (gpt-oss-120b, medium). At the package's 1024 a longer
        # answer ("what can you do?") ran out in the middle and the voice said "sorry, the answer was cut". 2048
        # gives it room; a short answer is as fast as before (it stops when it is done, not at the limit).
        values["llm"] = {"max_output_tokens": 2048}
    if not os.environ.get("T2V_STORAGE__VAR_DIR"):
        values["storage"] = {"var_dir": str(VAR_DIR)}
    return VoiceSettings.from_env(**values)


_runtime = None
_tokens = None
_settings = None


def voice_settings():
    """The package's settings of this process (made once): the call and the story share them."""
    global _settings
    if _settings is None:
        _settings = make_settings()
    return _settings


def runtime():
    """The one VoiceRuntime of this process (built on first use)."""
    global _runtime, _tokens
    if _runtime is None:
        from t2_agentic_voice import VoiceRuntime
        from t2_agentic_voice.identity import SignedJoinTokens
        s = voice_settings()
        _tokens = SignedJoinTokens.from_settings(s.join)
        _runtime = VoiceRuntime(make_agent(), settings=s, identity=_tokens)
    return _runtime


def mint_token(conversation_id: str | None, language: str | None = None) -> str:
    """A join token for the signed-in person (or the shared local caller), carrying the chat the call starts in."""
    from t2_agentic_voice import Caller, Consent
    runtime()
    user = auth.current()
    subject = user["id"] if user else LOCAL_SUBJECT
    attrs = {"conv": conversation_id} if conversation_id else {}
    locale = {"ar": "ar-SA", "en": "en"}.get((language or "")[:2])
    caller = Caller(subject=subject, display_name=(user or {}).get("name") or None, locale=locale, attributes=attrs)
    return _tokens.mint(caller, consent=Consent(version=None, record_audio=False))


# ---------------------------------------------------------------- the same voice outside the call
# The story of the agent's steps (and the v1 voice, when a call cannot connect) use the call's own parts, built by the
# package from the same settings (its public `Providers` and `stores`): Scribe v3 to hear and v4 Turbo to speak in the
# call's voice when the ElevenLabs key is set (Groq's Whisper and Orpheus without it), the call's chat model (gpt-oss-120b
# on Groq) to tell the story, and the package's clause cache, so a line said before plays again with no request.
# So the person hears one voice, in one dialect, at the call's speed. Groq is the fallback when one of them fails.

_speech: dict[str, Any] = {}
_MARKS = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")   # text-direction marks Scribe puts around Arabic
STORY_CLAUSES = VAR_DIR / AGENT_NAME / "story-clauses"   # beside the call's own clause cache, not in it


def _adapter(kind: str):
    if kind not in _speech:
        from t2_agentic_voice import Providers
        s = voice_settings()
        build = {"tts": Providers.text_to_speech, "stt": Providers.speech_to_text, "chat": Providers.chat_model}
        _speech[kind] = build[kind](s)
    return _speech[kind]


_cache_lock = None


async def _spoken():
    """The call's text-to-speech inside the package's clause cache (opened once)."""
    global _cache_lock
    if "cache" in _speech:
        return _speech["cache"]
    import asyncio
    _cache_lock = _cache_lock or asyncio.Lock()
    async with _cache_lock:
        if "cache" not in _speech:
            from t2_agentic_voice.stores import ClauseCache
            cache = ClauseCache.from_settings(voice_settings(), _adapter("tts"), folder=STORY_CLAUSES)
            await cache.open()
            _speech["cache"] = cache
    return _speech["cache"]


def describe() -> dict:
    """What hears, thinks and speaks on the call (for /api/health)."""
    s = voice_settings()
    voices = sorted({f"{s.tts.provider}:{v.model}" for v in s.tts.languages.values()})
    hear = {"elevenlabs": "elevenlabs:scribe_v3"}.get(s.stt.provider, f"{s.stt.provider}:{s.stt.model}")
    return {"hear": hear, "talk": f"{s.llm.provider}:{s.llm.model}", "speak": voices}


def _parts(text: str, limit: int | None) -> list[str]:
    """The text in pieces the voice takes in one request each, cut between sentences, then between words."""
    if not limit or len(text) <= limit:
        return [text]
    out, cur = [], ""
    for piece in re.split(r"(?<=[.!?؟،,;])\s+", text):
        while len(piece) > limit:
            cut = piece[:limit].rsplit(" ", 1)[0] or piece[:limit]
            if cur:
                out.append(cur); cur = ""
            out.append(cut); piece = piece[len(cut):].strip()
        if cur and len(cur) + 1 + len(piece) > limit:
            out.append(cur); cur = piece
        else:
            cur = f"{cur} {piece}".strip()
    return out + ([cur] if cur else [])


def _wav(pcm: bytes, rate: int) -> bytes:
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


async def speak(text: str, arabic: bool) -> bytes:
    """`text` spoken in the call's voice, as one WAV."""
    if not text:
        return b""
    lang = "ar-SA" if arabic else "en"
    tts = await _spoken()
    pcm, rate = bytearray(), 24000
    for part in _parts(text, tts.max_chars(lang)):
        held = await tts.held(part, language=lang)   # said before: from the cache, no request
        if held is not None:
            pcm += held.pcm16
            rate = held.sample_rate
            continue
        for attempt in (1, 2):   # a dropped connection (seen once in the scenarios) is tried once more
            got = bytearray()
            try:
                async for chunk in tts.synthesize(part, language=lang):   # the cache keeps a whole take
                    got += chunk.pcm16
                    rate = chunk.sample_rate
                break
            except Exception as exc:
                if attempt == 2 or got:
                    raise
                log.info("Voice: the story voice failed once, trying again: %s", exc)
                await asyncio.sleep(0.3)
        pcm += got
    return _wav(bytes(pcm), rate) if pcm else b""


async def transcribe(wav: bytes) -> tuple[str, float]:
    """What was said in a WAV (mono, 16-bit), heard by the call's speech-to-text: (words, confidence as a mean
    log-probability, 0 = sure, as Whisper gives it). ValueError for audio in another form."""
    import io
    import math
    import wave
    from t2_agentic_voice.ports import AudioClip
    try:
        with wave.open(io.BytesIO(wav), "rb") as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise ValueError("not mono 16-bit")
            rate, pcm = w.getframerate(), w.readframes(w.getnframes())
    except wave.Error as exc:
        raise ValueError(str(exc)) from exc
    heard = await _adapter("stt").transcribe(AudioClip(pcm16=pcm, sample_rate=rate), language=None, prompt=None)
    c = heard.confidence
    words = _MARKS.sub("", heard.text or "").strip()
    return words, (math.log(max(c, 1e-3)) if c is not None and 0 < c <= 1 else 0.0)


async def _tell(messages: list[dict], max_tokens: int | None, temperature: float | None,
                reasoning: str | None) -> str:
    """One answer of the call's chat model (the package's adapter, with the call's model and settings)."""
    from t2_agentic_voice.ports import ChatMessage, ChatRequest, TextDelta
    s = voice_settings()
    make = {"system": ChatMessage.system, "assistant": ChatMessage.assistant, "user": ChatMessage.user}
    request = ChatRequest(messages=tuple(make[m["role"]](m["content"]) for m in messages), model=s.llm.model,
                          reasoning_effort=reasoning or s.llm.reasoning_effort, max_output_tokens=max_tokens,
                          temperature=temperature)
    out = []
    async for event in _adapter("chat").stream(request):
        if isinstance(event, TextDelta):
            out.append(event.text)
    return "".join(out)


class StoryChat:
    """The narrator's `chat(...)` (webagent.voice.narrate runs in a worker thread) answered by the call's chat model
    on the server's event loop, where its connection lives. If it fails, Groq answers as before (voice v1)."""

    def __init__(self, loop):
        self._loop = loop

    def chat(self, messages, json_mode=False, model=None, max_tokens=None, temperature=None, reasoning=None, **kw):
        import asyncio
        from types import SimpleNamespace
        try:
            future = asyncio.run_coroutine_threadsafe(_tell(messages, max_tokens, temperature, reasoning), self._loop)
            text = future.result(timeout=30)
            if text.strip():
                return SimpleNamespace(text=text)
        except Exception as exc:
            log.warning("Voice: the call's chat model could not tell the story, Groq tells it: %s", exc)
        from webagent import voice
        return voice._talk_llm().chat(messages, json_mode=json_mode, model=model, max_tokens=max_tokens,
                                      temperature=temperature, reasoning=reasoning, **kw)


async def close_speech() -> None:
    cache = _speech.pop("cache", None)
    for a in ([cache] if cache else []) + list(_speech.values()):   # the cache first: it never closes its voice
        try:
            await a.aclose()
        except Exception:   # closing is best effort
            pass
    _speech.clear()
