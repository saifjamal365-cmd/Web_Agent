"""FastAPI: create tasks, follow them, approve or reply, cancel; serves the dashboard.

Run: uvicorn webagent.api.main:app --port 8020
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import time
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response as FastResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field, field_validator

from webagent import auth, control, files, scheduler, task_view, tracing, voice, voice_call
from webagent.agent import safety
from webagent.charts import without_charts
from webagent.config import ROOT, settings
from webagent.store import db
from webagent.worker import dispatch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("webagent.api")

# FastAPI's own OpenTelemetry request tracing off: our traces go to MLflow, and the voice package asks for it.
app = FastAPI(title="Web Agent", version="1.0.0",
              telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False})
app.add_middleware(auth.AuthMiddleware)   # accounts on: every /api route needs a signed-in person
WEB = ROOT / "web"

# Voice v2: the live voice call (T2 Agentic Voice), served under /voice. Its routes check their own join tokens,
# which /api/voice/call/token gives to the signed-in person. Off with WA_VOICE_CALL=0; the v1 voice stays.
VOICE_CALL = None
if voice_call.available():
    try:
        VOICE_CALL = voice_call.runtime()
        _voice_router = VOICE_CALL.router()
        # Started in our lifespan below instead, so a failure there never stops the API.
        _voice_router.lifespan_context = lambda _app: nullcontext()
        app.include_router(_voice_router, prefix="/voice")
    except Exception as exc:   # bad T2V_* settings: say so, keep the rest of the app
        log.error("Voice v2 is off: %s", exc)
        VOICE_CALL = None
_voice_started = False


# The live browser's sizes (webagent/browser/session.py DISPLAY_SIZES): 720p 1280x720 ... 1440p 2560x1440.
Display = Literal["720p", "900p", "1080p", "1440p"]


class NewTask(BaseModel):
    request: str = Field(min_length=3, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=36)
    start_url: str | None = Field(default=None, max_length=2000)
    source: Literal["user", "eval"] = "user"     # eval: from the eval scripts (traced in "web-agent-eval")
    display: Display | None = None               # the live browser's size; None: the default (1280x860)

    @field_validator("request")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("Write a task of at least 3 characters.")
        return v

    @field_validator("start_url")
    @classmethod
    def _url(cls, v: str | None) -> str | None:
        if v and not v.strip().lower().startswith(("http://", "https://")):
            raise ValueError("start_url must start with http:// or https://")
        return v.strip() if v else None


class Approval(BaseModel):
    approved: bool
    note: str | None = Field(default=None, max_length=500)


class ReplyIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class SayIn(BaseModel):
    text: str = Field(min_length=1, max_length=2400)   # a chat message (2000) and the mark or hint it may get


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    log.info("Web Agent API ready: %s", settings.describe())
    if settings.inline:
        # In inline mode the API process is also the worker: continue unfinished tasks.
        for t in db.list_tasks(limit=200):
            last = db.last_interaction(t["id"])
            if t["status"].startswith("waiting") and last and last["parked"] and not last["decided_at"]:
                continue  # waits for the person without a browser: their answer starts it
            if t["status"] in ("queued", "running", "waiting_approval", "waiting_user"):
                dispatch.submit(t["id"], resume=t["status"] != "queued")
        scheduler.start_inline()
        # The API runs the tasks itself here: make tracing ready now, not during the first task (about 20 s).
        import threading
        threading.Thread(target=tracing.warm, daemon=True, name="tracing-warm").start()
    global _voice_started
    async with AsyncExitStack() as voice_stack:
        if VOICE_CALL is not None:
            try:   # loads the turn models and makes the greetings' sound once (a few seconds)
                await voice_stack.enter_async_context(VOICE_CALL.lifespan(_app))
                _voice_started = True
                log.info("Voice v2 (live call) ready under /voice")
            except Exception as exc:
                log.error("Voice v2 could not start, the v1 voice stays: %s", exc)
        yield
        _voice_started = False
        if VOICE_CALL is not None:
            await voice_call.close_speech()


app.router.lifespan_context = lifespan


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
def health() -> dict:
    database = db.health()
    queue = dispatch.queue_ok()
    ok = database == "ok" and queue in ("ok", "inline") and bool(settings.groq_api_key)
    info = settings.describe()
    if settings.inline:
        info["load"] = dispatch.busy()
    if _voice_started:   # the story and the v1 voice speak and hear with the call's own voice (voice_call.speak)
        info["voice"] = voice_call.describe()
    return {"ok": ok, "database": database, "queue": queue, **info, "voice_call": _voice_started}


async def _speak(text: str) -> bytes:
    """A line read aloud: in the live call's voice when it runs (Groq Orpheus, or ElevenLabs if chosen), else Groq."""
    if _voice_started:
        t = voice._for_speech(text)
        try:
            return await voice_call.speak(t, voice.is_arabic(t))
        except Exception as exc:
            log.warning("Voice: the call's voice could not speak, Groq speaks this line: %s", exc)
    return await run_in_threadpool(voice.speak, text)


async def _hear(audio: bytes, name: str, task: dict | None) -> str:
    """What the person said: with the live call's speech-to-text when it runs (Groq Whisper, or ElevenLabs), else Groq."""
    if _voice_started and name.endswith(".wav"):
        try:
            words, confidence = await voice_call.transcribe(audio)
            heard = voice.Heard(words)
            heard.confidence = confidence
            return heard
        except Exception as exc:
            log.warning("Voice: the call's speech-to-text failed, Groq Whisper hears this turn: %s", exc)
    return await run_in_threadpool(voice.transcribe, audio, name, voice.whisper_prompt(task))


@app.post("/api/tasks", status_code=201)
def create_task(body: NewTask) -> dict:
    _own_chat(body.conversation_id)
    task = db.create_task(body.request, body.conversation_id, body.start_url, source=body.source,
                          user_id=auth.user_id(), display=body.display)
    try:
        dispatch.submit(task["id"])
    except Exception as exc:
        db.update_task(task["id"], status="failed", error=f"Could not queue the task: {type(exc).__name__}")
        raise HTTPException(503, "The task queue is not reachable. Is Redis (Memurai) running?") from exc
    return task


class ChatSend(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=36)
    display: Display | None = None
    # auto: code decides; add: the person chose "add it to the running job"; new: they chose "start a new job"
    choice: Literal["auto", "add", "new"] = "auto"


RUNS = ("queued", "running", "paused")


@app.post("/api/chat/send")
def chat_send(body: ChatSend) -> dict:
    """A message typed in the chat box. While a job of this chat runs, code decides whether the words are for that job
    or a new one (user 16 Dec: a change started a new task, so the plan was dropped and Edge restarted):
    {"as": "instruction"} the running job takes them and keeps its plan and browser; {"as": "ask", "question"} it is
    not clear, nothing changed; {"as": "task"} a new job started (after the person's "new", the running one stops)."""
    from webagent import followup
    from webagent.agent import smalltalk
    _own_chat(body.conversation_id)
    text_ = body.text.strip()
    if smalltalk.reply(text_):
        # "hi", "thanks", "مرحبا": a quick friendly reply of its own, never words for a running job (user 16 Dec: "hi"
        # could not be sent at all)
        return {"as": "task", "task": _start_task(text_, body.conversation_id, body.display)}
    running = None
    if body.conversation_id:
        rows = db.list_tasks(body.conversation_id, 20, user_id=auth.owner_filter())
        # a greeting's quick reply is never "the running job" (live 16 Dec: "and Jeddah" went to the "hi" message)
        running = next((t for t in rows if t["status"] in RUNS and not t.get("watch_id")
                        and not smalltalk.reply(t["request"])), None)
    if running and body.choice != "new":
        kind = "change" if body.choice == "add" else followup.classify(text_, running["request"])
        if kind == "change":
            words = followup.as_addition(text_) if body.choice == "add" else text_ + followup.and_hint(text_)
            r = say(running["id"], SayIn(text=words))
            return {"as": r.get("as", "instruction"), "task": db.get_task(running["id"])}
        if kind == "unclear":
            return {"as": "ask", "task": running,
                    "question": followup.ask_text(voice.is_arabic(text_), running["request"])}
    if running and body.choice == "new":
        cancel(running["id"])
    if len(text_) < 3:
        raise HTTPException(422, "Please write a little more for a new task.")
    task = create_task(NewTask(request=text_, conversation_id=body.conversation_id, display=body.display))
    return {"as": "task", "task": task}


def _start_task(text_: str, conversation_id: str | None, display: str | None) -> dict:
    """A new task for a short message the request rules would refuse (a two-letter "hi")."""
    task = db.create_task(text_, conversation_id, None, source="user", user_id=auth.user_id(), display=display)
    try:
        dispatch.submit(task["id"])
    except Exception as exc:
        db.update_task(task["id"], status="failed", error=f"Could not queue the task: {type(exc).__name__}")
        raise HTTPException(503, "The task queue is not reachable.") from exc
    return task


@app.get("/api/tasks")
def list_tasks(conversation_id: str | None = None, limit: int = 50) -> list[dict]:
    return db.list_tasks(conversation_id, min(max(limit, 1), 200), user_id=auth.owner_filter())


def _task_or_404(task_id: str) -> dict:
    t = db.get_task(task_id)
    if not t or not auth.can_see(t.get("user_id")):   # another account's task does not exist for you
        raise HTTPException(404, "No such task.")
    return t


def _own_chat(conversation_id: str | None) -> None:
    """A chat belongs to one account: you cannot add to (or read through) someone else's chat."""
    if auth.enabled() and conversation_id:
        owners = db.conversation_owners(conversation_id)
        if owners and owners != {auth.user_id()}:
            raise HTTPException(404, "No such chat.")


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str) -> dict:
    t = _task_or_404(task_id)
    place = dispatch.position(task_id) if t["status"] == "queued" else None
    return {**t, "steps": db.get_steps(task_id), "pending": db.pending_interaction(task_id), "queue_position": place,
            "call_lines": db.call_lines(task_id)}


@app.post("/api/tasks/{task_id}/approve")
def approve(task_id: str, body: Approval) -> dict:
    _task_or_404(task_id)
    if not db.answer_interaction(task_id, {"approved": body.approved, "note": body.note or ""}, kind="approval"):
        raise HTTPException(409, "This task is not waiting for an approval.")
    _continue_if_parked(task_id)
    return {"ok": True}


def _only_job_links(task: dict, text_: str) -> bool:
    """The text holds nothing but web addresses the job already has. Local 8 Dec: the form's link, pasted again in the
    chat, became the answer to "What is your full name?"."""
    links = re.findall(r"https?://\S+", text_ or "")
    rest = re.sub(r"https?://\S+", " ", text_ or "").strip(" .,،:;-\n\t")
    return bool(links) and not rest and all(u.rstrip(".,") in (task.get("request") or "") for u in links)


def _not_an_answer(task: dict, text_: str) -> None:
    p = db.pending_interaction(task["id"])
    if p and p["kind"] == "question" and _only_job_links(task, text_):
        raise HTTPException(409, "The agent already has this link and is working on it. Please answer its question: "
                                 + (p.get("message") or "")[:300])


@app.post("/api/tasks/{task_id}/reply")
def reply(task_id: str, body: ReplyIn) -> dict:
    _not_an_answer(_task_or_404(task_id), body.text)
    if not db.answer_interaction(task_id, {"text": body.text}, kind="question"):
        raise HTTPException(409, "This task is not waiting for a reply.")
    _continue_if_parked(task_id)
    return {"ok": True}


def _continue_if_parked(task_id: str) -> None:
    """The task gave its browser back while it waited: queue it again to continue from its checkpoint."""
    last = db.last_interaction(task_id)
    if last and last["parked"]:
        db.update_task(task_id, status="queued")
        dispatch.submit(task_id, resume=True)


@app.post("/api/tasks/{task_id}/say")
def say(task_id: str, body: SayIn) -> dict:
    """The person talks to the agent while it works ("go back to the previous tab"). If the agent is waiting for an
    answer, this is the answer; if it waits for an approval, it is a no with these words; otherwise the agent reads
    it before its next step (it also ends a pause)."""
    t = _task_or_404(task_id)
    if t["status"] in db.FINAL:
        raise HTTPException(409, "This task has already ended. Start a new one.")
    text_ = body.text.strip()
    _not_an_answer(t, text_)
    pending = db.pending_interaction(task_id)
    if pending and pending["kind"] == "question":
        db.answer_interaction(task_id, {"text": text_}, kind="question")
        _continue_if_parked(task_id)
        return {"ok": True, "as": "reply"}
    if pending and pending["kind"] == "approval":
        # Typed in the chat box while the agent waits for an OK (user 13 Dec: "write عمان as amman" started a new
        # task). A plain yes approves (payments still need the Approve button); anything else is a no with these
        # words, and the agent follows a requested change ("write it as amman") instead of stopping.
        problem = voice.voice_approval_problem(text_, pending)
        if problem == "money" and voice.YES.search(text_) and not voice.NO.search(text_):
            raise HTTPException(409, "This one involves paying or buying: please press Approve yourself.")
        if not problem:
            db.answer_interaction(task_id, {"approved": True, "note": "Approved in the chat: " + text_[:200]},
                                  kind="approval")
            _continue_if_parked(task_id)
            return {"ok": True, "as": "approval"}
        db.answer_interaction(task_id, {"approved": False, "note": text_}, kind="approval")
        _continue_if_parked(task_id)
        return {"ok": True, "as": "rejection"}
    db.add_instruction(task_id, text_)
    return {"ok": True, "as": "instruction"}


@app.post("/api/tasks/{task_id}/pause")
def pause(task_id: str) -> dict:
    """Stop before the next step and wait (the browser stays as it is) until resume, a new instruction, or cancel."""
    t = _task_or_404(task_id)
    if t["status"] in db.FINAL:
        raise HTTPException(409, "This task has already ended.")
    db.update_task(task_id, pause_requested=True)
    return {"ok": True}


@app.post("/api/tasks/{task_id}/resume")
def resume(task_id: str) -> dict:
    _task_or_404(task_id)
    db.update_task(task_id, pause_requested=False)
    return {"ok": True}


@app.post("/api/tasks/{task_id}/cancel")
def cancel(task_id: str) -> dict:
    t = _task_or_404(task_id)
    if t["status"] in db.FINAL:
        return {"ok": True, "status": t["status"]}
    last = db.last_interaction(task_id)
    if t["status"] == "queued" or (last and last["parked"] and not last["decided_at"]):
        # nothing holds this task (queued, or waiting without a browser): stop it right here
        if last and not last["decided_at"]:
            db.answer_interaction(task_id, {"cancelled": True})
        db.update_task(task_id, status="cancelled", cancel_requested=True, answer="Cancelled by the person.")
    else:
        db.update_task(task_id, cancel_requested=True)
    return {"ok": True}


# ---------------------------------------------------------------- chats: the list, rename, pin, delete, export;
# and one message: edit (ask again with new words), retry, delete

STILL_RUNNING = "This job is still running. End it first (End task), then try again."


class ChatIn(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    pinned: bool | None = None


class EditIn(BaseModel):
    request: str = Field(min_length=3, max_length=2000)


def _chat_or_404(chat_id: str) -> dict:
    chat_id = chat_id[:36]
    _own_chat(chat_id)
    found = [c for c in db.list_chats(user_id=auth.owner_filter()) if c["id"] == chat_id]
    if not found:
        raise HTTPException(404, "No such chat.")
    return found[0]


def _forget(task_ids: list[str]) -> None:
    """After a delete: the saved agent state (checkpoints) and the downloaded files of those tasks."""
    import shutil

    try:
        from webagent.agent.graph import checkpointer

        saver = checkpointer()
        for tid in task_ids:
            saver.delete_thread(tid)
    except Exception as exc:   # the messages are gone either way; old state only takes space
        log.warning("Could not remove the saved state of deleted tasks: %s", exc)
    for tid in task_ids:
        shutil.rmtree(files.DOWNLOADS / files.safe_name(tid), ignore_errors=True)


@app.get("/api/chats")
def list_chats(q: str = "", limit: int = 200) -> list[dict]:
    return db.list_chats(user_id=auth.owner_filter(), q=q[:200], limit=max(1, min(limit, 500)))


@app.patch("/api/chats/{chat_id}")
def update_chat(chat_id: str, body: ChatIn) -> dict:
    _chat_or_404(chat_id)
    fields = body.model_dump(exclude_unset=True)
    if not fields:
        raise HTTPException(400, "Send a new title or pinned.")
    return db.update_chat(chat_id[:36], user_id=auth.user_id(), **fields)


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str) -> dict:
    chat = _chat_or_404(chat_id)
    if db.chat_active_tasks(chat["id"]):
        raise HTTPException(409, "A job in this chat is still running. End it first, then delete the chat.")
    ids = db.delete_chat(chat["id"])
    _forget(ids)
    return {"ok": True, "deleted_messages": len(ids)}


@app.get("/api/chats/{chat_id}/export")
def export_chat(chat_id: str) -> Response:
    """The whole chat as a Markdown file: each request with its answer and sources."""
    chat = _chat_or_404(chat_id)
    rows = list(reversed(db.list_tasks(conversation_id=chat["id"], limit=1000, user_id=auth.owner_filter())))
    out = [f"# {chat['name']}", ""]
    for t in rows:
        out += [f"## You ({t['created_at'][:16].replace('T', ' ')} UTC)", "", t["request"], "",
                f"**Agent** ({LABEL_EN.get(t['status'], t['status'])})", "", without_charts(t["answer"]) or t["error"] or "(no answer yet)", ""]
        out += [f"- {s}" for s in t["sources"] or []] + ([""] if t["sources"] else [])
    from urllib.parse import quote

    name = files.safe_name(chat["name"])[:60] or "chat"   # may be Arabic: the header gives it in UTF-8 too
    return Response("\n".join(out), media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename=\"chat.md\"; filename*=UTF-8''{quote(name + '.md')}"})


LABEL_EN = {"done": "done", "partial": "partly done", "failed": "failed", "cancelled": "stopped", "queued": "queued", "running": "working"}


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str) -> dict:
    t = _task_or_404(task_id)
    if t["status"] in db.ACTIVE:
        raise HTTPException(409, STILL_RUNNING)
    db.delete_task(task_id)
    _forget([task_id])
    return {"ok": True}


@app.post("/api/tasks/{task_id}/edit", status_code=201)
def edit_task(task_id: str, body: EditIn) -> dict:
    """Change a message: the agent does it again with the new words, and the old message and answer go away."""
    t = _task_or_404(task_id)
    if t["status"] in db.ACTIVE:
        raise HTTPException(409, STILL_RUNNING)
    new = create_task(NewTask(request=body.request, conversation_id=t["conversation_id"]))
    db.delete_task(task_id)
    _forget([task_id])
    return new


@app.post("/api/tasks/{task_id}/retry", status_code=201)
def retry_task(task_id: str) -> dict:
    """Ask the same thing again as a new message (the old answer stays to compare)."""
    t = _task_or_404(task_id)
    if t["status"] in db.ACTIVE:
        raise HTTPException(409, STILL_RUNNING)
    return create_task(NewTask(request=t["request"], conversation_id=t["conversation_id"]))


# ---------------------------------------------------------------- voice (Groq: Whisper, a fast talk model, Orpheus)

MAX_AUDIO = 8 * 1024 * 1024


class SpeakIn(BaseModel):
    text: str = Field(min_length=1, max_length=1500)


@app.get("/api/voice")
def voice_info() -> dict:
    """What the voice uses. The dashboard calls this when Voice is turned on, which also opens the connections to
    Groq ahead of the first spoken turn."""
    import threading
    threading.Thread(target=voice.warm_up, daemon=True).start()
    return {"enabled": bool(settings.groq_api_key), "hear": settings.stt_model, "talk": settings.talk_model,
            "speak": {"ar": f"{settings.tts_model_ar} ({settings.tts_voice_ar})",
                      "en": f"{settings.tts_model_en} ({settings.tts_voice_en})"}}


class CallTokenIn(BaseModel):
    conversation_id: str | None = Field(default=None, max_length=36)
    language: Literal["en", "ar"] | None = None


@app.post("/api/voice/call/token")
def voice_call_token(body: CallTokenIn) -> dict:
    """Voice v2: a one-use join token (60 s) for a live call, as the signed-in person, in this chat."""
    if not _voice_started:
        raise HTTPException(503, "The live voice call is not running on this server.")
    _own_chat(body.conversation_id)
    return {"token": voice_call.mint_token(body.conversation_id, body.language)}


@app.get("/api/voice/call/{call_id}")
def voice_call_state(call_id: str) -> dict:
    """Voice v2: the chat and job a live call works with, so the dashboard can show the job the voice started."""
    state = voice_call.call_state(call_id[:80])
    me_ = auth.current()
    if not state or state["owner"] != (me_["id"] if me_ else voice_call.LOCAL_SUBJECT):
        return {"conversation_id": None, "task_id": None}
    # The value heard and waiting for the caller's yes: the screen shows it with Yes / No (research: show the value
    # on screen at once, so a mishearing is caught before it is typed)
    return {"conversation_id": state["conv"], "task_id": state["task"],
            "heard": voice_call.draft_state(call_id[:80])}


class DraftIn(BaseModel):
    ok: bool
    id: str = Field(default="", max_length=16)


@app.post("/api/voice/call/{call_id}/heard")
def voice_call_heard(call_id: str, body: DraftIn) -> dict:
    """The caller's Yes (it goes to the agent) or No (ask again) on the screen for the value the call heard."""
    me_ = auth.current()
    now_ = voice_call.draft_state(call_id[:80])
    if not now_ or (body.id and body.id != now_["id"]):
        return {"status": "gone"}
    out = voice_call.draft_answer(call_id[:80], me_["id"] if me_ else voice_call.LOCAL_SUBJECT, body.ok)
    return out or {"status": "gone"}


class CallFollowIn(BaseModel):
    conversation_id: str | None = Field(default=None, max_length=64)
    task_id: str | None = Field(default=None, max_length=64)


@app.post("/api/voice/call/{call_id}/follow")
def voice_call_follow(call_id: str, body: CallFollowIn) -> dict:
    """Voice v2: the chat the person works in on the screen becomes the call's chat (8 Dec: the call started before
    the chat existed, so it never saw the form link pasted in the chat and kept asking for it)."""
    _own_chat(body.conversation_id)
    if body.task_id:
        _task_or_404(body.task_id)
    me_ = auth.current()
    ok = voice_call.follow(call_id[:80], me_["id"] if me_ else voice_call.LOCAL_SUBJECT,
                           body.conversation_id, body.task_id)
    return {"followed": ok}


@app.post("/api/voice/speak")
async def voice_speak(body: SpeakIn) -> Response:
    """Read a line aloud (the dashboard narrates the agent's steps with this)."""
    try:
        audio = await _speak(body.text)
    except Exception as exc:
        log.warning("Voice speak failed: %s", exc)
        raise HTTPException(502, "The voice could not speak right now.") from exc
    if not audio:
        return Response(status_code=204)
    return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})


def _voice_act(turn: voice.Turn, task: dict | None, conversation_id: str | None) -> dict:
    """Do what the person asked by voice, through the same functions the dashboard buttons use."""
    out = {"task_id": task["id"] if task else None, "conversation_id": conversation_id or (task or {}).get("conversation_id")}
    active = bool(task) and task["status"] not in db.FINAL
    action, args = turn.action, turn.args
    if action == "wait":
        return {**out, "done": "wait"}   # half a sentence: the dashboard joins it to what comes next
    text = str(args.get("text") or args.get("request") or turn.heard).strip()
    pending = (task or {}).get("pending")
    if active and pending and pending.get("kind") == "approval" and action in ("say", "start_task", "none"):
        # Words while it waits for a yes/no are never taken as a silent "no": a clear yes or no counts,
        # anything else gets the question again.
        if voice.voice_approval_problem(turn.heard, pending) in ("", "money"):
            action = "approve"
        elif voice.NO.search(turn.heard):
            action = "reject"
        else:
            turn.reply = voice.unclear_yes_reply(turn.arabic)
            return {**out, "done": "none", "refused": "not a clear yes"}
    if action == "start_task" and active:
        action = "say"   # one job at a time: new words go to the running task
    if action in ("say", "later_task") and not active:
        action = "start_task"   # nothing running: a follow-up starts a new task in the same chat
    try:
        if action == "later_task":   # a separate job while one runs: queued, it starts after the current one
            request = str(args.get("request") or turn.heard).strip()
            if len(request) < 3:
                return {**out, "done": "none"}
            t = create_task(NewTask(request=request, conversation_id=out["conversation_id"]))
            return {**out, "queued_task_id": t["id"], "done": "later_task"}
        if action == "start_task":
            request = str(args.get("request") or turn.heard).strip()
            if len(request) < 3:
                return {**out, "done": "none"}
            t = create_task(NewTask(request=request, conversation_id=out["conversation_id"]))
            return {**out, "task_id": t["id"], "conversation_id": t["conversation_id"], "done": "start_task"}
        if not active:
            return {**out, "done": "none"}
        tid = task["id"]
        if action == "say":
            # The person's own words come first: the talk model's short version can drop details ("the
            # where-to-buy page" -> "that page") or even flip them, and the agent's model is the stronger one.
            words = turn.heard.strip()
            if words and voice._norm(text) and voice._norm(text) != voice._norm(words):
                text = f"{words[:600]}\n(The voice assistant understood: {text[:300]})"
            else:
                text = words or text
            r = say(tid, SayIn(text=text[:1000]))
            return {**out, "done": "say", "as": r.get("as")}
        if action in ("pause", "resume", "cancel"):
            {"pause": pause, "resume": resume, "cancel": cancel}[action](tid)
            return {**out, "done": action}
        if action == "approve":
            problem = voice.voice_approval_problem(turn.heard, pending)
            if problem == "money":
                turn.reply = voice.money_reply(turn.arabic)
                return {**out, "done": "none", "refused": problem}
            if problem:
                turn.reply = voice.unclear_yes_reply(turn.arabic)
                return {**out, "done": "none", "refused": problem}
            approve(tid, Approval(approved=True, note="Approved by voice: " + turn.heard[:200]))
            return {**out, "done": "approve"}
        if action == "reject" and pending and pending.get("kind") == "approval":
            approve(tid, Approval(approved=False, note=turn.heard[:500]))
            return {**out, "done": "reject"}
    except HTTPException as exc:
        log.info("Voice action %s not done: %s", action, exc.detail)
        return {**out, "done": "none", "error": exc.detail}
    return {**out, "done": "none"}


def _header_text(request: Request, name: str) -> str:
    """A header the dashboard sends URL-encoded (headers cannot carry Arabic as it is)."""
    raw = request.headers.get(name) or ""
    if not raw or len(raw) > 20000:
        return ""
    from urllib.parse import unquote
    return unquote(raw).strip()


def _agent_said(request: Request) -> list[str]:
    """What the dashboard just played aloud (header X-Agent-Said: URL-encoded JSON list), to catch echoes."""
    try:
        data = json.loads(_header_text(request, "x-agent-said") or "[]")
        return [str(x)[:600] for x in data[:10]] if isinstance(data, list) else []
    except (ValueError, TypeError):
        return []


class NarrateIn(BaseModel):
    task_id: str = Field(min_length=1, max_length=64)
    after_step: int = Field(default=0, ge=0)
    event: str = Field(default="", max_length=32)
    told: list[str] = Field(default_factory=list, max_length=10)
    language: str = Field(default="", max_length=8)   # the call's language now ("ar"/"en"): the story speaks it


@app.post("/api/voice/narrate")
async def voice_narrate(body: NarrateIn) -> dict:
    """The agent's work since `after_step`, told as a short spoken story (not the raw steps, not a list)."""
    t = _task_or_404(body.task_id)
    task = {**t, "steps": db.get_steps(body.task_id), "pending": db.pending_interaction(body.task_id)}
    # With the live call running, its own chat model tells the story (voice_call.StoryChat), as its voice says it.
    kw = {"llm": voice_call.StoryChat(asyncio.get_running_loop())} if _voice_started else {}
    text, last = await run_in_threadpool(voice.narrate, task, body.after_step, body.event,
                                         [x[:400] for x in body.told], language=body.language, **kw)
    spoken = ""
    if text:
        try:
            wav = await _speak(text)
            spoken = base64.b64encode(wav).decode() if wav else ""
        except Exception as exc:
            log.warning("Voice speak failed: %s", exc)
    p = task.get("pending")
    out = {"text": text, "last_step": last, "audio": spoken}
    if text and p and p.get("kind") == "question":
        out["question_id"] = p["id"]   # the page says when this line has played (/api/voice/said)
    return out


class SaidIn(BaseModel):
    task_id: str = Field(min_length=1, max_length=64)
    question_id: int = Field(ge=1)


@app.post("/api/voice/said")
def voice_said(body: SaidIn) -> dict:
    """The screen's voice has said the agent's question aloud on the call: the call's talker does not ask it again."""
    _task_or_404(body.task_id)
    p = db.pending_interaction(body.task_id)
    if p and p["id"] == body.question_id:
        task_view.mark_said_aloud(body.task_id, body.question_id)
        return {"ok": True}
    return {"ok": False}


@app.post("/api/voice/turn")
async def voice_turn(request: Request, task_id: str | None = None, conversation_id: str | None = None) -> dict:
    """One spoken turn: the audio of what the person said (WAV/WebM) -> words -> action -> spoken reply."""
    audio = await request.body()
    if not audio:
        raise HTTPException(400, "No audio.")
    if len(audio) > MAX_AUDIO:
        raise HTTPException(413, "That recording is too long.")
    name = "speech.webm" if "webm" in (request.headers.get("content-type") or "") else "speech.wav"
    task = None
    if task_id:
        t = db.get_task(task_id)
        if t and not auth.can_see(t.get("user_id")):
            raise HTTPException(404, "No such task.")
        if t:
            task = {**t, "steps": db.get_steps(task_id), "pending": db.pending_interaction(task_id)}
    _own_chat(conversation_id)
    t_start = time.time()
    try:
        heard = await _hear(audio, name, task)
    except Exception as exc:
        log.warning("Voice transcribe failed: %s", exc)
        raise HTTPException(502, "Could not hear that (speech-to-text failed).") from exc
    if voice.is_noise(heard):
        return {"heard": heard, "ignored": True}
    if voice.is_echo(heard, _agent_said(request)):
        return {"heard": heard, "ignored": True, "echo": True}   # the mic heard the agent's own voice
    t0 = time.time()
    timing = {"hear": int((t0 - t_start) * 1000)}
    confidence = float(getattr(heard, "confidence", 0.0) or 0.0)
    before = _header_text(request, "x-said-before")[:400]   # the start of the sentence, said before a pause
    heard = f"{before} {heard}" if before else str(heard)
    confirming = _header_text(request, "x-confirming")[:600]   # a job the voice asked "do you mean...?" about
    conv = conversation_id or (task or {}).get("conversation_id")
    chat = [c for c in db.list_tasks(conversation_id=conv, limit=4, user_id=auth.owner_filter())
            if c["id"] != task_id][:3] if conv else []
    if confirming and voice.YES.search(heard) and not voice.NO.search(heard) and len(heard.split()) <= 5:
        # "yes" to "do you mean...?": start exactly that job, no guessing
        ar = voice.is_arabic(heard) or voice.is_arabic(confirming)
        turn = voice.Turn(heard=heard, action="start_task", args={"request": confirming}, arabic=ar,
                          reply="تمام، أبشر." if ar else "Okay, on it.")
    else:
        turn = await run_in_threadpool(lambda: voice.think(heard, task, chat=chat, confidence=confidence,
                                                           confirming=confirming))
    timing["think"] = int((time.time() - t0) * 1000)
    if turn.action == "wait" and len(heard) > 300:
        turn.action, turn.reply = "none", voice.unclear_reply(turn.arabic)   # never hold on forever
    if turn.action == "wait":
        _voice_log(task_id, turn, confidence, {"done": "wait"}, t_start, timing)
        return {**voice.describe(turn), "done": "wait", "hold": heard, "audio": "",
                "task_id": task_id, "conversation_id": conversation_id}
    if turn.action == "confirm":
        guess = str(turn.args.get("request") or heard).strip()
        result = {"done": "confirm", "confirm": guess, "task_id": task_id, "conversation_id": conv}
    else:
        result = await run_in_threadpool(_voice_act, turn, task, conversation_id)
    spoken = ""
    t_speak = time.time()
    try:
        wav = await _speak(turn.reply)
        spoken = base64.b64encode(wav).decode() if wav else ""
    except Exception as exc:
        log.warning("Voice speak failed: %s", exc)
    timing["speak"] = int((time.time() - t_speak) * 1000)
    _voice_log(task_id, turn, confidence, result, t_start, timing)
    return {**voice.describe(turn), **result, "confidence": round(confidence, 2), "ms": timing, "audio": spoken}


def _voice_log(task_id: str | None, turn: voice.Turn, confidence: float, result: dict, t0: float,
               timing: dict | None = None) -> None:
    """One line per spoken turn in data/voice.jsonl (local only): what was heard, how sure, what was done."""
    if not settings.voice_log:
        return
    try:
        row = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": task_id, "heard": turn.heard,
               "confidence": round(confidence, 2), "action": turn.action, "args": turn.args, "reply": turn.reply,
               "done": result.get("done"), "ms": int((time.time() - t0) * 1000), "stages": timing or {}}
        path = Path(settings.voice_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as exc:
        log.debug("Voice log not written: %s", exc)


@app.get("/api/tasks/{task_id}/screen")
def screen(task_id: str, request: Request) -> Response:
    """The live picture. The page asks often while a task runs: an unchanged picture is answered with 304 (its
    ETag), and X-Page-Size gives the page's size in page pixels (the picture can be sharper than the page)."""
    _task_or_404(task_id)
    folder = Path(settings.live_dir) / files.safe_name(task_id)
    path = folder / "latest.jpg"
    headers = {"Cache-Control": "no-store"}
    for _ in range(2):   # (Windows) the browser may be replacing the picture this very moment
        try:
            st = path.stat()
            tag = f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
            headers["ETag"] = tag
            try:
                headers["X-Page-Size"] = (folder / "latest.size").read_text(encoding="utf-8").strip()[:20]
            except OSError:
                pass
            if request.headers.get("if-none-match") == tag:
                return Response(status_code=304, headers=headers)
            return Response(path.read_bytes(), media_type="image/jpeg", headers=headers)
        except FileNotFoundError:
            break
        except OSError:
            time.sleep(0.05)
    return Response(status_code=204, headers={"Cache-Control": "no-store"})


@app.get("/api/skills")
def skills() -> list[dict]:
    return db.list_skills()


class NewWatch(BaseModel):
    request: str = Field(min_length=3, max_length=2000)
    every_minutes: int = Field(ge=5, le=60 * 24 * 7, description="How often to check, in minutes (5 min to 7 days)")
    conversation_id: str | None = Field(default=None, max_length=36)


@app.post("/api/watches", status_code=201)
def create_watch(body: NewWatch) -> dict:
    _own_chat(body.conversation_id)
    w = db.create_watch(body.request.strip(), body.every_minutes, body.conversation_id, user_id=auth.user_id())
    if settings.inline:
        scheduler.start_inline()
    started = scheduler.tick()  # first run now
    return {**db.get_watch(w["id"]), "started_task": started[0] if started else None}


@app.get("/api/watches")
def list_watches() -> list[dict]:
    return db.list_watches(user_id=auth.owner_filter())


@app.delete("/api/watches/{watch_id}")
def stop_watch(watch_id: str) -> dict:
    w = db.get_watch(watch_id)
    if not w or not auth.can_see(w.get("user_id")) or not db.stop_watch(watch_id):
        raise HTTPException(404, "No such watch.")
    return {"ok": True}


# ---------------------------------------------------------------- files (for upload tasks; downloads of tasks)

MAX_UPLOAD = 25 * 1024 * 1024


@app.post("/api/files", status_code=201)
async def upload_file(request: Request, name: str) -> dict:
    """Give the agent a file (raw body, ?name=cv.pdf). It goes to the inbox; the agent can attach it to forms."""
    clean = files.safe_name(name)
    if files.blocked(clean):
        raise HTTPException(400, "Program files are not accepted.")
    data = await request.body()
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Files up to 25 MB.")
    path = files.unique_path(files.inbox(auth.user_id()), clean)
    path.write_bytes(data)
    return {"name": path.name, "where": "inbox", "size": len(data)}


@app.get("/api/files")
def list_files(task_id: str = "none") -> list[dict]:
    if task_id != "none":
        _task_or_404(task_id)
    return files.list_files(task_id, files.inbox(auth.user_id()))


@app.get("/api/files/{where}/{name}")
def get_file(where: str, name: str, task_id: str = "none") -> FileResponse:
    if where == "downloads":
        _task_or_404(task_id)
    folder = files.inbox(auth.user_id()) if where == "inbox" else files.downloads_dir(task_id) if where == "downloads" else None
    if folder is None:
        raise HTTPException(404, "No such folder.")
    path = (folder / files.safe_name(name)).resolve()
    if path.parent != folder.resolve() or not path.is_file():
        raise HTTPException(404, "No such file.")
    return FileResponse(path, filename=path.name)


@app.delete("/api/files/inbox/{name}")
def delete_file(name: str) -> dict:
    box = files.inbox(auth.user_id())
    path = (box / files.safe_name(name)).resolve()
    if path.parent != box.resolve() or not path.is_file():
        raise HTTPException(404, "No such file.")
    path.unlink()
    return {"ok": True}


# ---------------------------------------------------------------- saved logins (the person logs in, never the agent)

class LoginIn(BaseModel):
    url: str = Field(min_length=4, max_length=2000)


@app.post("/api/logins", status_code=202)
def open_login_window(body: LoginIn) -> dict:
    """Open a visible browser window on this computer at the site; the person logs in and closes it.
    Only the cookies of that website are kept (data/sessions/<site>.json)."""
    url = body.url.strip()
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url
    reason = safety.domain_reason(url)
    if reason:
        raise HTTPException(400, reason)
    if sys.platform != "win32" and not os.environ.get("DISPLAY"):
        raise HTTPException(501, "No screen on this server: run scripts/login.py on a computer with a screen and "
                                 "copy data/sessions/<site>.json here.")
    site = safety.domain_of(url)
    if settings.agent_edge:  # sign in right in the agent's Edge window (works for Google too)
        from webagent.browser import agent_edge
        if not agent_edge.open_tab(url):
            raise HTTPException(503, "Could not open the agent's Edge window. Is Microsoft Edge installed?")
        return {"ok": True, "site": site, "agent_edge": True, "message": AGENT_EDGE_SIGNIN.format(site=site)}
    st = _login_status(site)
    if st.get("state") == "open" and st.get("age", 1e9) < 15 * 60:
        return {"ok": True, "site": site, "already_open": True,
                "message": "The login window is already open on the computer that runs the agent."}
    env = {**os.environ, "WA_SESSIONS_DIR": str(files.sessions_dir(auth.user_id()))}  # saved to your account
    subprocess.Popen([sys.executable, str(ROOT / "scripts" / "login.py"), url], cwd=str(ROOT), env=env)
    return {"ok": True, "site": site,
            "message": "A login window opened on the computer that runs the agent. Log in, then close it."}


LOGIN_STATUS = files.DATA / "login_status"
AGENT_EDGE_SIGNIN = ("The {site} sign-in page is in the agent's Edge window (a normal Edge window, it may be behind "
                     "this one). Sign in there yourself, then reply \"done\". You do this only once: that window "
                     "remembers it.")


def _login_status(site: str) -> dict:
    path = LOGIN_STATUS / (files.safe_name(site) + ".json")
    try:
        st = json.loads(path.read_text(encoding="utf-8"))
        st["age"] = (datetime.now(timezone.utc) - datetime.fromisoformat(st["at"])).total_seconds()
        return st
    except (OSError, ValueError, KeyError):
        return {}


@app.get("/api/logins/{site}/status")
def login_status(site: str) -> dict:
    """What happened in the last login window for this site: open, saved or not_signed_in."""
    if settings.agent_edge:
        return {"site": site, "state": "agent_edge", "message": AGENT_EDGE_SIGNIN.format(site=site), "age": None}
    st =_login_status(safety.domain_of(site) or site)
    return {"site": site, "state": st.get("state", ""), "message": st.get("message", ""), "age": st.get("age")}


@app.get("/api/logins")
def list_logins() -> list[dict]:
    folder = files.sessions_dir(auth.user_id())
    folder.mkdir(parents=True, exist_ok=True)
    return [{"site": f.stem, "saved": datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat()}
            for f in sorted(folder.glob("*.json"))]


@app.delete("/api/logins/{site}")
def forget_login(site: str) -> dict:
    folder = files.sessions_dir(auth.user_id())
    path = (folder / (files.safe_name(site) + ".json")).resolve()
    if path.parent != folder.resolve() or not path.is_file():
        raise HTTPException(404, "No saved login for that site.")
    path.unlink()
    return {"ok": True}


# ---------------------------------------------------------------- display size of the live browser

class DisplayIn(BaseModel):
    size: Display


@app.post("/api/tasks/{task_id}/display")
def set_display(task_id: str, body: DisplayIn) -> dict:
    """The person picks the live browser's size (720p to 1440p). A running task changes it before its next step,
    or at once while it waits or the person drives; a queued task opens its browser at that size."""
    t = _task_or_404(task_id)
    if t["status"] in db.FINAL:
        raise HTTPException(409, "This task has ended.")
    db.update_task(task_id, display=body.size)
    return {"ok": True, "display": body.size}


# ---------------------------------------------------------------- take over (the person drives the browser)

class InputIn(BaseModel):
    events: list[dict] = Field(default_factory=list, max_length=control.MAX_BATCH)


TAKEOVER_STATES = ("running", "paused", "waiting_approval", "waiting_user")


@app.post("/api/tasks/{task_id}/takeover")
def take_over(task_id: str) -> dict:
    """The person controls the task's browser (to sign in, for example): the agent stops before its next step
    (or keeps waiting for their answer) and the live view takes their clicks and keys."""
    t = _task_or_404(task_id)
    if t["status"] not in TAKEOVER_STATES:
        raise HTTPException(409, "The browser is not open yet." if t["status"] == "queued" else "This task has ended.")
    if t.get("takeover"):
        return {"ok": True, "takeover": t["takeover"]}
    db.update_task(task_id, takeover="requested")
    pending, last = db.pending_interaction(task_id), db.last_interaction(task_id)
    if pending and last and last["parked"] and last["id"] == pending["id"]:
        # The task gave its browser back while it waited: start it again so the browser opens for you.
        db.update_task(task_id, status="queued")
        dispatch.submit(task_id, resume=True)
    elif not pending:
        db.update_task(task_id, pause_requested=True)   # stop before the next step; the browser stays
    return {"ok": True, "takeover": "requested"}


@app.delete("/api/tasks/{task_id}/takeover")
def give_back(task_id: str) -> dict:
    """The person is done: their sign-in is saved for their account and the agent goes on."""
    t = _task_or_404(task_id)
    db.update_task(task_id, takeover=None, pause_requested=False)
    control.drop(task_id)
    p = db.pending_interaction(task_id)
    was_driving = t.get("takeover") == "active"   # "Cancel" before control came is not "I signed in"
    if was_driving and p and p["kind"] == "question" and t["status"] not in db.FINAL:
        # "I signed in": the agent uses it. Any other question (a CAPTCHA, a cookie wall): "I'm done, go on" in the
        # same place it asked (user 7 Dec: take over, do the check, then tell it you are done, all in one box).
        login = (p.get("action") or {}).get("tool") == "login"
        db.answer_interaction(task_id, {"text": "done" if login else
                                        "Done: I did it myself in the browser. Look at the page again and go on."},
                              kind="question")
        _continue_if_parked(task_id)
    return {"ok": True}


@app.post("/api/tasks/{task_id}/input", status_code=204)
def take_over_input(task_id: str, body: InputIn) -> FastResponse:
    """Clicks and keys on the live view while the person is in control. Never stored or logged (may be a password)."""
    t = _task_or_404(task_id)
    if not t.get("takeover"):
        raise HTTPException(409, "Press Take over first.")
    control.push(task_id, control.clean(body.events))
    return FastResponse(status_code=204)


# ---------------------------------------------------------------- accounts (WA_ACCOUNTS=1)

EMAIL = __import__("re").compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


class SignUpIn(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=8, max_length=200)
    name: str = Field(default="", max_length=120)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip().lower()
        if not EMAIL.fullmatch(v):
            raise ValueError("Write a valid email address.")
        return v


class SignInIn(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=200)


def _set_cookie(request: Request, response: FastResponse, token: str, max_age: int) -> None:
    https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").startswith("https")
    response.set_cookie(auth.COOKIE, token, max_age=max_age, httponly=True, samesite="lax", secure=https, path="/")


def _client(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")


@app.get("/api/auth/me")
def auth_me() -> dict:
    out = {"accounts": auth.enabled(), "user": auth.current()}
    if not auth.enabled():
        return out
    return {**out, "who_may_sign_up": auth.who_may_sign_up(), "email_only": settings.email_only}


NOT_ALLOWED = "Web Agent accounts are only for {who} emails."


@app.post("/api/auth/signup", status_code=201)
def sign_up(body: SignUpIn, request: Request, response: FastResponse) -> dict:
    if not auth.enabled():
        raise HTTPException(404, "Accounts are off on this server.")
    key = "signup:" + _client(request)
    if auth.too_many_fails(key):
        raise HTTPException(429, "Too many tries. Wait 15 minutes.")
    if not auth.email_allowed(body.email):
        auth.note_fail(key)
        raise HTTPException(403, NOT_ALLOWED.format(who=auth.who_may_sign_up() or "allowed"))
    user = db.create_user(body.email, body.name, auth.hash_password(body.password))
    if not user:
        raise HTTPException(409, "An account with this email already exists. Sign in instead.")
    token, age = auth.start_session(user["id"])
    _set_cookie(request, response, token, age)
    return {"user": user}


@app.post("/api/auth/login")
def sign_in(body: SignInIn, request: Request, response: FastResponse) -> dict:
    if not auth.enabled():
        raise HTTPException(404, "Accounts are off on this server.")
    email = body.email.strip().lower()
    key = "login:" + email + ":" + _client(request)
    if auth.too_many_fails(key):
        raise HTTPException(429, "Too many wrong passwords. Wait 15 minutes.")
    found = db.user_login(email)
    ok = auth.check_password(body.password, found[1] if found else auth._DUMMY)
    if not (found and ok):
        auth.note_fail(key)
        raise HTTPException(401, "Wrong email or password.")
    if not auth.email_allowed(email):   # an account made before the rule became stricter
        raise HTTPException(403, NOT_ALLOWED.format(who=auth.who_may_sign_up() or "allowed"))
    auth.clear_fails(key)
    token, age = auth.start_session(found[0]["id"])
    _set_cookie(request, response, token, age)
    return {"user": found[0]}


class EmailIn(BaseModel):
    email: str = Field(min_length=3, max_length=320)


@app.post("/api/auth/email")
def sign_in_by_email(body: EmailIn, request: Request, response: FastResponse) -> dict:
    """TESTING ONLY (WA_EMAIL_ONLY=1): sign in with an allowed email alone; the first time makes the account."""
    if not (auth.enabled() and settings.email_only):
        raise HTTPException(404, "Sign-in by email alone is off on this server.")
    email = body.email.strip().lower()
    key = "email:" + _client(request)
    if auth.too_many_fails(key):
        raise HTTPException(429, "Too many tries. Wait 15 minutes.")
    if not EMAIL.fullmatch(email):
        raise HTTPException(422, "Write a valid email address.")
    if not auth.email_allowed(email):
        auth.note_fail(key)
        raise HTTPException(403, NOT_ALLOWED.format(who=auth.who_may_sign_up() or "allowed"))
    found = db.user_login(email)
    # A new account gets a random password nobody knows: with email-only off again, it signs in no other way.
    user = found[0] if found else (db.create_user(email, "", auth.hash_password(secrets.token_urlsafe(24)))
                                   or db.user_login(email)[0])
    token, age = auth.start_session(user["id"])
    _set_cookie(request, response, token, age)
    return {"user": user}


@app.post("/api/auth/logout")
def sign_out(request: Request, response: FastResponse) -> dict:
    token = request.cookies.get(auth.COOKIE)
    if token:
        db.delete_auth_session(auth.token_hash(token))
    response.delete_cookie(auth.COOKIE, path="/")
    return {"ok": True}
