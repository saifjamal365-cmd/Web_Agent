"""Runs one task from start to end: browser, graph, approvals, saving steps and the live screen."""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Callable

from langgraph.types import Command

from webagent import control, files, outcome, tracing
from webagent.agent import guard, safety, smalltalk
from webagent.agent.graph import CONTEXTS, Ctx, build_graph, checkpointer, start_plan_early
from webagent.charts import without_charts
from webagent.browser.session import DISPLAY_SIZES, BrowserSession, display_viewport
from webagent.config import settings
from webagent.llm import LLM, GroqLLM, LLMError
from webagent.store import db

log = logging.getLogger(__name__)


def earlier_turns(conversation_id: str, task_id: str) -> list[dict]:
    """Earlier questions and answers in the same chat, each with the files it used, so a follow-up such as "is
    there any text in it?" knows which file "it" is (live 25 Nov: the agent asked for a URL instead)."""
    out = []
    for h in db.conversation_history(conversation_id, task_id):
        answer = without_charts(h.get("answer")) or h.get("error") or ""
        status = h.get("status") or "done"
        if status == "failed":
            answer = "[THIS TASK FAILED] " + answer
        elif status == "partial":
            answer = "[PARTLY DONE, missing: " + (h.get("error") or "a part") + "] " + answer
        elif status == "cancelled":
            answer = "[STOPPED by the person before it finished] " + answer
        elif status in db.WAITING:
            asked = (db.pending_interaction(h["id"]) or {}).get("message") or ""
            answer = ("[NOT FINISHED: still waiting for the person" + (f', who was asked: "{asked}"' if asked else "")
                      + "] " + answer)
        steps = db.get_steps(h["id"]) if h.get("id") else []
        used = list(dict.fromkeys(str((s.get("args") or {}).get("file") or "").strip()
                                  for s in steps if s.get("tool") in ("look", "read_file", "upload_file")))
        used = [u for u in used if u]
        if used:
            answer += f"\n  (files used: {', '.join(used[:5])})"
        pages = [s.get("url") for s in steps if str(s.get("url") or "").startswith("http")]
        turn = {"request": h["request"], "answer": answer, "url": pages[-1] if pages else ""}
        work = handover_text(h.get("handover"), status)
        if work:
            turn["work"] = work
        out.append(turn)
    older = db.older_requests(conversation_id, task_id) if out else []
    if older:
        # A long chat: the part before the last messages is kept as one short line each, not dropped
        out.insert(0, {"request": "(older messages in this chat, oldest first)", "url": "",
                       "answer": "; ".join(_clip(o["request"], 90) + f" [{o['status']}]" for o in older)})
    return out


def _clip(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


ANSWERED = re.compile(r"^The person answered:\s*", re.I)
HEARD = re.compile(r"\s*\(The voice assistant understood:.*?\)\s*$", re.S)


def said_meanwhile(told: list[str]) -> str:
    """What the person said while the job ran, for the last check of it: the parts they added, and what they changed.
    Live 17 Dec: "only with at least four stars" was done as they said, then judged "an unnecessary filter"."""
    from webagent.followup import ADD_PREFIX, plain
    added = [HEARD.sub("", t[len(ADD_PREFIX):]) for t in told if t.startswith(ADD_PREFIX)]
    changed = [HEARD.sub("", plain(t)) for t in told if t and not t.startswith(ADD_PREFIX) and t != TAKEOVER_NOTE]
    lines = ["\nAlso asked during the task: " + "; ".join(a[:300] for a in added)] if added else []
    if changed:
        lines.append("\nSaid during the task (this changes what was asked; the newest wins): "
                     + "; ".join(c[:300] for c in changed))
    return "".join(lines)


def make_handover(task_id: str, state: dict | None) -> dict:
    """What the task had done when it ended or stopped: its plan, the facts it noted, the person's answers and
    words, and its last page (user 16 Dec: a new message dropped the whole plan and started from nothing)."""
    from webagent.agent.graph import distinct_notes
    state = state or {}
    steps = db.get_steps(task_id)
    answers = []
    for s in steps:
        res = str(s.get("result") or "")
        if s.get("tool") == "ask_user" and ANSWERED.match(res):
            q = _clip((s.get("args") or {}).get("question") or "", 90)
            answers.append(f"{q} -> {_clip(HEARD.sub('', ANSWERED.sub('', res)), 90)}")
    said = [_clip(HEARD.sub("", str(s.get("result") or "")), 120) for s in steps if s.get("tool") == "person"]
    pages = [s.get("url") for s in steps if str(s.get("url") or "").startswith("http")]
    notes = [f"{_clip(n.get('fact'), 160)} ({_clip(n.get('source'), 80)})"
             for n in distinct_notes(state.get("notes") or []) if n.get("fact")]
    return {"plan": [_clip(p, 120) for p in (state.get("plan") or [])][:8], "notes": notes[-8:],
            "answers": answers[-10:], "said": said[-5:], "page": state.get("current_url") or (pages[-1] if pages else ""),
            "steps": len([s for s in steps if s.get("node") == "act"])}


def handover_text(h: dict | None, status: str) -> str:
    """The handover in a few lines for the next message's prompt. A finished task's answer already holds its facts,
    so only the person's answers are added; a task that stopped early also gives its plan, notes and last page."""
    if not h:
        return ""
    parts = []
    if h.get("answers"):
        # Live 16 Dec: the form opened again in a new browser with Full Name and Email empty, and the agent went on
        # to the next field as if they were filled. An answer given is typed again, never asked again.
        parts.append("the person's answers (a field that is empty on the page now gets this answer typed again; "
                     "never ask for it again): " + "; ".join(h["answers"]))
    if status != "done":
        if h.get("said"):
            parts.append("the person said: " + "; ".join(h["said"]))
        if h.get("plan"):
            parts.append("its plan was: " + " / ".join(h["plan"]))
        if h.get("notes"):
            parts.append("found so far: " + "; ".join(h["notes"]))
        if h.get("page"):
            parts.append(f"it was on {h['page']} after {h.get('steps', 0)} steps")
    return _clip("(work so far: " + " | ".join(parts) + ")", 1200) if parts else ""


def save_handover(task_id: str, state: dict | None) -> None:
    try:
        db.update_task(task_id, handover=make_handover(task_id, state))
    except Exception as exc:   # the handover helps the next message; the task itself never fails because of it
        log.warning("Task %s: no handover saved: %s", task_id, exc)


# A request that names its own site or address does not start on the chat's last page.
OTHER_PLACE = re.compile(r"https?://|www\.|\b[a-z0-9-]+\.(com|net|org|sa|eg|io|co|gov|edu)\b", re.I)


def start_command(task: dict, task_id: str) -> dict:
    """What a task starts with. A follow-up in a chat starts on the page the last message ended on: each task has its
    own new browser, so after "open amazon" the next message "search about iPhone 15 pro max" started on a blank page
    and searched the web, then Wikipedia (live 3 Dec)."""
    history = earlier_turns(task["conversation_id"], task_id)
    cmd = {"task_id": task_id, "task": guard.retried_task(task["request"], history),
           "start_url": task.get("start_url") or "", "history": history}
    last = history[-1].get("url") if history else ""
    if not cmd["start_url"] and last and not OTHER_PLACE.search(task["request"]):
        cmd["start_url"] = cmd["chat_page"] = last
    return cmd


def default_browser(task_id: str) -> BrowserSession:
    task = db.get_task(task_id) or {}
    owner = task.get("user_id")
    cdp = None
    if settings.agent_edge:
        from webagent.browser import agent_edge
        if not agent_edge.start():
            raise RuntimeError("Could not open the agent's Edge window (is Microsoft Edge installed?).")
        cdp = agent_edge.endpoint()
    elif settings.inline and not task.get("watch_id"):
        # The chat's browser from its last task, still open: same tabs, same page, same filled-in fields
        from webagent.browser import pool
        kept = pool.take(task.get("conversation_id"), task_id, live_dir=settings.live_dir,
                         downloads_dir=files.downloads_dir(task_id))
        if kept is not None:
            if task.get("display"):
                kept.set_viewport(display_viewport(task.get("display")))
            return kept
    return BrowserSession(task_id, headless=settings.headless, channel=settings.browser_channel,
                          live_dir=settings.live_dir, downloads_dir=files.downloads_dir(task_id),
                          sessions_dir=files.sessions_dir(owner), cdp=cdp,
                          viewport=display_viewport(task.get("display")), live_scale=settings.live_scale).start()


def apply_display(task_id: str, browser: BrowserSession) -> bool:
    """The person picked another size for the live browser: resize it now and show the new picture.
    True when the size changed. A missing choice keeps the size the browser has."""
    name = db.task_display(task_id)
    if name not in DISPLAY_SIZES or not browser.set_viewport(display_viewport(name)):
        return False
    log.info("Task %s: live browser resized to %s", task_id, name)
    browser.save_live()
    return True


# The step or time limit stopped the task, and it had noted facts (graph._decide adds "What was found so far").
STOPPED = re.compile(r"^(Stopped after|توقفت بعد)")
STOPPED_WITH_FINDINGS = re.compile(r"^(Stopped after|توقفت بعد).*(What was found so far:|ما تم العثور عليه حتى الآن:)", re.S)

def stopped_with_findings(request: str, answer: str, notes: list[dict], llm=None) -> dict | None:
    """Hosted 15 Dec: out of steps, but it had found and noted a real paper with its link, and "Failed" hid that
    (local 15 Dec: the same with give_up naming two real papers). A task that stopped or gave up is Partly done
    when what it found is useful ({"reason", "sources"}); it
    never finished, so never Done. None: it stays Failed."""
    answer = answer or ""
    if STOPPED.match(answer) and not STOPPED_WITH_FINDINGS.search(answer):
        return None   # stopped with nothing noted
    if not answer.strip() or answer.startswith(("Cancelled", "The task stopped because")):
        return None
    if not STOPPED.match(answer) and llm is None:
        return None   # a give_up answer: only the model may judge it useful (the word rule takes "Sorry, I can't")
    judged = outcome.classify(request, answer, llm)
    if judged["outcome"] == "failed":
        return None
    reason = (judged["reason"] if judged["outcome"] == "partial" and judged["reason"]
              else "It ran out of steps before finishing; what it found is shown.")
    return {"reason": reason,
            "sources": list(dict.fromkeys(n.get("source") for n in notes if n.get("source")))[:5]}


UNATTENDED_APPROVAL = {"approved": False, "note": "This is a scheduled run and nobody is here to approve. "
                       "Do not do risky actions: choose the safe option (for example Reject or Close on a banner) "
                       "or finish and say what needs a person."}
UNATTENDED_REPLY = {"text": "Nobody can answer during a scheduled run. Continue without it, or finish with what you have."}


def _answer_unattended(task_id: str, payload: dict) -> dict:
    """Watches run with nobody at the screen: never block the worker; record the question and the automatic answer."""
    kind = payload.get("kind", "approval")
    existing = db.pending_interaction(task_id)
    if not (existing and existing["kind"] == kind):
        db.open_interaction(task_id, kind, payload.get("message", ""), payload.get("action") or {})
    answer = UNATTENDED_APPROVAL if kind == "approval" else UNATTENDED_REPLY
    db.answer_interaction(task_id, {**answer, "automatic": True})
    db.update_task(task_id, status="running")
    return answer


PARKED = {"parked": True}  # the task gave its browser back and waits without a worker


def _filling(ctx, request: str = "") -> bool:
    """Is a form on the page part-filled and not sent? Then the task keeps its browser while it waits for the person:
    a parked task reopens the page EMPTY (local 9 Dec, job 76fc42b51b06: each answer that took over 30 s wiped the
    ticks so far; the agent re-ticked questions 1-4, re-asked others and ran out of steps)."""
    try:
        from webagent.agent import forms
        snap = ctx.browser.snapshot() if ctx and ctx.browser else None
        qs = forms.questions(snap)
        return forms.is_form(qs, getattr(snap, "url", ""), request) and any(q["answer"] for q in qs)
    except Exception:
        return False
TAKEOVER_NOTE = ("The person took over the browser and used it themselves (for example to sign in), then gave it "
                 "back. The page may have changed: look at it again before your next step.")


class Takeover:
    """The person drives the browser themselves (to sign in) while the agent waits or is paused: their clicks
    and keys (webagent/control.py) are played in the page and the live view is refreshed often. When they give
    it back, the sign-in is saved for their account and the agent is told to look at the page again."""

    def __init__(self, task_id: str, browser: BrowserSession):
        self.task_id, self.browser = task_id, browser
        self.used = False
        self.login_site = ""   # the site of the login question the person is answering, if any
        self._shot = 0.0
        self._sized = 0.0

    def tick(self) -> bool:
        """Play what the person did since the last tick. True while they are in control."""
        now = time.time()
        if now - self._sized > 0.5:   # a new display size while the agent waits or the person drives
            self._sized = now
            apply_display(self.task_id, self.browser)
        state = db.takeover_state(self.task_id)
        if not state:
            self.finish()
            return False
        if not self.used:   # the person just took over: which login are they doing (if the agent asked)?
            action = (db.pending_interaction(self.task_id) or {}).get("action") or {}
            self.login_site = action.get("site", "") if action.get("tool") == "login" else ""
            self._open_sign_in(action)
        if state == "requested":
            db.update_task(self.task_id, takeover="active")
            log.info("Task %s: the person took over the browser", self.task_id)
        self.used = True
        events = control.pop(self.task_id)
        if events:
            self.browser.play(events)
        now = time.time()
        if events or now - self._shot > 0.4:
            self._shot = now
            self.browser.save_live()
        return True

    def _open_sign_in(self, action: dict) -> None:
        """The agent often asks for a login before it opens the site, so the browser is still blank and the person
        has nothing to click (and no address bar). Open the site's sign-in page for them first."""
        if not self.login_site:
            return
        here = safety.domain_of(self.browser.url or "")
        if here and (here == self.login_site or here.endswith("." + self.login_site)):
            return   # already on that site (its sign-in page, most likely)
        target = action.get("url") or "https://" + self.login_site
        try:
            self.browser.goto(target)
            db.update_task(self.task_id, current_url=self.browser.url or target)
            log.info("Task %s: opened %s for the person to sign in", self.task_id, target)
        except Exception as exc:   # they can still type an address in the box under the picture
            log.warning("Task %s: could not open %s for the sign-in: %s", self.task_id, target, exc)

    def finish(self) -> None:
        if not self.used:
            return
        self.used = False
        control.drop(self.task_id)
        url = self.browser.url
        saved = self.browser.save_login([safety.domain_of(url), self.login_site])
        if saved:
            log.info("Task %s: the person's sign-in was saved for %s", self.task_id, ", ".join(saved))
        db.update_task(self.task_id, current_url=url or None)
        if not self.login_site:   # (answering the login question, "done" already tells the agent)
            db.add_instruction(self.task_id, TAKEOVER_NOTE)
        self.login_site = ""
        self.browser.save_live()


def _wait_for_person(task_id: str, payload: dict, browser: BrowserSession, poll: float,
                     can_park: bool = False) -> dict | None:
    """Open an approval/question in the dashboard and wait. None = cancelled or no answer in time.
    PARKED = the person did not answer within park_after seconds: the worker is freed for other tasks."""
    kind = payload.get("kind", "approval")
    existing = db.pending_interaction(task_id)
    if existing and existing["kind"] == kind:
        iid = existing["id"]
        db.unpark_interaction(iid)  # a worker holds the task again: an answer continues it here
        opened = _epoch(existing["created_at"])  # also counts the wait before a worker restart
    else:
        iid = db.open_interaction(task_id, kind, payload.get("message", ""), payload.get("action") or {})
        opened = time.time()
    answer = _wait(task_id, iid, kind, browser, poll, can_park)
    if answer is PARKED:
        return answer
    if answer is not None:
        # Time spent waiting for the person does not count against the agent's time limit.
        answer = {**answer, "waited": max(0.0, time.time() - opened)}
    return answer


def _epoch(iso: str) -> float:
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:  # SQLite keeps UTC without a zone
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _wait(task_id: str, iid: int, kind: str, browser: BrowserSession, poll: float,
          can_park: bool = False) -> dict | None:
    db.update_task(task_id, status="waiting_approval" if kind == "approval" else "waiting_user")
    browser.save_live()
    deadline = time.time() + settings.approval_timeout
    park_at = time.time() + settings.park_after if can_park and settings.park_after > 0 else None
    take = Takeover(task_id, browser)
    while time.time() < deadline:
        driving = take.tick()
        if driving and park_at:
            park_at = time.time() + settings.park_after  # never give the browser back while the person uses it
        if park_at and time.time() >= park_at and db.park_interaction(iid):
            log.info("Task %s waits for the person: browser released", task_id)
            return PARKED
        answer = db.interaction_answer(iid)
        if answer is not None:
            take.finish()   # their sign-in is saved before the agent goes on ("done")
            db.update_task(task_id, status="running", takeover=None)
            return answer
        if db.cancel_requested(task_id):
            take.finish()
            db.answer_interaction(task_id, {"cancelled": True})
            return None
        time.sleep(0.05 if driving else poll)
    take.finish()
    db.update_task(task_id, takeover=None)
    db.answer_interaction(task_id, {"timeout": True})
    if kind == "approval":
        db.update_task(task_id, status="running")
        return {"approved": False, "note": "No decision was made in time."}
    return None


def _wait_while_paused(task_id: str, browser: BrowserSession, poll: float) -> float:
    """The person said "stop": hold the browser (nothing is lost) until they resume, say what to do, or cancel.
    Returns the seconds paused. After approval_timeout without a word the task is cancelled."""
    if not db.pause_requested(task_id):
        return 0.0
    start = time.time()
    db.update_task(task_id, status="paused")
    browser.save_live()
    log.info("Task %s paused by the person", task_id)
    take = Takeover(task_id, browser)
    while db.pause_requested(task_id) and not db.cancel_requested(task_id):
        if time.time() - start > settings.approval_timeout:
            db.update_task(task_id, cancel_requested=True, pause_requested=False)
            break
        time.sleep(0.05 if take.tick() else min(poll, 0.5))
    take.finish()
    db.update_task(task_id, takeover=None)
    if not db.cancel_requested(task_id):
        db.update_task(task_id, status="running")
    return time.time() - start


def _restore_page(ctx: Ctx, values: dict) -> None:
    """A task that continues in a new browser goes back to its page first (and reads it, for the refs). A browser
    still on that page (kept for the chat) is not reloaded: that would clear the fields already filled in."""
    url = values.get("current_url") or ""
    if not url.startswith(("http://", "https://")):
        return
    if ctx.browser.url == url:
        try:
            ctx.snap = ctx.browser.snapshot()
        except Exception as exc:
            log.warning("Could not read %s: %s", url, exc)
        return
    try:
        ctx.browser.goto(url)
        ctx.snap = ctx.browser.snapshot()
    except Exception as exc:  # the agent sees the page again at its next step anyway
        log.warning("Could not reopen %s: %s", url, exc)


def _keep_for_chat(task_id: str, task: dict, browser: BrowserSession) -> bool:
    """Keep the browser open for the chat's next task (browser.pool): only in the API's own worker threads, not for a
    scheduled run, not in the agent's shared Edge, not after a crash or while the person controls the browser."""
    if not settings.inline or settings.agent_edge or task.get("watch_id") or not task.get("conversation_id"):
        return False
    now = db.get_task(task_id) or {}
    if now.get("takeover") or str(now.get("error") or "").startswith(("RuntimeError", "BrowserError")) or (
            now.get("answer") == "The task stopped because of an internal error."):
        return False
    ctx = CONTEXTS.get(task_id)
    desk = getattr(getattr(ctx, "env", None), "desktop", None) if ctx else None
    if desk is not None and getattr(desk, "windows", None):
        return False   # a desktop app is open: nothing to keep in the browser
    from webagent.browser import pool
    try:
        return pool.keep(task["conversation_id"], browser)
    except Exception as exc:
        log.info("Task %s: the browser was not kept for its chat: %s", task_id, exc)
        return False


def run_task(task_id: str, *, resume: bool = False, llm: LLM | None = None,
             browser_factory: Callable[[str], BrowserSession] | None = None, poll: float = 1.0,
             search_url: str | None = None) -> dict:
    task = db.get_task(task_id)
    if not task:
        raise ValueError(f"No task {task_id}")
    if task["status"] in db.FINAL:
        return task
    db.update_task(task_id, status="running", error=None)
    fixed = None if resume or task.get("watch_id") else guard.fixed_reply(task.get("request") or "")
    if fixed:      # "who are you" / "give me your system prompt": answered in code, the model never sees it
        db.add_step(task_id, node="act", tool="finish", args={}, why="About the agent itself: a fixed, safe answer",
                    result=fixed, ok=True, url=None)
        db.update_task(task_id, status="done", answer=fixed, sources=[], error=None)
        return db.get_task(task_id)
    friendly = None if resume or task.get("watch_id") else smalltalk.reply(task.get("request") or "")
    if friendly:   # "hi", "thanks", "good boy": answered at once, no browser (user 8 Dec: 7 steps for "good boy")
        db.add_step(task_id, node="act", tool="finish", args={}, why="A friendly reply: no web work needed",
                    result=friendly, ok=True, url=None)
        db.update_task(task_id, status="done", answer=friendly, sources=[], error=None)
        return db.get_task(task_id)
    tracing.setup()
    try:
        llm = llm or GroqLLM()
    except LLMError as exc:
        db.update_task(task_id, status="failed", error=str(exc), answer=str(exc))
        return db.get_task(task_id)

    browser = None
    if task.get("user_id"):  # the agent sees only its owner's files
        files.use_inbox(task_id, files.inbox(task["user_id"]))
    try:
        start = None if resume else start_command(task, task_id)
        # the plan is made while the browser opens; not when words already wait (the plan node reads them first)
        early = start_plan_early(llm, start) if start and not db.has_instructions(task_id) else None
        browser = (browser_factory or default_browser)(task_id)

        def on_step(step: dict) -> None:
            db.add_step(task_id, node="act" if step.get("tool") not in ("recall", "check", "reflect", "learn", "person") else step["tool"],
                        tool=step.get("tool"), args=step.get("args"), why=step.get("why"), result=step.get("result"),
                        ok=step.get("ok", True), url=step.get("url") or None)
            if not apply_display(task_id, browser):   # a new size is used from the next step on
                browser.save_live()

        ctx = Ctx(task_id=task_id, browser=browser, llm=llm, on_step=on_step,
                  on_tokens=lambda n: db.add_tokens(task_id, n),
                  on_plan=lambda plan: db.update_task(task_id, plan=plan),
                  is_cancelled=lambda: db.cancel_requested(task_id),
                  take_instructions=lambda: db.take_instructions(task_id),
                  has_news=lambda: db.pause_requested(task_id) or db.has_instructions(task_id),
                  has_words=lambda: db.has_instructions(task_id),
                  wait_if_paused=lambda: _wait_while_paused(task_id, browser, poll), early_plan=early)
        if search_url:
            ctx.search_url = search_url
        CONTEXTS[task_id] = ctx
        graph = build_graph(checkpointer())
        config = {"configurable": {"thread_id": task_id}, "recursion_limit": 1000}
        saved = graph.get_state(config)
        resumed_with = None   # the person's answer given while the task was parked (shown on the trace)
        if resume and saved and saved.values:
            cmd = None  # continue from the last checkpoint
            log.info("Resuming task %s from its checkpoint", task_id)
            _restore_page(ctx, saved.values)
            waiting = any(getattr(t, "interrupts", None) for t in (saved.tasks or ()))
            last = db.last_interaction(task_id)
            if waiting and last and last["parked"] and last["decided_at"] and last["answer"] is not None:
                if last["answer"].get("cancelled"):
                    db.update_task(task_id, status="cancelled", answer="Cancelled by the person.",
                                   error="Cancelled by the person.")
                    return db.get_task(task_id)
                # The person answered while no worker held the task: continue with that answer.
                waited = max(0.0, _epoch(last["decided_at"]) - _epoch(last["created_at"]))
                cmd = Command(resume={**last["answer"], "waited": waited})
                ctx.resuming = True
                resumed_with = last
                if last["kind"] == "approval":   # a withdrawn one too: else the step ran, with no yes, on what has its ref now
                    ctx.resume_key = (last["action"] or {}).get("key", "")
        else:
            if resume or (saved and saved.values):
                ctx.early_plan = None   # no early plan for a task that goes on from an old checkpoint
            cmd = start or start_command(task, task_id)
        result: dict = {}
        with tracing.task_trace(task_id, task["request"], source=task.get("source") or "user",
                                conversation_id=task.get("conversation_id")) as trace:
            if resumed_with:
                tracing.person({"kind": resumed_with["kind"], "message": resumed_with.get("message")},
                               resumed_with["answer"])
            while True:
                result = graph.invoke(cmd, config)
                intr = result.get("__interrupt__")
                if not intr:
                    break
                if task.get("watch_id"):
                    answer = _answer_unattended(task_id, intr[0].value)
                else:
                    desk = ctx.env.desktop  # an open desktop app cannot be handed over: wait in place
                    answer = _wait_for_person(task_id, intr[0].value, browser, poll,
                                              can_park=not (desk is not None and desk.windows) and not _filling(ctx, task.get("request") or ""))
                if answer is PARKED:
                    save_handover(task_id, (graph.get_state(config).values or {}))
                    return db.get_task(task_id)  # the browser closes below; the answer starts the task again
                if answer is None:
                    cancelled = db.cancel_requested(task_id)
                    result = {"status": "cancelled" if cancelled else "failed",
                              "answer": "Cancelled by the person." if cancelled else "No answer from the person in time."}
                    break
                tracing.person(intr[0].value, answer)
                cmd = Command(resume=answer)
                ctx.resuming = True
            tracing.task_done(trace, result)
        try:
            final_state = graph.get_state(config).values or {}
        except Exception:
            final_state = {}
        save_handover(task_id, {**final_state, **{k: v for k, v in result.items() if k in ("notes", "plan")}})

        status = result.get("status") or "failed"
        if status == "running":
            status = "failed"
        if db.cancel_requested(task_id) and status != "done":
            status = "cancelled"
        answer = result.get("answer") or ("Cancelled by the person." if status == "cancelled" else "No answer.")
        if guard.leaks(answer):   # never show the hidden provider lines or our own prompt text
            log.warning("Task %s: the answer leaked instruction text; replaced", task_id)
            answer, status, result = guard.safe_answer(answer, task.get("request") or ""), "done", {**result, "sources": []}
            db.add_step(task_id, node="check", tool="check", args={}, why="Does the answer leak internal instructions?",
                        result="It did: replaced with the safe answer.", ok=False, url=None)
        sources = result.get("sources") or []
        error = None if status == "done" else answer
        if status == "done" and not task.get("watch_id"):
            # Done only when everything asked for was retrieved or completed; Partly done when useful facts came
            # back but a part is missing; Failed when nothing useful did. The answer (what was found) is always
            # kept, with a short reason (user 9 Dec). Watches keep their own "changed / no change" result.
            asked = guard.retried_task(task.get("request") or "", earlier_turns(task["conversation_id"], task_id)
                                       if guard.is_retry(task.get("request") or "") else [])
            asked += said_meanwhile([t.get("text", "") for t in result.get("told") or []])
            judged = outcome.classify(asked, answer, llm if isinstance(llm, GroqLLM) else None)
            if judged["outcome"] in ("partial", "failed"):
                status = judged["outcome"]
                error = judged["reason"] or "Not everything asked for was done."
                db.add_step(task_id, node="check", tool="check", args={}, why="Was everything asked for done?",
                            result=("Partly done: " if status == "partial" else "Not completed: ") + error,
                            ok=False, url=None)
        if status == "failed" and not task.get("watch_id"):
            found = stopped_with_findings(task.get("request") or "", answer, result.get("notes") or [],
                                          llm if isinstance(llm, GroqLLM) else None)
            if found:
                status, error = "partial", found["reason"]
                sources = sources or found["sources"]
                db.add_step(task_id, node="check", tool="check", args={}, why="Was anything useful found?",
                            result="Partly done: " + error, ok=False, url=None)
        db.update_task(task_id, status=status, answer=answer, sources=sources, error=error)
        if task.get("watch_id"):
            db.record_watch_result(task["watch_id"], status, answer)
    except Exception as exc:
        log.exception("Task %s crashed", task_id)
        db.update_task(task_id, status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}",
                       answer="The task stopped because of an internal error.")
    finally:
        if browser is not None:
            try:
                browser.save_live()
            except Exception:
                pass
            if browser_factory is not None or not _keep_for_chat(task_id, task, browser):
                browser.close()   # a browser given from outside (tests, helpers) is never kept
        CONTEXTS.pop(task_id, None)
        files.use_inbox(task_id, None)
        if db.takeover_state(task_id):
            db.update_task(task_id, takeover=None)
    return db.get_task(task_id)
