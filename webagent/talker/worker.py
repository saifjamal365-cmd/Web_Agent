"""The real web agent as the desk's worker (`WebAgentWorker`, a `shapes.Worker`): one chat's job, read from the
database and commanded through the API's own functions, as the person the chat belongs to.

- **The job it speaks of** is the chat's newest one still going (not a scheduled repeat's, not a greeting's quick
  reply), else the one that ended last: one begun from the chat box or a button is seen like one begun here.
- **Events are the differences between two looks** (`look`, called about every 0.3 s and after each command). A job
  already over when first seen has none, unless it was begun here: then its end is news however fast it came.
- **A pause and a cancel count as soon as they are asked for**, though the agent ends its step first.
- **An approval opens once its words are ready** (step_words.py): they come from a model, beside the looks, so a look
  never waits. Until then the page's own button can settle it, and the desk knows of none.
- **A change while a question or an approval is open** answers neither: the words go to the agent as an instruction,
  then what was open is withdrawn, and the agent reads the words before it chooses its next step (graph.gate)."""
from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Final

from webagent import auth, followup, voice
from webagent.agent import smalltalk
from webagent.charts import without_charts
from webagent.store import db
from webagent.talker.shapes import OVER, EventKind, JobState, Listener, Open, RefusedError, Snapshot, WorkerEvent
from webagent.talker.step_words import LIMIT_S, Model, StepWords, raw, word
from webagent.talker.words import as_said
from webagent.task_view import question_of

MOST_RESULT: Final = 3000
ENDED: Final = "no job is under way: it has ended"
_CRASHED = "The task stopped because of an internal error."   # runner.run_task: its `error` is a Python one
_STOPPED = "Cancelled by the person."
_BY_HAND = "The model wrote its final answer as text"   # the graph's own note on a step, nothing to say aloud
_CHECKED = re.compile(r"\s*\(Note: (?:not checked fully|the automatic check was not|this answer could not be checked).*\Z", re.S)   # graph.check's
_LATE = '(NOT done, since they said it just as the work ended: "{}". Say so, and that you can do it now.)'
_PART, _NOT_DONE = "(It may not be all they asked for.)", "(It was not done.)"


@dataclass(frozen=True)
class _Job:
    """One look at one job: the snapshot, and what tells the next look what is new."""

    id: str
    now: Snapshot
    steps: tuple[tuple[int, str], ...]   # (number, why) of each step that has a why
    said: tuple[tuple[int, str], ...]    # (id, words) of what the person added
    paused: bool
    unworded: dict | None                # an approval that has no words yet


class WebAgentWorker:
    """The module's docstring. `owner` is the account's id, None when accounts are off; `model` words the steps that
    wait for a yes (the agent's own by default)."""

    def __init__(self, conversation_id: str, owner: str | None, *, model: Model | None = None) -> None:
        self._chat, self._owner, self._model = conversation_id, owner, model
        self._job: _Job | None = None
        self._events: list[WorkerEvent] = []
        self._listeners: list[Listener] = []
        self._begun: set[str] = set()     # jobs begun here
        self._seen: set[str] = set()      # jobs whose "started" was told, or that were over when first seen
        self._words: dict[tuple[int, str], StepWords] = {}              # by the interaction's id
        self._wording: dict[tuple[int, str], asyncio.Task[None]] = {}
        self._steps: tuple[str, int, list[dict]] = ("", -1, [])   # the last steps read: (job, how many, they)
        self._looking = asyncio.Lock()    # an older look must not be applied after a newer one

    @property
    def events(self) -> Sequence[WorkerEvent]:
        return tuple(self._events)

    @property
    def task_id(self) -> str | None:
        """The job it speaks of now."""
        return None if self._job is None else self._job.id

    def snapshot(self) -> Snapshot | None:
        return None if self._job is None else self._job.now

    def listen(self, listener: Listener) -> None:
        self._listeners.append(listener)

    async def look(self) -> None:
        """Read the database once, and tell the listeners what changed since the last look."""
        async with self._looking:
            had, newest = await asyncio.to_thread(self._read)
            if had is not None:   # the job spoken of so far: its end is told before another takes its place
                self._changed(had)
            if newest is not None and newest.id != self.task_id:
                self._taken_up(newest)
            elif newest is None and had is None:
                self._job = None   # the chat's messages were deleted

    # The commands

    async def start(self, request: str) -> None:
        """A new job in this chat, beside any other: whether there may be one is the desk's to say."""
        text = request.strip()
        if not text:
            raise RefusedError("there are no words to begin a job with")

        def begin(api: Any) -> str:
            api._own_chat(self._chat)
            return api._start_task(text, self._chat, None)["id"]   # whole: the page's form takes 2000 characters

        async with self._looking:   # a look in between would take a job that ended at once for an old one
            self._begun.add(await self._as_owner(begin))
        await self.look()

    async def change(self, text: str) -> None:
        words = text.strip()
        if not words:
            raise RefusedError("there are no words to pass on")

        def tell(api: Any, task: dict) -> None:
            asked = db.pending_interaction(task["id"])
            db.add_instruction(task["id"], words)   # first, so the agent has the words when it goes on; ends a pause
            if asked and db.answer_interaction(task["id"], {"withdrawn": True}, interaction_id=asked["id"]):
                api._continue_if_parked(task["id"])

        await self._order(tell)

    async def answer(self, question_id: int, text: str) -> None:
        words = text.strip()
        if not words:
            raise RefusedError("there are no words to answer with")

        def reply(api: Any, task: dict) -> None:
            api._not_an_answer(task, words)
            self._settle(api, task, "question", question_id, {"text": words})

        await self._order(reply)

    async def approve(self, step_id: int) -> None:
        await self._decide(step_id, approved=True)

    async def decline(self, step_id: int) -> None:
        await self._decide(step_id, approved=False)

    async def pause(self) -> None:
        await self._order(lambda api, task: api.pause(task["id"]))

    async def resume(self) -> None:
        await self._order(lambda api, task: api.resume(task["id"]))

    async def stop(self) -> None:
        await self._order(lambda api, task: api.cancel(task["id"]))

    async def aclose(self) -> None:
        """Nothing to stop in the web agent: its jobs go on. Only the wording of a step is let go of."""
        tasks = tuple(self._wording.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._wording.clear()

    async def _decide(self, step_id: int, *, approved: bool) -> None:
        await self._order(lambda api, task: self._settle(api, task, "approval", step_id,
                                                         {"approved": approved, "note": ""}))

    @staticmethod
    def _settle(api: Any, task: dict, kind: str, number: int, answer: dict) -> None:
        """Answer the interaction `number`, if it is the one still open, and go on with a job that was paused or had
        given its browser back."""
        if not db.answer_interaction(task["id"], answer, kind=kind, interaction_id=number):
            raise RefusedError(f"{'question' if kind == 'question' else 'step'} {number} is no longer open")
        db.update_task(task["id"], pause_requested=False)
        api._continue_if_parked(task["id"])

    async def _order(self, act: Callable[[Any, dict], object]) -> None:
        """Do `act` on the job under way, then look, so that its effect is on the next snapshot."""
        job = self.task_id

        def on_the_job(api: Any) -> None:
            task = api._task_or_404(job) if job else None
            if task is None or task["status"] in db.FINAL or task["cancel_requested"]:
                raise RefusedError(ENDED)
            act(api, task)

        try:
            await self._as_owner(on_the_job)
        finally:
            await self.look()   # a refusal too: the job was not as the desk thought

    async def _as_owner[T](self, act: Callable[[Any], T]) -> T:
        """Run `act` on the API's functions in a thread, as the person the chat belongs to: their owner checks hold."""

        def run() -> T:
            from fastapi import HTTPException

            from webagent.api import main   # late: main imports the talker

            user = db.get_user(self._owner) if auth.enabled() and self._owner else None
            if auth.enabled() and user is None:
                raise RefusedError("their account was not found: they need to sign in again")
            token = auth._current.set(user)
            try:
                return act(main)
            except HTTPException as exc:
                raise RefusedError(str(exc.detail)) from exc
            finally:
                auth._current.reset(token)

        return await asyncio.to_thread(run)

    # What a look reads (in a thread)

    def _read(self) -> tuple[_Job | None, _Job | None]:
        """The job spoken of so far as it is now, and the one to speak of from now on (often the same)."""
        rows = db.list_tasks(self._chat, 20, user_id=self._owner if auth.enabled() else db.ANYONE)
        rows = [t for t in rows if not t["watch_id"] and not smalltalk.reply(_own_words(t["request"]))]
        had = next((t for t in rows if t["id"] == self.task_id), None)
        if had is None and self.task_id:   # more than 20 messages ago, or deleted
            had = db.get_task(self.task_id)
        newest = next((t for t in rows if _state(t) not in OVER), rows[0] if rows else None)
        if newest and had and _state(newest) in OVER and _state(had) in ("done", "failed") and (
                _moment(had["finished_at"]) > _moment(newest["created_at"])):
            newest = had   # none goes on, and this one ended last: its result is the one they ask about
        job = self._look_at(newest) if newest else None
        if had is None:
            return None, job
        return (job if job is not None and job.id == had["id"] else self._look_at(had)), job

    def _look_at(self, task: dict) -> _Job:
        state, over = _state(task), task["status"] in db.FINAL or task["cancel_requested"]
        steps = self._steps_of(task)
        told = [(s["n"], s["ok"], _line(s["why"])) for s in steps if s["node"] == "act" and s["tool"] != "model"
                and _line(s["why"]) and not s["why"].startswith(_BY_HAND)]
        told_it = [i for i in db.instructions(task["id"]) if not _ours(i["text"])]
        said = tuple((i["id"], _own_words(i["text"])) for i in told_it)
        # Passed on as the job was finishing, so the agent never read them: no one may take its result for their answer
        late = [_own_words(i["text"]) for i in told_it if not i["taken"]] if state in ("done", "failed") else []
        pending = None if over else db.pending_interaction(task["id"])
        asked = self._open(pending) if pending else None
        if asked is not None and state == "working":
            state = "waiting"
        done = told if over else told[:-1]
        now = Snapshot(state=state, goal=_goal(task, [words for _, words in said if words not in late]),
                       steps=tuple(why for _, ok, why in done if ok), current="" if over or not told else told[-1][2],
                       open=asked, result=_result(task, late) if over else "", notes=_notes(task) if over else (),
                       seconds=_seconds(task, over))
        return _Job(id=task["id"], now=now, steps=tuple((n, why) for n, _, why in told), said=said,
                    paused=state == "paused", unworded=pending if pending and asked is None else None)

    def _steps_of(self, task: dict) -> list[dict]:
        """The job's steps, read again only when it has more of them."""
        if self._steps[:2] != (task["id"], task["steps_count"]):
            self._steps = (task["id"], task["steps_count"], db.get_steps(task["id"]))
        return self._steps[2]

    def _open(self, pending: dict) -> Open | None:
        """What the agent waits for; None for an approval whose words are not ready."""
        if pending["kind"] == "question":
            asked = question_of(pending)
            return Open(number=pending["id"], kind="question", text=asked["say"] or pending["message"],
                        options=tuple(asked["choices"]))
        words = self._words.get(_key(pending))
        if words is None:
            return None
        return Open(number=pending["id"], kind="step", text=words.en, text_ar=words.ar, pays=words.pays)

    # What a look tells

    def _taken_up(self, job: _Job) -> None:
        """Another job than before is spoken of from now on."""
        if self._job is not None and self._job.now.open is not None:
            self._emit("closed", ref=self._job.now.open.number)   # no one is asked about the other job now
        self._job = job
        first = job.id not in self._seen
        self._seen.add(job.id)
        if job.now.over and not (first and job.id in self._begun):
            return
        if first:
            self._emit("started", job.now.goal)
        self._opened(job)
        self._ended(job)
        self._word(job)

    def _changed(self, job: _Job) -> None:
        """The same job, a look later."""
        was, self._job = self._job, job
        if was is None or was.now.over:
            return
        before, after = was.now.open, job.now.open
        new = after is not None and (before is None or before.number != after.number)
        if before is not None and (after is None or new):
            self._emit("closed", ref=before.number)
        for _, words in job.said[len(was.said):]:
            self._emit("changed", words)
        for _, why in job.steps[len(was.steps):]:
            self._emit("step", why)
        if job.paused and not was.paused:
            self._emit("paused")
        elif was.paused and not job.paused and not job.now.over and not new:   # a new question says as much itself
            self._emit("resumed")
        if new:
            self._opened(job)
        self._ended(job)
        self._word(job)

    def _opened(self, job: _Job) -> None:
        asked = job.now.open
        if asked is not None:
            self._emit("question" if asked.kind == "question" else "approval", asked.text, ref=asked.number)

    def _ended(self, job: _Job) -> None:
        if job.now.state == "done" or job.now.state == "failed":
            self._emit(job.now.state, job.now.result)
        elif job.now.state == "stopped":
            self._emit("stopped")

    def _word(self, job: _Job) -> None:
        """Have the open approval worded, once; the look after that opens it."""
        pending = job.unworded
        if pending is not None and _key(pending) not in self._wording:
            self._wording[_key(pending)] = asyncio.create_task(self._put_in_words(pending))

    async def _put_in_words(self, pending: dict) -> None:
        try:
            words = await asyncio.wait_for(asyncio.to_thread(word, pending, self._model), LIMIT_S)
        except TimeoutError:
            words = raw(pending)
        self._words[_key(pending)] = words

    def _emit(self, kind: EventKind, text: str = "", *, ref: int | None = None) -> None:
        event = WorkerEvent(number=len(self._events) + 1, kind=kind, text=text, ref=ref)
        self._events.append(event)
        for listener in self._listeners:
            listener(event)


def _key(pending: dict) -> tuple[int, str]:
    """An approval's own name: SQLite gives a deleted one's number again, and its words are not this one's."""
    return pending["id"], str(pending["created_at"])


def _state(task: dict) -> JobState:
    """How the job stands, leaving out what it may wait for."""
    if task["cancel_requested"] or task["status"] == "cancelled":
        return "stopped"
    if task["status"] in ("done", "partial"):   # partial: `_result` says what is missing
        return "done"
    if task["status"] == "failed":
        return "failed"
    return "paused" if task["paused"] else "working"


def _own_words(text: str) -> str:
    """The person's own words, without the marks the chat box and the voice add for the agent."""
    return as_said(followup.plain(text)).strip()


def _ours(text: str) -> bool:
    """Whether an instruction is the runner's note after a take-over, not the person's words."""
    from webagent.runner import TAKEOVER_NOTE
    return text == TAKEOVER_NOTE


def _goal(task: dict, added: list[str]) -> str:
    """The request, and the last few things they added to it, briefly."""
    briefly = [x if len(x) <= 160 else x[:159].rstrip() + "…" for x in (" ".join(a.split()) for a in added[-4:]) if x]
    return ". ".join([_own_words(task["request"]).rstrip(" ."), *briefly])


def _line(text: str | None) -> str:
    """A step's why, as one spoken line."""
    return " ".join(voice.speakable(text or "").split())[:200]


def _notes(task: dict) -> tuple[str, ...]:
    """The facts the agent noted on its way, which its answer may leave out ("what was its rating?")."""
    noted = (task.get("handover") or {}).get("notes") or []
    return tuple(line for line in (re.sub(r"[\s()]+$", "", _line(note)) for note in noted) if line)


def _result(task: dict, late: list[str]) -> str:
    """The answer as it can be said, whole up to `MOST_RESULT` characters, after a word that it may not be all. What its
    checker found wrong is for the page alone: told that the answer "lacks details", the talker made them up (live 17
    Dec, a price trend). Only a job with no answer says why."""
    answer, error = _said(_CHECKED.sub("", task["answer"] or "")), _said(task["error"])
    if answer == _STOPPED:
        return ""
    if late:
        answer = f"{_LATE.format(' '.join(late)[:200])} {answer or error}"
    missing = error if task["status"] in ("partial", "failed") and error != answer and answer != _CRASHED else ""
    if missing and answer:
        answer = f"{_PART if task['status'] == 'partial' else _NOT_DONE} {answer}"
    text = answer or missing
    return text if len(text) <= MOST_RESULT else text[: MOST_RESULT - 1].rstrip() + "…"


def _said(text: str | None) -> str:
    """An answer's words: no charts, links, tables' lines or markdown."""
    lines = []
    for line in voice.speakable(without_charts(text)).splitlines():
        line = re.sub(r"^\s*(?:#{1,6}\s+|>\s*|[-*•]\s+)", "", line)
        line = re.sub(r"\s*\|\s*", ", ", line.strip().strip("|").strip())
        line = re.sub(r"\*+|`+|(?<!\w)_+|_+(?!\w)", "", line).strip()
        if re.search(r"\w", line):   # a table's rule and an empty line say nothing
            lines.append(line)
    return "\n".join(lines)


def _seconds(task: dict, over: bool) -> float:
    began, ended = _moment(task["created_at"]), _moment(task["finished_at"] or (task["updated_at"] if over else None))
    return max(0.0, (ended - began).total_seconds())


def _moment(at: str | None) -> datetime:
    if at is None:
        return datetime.now(timezone.utc)
    moment = datetime.fromisoformat(at)
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)   # SQLite keeps UTC without a zone
