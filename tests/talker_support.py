"""What the tests of the talker share: a scripted web job (`FakeWorker`), a clock that moves only when told, a call that
keeps what was asked of it, the desks over them (`Scene`), and a whole call held in text (`DeskCall`): the voice
library's real session, talker, tools and output guard, the app's real desks and tools, and a model played by code,
which does what its prompt asks as plainly as it can. No network, no key, no real model."""
from __future__ import annotations

import asyncio
import os
import re
import tempfile
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any
from unittest import mock

from t2_agentic_voice import AppTurnEnd, BoardContext, CallContext, Caller, VoiceSettings
from t2_agentic_voice.evals import FunctionLLM, Pause, ScriptedLLM, TextCall, is_consent_check
from t2_agentic_voice.events import AgentSpeechEnded, AppTurnBegan, CallStarted, Event, Interrupted, UserTurnEnded
from t2_agentic_voice.ports import ChatEvent, ChatRequest

from webagent.talker import settings as voice_settings
from webagent.talker.agent import notices, talker
from webagent.talker.desk import OBSERVED, Desk
from webagent.talker.desks import LOCAL, LOOK_S, Desks
from webagent.talker.shapes import (Clock, EventKind, JobState, Listener, MachineClock, Open, RefusedError, Snapshot,
                                    WorkerEvent)
from webagent.talker.words import DEFAULT, Words

CALL, CHAT = "call-1", "chat-1"
ERROR_LINE = "Something went wrong."
_AT = datetime(2026, 1, 1, tzinfo=UTC)


def caller(owner: str = LOCAL, conv: str = CHAT) -> Caller:
    """The person a join token says is calling, in their chat."""
    return Caller(subject=owner, attributes={"conv": conv})


def in_a_loop[**P](
    test: Callable[P, Coroutine[None, None, None]],
) -> Callable[P, None]:
    """An async test run to its end on a loop of its own."""

    @wraps(test)
    def run(*args: P.args, **kwargs: P.kwargs) -> None:
        asyncio.run(test(*args, **kwargs))

    return run


async def settle() -> None:
    """Let what is ready run."""
    for _ in range(12):
        await asyncio.sleep(0)


class FakeClock:
    """A clock that `advance` alone moves, in small steps, what is due at each then run."""

    def __init__(self) -> None:
        self.time = 100.0
        self._waits: list[tuple[float, asyncio.Event]] = []

    def now(self) -> float:
        return self.time

    async def sleep(self, seconds: float) -> None:
        due = asyncio.Event()
        self._waits.append((self.time + seconds, due))
        await due.wait()

    async def advance(self, seconds: float) -> None:
        await settle()
        end = self.time + seconds
        while self.time < end:
            self.time = min(end, self.time + 0.25)
            for at, due in self._waits:
                if at <= self.time:
                    due.set()
            self._waits = [each for each in self._waits if each[0] > self.time]
            await settle()


APPROVED = "The person approved it"


@dataclass(frozen=True)
class Step:
    """The worker does `text`, which takes `seconds`."""

    text: str
    seconds: float = 3.0
    goal: str = ""


@dataclass(frozen=True)
class Ask:
    """The worker needs an answer, one of `options` when there are some."""

    text: str
    options: tuple[str, ...] = ()
    goal: str = ""


@dataclass(frozen=True)
class NeedsYes:
    """The worker needs a yes before it does `text` (`text_ar` in Arabic); `pays` when it pays,
    orders or books."""

    text: str
    text_ar: str = ""
    pays: bool = False
    goal: str = ""


@dataclass(frozen=True)
class Finish:
    """The job is done, with this result."""

    text: str
    goal: str = ""


type Move = Step | Ask | NeedsYes | Finish


@dataclass
class Job:
    """The job under way, as a player reads it: the goal, the steps done, and everything that
    happened so far in order (`log`), each line as a player may be told it."""

    goal: str
    began: float
    steps: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    current: str = ""
    open: Open | None = None
    result: str = ""
    ended: JobState | None = None
    ended_at: float | None = None
    changes: int = 0
    going: asyncio.Event = field(default_factory=asyncio.Event)
    settled: asyncio.Event = field(default_factory=asyncio.Event)


class ScriptedPlayer:
    """Plays the moves given, in order, for every job in turn (a test's): a list, or a list for
    each job. Past its end a job finishes."""

    def __init__(self, *jobs: Iterable[Move]) -> None:
        self._jobs = [list(moves) for moves in jobs]
        self._playing: tuple[Job, list[Move]] | None = None

    async def move(self, job: Job) -> Move:
        if self._playing is None or self._playing[0] is not job:
            self._playing = (job, self._jobs.pop(0) if self._jobs else [])
        moves = self._playing[1]
        return moves.pop(0) if moves else Finish("Done.")


class FakeWorker:
    """A web job that plays `jobs`, its moves in order, for each job in turn; it meets the app's `ChatWorker`."""

    def __init__(self, *jobs: Iterable[Move], clock: Clock | None = None, name: str = "job") -> None:
        self._player, self._clock, self._name = ScriptedPlayer(*jobs), clock or MachineClock(), name
        self._begun = self.looks = 0
        self.fails: Exception | None = None   # what a look raises
        self._job: Job | None = None
        self._task: asyncio.Task[None] | None = None
        self._events: list[WorkerEvent] = []
        self._listeners: list[Listener] = []
        self._opened = 0

    @property
    def task_id(self) -> str | None:
        return f"{self._name}-{self._begun}" if self._begun else None

    async def look(self) -> None:
        self.looks += 1
        if self.fails is not None:
            raise self.fails

    @property
    def events(self) -> tuple[WorkerEvent, ...]:
        return tuple(self._events)

    def listen(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def snapshot(self) -> Snapshot | None:
        job = self._job
        if job is None:
            return None
        until = self._clock.now() if job.ended_at is None else job.ended_at
        return Snapshot(
            state=_state(job),
            goal=job.goal,
            steps=tuple(job.steps),
            current=job.current,
            open=job.open,
            result=job.result,
            seconds=max(0.0, until - job.began),
        )

    async def start(self, request: str) -> None:
        if self._job is not None and self._job.ended is None:
            raise RefusedError("a job is already under way")
        job = self._job = Job(goal=request, began=self._clock.now())
        self._begun += 1
        job.going.set()
        self._emit("started", request)
        self._task = asyncio.create_task(self._work(job))

    async def change(self, text: str) -> None:
        job = self._live()
        job.goal = f"{job.goal}. {text}"
        job.changes += 1
        if job.open is not None:
            unmet = "was not answered" if job.open.kind == "question" else "was not done"
            self._close(job, f'"{job.open.text}" {unmet}: the person changed the request instead')
        job.log.append(f"The person changed the request: {text}")
        self._emit("changed", text)
        job.going.set()

    async def answer(self, question_id: int, text: str) -> None:
        job = self._waiting("question", question_id)
        self._close(job, f"The person answered: {text}")

    async def approve(self, step_id: int) -> None:
        job = self._waiting("step", step_id)
        text = "" if job.open is None else job.open.text
        job.steps.append(text)
        self._close(job, f"{APPROVED}, and it is done, never to be asked for again: {text}")

    async def decline(self, step_id: int) -> None:
        job = self._waiting("step", step_id)
        text = "" if job.open is None else job.open.text
        self._close(job, f"The person said no to this step; do not do it: {text}")

    async def pause(self) -> None:
        job = self._live()
        if job.going.is_set():
            job.going.clear()
            self._emit("paused")

    async def resume(self) -> None:
        job = self._live()
        if not job.going.is_set():
            job.going.set()
            self._emit("resumed")

    async def stop(self) -> None:
        job = self._live()
        if self._task is not None:
            self._task.cancel()
        self._end(job, "stopped")

    async def aclose(self) -> None:
        """Let go of the job, with no event: the worker is put away."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._job = self._task = None

    def _live(self) -> Job:
        if self._job is None or self._job.ended is not None:
            raise RefusedError("no job is under way: it has ended")
        return self._job

    def _waiting(self, kind: str, number: int) -> Job:
        job = self._live()
        if job.open is None or (job.open.kind, job.open.number) != (kind, number):
            raise RefusedError(f"{kind} {number} is no longer open")
        return job

    async def _work(self, job: Job) -> None:
        """The job to its end, a move at a time."""
        try:
            while job.ended is None:
                await job.going.wait()
                seen = job.changes
                move = await self._player.move(job)
                if job.changes != seen or not job.going.is_set():
                    continue  # chosen for a request that has changed, or for a paused job
                job.goal = move.goal or job.goal
                await self._make(job, move)
        except Exception:  # a player that failed ends the job, never the desk
            job.result = "The job stopped on an error before it had a result."
            self._end(job, "failed")

    async def _make(self, job: Job, move: Move) -> None:
        match move:
            case Step(text=text, seconds=seconds):
                job.current = text
                self._emit("step", text)
                await self._clock.sleep(seconds)
                await job.going.wait()
                job.current = ""
                job.steps.append(text)
                job.log.append(f"Step done: {text}")
            case Ask(text=text, options=options):
                await self._wait_for(job, "question", text=text, options=options)
            case NeedsYes(text=text, text_ar=text_ar, pays=pays):
                await self._wait_for(job, "approval", text=text, text_ar=text_ar, pays=pays)
            case Finish(text=text):
                job.result = text
                self._end(job, "done")

    async def _wait_for(
        self,
        job: Job,
        kind: EventKind,
        *,
        text: str,
        text_ar: str = "",
        options: tuple[str, ...] = (),
        pays: bool = False,
    ) -> None:
        self._opened += 1
        job.open = Open(
            number=self._opened,
            kind="question" if kind == "question" else "step",
            text=text,
            text_ar=text_ar,
            options=options,
            pays=pays,
        )
        job.log.append(f"You asked the person: {text}")
        job.settled.clear()
        self._emit(kind, text, ref=job.open.number)
        await job.settled.wait()

    def _close(self, job: Job, line: str) -> None:
        """What was open is settled, as `line` says, and the work goes on."""
        number = None if job.open is None else job.open.number
        job.open = None
        job.log.append(line)
        self._emit("closed", line, ref=number)
        job.settled.set()
        job.going.set()

    def _end(self, job: Job, ended: JobState) -> None:
        number = None if job.open is None else job.open.number
        job.ended, job.ended_at = ended, self._clock.now()
        job.open, job.current = None, ""
        if number is not None:
            self._emit("closed", ref=number)
        kinds: dict[JobState, EventKind] = {"done": "done", "stopped": "stopped"}
        self._emit(kinds.get(ended, "failed"), job.result)

    def _emit(self, kind: EventKind, text: str = "", *, ref: int | None = None) -> None:
        event = WorkerEvent(number=len(self._events) + 1, kind=kind, text=text, ref=ref)
        self._events.append(event)
        for listener in self._listeners:
            listener(event)


def _state(job: Job) -> JobState:
    if job.ended is not None:
        return job.ended
    if not job.going.is_set():
        return "paused"
    return "working" if job.open is None else "waiting"


class FakeLive:
    """A connected call: each turn of ours reads the board as the library's talker does, and ends
    as the next of `ends` says (`said` past them)."""

    def __init__(self, scene: Scene) -> None:
        self._scene = scene
        self.ends: list[AppTurnEnd] = []
        self.rung: list[tuple[bool, str]] = []  # each turn of ours: urgent, and its board
        self.words: list[str] = []
        self.withdrawn = 0
        self.held: asyncio.Event | None = None  # set to hold a turn back, as a busy call does

    async def speak_up(self, *, urgent: bool = False) -> AppTurnEnd:
        if self.held is not None:
            await self.held.wait()
        self.rung.append((urgent, self._scene.board(app=True)))
        return self.ends.pop(0) if self.ends else AppTurnEnd(how="said", played=1.0, text="Told.")

    async def typed(self, text: str) -> AppTurnEnd:
        self.words.append(text)
        return AppTurnEnd(how="said", played=1.0, text="Got it.")

    async def withdraw(self) -> bool:
        self.withdrawn += 1
        return True


class KeptDesks(Desks):
    """The app's desks, the lines of the calls kept here and not in the database."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.kept: list[tuple[str, str, str]] = []

    async def keep_line(self, job: str, who: str, text: str) -> None:
        self.kept.append((job, who, text))


class Scene:
    """One chat's desk over a job that plays `jobs`, with its clock and, once `connect`ed, its call."""

    def __init__(self, *jobs: Iterable[Move]) -> None:
        self.clock = FakeClock()
        self.worker = FakeWorker(*jobs, clock=self.clock)
        self.desk = Desk(self.worker, clock=self.clock, notices=frozenset({ERROR_LINE}))
        self.live = FakeLive(self)
        self._turns = 0

    async def connect(self) -> None:
        self.desk.bell.live = lambda call_id: self.live if call_id == CALL else None
        await self.desk.observed(CallStarted(call_id=CALL, at=_AT))

    def board(self, heard: str = "", *, app: bool = False) -> str:
        """The note as the talker reads it: for the person's turn `heard`, or for one of ours."""
        ctx = BoardContext(caller=caller(), call_id=CALL, language="en", heard=heard, app_turn=app)
        return self.desk.board(ctx)

    def ctx(self, heard: str) -> CallContext:
        """What a tool sees in the turn `heard`."""
        return CallContext(caller=caller(), call_id=CALL, language="en", heard=heard)

    async def ended(self, heard: str, *, typed: bool = False) -> int:
        """The person's turn is over; its number."""
        turn_id, self._turns = self._turns, self._turns + 1
        if typed:
            began = AppTurnBegan(call_id=CALL, turn_id=turn_id, at=_AT, source="typed")
            await self.desk.observed(began)
        await self.desk.observed(UserTurnEnded(call_id=CALL, turn_id=turn_id, at=_AT, heard=heard))
        await settle()
        return turn_id

    async def answered(self, turn_id: int, text: str = "Okay.", played: float = 1.0) -> None:
        """The reply to the turn `turn_id` ended."""
        spoke = AgentSpeechEnded(
            call_id=CALL, turn_id=turn_id, at=_AT, text=text, played_fraction=played
        )
        await self.desk.observed(spoke)
        await settle()

    async def cut(self, turn_id: int, *, by: str = "", played: float = 0.0) -> None:
        """The reply to the turn `turn_id` was cut, `played` of it heard: by new words, or by
        `by`, the "stop" said or the page's "button"."""
        await self.answered(turn_id, "" if played == 0 else "It is looking", played)
        at = {"call_id": CALL, "turn_id": turn_id, "at": _AT}
        reason = "stop_word" if by == "stop" else None
        await self.desk.observed(
            Interrupted.model_validate(
                at | {"kind": "stop" if by else "new_words", "reason": reason}
            )
        )
        await settle()

    async def pass_time(self, seconds: float) -> None:
        """Time goes by, the desk looking at it as the app's loop has it do."""
        for _ in range(round(seconds / LOOK_S)):
            await self.clock.advance(LOOK_S)
            self.desk.bell.tick()
            await settle()


_UNTOLD = re.compile(r"(?:NOT TOLD YET|NEW, [^:]*): (.*)\]$", re.DOTALL)
# What the guard tells the model of a claim it held back, and of the rest of that answer.
HELD = "the output guard held back"
PROGRESS = "Still on it."
DONE = "Okay, I'm on it."
CHOICE = "Paused. Shall I cancel it, or carry on?"
# The tools with no line of the talker's.
SILENT = {"approve_step", "task_status", "switch_language"}
# One tool call of the model's: its name and its arguments.
type Call = tuple[str, dict[str, Any]]
# What it calls for each of the caller's lines: one tool, or several in one answer.
type Orders = Mapping[str, Call | list[Call]]


class CallClock:
    """The call's clock, for the desk and the worker, which are made before it is."""

    def __init__(self) -> None:
        self.call: TextCall | None = None

    def now(self) -> float:
        return 0.0 if self.call is None else self.call._time.now()

    async def sleep(self, seconds: float) -> None:
        assert self.call is not None
        await self.call._time.sleep(seconds)


class Model:
    """The talker's model (the module's docstring): `orders` maps the caller's words to the tool
    it calls for them, each with its arguments, or to several; `says`, the words it says to
    others. `notes` keeps each turn's message. `claims` has it word a piece of news as its own
    doing, until it is told that a sentence of it was held back (`stubborn`: even then), and
    `thinks_s` is how long it takes over each answer."""

    def __init__(
        self,
        orders: Orders,
        says: Mapping[str, str],
    ) -> None:
        self.orders, self.says = orders, says
        self.notes: list[str] = []
        self.claims: dict[str, str] = {}  # news it words as a claim of its own, at first
        self.stubborn = False
        self.thinks_s = 0.0

    def __call__(self, request: ChatRequest) -> Sequence[ChatEvent | Pause]:
        answer = self._answer(request)
        return [Pause(self.thinks_s), *answer] if self.thinks_s else answer

    def _answer(self, request: ChatRequest) -> Sequence[ChatEvent]:
        if is_consent_check(request):  # of an answer to a read-back no list places
            return ScriptedLLM.reply("change")
        now = next(m for m in reversed(request.messages) if m.role == "user").content
        last = request.messages[-2:]  # a tool's result, and the line on the reply's language
        if any(m.role == "tool" for m in last):
            asked = next(m.tool_calls for m in reversed(request.messages) if m.tool_calls)
            result = next(m.content for m in reversed(request.messages) if m.role == "tool")
            return ScriptedLLM.reply(self._after(asked[-1].name, result))
        self.notes.append(now)
        held = any(HELD in m.content for m in request.messages[-2:])  # sent again by the guard
        words = now.split(" [", 1)[0]
        if words in self.orders:
            asked_for = self.orders[words]
            given = asked_for if isinstance(asked_for, list) else [asked_for]
            return ScriptedLLM.call_tools(*(self._worded(*call) for call in given))
        if "Call approve_step" in self._untold(now):
            return ScriptedLLM.call_tool("approve_step")
        told = [self.says.get(words, ""), self._news(now)]
        text = " ".join(each for each in told if each)
        for news, claim in self.claims.items():
            text = claim if news in text and (self.stubborn or not held) else text
        return ScriptedLLM.reply(text) if text else []

    @staticmethod
    def _worded(tool: str, given: dict[str, Any]) -> Call:
        """The call with the line the talker says as it gives it, unless the test gave one."""
        if tool in SILENT:
            return tool, given
        return tool, {"say": CHOICE if tool == "pause_task" else DONE, **given}

    @staticmethod
    def _untold(now: str) -> str:
        found = _UNTOLD.search(now)
        return "" if found is None else found.group(1)

    def _news(self, now: str) -> str:
        """What the note holds that is not told: a question as it is asked, any other as it is."""
        if "QUIET FOR A WHILE" in now:
            return PROGRESS
        untold = self._untold(now)
        asked = re.search(r'question \d+: "([^"]*)"', untold)
        return untold if asked is None else asked.group(1)

    @staticmethod
    def _after(tool: str, result: str) -> str:
        """What it says once `tool` returned `result`: the question a refusal has it ask, the
        choice a pause leaves, else that the work goes on."""
        refused = re.search(r'question \d+: \\"([^"\\]*)\\"', result)
        if refused is not None:
            return refused.group(1)
        return CHOICE if tool == "pause_task" else DONE


def served() -> VoiceSettings:
    """The voice's settings as the app serves them, for a call in a test."""
    given = {k: v for k, v in os.environ.items() if not k.startswith("T2V_")}
    with mock.patch.dict(os.environ, {**given, "T2V_ENV": "test"}, clear=True), \
            mock.patch.object(voice_settings, "FOLDER", Path(tempfile.mkdtemp(prefix="webagent-voice-"))):
        return voice_settings.load()


class DeskCall(TextCall):
    """A whole call in text in `chat`, in front of the app's desks, over a job that plays `jobs`, or over `worker`
    (test_talker_whole.py's real web agent)."""

    def __init__(self, *jobs: Iterable[Move], orders: Orders | None = None, says: Mapping[str, str] | None = None,
                 words: Words = DEFAULT, language: Any = "en", chat: str = CHAT, worker: Any = None) -> None:
        self.moment, self.chat = CallClock(), chat
        self.worker = worker or FakeWorker(*jobs, clock=self.moment)
        self.desks = KeptDesks(lambda conv, owner: self.worker, live=lambda _: self.live, notices=notices(),
                               clock=self.moment)
        self.model = Model(orders or {}, says or {})
        super().__init__(talker(self.desks, words), llm=FunctionLLM(self.model), settings=served(), language=language,
                         caller=caller(conv=chat))
        self._heard: asyncio.Queue[Event] = asyncio.Queue()
        self._beside: list[asyncio.Task[None]] = []

    @property
    def desk(self) -> Desk:
        """The desk of the call's chat."""
        return self.desks._places[LOCAL, self.chat].desk

    async def __aenter__(self) -> DeskCall:
        await super().__aenter__()
        self.moment.call = self
        self._beside = [asyncio.create_task(self._observed()), asyncio.create_task(self.desks.run())]
        started = next(event for event in self.emitted if isinstance(event, CallStarted))
        assert self.desks.begin(started.call_id, LOCAL, self.chat)
        await self.advance(3.0)  # greeted
        return self

    async def __aexit__(self, *error: Any) -> None:
        for task in self._beside:
            task.cancel()
        await asyncio.gather(*self._beside, return_exceptions=True)
        await self.desks.aclose()
        await super().__aexit__(*error)

    def _emit(self, event: Event) -> None:
        super()._emit(event)
        if isinstance(event, OBSERVED):
            self._heard.put_nowait(event)

    async def _observed(self) -> None:
        """The call's events, each handed on in order, as the runtime's observers get them."""
        while True:
            await self.desks.observed(await self._heard.get())

    @property
    def job(self) -> Snapshot:
        """The worker's job as it stands."""
        job = self.worker.snapshot()
        assert job is not None
        return job

    @property
    def state(self) -> str:
        """How the job stands."""
        return self.job.state

    def player_heard(self, line: str) -> bool:
        """Whether the worker was told `line`, as its player reads it."""
        return self.worker._job is not None and line in self.worker._job.log

    @property
    def said(self) -> str:
        """Every word of the talker's the caller heard, a clause they heard only the start of
        too; one still playing is not yet among them."""
        clauses = [c for r in self._parts()[1].history.replies() for c in r.clauses]
        return " ".join(c.text for c in clauses if c.fate != "unplayed")

    async def until_saying(self, text: str) -> None:
        """Move the clock on until the talker's newest reply begins to say `text`."""
        for _ in range(400):
            newest = self._parts()[1].history.replies()[-1]
            if any(text in clause.text for clause in newest.clauses):
                return
            await self.advance(0.1)
        raise AssertionError(f"never said: {text}")

    def told(self, text: str) -> int:
        """How often the caller heard `text` begin."""
        return self.said.count(text)
