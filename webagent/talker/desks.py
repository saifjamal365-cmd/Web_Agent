"""Every desk of the process (`Desks`): one for each person's chat, found for each of the library's contexts and
events, and the one loop that looks at their jobs.

- **A call belongs to the chat it began in.** The contexts (the board's, a tool's) carry the call's verified caller and
  the chat its token was made for; the events carry only the call's id. So a call is claimed for its chat by the first
  context, or by the page (`begin`) right after it connects, whichever is first. What happened in it before is kept,
  and the desk gets it in order.
- **The newest call of a chat has its desk.** An older one still open is told so and orders nothing.
- **One loop** (`run`) looks at the jobs that matter now: of a chat with a call, with a job that waits for another, or
  with a job its desk began. What goes wrong in one is logged and never stops the others.
- **A desk outlives its call**, so a person who hangs up and calls again in the same chat is not told the same news
  twice. With no call and nothing to do, it is let go after half an hour.
- **What was said is kept with the chat's job**, so the chat and the call are one conversation. Lines from before there
  is any job wait for the first."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, Protocol

from t2_agentic_voice import BoardContext, CallContext, ToolError
from t2_agentic_voice.events import AgentSpeechEnded, CallEnded, CallStarted, Event, UserTurnEnded

from webagent.store import db
from webagent.talker.bell import Live
from webagent.talker.desk import Desk
from webagent.talker.shapes import Clock, MachineClock, Worker
from webagent.talker.words import as_said

log = logging.getLogger("webagent.talker")

LOCAL: Final = "local"   # the caller when accounts are off (one shared space)
LOOK_S: Final = 0.3
KEPT_S: Final = 30 * 60.0
ELSEWHERE: Final = ("This chat went on in a newer call, which has the job now. Tell them so in a sentence; nothing can "
                    "be done from this call.")
_MARKS = re.compile(r"[‎‏‪-‮⁦-⁩]")   # text-direction marks speech-to-text puts in Arabic


class ChatWorker(Worker, Protocol):
    """A worker whose job lives in the database: `look` reads it, and `task_id` is the job it speaks of now."""

    @property
    def task_id(self) -> str | None: ...

    async def look(self) -> None: ...


# Makes the worker of a chat, for its owner (None when accounts are off).
type MakeWorker = Callable[[str, str | None], ChatWorker]


@dataclass(eq=False)
class Place:
    """A chat's desk and its worker, whose it is, the lines said that are still to be kept (each with its job, None
    before there is one), and since when it has had nothing to do."""

    owner: str
    conv: str
    worker: ChatWorker
    desk: Desk
    free_from: float
    lines: list[tuple[str | None, str, str]] = field(default_factory=list)
    looked: bool = False
    failing: bool = False

    @property
    def next_up(self) -> str | None:
        """The job that waits for the one under way, as the person asked for it."""
        waits = self.desk.jobs.next_up
        return None if waits is None else as_said(waits)

    @property
    def busy(self) -> bool:
        """Whether its job is to be looked at now."""
        jobs = self.desk.jobs
        ours = bool(jobs.sent) and jobs.under_way is not None
        return self.desk.bell.call_id is not None or jobs.next_up is not None or ours


@dataclass(eq=False)
class _Call:
    """A call: the chat it was claimed for, its events the desk has not had yet, and whether the desk took it up."""

    place: Place | None = None
    events: list[Event] = field(default_factory=list)
    passing: asyncio.Task[None] | None = None
    began: bool = False


class Desks:
    """The module's docstring. `make_worker` makes a chat's worker; `live` gives the call of an id while it is
    connected; `notices` are the lines the library says when a reply failed, which tell no news."""

    def __init__(self, make_worker: MakeWorker, *, live: Callable[[str], Live | None] = lambda _: None,
                 notices: frozenset[str] = frozenset(), clock: Clock | None = None) -> None:
        self._make_worker, self.live, self._notices = make_worker, live, notices
        self._clock = clock or MachineClock()
        self._places: dict[tuple[str, str], Place] = {}
        self._calls: dict[str, _Call] = {}

    # Which desk

    def of(self, ctx: BoardContext | CallContext) -> Desk:
        """The desk of the call a context is of (a board's, a tool's, an action's)."""
        return self._place_of(ctx).desk

    def _place_of(self, ctx: BoardContext | CallContext) -> Place:
        call = self._claim(ctx.call_id, ctx.caller.subject, ctx.caller.attributes["conv"])
        place = call.place
        assert place is not None
        if not call.began:   # its CallStarted is still on its way
            self._begin(call, ctx.call_id)
        elif place.desk.bell.call_id != ctx.call_id:   # a newer call of this chat took it, and may be over
            raise ToolError(ELSEWHERE)
        return place

    def begin(self, call_id: str, owner: str, conv: str) -> bool:
        """The page says which chat its call began in. False when the call is another chat's already."""
        call = self._calls.get(call_id)
        if call is None or call.place is None:
            call = self._claim(call_id, owner, conv)
        place = call.place
        return place is not None and (place.owner, place.conv) == (owner, conv)

    def place(self, call_id: str, owner: str) -> Place | None:
        """Where the call `call_id` of `owner` is; None for a call that is not theirs, or not known."""
        call = self._calls.get(call_id)
        place = None if call is None else call.place
        return place if place is not None and place.owner == owner else None

    def _claim(self, call_id: str, owner: str, conv: str) -> _Call:
        call = self._calls.setdefault(call_id, _Call())
        if call.place is not None and (call.place.owner, call.place.conv) != (owner, conv):
            bell = call.place.desk.bell   # claimed wrongly: its token says where it belongs
            if bell.call_id == call_id:
                bell.call(None)
            call.place, call.began = None, False
        if call.place is None:
            call.place = self._at(owner, conv)
            if call.events and isinstance(call.events[0], CallStarted):
                self._begin(call, call_id)
            self._pass_on(call)
        return call

    def _begin(self, call: _Call, call_id: str) -> None:
        if call.place is not None and not call.began:
            call.began = True
            call.place.desk.call_began(call_id)

    def _at(self, owner: str, conv: str) -> Place:
        place = self._places.get((owner, conv))
        if place is None:
            worker = self._make_worker(conv, None if owner == LOCAL else owner)
            desk = Desk(worker, clock=self._clock, notices=self._notices)
            desk.bell.live = lambda call_id: self.live(call_id)
            place = self._places[owner, conv] = Place(owner, conv, worker, desk, self._clock.now())
        return place

    # The talker's note

    async def board(self, ctx: BoardContext) -> str:
        """The agent's board: the note of the call's own chat. On the event loop, since the job's state is at hand."""
        try:
            place = self._place_of(ctx)
        except ToolError:
            return ELSEWHERE
        if not place.looked:   # a chat whose job began before this call: never "no job yet"
            await self._look(place)
        return place.desk.board(ctx)

    # The calls' events

    async def observed(self, event: Event) -> None:
        """One of the calls' events (desk.py's `OBSERVED`), in order. Taken at once: the runtime hands every call's
        events on in one line, and an order may take a while."""
        call = self._calls.setdefault(event.call_id, _Call())
        call.events.append(event)
        if call.place is not None:
            self._pass_on(call)
        elif isinstance(event, CallEnded):
            del self._calls[event.call_id]   # nothing was said in it

    def _pass_on(self, call: _Call) -> None:
        if call.events and (call.passing is None or call.passing.done()):
            call.passing = asyncio.create_task(self._hand_over(call))

    async def _hand_over(self, call: _Call) -> None:
        while call.events and (place := call.place) is not None:
            event = call.events.pop(0)
            try:
                if isinstance(event, CallStarted):
                    self._begin(call, event.call_id)
                    continue
                self._keep(place, event)
                await place.desk.observed(event)
            except Exception as exc:   # the call goes on
                log.warning("Voice: an event of a call was not followed (%s): %s", type(event).__name__, exc)

    def _keep(self, place: Place, event: Event) -> None:
        """A line of the call, for the chat: with the job it was said about, before what it orders begins another."""
        if isinstance(event, UserTurnEnded):
            who, text = "typed" if place.desk.how(event.turn_id) == "typed" else "caller", event.heard
        elif isinstance(event, AgentSpeechEnded) and event.played_fraction > 0:   # else nobody heard it
            who, text = "voice", event.text
        else:
            return
        text = " ".join(_MARKS.sub("", text).split())
        if text:
            place.lines.append((place.worker.task_id, who, text))

    # The loop

    async def run(self) -> None:
        """Look at the jobs until cancelled."""
        while True:
            await self._clock.sleep(LOOK_S)
            await self.look()

    async def look(self) -> None:
        """One look at every desk that has something to do, and the desks nobody needs any more let go."""
        now = self._clock.now()
        places = list(self._places.values())
        await asyncio.gather(*(self._look(place) for place in places if place.busy or place.lines))
        for place in places:
            if place.busy:
                place.free_from = now
            elif now - place.free_from >= KEPT_S:
                await self._let_go(place)

    async def _look(self, place: Place) -> None:
        try:
            await place.worker.look()
            place.looked = True
            place.desk.bell.tick()
            await self._write(place)
            place.failing = False
        except Exception as exc:
            if not place.failing:   # once, not three times a second
                log.warning("Voice: a job could not be looked at: %s", exc, exc_info=True)
            place.failing = True

    async def _write(self, place: Place) -> None:
        """The lines said so far, kept with their job."""
        while place.lines:
            job, who, text = place.lines[0]
            job = job or place.worker.task_id
            if job is None:
                return
            line = place.lines.pop(0)   # first, so that two looks at once never write it twice
            try:
                await self.keep_line(job, who, text)
            except Exception:
                place.lines.insert(0, line)
                raise

    async def keep_line(self, job: str, who: str, text: str) -> None:
        """One line into the chat: `who` is "caller", "typed" or "voice"."""
        await asyncio.to_thread(db.add_call_line, job, who, text)

    async def _let_go(self, place: Place) -> None:
        self._places.pop((place.owner, place.conv), None)
        self._calls = {key: call for key, call in self._calls.items() if call.place is not place}
        try:
            await place.desk.aclose()
        except Exception as exc:
            log.warning("Voice: a desk was not closed cleanly: %s", exc)

    async def aclose(self) -> None:
        """Keep the last lines, and let go of every desk."""
        passing = [call.passing for call in self._calls.values() if call.passing is not None]
        await asyncio.gather(*passing, return_exceptions=True)
        for place in list(self._places.values()):
            try:
                await self._write(place)
            except Exception as exc:
                log.warning("Voice: the last lines of a call were not kept: %s", exc)
            await self._let_go(place)
