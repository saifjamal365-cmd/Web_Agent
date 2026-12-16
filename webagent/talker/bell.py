"""When the talker speaks up by itself (`Bell`): the news not told yet (news.py), the call it is
told in, and the rhythm.

- **News rings as it comes** (`LiveCall.speak_up`), urgently for what the worker waits on; the
  library finds the free moment. If the person speaks first, the turn is dropped and theirs has
  the same board.
- **Told is what was heard**: a turn of ours settles the news on its board by its end
  (`AppTurnEnd`): said, or at least half of it played, whatever stopped the rest (the person, or a
  sentence the library held back). News that was not heard rings again at the next quiet moment, a
  few times (news.py's `MOST_TRIES`), then waits for the person's turn.
- **A paused job asks nothing**: while it is paused, its question or its step is not told.
- **Quiet work** gets one short line after about 10, then 20, then 40 quiet seconds (`QUIET_S`),
  and only when the job has moved on since the last."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Sequence
from typing import Any, Final, Protocol

from t2_agentic_voice import AppTurnEnd

from webagent.talker.chat import HEARD
from webagent.talker.news import Item, Kind, News
from webagent.talker.shapes import Clock, Snapshot

QUIET_S: Final = (10.0, 20.0, 40.0)
# How long a reply to the person's turn is waited for, and how long untold news waits to ring
# again.
_REPLY_S: Final = 15.0
_AGAIN_S: Final = 3.0


class Live(Protocol):
    """The part of a `LiveCall` the desk uses."""

    async def speak_up(self, *, urgent: bool = False) -> AppTurnEnd: ...

    async def typed(self, text: str) -> AppTurnEnd: ...

    async def withdraw(self) -> bool: ...


class Bell:
    """The bell of one desk (the module's docstring): `job` gives the job as it stands;
    `live`, set by whoever serves the calls, the call of an id while it is connected."""

    def __init__(self, clock: Clock, job: Callable[[], Snapshot | None]) -> None:
        self._clock, self._job = clock, job
        self.live: Callable[[str], Live | None] = lambda _: None
        self.news = News()
        self.call_id: str | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._ringing = 0
        self._shown: frozenset[int] = frozenset()  # the news on the board of our own turn
        self._progressing = False  # whether that turn is a short line on the work
        self.call(None)

    # The call and the rhythm

    def call(self, call_id: str | None) -> None:
        """The call the desk has from now on, None for none."""
        self.call_id = call_id
        self._quiet_from = self._rung_at = self._clock.now()
        self._reply_by = 0.0
        self.job_began()

    def job_began(self) -> None:
        """A new job: its short lines start from the first gap."""
        self._lines_said, self._last_step = 0, ""

    def person_spoke(self, *, heard: bool) -> None:
        """The person's turn ended; when something was `heard`, a reply is on its way."""
        self._quiet_from = self._clock.now()
        if heard:
            self._reply_by = self._quiet_from + _REPLY_S

    def talker_spoke(self) -> None:
        """The talker's reply ended."""
        self._quiet_from, self._reply_by = self._clock.now(), 0.0

    # What to tell

    def tell(self, kind: Kind, text: str, ref: int | None = None) -> None:
        """News: kept until it was heard, and rung for now."""
        self._ring(urgent=self.news.add(kind, text, ref=ref).urgent)

    def untold(self, items: Sequence[Item] | None = None) -> Sequence[Item]:
        """The news to tell now (of `items`, when given): not a paused job's question or step."""
        job = self._job()
        held = ("question", "step") if job is not None and job.state == "paused" else ()
        return [
            each
            for each in (self.news.untold() if items is None else items)
            if each.kind not in held
        ]

    def for_our_turn(self) -> tuple[Sequence[Item], bool]:
        """What a turn of ours is to tell, kept until its end settles it: the news, and with none,
        whether a short line on the work is due."""
        news = self.untold()
        self._shown = frozenset(item.key for item in news)
        self._progressing = not news and self._line_due()
        return news, self._progressing

    def tick(self) -> None:
        """Ring for news that was not heard yet, or for a short line on quiet work."""
        now = self._clock.now()
        if self.call_id is None or self._ringing or now < self._reply_by:
            return
        waiting = self.untold(self.news.worth_a_turn())
        if waiting:
            if now - max(self._rung_at, self._quiet_from) >= _AGAIN_S:
                self._ring(urgent=any(item.urgent for item in waiting))
        elif self._line_due():
            self._ring(urgent=False)

    def _line_due(self) -> bool:
        now, job = self._clock.now(), self._job()
        gap = QUIET_S[min(self._lines_said, len(QUIET_S) - 1)]
        moved = job is not None and job.current not in ("", self._last_step)
        quiet = now >= self._reply_by and now - self._quiet_from >= gap
        return job is not None and job.state == "working" and moved and quiet

    def _ring(self, *, urgent: bool) -> None:
        live = self._live()
        if live is not None:
            self._ringing += 1
            self.spawn(self._speak_up(live, urgent))

    async def _speak_up(self, live: Live, urgent: bool) -> None:
        """One turn of our own, and what its end settles."""
        try:
            end = await live.speak_up(urgent=urgent)
        finally:
            self._ringing -= 1
        self._rung_at = self._clock.now()
        if end.how == "dropped":
            return
        if end.how == "said" or end.played >= HEARD:
            self.news.told(self._shown)
        else:
            self.news.tried(self._shown)
        if self._progressing:
            job = self._job()
            self._last_step = "" if job is None else job.current
            self._lines_said += 1
        self._shown, self._progressing = frozenset(), False

    # The call itself

    def typed(self, text: str) -> bool:
        """Hand the call words typed on the page; whether there was a call to take them."""
        live = self._live()
        if live is not None:
            self.spawn(live.typed(text))
        return live is not None

    def withdraw(self) -> None:
        """Put away a read-back that waits for a yes: its step was settled elsewhere."""
        live = self._live()
        if live is not None:
            self.spawn(live.withdraw())

    def _live(self) -> Live | None:
        return None if self.call_id is None else self.live(self.call_id)

    def spawn(self, work: Coroutine[Any, Any, object]) -> None:
        """Run `work` beside the desk, let go at its close."""
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def aclose(self) -> None:
        """Let go of what is under way."""
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
