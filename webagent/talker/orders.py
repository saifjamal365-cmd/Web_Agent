"""The orders the talker's tools give (`Orders`), each sent to the worker only once the person's
turn has really ended. The talker starts on a turn before it is certain to be over, so a tool may
run on half a sentence: an order is noted with its turn, and the turn's end (`UserTurnEnded`) sends
it when its words are the ones it was given on, or drops it when the turn went on (the talker then
reads the whole turn and orders again). An order noted after the turn's end goes at once.

**An order given twice goes once, two orders go both.** The talker may read a turn again and give
its orders anew, so one of the same tool from an earlier reading of the turn is the same order; in
one reading, one that sends the same thing is. Two jobs or two changes in one breath differ in what
they send. The same words in another turn are another order: "two" may answer two questions.

The last orders are kept, to know one given again."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final, Literal

from t2_agentic_voice import get_logger

from webagent.talker.shapes import RefusedError
from webagent.talker.turns import Turn
from webagent.talker.words import plain

Status = Literal["waiting", "sent", "dropped", "refused"]
KEPT = 30

log = get_logger(__name__)

# What each order's tool answers the talker: how things stand from now on, newer than the note.
PASSED_ON: Final = {
    "start_task": "Passed on. The job has just begun.",
    "change_task": "Passed on. The job goes on with it; what it had asked before is dropped.",
    "answer_question": "Passed on. That question is closed, and the job goes on.",
    "decline_step": "Passed on. The step will not be done.",
}
STOPPED: Final = "They said stop, so the job is paused. Ask them now: cancel it, or carry on?"


@dataclass
class Order:
    """One order: the tool that gave it, the turn it was given in and at which reading of it, the
    words heard, the talker's own (`message`), what the worker is sent (`sent`, "" for an order
    that carries no words), and how it went."""

    tool: str
    turn: Turn
    heard: str
    message: str
    sent: str
    send: Callable[[], Awaitable[None]]
    reading: int = 0
    number: int = 0
    status: Status = "waiting"
    why: str = ""

    def repeats(self, other: Order) -> bool:
        """Whether this is `other` given again (the module's docstring)."""
        same = self.turn is other.turn and self.tool == other.tool
        return same and (self.reading != other.reading or self.sent == other.sent)


class Orders:
    """The orders of the call (the module's docstring); `refused` is told of one the worker did
    not take."""

    def __init__(self, refused: Callable[[Order], None]) -> None:
        self._refused = refused
        self._count = 0
        self.kept: list[Order] = []

    async def note(self, order: Order) -> None:
        """Take `order`: sent now when its turn has ended, else at its end. One given again takes
        the place of the one that waits, and is nothing once that one went."""
        order.reading = order.turn.readings
        given = [other for other in self.kept if order.repeats(other)]
        if any(other.status == "sent" for other in given):
            return
        for other in given:
            if other.status == "waiting":
                other.status, other.why = "dropped", "given again"
        self._count += 1
        order.number = self._count
        self.kept = [*self.kept[-(KEPT - 1) :], order]
        if order.turn.turn_id is not None:
            await self._send(order)

    async def turn_ended(self, heard: str) -> None:
        """The person's turn is over, and these are its words."""
        for order in self.kept:
            if order.status != "waiting":
                continue
            if plain(order.turn.words) == plain(heard):
                await self._send(order)
            else:
                order.status, order.why = "dropped", "the person went on"

    def of(self, turn: Turn) -> bool:
        """Whether an order was given in `turn`."""
        return any(order.turn is turn for order in self.kept)

    def drop(self) -> None:
        """The call ended: an order whose turn never did goes nowhere."""
        for order in self.kept:
            if order.status == "waiting":
                order.status, order.why = "dropped", "the call ended"

    async def _send(self, order: Order) -> None:
        order.status = "sent"
        try:
            await order.send()
        except RefusedError as error:
            order.status, order.why = "refused", error.reason
            log.info("order_refused", tool=order.tool)
            self._refused(order)
        except Exception as error:  # the job never had it, so they are told, as of any other
            order.status, order.why = "refused", "something went wrong on our side"
            log.warning("order_failed", tool=order.tool, error=type(error).__name__)
            self._refused(order)
