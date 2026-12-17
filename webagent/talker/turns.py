"""The person's turns under way (`Turns`), as the call's events and the talker's readings of the
board tell them: each with what the talker was shown for it, so a reply that was heard can settle
its news.

- **When they began to speak.** An answer is for the question that was open when its words began,
  not for one that opened meanwhile. The library's public events say when a turn ended, not when
  it began, so `spoken_s` estimates its length from its words. An error of a second or two is
  harmless: a question takes longer than that to say. Typed words carry the question that was on
  the page.
- **A request in pieces.** They may go on before the reply to their turn makes a sound: the library
  then has the talker read both turns as one message, while a tool's `ctx.heard` holds the newest
  words alone. So the words of such a turn, when it gave no order, go before those of the order
  that follows (`whole`), until a reply is heard.
- **A new job beside another** is refused once, and the choice asked for (`offer`). Their next turn
  may be that choice ("after it"), which alone does not say what: it carries the job's words
  (`Turn.offered`). After that turn they are let go.
- **A stop that cut a reply** (`lone_stop`): the library takes "stop", said alone over a reply, for
  the voice, and has no one answer it. The cut and the turn's end are told in either order."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Final

from webagent.talker.shapes import Clock
from webagent.talker.words import only_stop, plain

# A caller's pace, in characters a second, and the time from their last word to the talker.
_PACE: Final = 14.0
_HEARD_AFTER_S: Final = 0.9
_TURNS = 8


def spoken_s(heard: str) -> float:
    """About how long ago a turn heard as `heard` began, as the talker starts on it."""
    return len(heard) / _PACE + _HEARD_AFTER_S


@dataclass(eq=False)
class Turn:
    """A turn of the person's: its words, the question that was open when they began (`question`,
    None for none), the new job it may be the choice about (`offered`, its words), its number once
    it ended, the news on its board, how often the talker read the board for it (`readings`), the
    pieces it goes on with (`before`, None until asked for), and whether the talker's answer to it
    was sent back once (`sent_back`)."""

    words: str
    question: int | None
    offered: str = ""
    turn_id: int | None = None
    shown: frozenset[int] = field(default_factory=frozenset)
    readings: int = 0
    before: tuple[str, ...] | None = None
    sent_back: bool = False


class Turns:
    """The module's docstring."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._asked: list[tuple[int, float]] = []  # each question's number, and when it opened
        self.call_began()

    def call_began(self) -> None:
        """A new call, whose turns are numbered from the first again."""
        self._turns: deque[Turn] = deque(maxlen=_TURNS)
        self._pieces: list[str] = []
        self._unheard: Turn | None = None  # the turn whose reply just ended, none of it heard
        self._offered: tuple[Turn, str] | None = None  # the job refused, and the turn it was in
        self._stop: Turn | None = None  # the last turn, only a stop, the talker has not read
        self._cut = False  # whether their voice stopped a reply, its turn still to end

    def question(self, number: int) -> None:
        """Question `number` opened now."""
        self._asked.append((number, self._clock.now()))

    def opened(self, words: str, question: int | None) -> Turn:
        """A turn under way, the newest."""
        offered = "" if self._offered is None else self._offered[1]
        self._turns.append(Turn(words, question, offered))
        return self._turns[-1]

    def of(self, heard: str) -> Turn:
        """The turn of these words: the newest, when they are its words and its reply is not over,
        or a new one, begun as long ago as they took to say."""
        newest = self._turns[-1] if self._turns else None
        if newest is not None and plain(newest.words) == plain(heard):
            return newest
        began = self._clock.now() - spoken_s(heard)
        asked = next((number for number, at in reversed(self._asked) if at <= began), None)
        return self.opened(heard, asked)

    def read(self, heard: str, shown: Iterable[int]) -> None:
        """The talker reads the board for the turn `heard`, with the news `shown` on it."""
        turn = self.of(heard)
        turn.shown, turn.readings = frozenset(shown), turn.readings + 1
        turn.sent_back = False  # once for each reply: an earlier one may have been thrown away unheard
        self._stop = None  # the talker's to answer

    def ended(self, heard: str, turn_id: int) -> None:
        """The turn's words were `heard`, "" for none, and it is over."""
        self._stop = None
        if heard:
            turn = self.of(heard)
            turn.turn_id = turn_id
            if self._offered is not None and self._offered[0] is not turn:
                self._offered = None  # chosen in this turn, or let go
            if only_stop(heard) and not turn.readings:
                self._stop = turn
        self._cut = self._cut and self._stop is not None

    def replied(self, turn_id: int | None, *, heard: bool) -> Turn | None:
        """The reply to the turn `turn_id` (None: to none) ended, some of it `heard` or not: that
        turn, let go."""
        found = next((each for each in self._turns if each.turn_id == turn_id), None)
        if found is None or turn_id is None:
            found = None
        else:
            self._turns.remove(found)
        self._unheard = None if heard else found
        if heard:
            self._pieces.clear()
        return found

    def went_on(self, turn_id: int | None) -> Turn | None:
        """New words cut the reply to the turn `turn_id`: that turn, when none of it was heard."""
        turn = self._unheard
        return turn if turn is not None and turn.turn_id == turn_id else None

    def piece(self, turn: Turn) -> None:
        """`turn` gave no order: what follows goes on with it."""
        self._pieces.append(turn.words)

    def whole(self, heard: str) -> str:
        """The words of the turn `heard`, after the pieces it goes on with."""
        turn = self.of(heard)
        if turn.before is None:
            turn.before = tuple(self._pieces)
        return " ".join([*turn.before, turn.words])

    def passed_on(self) -> None:
        """An order took the words said so far."""
        self._pieces.clear()

    def offer(self, heard: str, job: str) -> None:
        """They are asked in the turn `heard` when to do the new `job`: kept for their answer."""
        self._offered = (self.of(heard), job)

    def offer_open(self) -> str:
        """The new job they were asked about and did not choose for yet, "" for none."""
        return "" if self._offered is None else self._offered[1]

    def send_back(self, heard: str) -> bool:
        """Whether to send the talker's answer to the turn `heard` back to be thought over: once a
        reply, since a second time would leave the person with no answer at all."""
        turn = self.of(heard)
        first, turn.sent_back = not turn.sent_back, True
        return first

    def cut(self) -> None:
        """Their voice stopped a reply."""
        self._cut = True

    def lone_stop(self) -> Turn | None:
        """The turn that was only a stop and cut a reply, once, when both were told."""
        if self._stop is None or not self._cut:
            return None
        turn, self._stop, self._cut = self._stop, None, False
        if turn in self._turns:
            self._turns.remove(turn)  # no reply of its own follows
        return turn
