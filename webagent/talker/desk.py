"""The desk of one chat, between the talker and the worker: code, no model. It holds the chat's one job and
at most one that waits for it (jobs.py), and what the person was told. desks.py keeps one for each chat.

- **The board** (`board`, the agent's `VoiceAgent.board`): the job's true state, read for every
  turn (board.py). News leaves it when a reply that had it was really heard: a turn of ours by its
  end (bell.py), the person's own by `AgentSpeechEnded`, at least half played.
- **Orders** go when the person's turn has really ended (orders.py), their words carried in the
  way chosen (words.py), with the pieces said before them that the talker read in the same message
  (turns.py), and, for a job or a change, the links they gave that the job does not have. An answer is for the
  question that was open when the person began to speak (turns.py); an old one is refused, and the talker asks the
  open one.
- **"Stop" alone pauses the job**, and the talker asks: cancel it, or carry on? Said in silence it
  is the talker's (pause_task). Over a reply the library stops the voice and answers nothing, so
  the desk pauses the job itself and has the talker ask (`_hold`). The page's button that stops
  the voice leaves the job alone.
- **The buttons** reach the job directly; a step they settle is put away in the call too. **Words typed during a
  call** are a turn of the conversation like any other (`typed`).

The talker's tools call the methods under "From the talker" and raise `ToolError` for what cannot
be done, in words it can pass on."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Final, Literal

from pydantic import JsonValue
from t2_agentic_voice import BoardContext, CallContext, ToolError
from t2_agentic_voice.events import (
    AgentSpeechEnded,
    AppTurnBegan,
    CallEnded,
    CallStarted,
    Event,
    Interrupted,
    UserTurnEnded,
)

from webagent.talker.bell import Bell
from webagent.talker.board import FAILED, FOUND, NEXT, TOLD_NOW, cut, question_line, render, state_line, status, step_line
from webagent.talker.chat import HEARD, Chat, links_in
from webagent.talker.jobs import Beside, Jobs, Which
from webagent.talker.news import MOST_TRIES
from webagent.talker.orders import PASSED_ON, STOPPED, Order, Orders
from webagent.talker.shapes import Clock, MachineClock, Open, RefusedError, Worker, WorkerEvent
from webagent.talker.turns import Turns
from webagent.talker.words import Words, as_said, carried, only_stop, with_links, with_more

OBSERVED: Final[tuple[type[Event], ...]] = (
    CallStarted,
    CallEnded,
    AppTurnBegan,
    UserTurnEnded,
    AgentSpeechEnded,
    Interrupted,
)
type Control = Literal["pause", "resume"]

NO_JOB: Final = "No job is under way. Tell them so in plain words, with no other tool."


class Desk:
    """One chat's desk (the module's docstring), on `worker`; `notices`, the lines the
    library says when a reply failed, which tell no news."""

    def __init__(
        self, worker: Worker, *, clock: Clock | None = None, notices: frozenset[str] = frozenset()
    ) -> None:
        self.worker, self._clock, self._notices = worker, clock or MachineClock(), notices
        self.bell = Bell(self._clock, worker.snapshot)
        self.chat, self.turns = Chat(), Turns(self._clock)
        self.jobs, self.orders = Jobs(worker), Orders(self._order_refused)
        self._typed: set[int] = set()  # the call's turns that were typed
        self._begun_offer = ""  # the job they were asked about that began by itself, as the other one ended
        self._settling: int | None = None  # the step a spoken yes is approving now
        self._reading: int | None = None  # the step the talker's reply under way reads out
        worker.listen(self._happened)

    def board(self, ctx: BoardContext) -> str:
        """The note for this turn, and the news on it kept, to be settled when it was heard."""
        if ctx.app_turn:
            unheard, offered = False, ""
            news, progress = self.bell.for_our_turn()
        else:
            untold, progress = self.bell.untold(), False
            # A question is asked right after their turn, unless the bell gave up on it
            news = [i for i in untold if i.kind != "question" or i.tries >= MOST_TRIES]
            unheard = len(news) < len(untold)
            self.turns.read(ctx.heard, (item.key for item in news))
            offered = self.turns.of(ctx.heard).offered
        return render(
            self.worker.snapshot(),
            news=news,
            given=self.chat.given(),
            next_up=self.jobs.next_up,
            app_turn=ctx.app_turn,
            progress=progress,
            unheard=unheard,
            offered=offered,
            begun=bool(offered) and offered == self._begun_offer,
        )

    # From the call

    def call_began(self, call_id: str) -> None:
        """The call `call_id` has the desk from now on: the chat's newest."""
        self.bell.call(call_id)
        self.orders.drop()  # an earlier call's whose turn never ended
        self.turns.call_began()
        self._typed.clear()

    async def observed(self, event: Event) -> None:
        """One of the call's events (`OBSERVED`), as the runtime's observers get them."""
        if isinstance(event, CallStarted):
            self.call_began(event.call_id)
        elif event.call_id != self.bell.call_id:
            return  # an earlier call's: the newest has the desk
        elif isinstance(event, CallEnded):
            self.bell.call(None)
            self.orders.drop()
        elif isinstance(event, AppTurnBegan):
            if event.source == "typed":
                self._typed.add(event.turn_id)
        elif isinstance(event, UserTurnEnded):
            await self._person_ended(event)
        elif isinstance(event, AgentSpeechEnded):
            self._talker_ended(event)
        elif isinstance(event, Interrupted):
            await self._cut(event)

    async def _cut(self, event: Interrupted) -> None:
        """A reply was cut, its `AgentSpeechEnded` already here."""
        if event.kind == "stop" and event.reason is not None:  # said: the button gives no reason
            self.turns.cut()
            await self._hold()
        elif event.kind == "new_words":
            turn = self.turns.went_on(event.turn_id)
            if turn is not None and not self.orders.of(turn):
                self.turns.piece(turn)

    async def _person_ended(self, event: UserTurnEnded) -> None:
        heard = event.heard.strip()
        self.bell.person_spoke(heard=bool(heard))
        self.chat.said("person", self.how(event.turn_id), heard)
        self.turns.ended(heard, event.turn_id)
        await self.orders.turn_ended(heard)
        await self._hold()

    async def _hold(self) -> None:
        """Their "stop" cut a reply and no one answers it: the job is paused, and the talker asks
        what now. Over a read-back it is the talker's, and the job stands still at its step."""
        turn, job = self.turns.lone_stop(), self.jobs.under_way
        if turn is None or job is None or job.state == "paused":
            return
        if job.open is not None and job.open.kind == "step" and not job.open.pays:
            return
        await self.orders.note(Order("pause_task", turn, turn.words, "", "", self.worker.pause))
        self.bell.tell("paused", STOPPED)

    def _talker_ended(self, event: AgentSpeechEnded) -> None:
        said = event.text.strip()
        self.bell.talker_spoke()
        self.chat.said("talker", "spoken", said)
        turn = self.turns.replied(event.turn_id, heard=bool(said) and event.played_fraction > 0)
        told = said not in self._notices | {""}  # a reply, not the error line
        if told and self._reading is not None and event.played_fraction >= HEARD:
            self.bell.news.closed(self._reading)  # it may have opened after the note was read
        self._reading = None
        if turn is not None and told and event.played_fraction >= HEARD:
            self.bell.news.told(turn.shown)

    def how(self, turn_id: int | None) -> Literal["spoken", "typed"]:
        """How the person said the turn `turn_id` of this call."""
        return "typed" if turn_id in self._typed else "spoken"

    # From the worker

    def _happened(self, event: WorkerEvent) -> None:
        if event.kind not in ("paused", "step"):  # the step they stopped it in still ends
            self.bell.news.over("paused")  # it goes on, or is over
        if event.kind == "started":
            self.bell.job_began()
        elif event.kind == "resumed":
            self.ask_again()
        elif event.kind in ("question", "approval"):
            self._opened()
        elif event.kind == "closed" and event.ref is not None:
            self.bell.news.closed(event.ref)
            if event.ref != self._settling:  # settled elsewhere: no yes is waited for now
                self.bell.withdraw()
        elif event.kind in ("done", "failed"):
            job = self.worker.snapshot()
            goal = "" if job is None else cut(as_said(job.goal), 100)
            told = (FOUND if event.kind == "done" else FAILED).format(goal, cut(event.text, TOLD_NOW))
            offered = self.turns.offer_open()
            if self.jobs.next_up is None and offered not in ("", self._begun_offer):
                # Nothing to choose between any more. Live 17 Dec: "after it", said as the first one ended, lost the second
                self._begun_offer = offered
                self.jobs.next_up = self._with_links("", offered)
            if self.jobs.next_up is not None:
                told += NEXT.format(cut(as_said(self.jobs.next_up), 80))
            self.bell.tell("end", told)
        if event.kind in ("done", "failed", "stopped") and self.jobs.next_up is not None:
            self.bell.spawn(self._begin_next(self.jobs.next_up))

    async def _begin_next(self, request: str) -> None:
        try:
            await self.jobs.begin_next()
        except RefusedError as error:
            waited = cut(request, 80)
            self.bell.tell("refused", f'The job that waited, "{waited}", did not begin: {error.reason}. Tell them.')

    def ask_again(self) -> None:
        """What the job waits for, asked once more: they said to go on, and it cannot."""
        if (job := self.jobs.under_way) is not None and job.open is not None:
            self.bell.news.closed(job.open.number)
            self._opened()

    def _opened(self) -> None:
        job = self.worker.snapshot()
        if job is None or (asked := job.open) is None:
            return
        if asked.kind == "question":
            self.turns.question(asked.number)
            self.bell.tell("question", f"Ask them now {question_line(asked)}", asked.number)
        else:
            self.bell.tell("step", step_line(asked), asked.number)

    # From the talker

    async def start(
        self, ctx: CallContext, words: Words, message: str, beside: Beside
    ) -> dict[str, JsonValue] | None:
        """A new job; beside one under way it does not begin, and cancels nothing, unless the person
        chose to have it instead of that one, or after it: None, and the reply asks them which."""
        job = self.jobs.under_way
        heard, offered = self.turns.whole(ctx.heard), self.turns.of(ctx.heard).offered
        if job is not None and beside == "ask":
            self.turns.offer(ctx.heard, carried(words, heard, message))
            self._begun_offer = ""
            self.only_said(ctx)  # the reply asks which, and tells no news
            return None
        if words == "caller" and offered not in heard:
            heard = f"{offered}. {heard}"  # "after it" alone does not say what
        return await self._begin(ctx, message, carried(words, heard, message), beside)

    async def choose(self, ctx: CallContext, words: Words, beside: Beside, also: str) -> dict[str, JsonValue]:
        """The new job they were asked about, begun as they chose, in the words it was asked in, and with what they
        added as they chose (`also`, "" for nothing)."""
        if self.offer_begun(ctx):
            if also.strip():
                return await self.change(ctx, words, also)
            return {"status": "it has begun already: the other job had ended"}
        offered = self.turns.of(ctx.heard).offered
        request = with_more(offered, self.turns.whole(ctx.heard), also) if also.strip() else offered
        answer = await self._begin(ctx, "", request, beside, chosen=offered)
        if beside == "after":
            self.ask_again()
        return answer

    def offer_begun(self, ctx: CallContext) -> bool:
        """Whether the new job this turn may choose about began by itself meanwhile."""
        return bool(self._begun_offer) and self.turns.of(ctx.heard).offered == self._begun_offer

    async def _begin(
        self, ctx: CallContext, message: str, request: str, beside: Beside, *, chosen: str = ""
    ) -> dict[str, JsonValue]:
        """Begin `request`; `chosen`, the job they were asked about, when it is that one."""
        waits = self.jobs.next_up
        if self.jobs.under_way is not None and beside == "after" and waits is not None:
            raise ToolError(f'One job already waits: "{cut(waits, 100)}". Tell them.')
        request = self._with_links(ctx.heard, request)

        async def begin() -> None:
            if not chosen or chosen != self._begun_offer:   # else the other job ended before this turn did
                await self.jobs.begin(request, beside)

        return await self._order(ctx, "start_task", message, request, begin)

    async def change(self, ctx: CallContext, words: Words, message: str) -> dict[str, JsonValue]:
        """A change to the job under way."""
        self._under_way("No job is under way. For something new, call start_task.")
        job = self.jobs.under_way
        has = "" if job is None else f"{job.goal}\n{self.jobs.sent}"
        text = self._with_links(ctx.heard, carried(words, self.turns.whole(ctx.heard), message), has)
        send = self._of_this_job(lambda: self.jobs.change(text))
        return await self._order(ctx, "change_task", message, text, send)

    def _of_this_job(self, send: Callable[[], Awaitable[None]]) -> Callable[[], Awaitable[None]]:
        """`send`, for the job under way now alone: an order waits for its turn's end, and the next job may have begun."""
        job = self.worker.task_id

        async def checked() -> None:
            if self.worker.task_id != job:
                raise RefusedError("that job had just ended, and another is under way now")
            await send()

        return checked

    def _with_links(self, heard: str, text: str, has: str = "") -> str:
        """`text` with every link the person gave that neither it nor the job (`has`) holds."""
        given = dict.fromkeys([*self.chat.links(), *links_in(heard)])
        return with_links(text, (link for link in given if link not in text and link not in has))

    async def answer(self, ctx: CallContext, words: Words, message: str) -> dict[str, JsonValue]:
        """The answer to the open question, when it was open as the person began to speak."""
        asked = self._open(
            "question",  # with the facts beside it: sent on to task_status, the talker went round until it had no turn left
            "No question is open, so nothing was passed on. A wish is change_task. For a question of theirs, this is all "
            f"that is known:\n{status(self.worker.snapshot())}",
        )
        turn = self.turns.of(ctx.heard)
        if turn.question != asked.number:  # the reply asks it, so no turn of ours does
            asks = (i.key for i in self.bell.news.untold() if i.ref == asked.number)
            turn.shown = turn.shown.union(asks)
            raise ToolError(
                "They began to speak before this question was asked, so this is no answer to it. "
                f"Ask them now {question_line(asked)}"
            )
        text = carried(words, self.turns.whole(ctx.heard), message)
        return await self._order(
            ctx, "pass_on_answer", message, text, lambda: self.worker.answer(asked.number, text)
        )

    async def decline(self, ctx: CallContext) -> dict[str, JsonValue]:
        """No to the step that waits."""
        step = self._open("step", "No step waits for a yes.")
        return await self._order(
            ctx, "decline_step", "", "", lambda: self.worker.decline(step.number)
        )

    async def control(self, ctx: CallContext, what: Control) -> dict[str, JsonValue]:
        """Pause the job, or go on with it."""
        self._under_way(NO_JOB)
        self.bell.news.over("paused")  # the talker has their stop, or their answer to it
        return await self._order(ctx, f"{what}_task", "", "", self._of_this_job(getattr(self.worker, what)))

    def only_said(self, ctx: CallContext) -> None:
        """The reply to this turn is the order's own line: no news was told in it, so what its
        note held is told by a turn of ours."""
        self.turns.of(ctx.heard).shown = frozenset()

    async def cancel(self, ctx: CallContext, which: Which) -> dict[str, JsonValue]:
        """Cancel the job under way, the one that waits for it, or both. "Stop" alone cancels
        nothing that still runs: it pauses, and they choose."""
        job = self.jobs.under_way
        if job is not None and job.state != "paused" and only_stop(ctx.heard):
            raise ToolError("They said only stop. Nothing was cancelled: call pause_task.")
        if which == "next":
            waits = self.jobs.next_up
            if waits is None:
                raise ToolError("No job waits after this one. Nothing was cancelled.")
            return await self._order(ctx, "drop_next", "", "", lambda: self.jobs.drop_next(waits))
        self._under_way(NO_JOB)
        if which == "both":
            return await self._order(ctx, "stop_task", "", "", self.jobs.stop_both)
        return await self._order(ctx, "stop_task", "", "", self._of_this_job(self.worker.stop))

    def step_to_approve(self) -> Open:
        """The step a spoken yes may approve: the one that waits, unless it spends money."""
        step = self._open("step", "No step waits for a yes.")
        if step.pays:
            raise ToolError(
                "This step spends money: only the Approve button on the page approves it. Say so."
            )
        self._reading = step.number
        return step

    async def approve_spoken(self, number: int) -> None:
        """The person's spoken yes to step `number`, after its read-back."""
        self._settling = number
        try:
            await self.worker.approve(number)
        finally:
            self._settling = None

    def _under_way(self, otherwise: str) -> None:
        if self.jobs.under_way is None:
            raise ToolError(otherwise)

    def _open(self, kind: Literal["question", "step"], otherwise: str) -> Open:
        job = self.worker.snapshot()
        if job is None or job.open is None or job.open.kind != kind:
            raise ToolError(otherwise)
        return job.open

    async def _order(
        self,
        ctx: CallContext,
        tool: str,
        message: str,
        sent: str,
        send: Callable[[], Awaitable[None]],
    ) -> dict[str, JsonValue]:
        """Note an order of this turn's, and say how the job stood as it was given."""
        turn = self.turns.of(ctx.heard)

        async def passed_on() -> None:
            await send()
            if sent:
                self.turns.passed_on()

        heard = self.turns.whole(ctx.heard) if sent else turn.words
        await self.orders.note(Order(tool, turn, heard, message, sent, passed_on))
        return {"status": PASSED_ON.get(tool, "done")}

    def _order_refused(self, order: Order) -> None:
        about = f' ("{cut(order.sent, 80)}")' if order.sent else ""
        self.bell.tell("refused", f"{order.tool}{about} was not possible: {order.why}. Tell them.")

    # From the page

    def typed(self, text: str, question: int | None = None) -> bool:
        """Words typed on the page, `question` the one it showed as they were begun: a turn of the conversation,
        answered aloud. False when no call is there to take them."""
        taken = self.bell.typed(text)
        if taken:
            self.turns.opened(text, question)
        return taken

    async def aclose(self) -> None:
        """Let go of what is under way."""
        await asyncio.gather(self.bell.aclose(), self.worker.aclose())
