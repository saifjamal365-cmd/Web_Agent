"""The talker's tools over the desks (`desk_tools`): each one an order the person gave, plain and
under its own name, so a log shows what was chosen and code can refuse what cannot be. The agent is one for the
process, so each call of a tool finds the desk of its own chat (`desks.of(ctx)`).

- **The words** (words.py): with `caller` the tools take no text, and the desk sends what was
  heard; with `talker` and `both` they take a `message`, the talker's own wording.
- **Each order returns at once**, as passed on: the desk sends it when the person's turn has really
  ended, and the worker's news comes by the board. Each writes, so a stop lets it finish
  (`on_interrupt="finish"`), and none is for a turn the talker starts by itself.
- **The spoken line goes with the order** (`say`): the talker writes it in the call itself, and it
  ends the reply, so the model is not asked a second time. The person waits less, and a second
  answer is where the model asked questions of its own.
- **`just_talk`** is how the talker says something and passes nothing on. Every answer to the person
  is a tool, so the talker has to choose: left to speak freely while a job ran, it made up the
  weather and the price of gold, and chatted over wishes it never passed on (`outside` in the
  plan's log). It names why; "anything else" is sent back, once.
- **`approve_step`** is an action (`@action`): the library reads the waiting step back and runs it
  only after the person's spoken yes. The talker gives nothing: the desk fills the step in, so it
  cannot word one thing and approve another. A step that spends money is refused here: only the
  button approves it.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Annotated, Final, Literal

from pydantic import BaseModel, Field, JsonValue
from t2_agentic_voice import (
    Action,
    ActionContext,
    ActionRejected,
    CallContext,
    Claims,
    ReadBack,
    Say,
    Tool,
    ToolError,
    ToolResult,
    action,
)

from webagent.talker.board import status
from webagent.talker.desk import Desk
from webagent.talker.desks import Desks
from webagent.talker.jobs import Beside, Which
from webagent.talker.shapes import RefusedError
from webagent.talker.words import Words, only_stop

type Answer = dict[str, JsonValue]
Message = Annotated[
    str,
    Field(
        min_length=1,
        max_length=1500,
        description=(
            "What they want passed on, in your words, in their language: complete, with what "
            "speech-to-text clearly misheard put right. Only what they said or agreed to."
        ),
    ),
]
Spoken = Annotated[
    str,
    Field(
        min_length=1,
        max_length=300,
        description=(
            "What you say to them as you do it, spoken right after: one short, natural line in "
            'the language you answer in, like "Sure, only Lenovo then" or «أبشر، أدور لك الحين». '
            "It says what you do now, never that it is done. No question, no result."
        ),
    ),
]
SpokenChoice = Annotated[
    str,
    Field(
        min_length=1,
        max_length=300,
        description="What you say to them: that it is paused, then ask: cancel it, or carry on?",
    ),
]
# In Arabic, then in English: 'indi shughla mashya al-hin. tabi hadhi ba'daha, walla badalha?
WHEN: Final = ("عندي شغلة ماشية الحين. تبي هذي بعدها، ولا بدالها؟",
               "I'm still on the other one. Do you want this after it, or instead of it?")
# al-'afw! bakammil, wa agullak awwal ma yikhlas: you're welcome! I'll go on, and tell you as soon as it's done.
WELCOME: Final = ("العفو! بكمّل الشغل، وأقولك أول ما يخلص.", "You're welcome! I'll carry on, and tell you when it's done.")
# tamam, waggaft. alghih, walla akammil?: okay, I stopped. Do I cancel it, or go on?
PAUSED: Final = ("تمام، وقفت. ألغيه، ولا أكمل؟", "Okay, it's paused. Should I cancel it, or carry on?")
# Else the model may go on calling tools until its requests run out, and say nothing.
SPEAK: Final = "Tell them in a sentence, in plain words. No other tool."
# And of a job that is over, its whole result: they asked for a part of it, or for all.
MORE: Final = "Tell them what they asked of it, in plain words, no link read out. No other tool."
Choice = Annotated[
    Literal["after it", "instead of it", "neither", "they said something else"],
    Field(
        description=(
            "after it: later, then, when it is done, «بعده», «بعدين». instead of it: now, first, "
            "drop the other, «بداله», «الحين». neither: never mind, forget it, «لا خلاص»: only the "
            "new job is dropped. they said something else: a question, a wish, anything that does "
            "not choose."
        )
    ),
]
Also = Annotated[
    str,
    Field(
        max_length=1500,
        description='What they added about the new job as they chose ("after it, but only direct ones"), else leave it out.',
    ),
]
Why = Annotated[
    Literal[
        "greeting or thanks",
        "words for someone else",
        "they did not answer the open question",
        "the note has what they ask",
        "they choose between jobs",
        "they asked for another language",
        "anything else",
    ],
    Field(description="Why nothing is to be passed on or looked up."),
]
Talk = Annotated[
    str,
    Field(
        min_length=1,
        max_length=600,
        description="What you say to them, in the language you answer in: a sentence or two.",
    ),
]
THANKS: Final = "thanks, that's all, or goodbye"
STOP: Final = "only stop or wait"
Meant = Annotated[
    Literal["cancel or drop the job", "only stop or wait", "thanks, that's all, or goodbye", "something else"],
    Field(
        description=(
            'What their words say, taken as they stand. "That\'s all, thank you" and «خلاص مشكور» are thanks: they '
            "want nothing more now, and still want the job's result."
        )
    ),
]
BesideField = Annotated[
    Beside,
    Field(
        description=(
            "Only when a job is already under way, and only as they chose: replace, to cancel "
            "that job for this one; after, to do this one when it ends. Else ask."
        )
    ),
]
WhichField = Annotated[
    Which,
    Field(
        description=(
            "Which job they mean: current, the one under way; next, the one that starts after it, "
            "which the note names; both, only when they want neither."
        )
    ),
]
# How many steps one call may approve: a job may ask for several.
MOST_STEPS: Final = 50


class WaitingStep(BaseModel):
    """The step that waits: filled in by the desk, whatever the talker gives, in both languages,
    since the person may change language between hearing it and saying yes."""

    number: int = Field(default=0, description="Leave it out: the desk knows the step.")
    what: str = Field(default="", description="Leave it out: the desk knows the step.")
    what_ar: str = Field(default="", description="Leave it out: the desk knows the step.")


class ApprovedStep(BaseModel):
    """The step the worker was allowed to do."""

    number: int


def _order(name: str, description: str, function: Callable[..., Awaitable[ToolResult]]) -> Tool:
    return Tool.from_function(
        function, name=name, description=description, on_interrupt="finish", model_line=False
    )


def _pass_on(desks: Desks, words: Words) -> Tool:
    async def passed(ctx: CallContext, message: str, say: str) -> ToolResult:
        desk = desks.of(ctx)
        job = desk.worker.snapshot()
        none_open = job is None or job.open is None or job.open.kind != "question"
        if none_open and not desk.turns.send_back(ctx.heard):
            # Sent back once, with the facts: what it says now is its answer. Refused again and again, it had no turn left
            desk.only_said(ctx)
            return ToolResult(data={"status": "said"}, say=say.strip() or None)
        return _said(desk, ctx, await desk.answer(ctx, words, message), say)

    description = (
        "Pass on their answer to the question the job has open. Not for a question of theirs: that is "
        "task_status or start_task. Never an answer of your own or a guess."
    )
    if words == "caller":

        async def as_heard(ctx: CallContext, say: Spoken) -> ToolResult:
            return await passed(ctx, "", say)

        return _order("pass_on_answer", f"{description} Their words are sent as heard.", as_heard)

    async def worded(ctx: CallContext, message: Message, say: Spoken) -> ToolResult:
        return await passed(ctx, message, say)

    return _order("pass_on_answer", description, worded)


def _carrying(
    desks: Desks,
    words: Words,
    name: str,
    description: str,
    run: Callable[[Desk, CallContext, str], Awaitable[Answer]],
) -> Tool:
    """A tool that passes the person's words on, with the talker's `message` unless `words` is
    `caller`."""
    if words == "caller":

        async def as_heard(ctx: CallContext, say: Spoken) -> ToolResult:
            desk = desks.of(ctx)
            return _said(desk, ctx, await run(desk, ctx, ""), say)

        return _order(name, f"{description} Their words are sent as heard.", as_heard)

    async def worded(ctx: CallContext, message: Message, say: Spoken) -> ToolResult:
        desk = desks.of(ctx)
        return _said(desk, ctx, await run(desk, ctx, message), say)

    return _order(name, description, worded)


def _start(desks: Desks, words: Words) -> Tool:
    description = (
        "Start a new web job from what they asked for. Any request to find, compare, fill in, "
        "book or order something on the web is one."
    )

    async def begun(ctx: CallContext, message: str, beside: Beside, say: str) -> ToolResult:
        desk = desks.of(ctx)
        answer = await desk.start(ctx, words, message, beside)
        if answer is None:   # asked by code: left to the model, it took two more requests and 6 seconds (live 17 Dec)
            return ToolResult(data={"status": "Not begun: they are asked when."}, say=WHEN[ctx.language == "en"])
        return _said(desk, ctx, answer, say)

    if words == "caller":

        async def as_heard(
            ctx: CallContext, say: Spoken, beside: BesideField = "ask"
        ) -> ToolResult:
            return await begun(ctx, "", beside, say)

        return _order("start_task", f"{description} Their words are sent as heard.", as_heard)

    async def worded(
        ctx: CallContext, message: Message, say: Spoken, beside: BesideField = "ask"
    ) -> ToolResult:
        return await begun(ctx, message, beside, say)

    return _order("start_task", description, worded)


def _choose(desks: Desks, words: Words) -> Tool:
    async def chosen(ctx: CallContext, which: Choice, say: Spoken, also: Also = "") -> ToolResult:
        desk = desks.of(ctx)
        if not desk.turns.of(ctx.heard).offered:
            raise ToolError("No new job waits for a choice. For a new one: start_task.")
        if which == "they said something else":
            raise ToolError(
                "Nothing was chosen. Answer what they said: task_status for how it goes, "
                "change_task for a wish, pass_on_answer for the job's question."
            )
        if which == "neither" and desk.offer_begun(ctx):  # the other had ended, so it began meanwhile
            return _said(desk, ctx, await desk.cancel(ctx, "current"), say)
        if which == "neither":  # the job under way goes on, untouched
            desk.ask_again()
            return _said(desk, ctx, {"status": "the new job is dropped"}, say)
        beside: Beside = "after" if which == "after it" else "replace"
        return _said(desk, ctx, await desk.choose(ctx, words, beside, also), say)

    return _order(
        "choose_job",
        "Their answer to your question about a new job: instead of the one under way, or after it?",
        chosen,
    )


def statements(say: str) -> str:
    """`say` without its questions: the job asks what it needs, and a question of the talker's own
    would have the person answer what no one waits for."""
    parts = re.findall(r"[^.!?؟]+[.!?؟]*", say)
    return "".join(part for part in parts if not part.rstrip().endswith(("?", "؟"))).strip()


def _said(
    desk: Desk, ctx: CallContext, answer: Answer, say: str, *, asks: bool = False
) -> ToolResult:
    """`answer`, and the line that ends the reply (`ToolResult.say`), so the model is not asked
    again; `asks`, whether it may hold a question. With nothing left to say, the model is."""
    line = say.strip() if asks else statements(say)
    if line:
        desk.only_said(ctx)
    return ToolResult(data=answer, say=line or None)


def approve_step(desks: Desks) -> Action:
    """The action that approves the waiting step on a spoken yes (the module's docstring)."""

    async def the_waiting_step(ctx: CallContext, draft: WaitingStep) -> WaitingStep:
        step = desks.of(ctx).step_to_approve()
        english = step.text.rstrip(" .")
        return WaitingStep(
            number=step.number, what=english, what_ar=step.text_ar.rstrip(" .") or english
        )

    @action(
        name="approve_step",
        description=(
            "Read the waiting step back to them and ask for their yes. Call it at once when the "
            "note says a step waits for it. Give no arguments."
        ),
        read_back=ReadBack(
            {
                "en": ("I'm ready to {what}.", "Shall I go ahead?"),
                # "al-khatwa al-jaya: ... akammil?": the next step: ... Shall I go on?
                "ar": ("الخطوة الجاية: {what_ar}.", "أكمل؟"),
            },
            # kammil, kammilha, kammilu, tawakkal: go on, go on with it, go on (all), go ahead
            send_words={"ar": ["كمل", "كملها", "كملوا", "توكل"]},
        ),
        # "tamam": okay.
        sending=Say(en="Okay.", ar="تمام."),
        # "wasalat muwafagtak, wash-shughl mustamirr": your yes arrived, and the work goes on.
        done=Say(en="Got your yes. Going on with it.", ar="وصلت موافقتك، والشغل مستمر."),
        # "hal-khatwa ma 'ad tintidhir, fa ma sar shay": it no longer waits; nothing was done.
        failed=Say(
            en="That step was no longer waiting, so nothing was sent.",
            ar="هالخطوة ما عاد تنتظر، فما صار شي.",
        ),
        claims=Claims(
            {
                "en": ["approved the step", "step is approved", "approved it for you"],
                # wafagt 'ala al-khatwa, tammat al-muwafaga 'ala al-khatwa: I approved the step,
                # the step was approved
                "ar": ["وافقت على الخطوة", "تمت الموافقة على الخطوة"],
            }
        ),
        validate=the_waiting_step,
        max_per_call=MOST_STEPS,
    )
    async def approve(ctx: ActionContext, draft: WaitingStep) -> ApprovedStep:
        try:
            await desks.of(ctx).approve_spoken(draft.number)
        except RefusedError as error:
            raise ActionRejected(error.reason) from None
        return ApprovedStep(number=draft.number)

    return approve


def desk_tools(desks: Desks, words: Words) -> list[Tool | Action]:
    """Every tool of the talker, on `desks`, the words carried as `words` says."""

    async def declined(ctx: CallContext, say: Spoken) -> ToolResult:
        desk = desks.of(ctx)
        return _said(desk, ctx, await desk.decline(ctx), say)

    def goes_on(ctx: CallContext) -> ToolResult:
        """A thanks or a goodbye ends nothing. Live 17 Dec: "Thanks, that's all" cancelled the job, every time."""
        desks.of(ctx).only_said(ctx)
        return ToolResult(data={"status": "Nothing was stopped: the job goes on."}, say=WELCOME[ctx.language == "en"])

    async def cancelled(ctx: CallContext, they_said: Meant, say: Spoken, which: WhichField = "current") -> ToolResult:
        desk = desks.of(ctx)
        job = desk.jobs.under_way
        if they_said == THANKS and job is not None and job.state != "paused":   # "no, thanks" to a paused one drops it
            return goes_on(ctx)
        if job is not None and job.state != "paused" and (they_said == STOP or only_stop(ctx.heard)):
            answer = await desk.control(ctx, "pause")
            return _said(desk, ctx, answer, PAUSED[ctx.language == "en"], asks=True)
        if they_said == "something else" and desk.turns.send_back(ctx.heard):
            raise ToolError("Nothing was cancelled: only words that drop the job do that. Answer what they said.")
        if desk.turns.of(ctx.heard).offered and desk.turns.send_back(ctx.heard):
            raise ToolError(
                "Nothing was cancelled. You had asked them about a new job: to drop that one, call "
                "choose_job with neither. Only if they clearly cancel the job under way, call "
                "stop_task again."
            )
        return _said(desk, ctx, await desk.cancel(ctx, which), say)

    async def paused(ctx: CallContext, they_said: Meant, say: SpokenChoice) -> ToolResult:
        desk = desks.of(ctx)
        job = desk.jobs.under_way
        if they_said == THANKS and job is not None and job.state != "paused":
            return goes_on(ctx)
        return _said(desk, ctx, await desk.control(ctx, "pause"), say, asks=True)

    async def resumed(ctx: CallContext, say: Spoken) -> ToolResult:
        desk = desks.of(ctx)
        return _said(desk, ctx, await desk.control(ctx, "resume"), say)

    async def talked(ctx: CallContext, why: Why, say: Talk) -> ToolResult:
        desk = desks.of(ctx)
        if why == "anything else" and desk.turns.send_back(ctx.heard):
            raise ToolError(
                "Not said. Something new to find or look up is start_task; a change or an answer "
                "goes to change_task or pass_on_answer."
            )
        if why == "they choose between jobs" and desk.jobs.under_way is not None and not desk.offer_begun(ctx):
            asked = desk.turns.of(ctx.heard).offered or desk.turns.whole(ctx.heard)
            desk.turns.offer(ctx.heard, asked)  # asked again, it is still that job
        if why != "the note has what they ask":
            desk.only_said(ctx)
        return ToolResult(data={"status": "said"}, say=say.strip() or None)

    async def status_now(ctx: CallContext) -> Answer:
        desk = desks.of(ctx)
        job = desk.worker.snapshot()
        if job is not None and not job.over:
            desk.only_said(ctx)   # it tells how this job goes: the end of the one before is still to be told
        return {"status": status(job), "now": MORE if job is not None and job.over else SPEAK}

    return [
        Tool.from_function(
            status_now,
            name="task_status",
            description=(
                "How the job is going, only when they ask: found anything, how long? Once it is over, its whole "
                "result: also for more detail on what was found (the second one? read me the rest)."
            ),
            read_only=True,
            model_line=False,
        ),
        _start(desks, words),
        _choose(desks, words),
        _carrying(
            desks,
            words,
            "change_task",
            "Change, narrow or add to the job under way, even while it waits for an answer or a "
            "yes: what they now want of it.",
            lambda desk, ctx, message: desk.change(ctx, words, message),
        ),
        _pass_on(desks, words),
        approve_step(desks),
        Tool.from_function(
            talked,
            name="just_talk",
            description=(
                "Only when there is nothing to pass on or look up: a greeting, thanks, words for "
                "someone else, the open question again when they did not answer it, or what the "
                "note already says. Never for a fact from the web: that is start_task."
            ),
            model_line=False,
        ),
        _order(
            "decline_step",
            "They said no to the waiting step, and want nothing else of it.",
            declined,
        ),
        _order("pause_task", "Pause the job: they said stop or wait, and nothing more.", paused),
        _order("resume_task", "Go on with the paused job.", resumed),
        _order(
            "stop_task", "Cancel a job for good: they said clearly that they drop it.", cancelled
        ),
    ]
