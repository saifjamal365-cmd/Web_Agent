"""One chat's desk and the talker in front of it, on a scripted job (talker_support.py): the note the talker reads, what
counts as told, when an order goes and with which words and links, and whole calls in text, where the talker, its tools
and the output guard are the real ones."""
import asyncio

import pytest

pytest.importorskip("t2_agentic_voice")

from t2_agentic_voice import AppTurnEnd, Tool, ToolError  # noqa: E402
from talker_support import (CHOICE, DONE, PROGRESS, Ask, DeskCall, Finish, NeedsYes, Scene, Step,  # noqa: E402
                            in_a_loop, settle)

from webagent.runner import HEARD  # noqa: E402
from webagent.store.db import _chat_title  # noqa: E402
from webagent.talker.agent import PROMPT, notices, talker  # noqa: E402
from webagent.talker.board import MOST, NEWS, status  # noqa: E402
from webagent.talker.desks import Desks  # noqa: E402
from webagent.talker.orders import STOPPED  # noqa: E402
from webagent.talker.shapes import RefusedError, Snapshot  # noqa: E402
from webagent.talker.tools import statements  # noqa: E402
from webagent.talker.words import as_said, carried, with_links  # noqa: E402

LONG = [Step(f"Reading page {n}", 30) for n in range(1, 8)]
FORM = "https://forms.example/abc"


def changes(scene):
    return [event.text for event in scene.worker.events if event.kind == "changed"]


# ---------------------------------------------------------------- the note

@in_a_loop
async def test_the_note_says_how_the_job_stands_and_never_recites_its_steps():
    scene = Scene([Step("Opening the shop", 2), Step("Comparing prices", 30)])
    assert "No job yet." in scene.board("hello")
    await scene.worker.start("find a lamp under 200")
    await scene.clock.advance(4)
    note = scene.board("how is it going")
    assert '"find a lamp under 200". working on it.' in note and "Comparing prices" not in note
    asked = status(scene.worker.snapshot())
    assert "Last done: Opening the shop. Now: Comparing prices." in asked and "No result yet" in asked


@in_a_loop
async def test_a_long_result_is_told_at_length_and_is_whole_behind_task_status():
    result = "\n".join(f"{n}. Lamp number {n}, {100 + n} riyals at shop {n}." for n in range(1, 60))
    scene = Scene([Finish(result)])
    await scene.connect()
    await scene.worker.start("compare lamps")
    await settle()
    (_, news), = scene.live.rung
    assert "Lamp number 14," in news and "Lamp number 30," not in news   # about 700 characters of it
    after = scene.board("thanks")
    assert "Lamp number 20," in after and "The rest of it: task_status." in after and len(after) < 1900
    whole = status(scene.worker.snapshot())
    assert "\n59. Lamp number 59, 159 riyals at shop 59." in whole   # its lines kept, for "the second one?"


@in_a_loop
async def test_the_note_keeps_its_size_and_its_end():
    scene = Scene([Ask("which one " * 60, options=("long choice " * 20,) * 5)])
    await scene.connect()
    scene.desk.jobs.next_up = "another " * 80
    for n in range(9):
        scene.desk.chat.said("person", "typed", f"https://example.com/{n}/" + "x" * 300)
    await scene.worker.start("a request " * 200)
    await settle()
    _, note = scene.live.rung[-1]
    assert len(note) <= MOST < 1900
    assert "NOT TOLD YET: Ask them now question 1" in note.splitlines()[-1]


# ---------------------------------------------------------------- what was told

@in_a_loop
async def test_a_question_rings_at_once_and_is_told_once():
    scene = Scene([Ask("Which city?")])
    await scene.connect()
    await scene.worker.start("book a hotel")
    await settle()
    [(urgent, note)] = scene.live.rung
    assert urgent and 'Ask them now question 1: "Which city?"' in note
    await scene.pass_time(60)
    assert len(scene.live.rung) == 1


@pytest.mark.parametrize(("end", "told"), [
    (AppTurnEnd(how="cut", played=0.7, text="The lamp"), True),
    (AppTurnEnd(how="cut", played=0.2, text="The"), False),
    (AppTurnEnd(how="failed"), False),
    (AppTurnEnd(how="dropped"), False),
])
@in_a_loop
async def test_news_that_was_cut_is_told_again(end, told):
    scene = Scene([Finish("150 riyals.")])
    scene.live.ends = [end]
    await scene.connect()
    await scene.worker.start("find a lamp")
    await settle()
    assert (NEWS not in scene.board("hm")) is told
    await scene.pass_time(10)
    assert len(scene.live.rung) == (1 if told else 2)


@in_a_loop
async def test_a_call_that_begins_later_is_told_what_it_missed_and_the_next_one_is_not_told_again():
    scene = Scene([Finish("150 riyals.")])
    await scene.worker.start("find a lamp")
    await settle()
    assert scene.live.rung == []
    await scene.connect()
    await scene.pass_time(4)
    assert len(scene.live.rung) == 1
    await scene.connect()   # they hung up, and call again
    await scene.pass_time(60)
    assert len(scene.live.rung) == 1


# ---------------------------------------------------------------- orders, and the words they carry

def test_the_talkers_reading_is_marked_as_the_web_agent_and_the_chat_list_know_it():
    sent = carried("both", "find a lamb", "Find a lamp")
    assert sent == "find a lamb\n(The voice assistant understood: Find a lamp)"
    assert carried("both", "only Lenovo", "Only Lenovo.") == "only Lenovo"
    linked = with_links(sent, [FORM])
    assert linked == f"find a lamb\nLinks the person gave: {FORM}\n(The voice assistant understood: Find a lamp)"
    assert HEARD.sub("", linked) == f"find a lamb\nLinks the person gave: {FORM}"   # so the mark stays the last thing
    assert _chat_title(linked) == "Find a lamp" and as_said(linked) == "find a lamb"
    assert _chat_title(with_links("fill this form", [FORM])) == "fill this form"


@in_a_loop
async def test_an_order_goes_once_when_the_turn_has_ended_on_its_words():
    scene = Scene(LONG)
    await scene.connect()
    await scene.worker.start("find a laptop")
    await scene.desk.change(scene.ctx("only lenovo"), "both", "Lenovo only")
    assert changes(scene) == []   # they may still go on
    await scene.desk.change(scene.ctx("only lenovo under three thousand"), "caller", "")
    await scene.ended("only lenovo under three thousand")
    await scene.desk.change(scene.ctx("only lenovo under three thousand"), "caller", "")   # read again
    assert changes(scene) == ["only lenovo under three thousand"]


@in_a_loop
async def test_an_order_that_could_not_be_done_is_told_whatever_went_wrong():
    scene = Scene(LONG)
    await scene.connect()
    await scene.worker.start("find a laptop")

    async def broken(text):
        raise OSError("the database is away")

    scene.worker.change = broken
    await scene.desk.change(scene.ctx("only lenovo"), "caller", "")
    await scene.ended("only lenovo")
    _, note = scene.live.rung[-1]
    assert 'change_task ("only lenovo") was not possible: something went wrong on our side' in note
    assert "database" not in note


@in_a_loop
async def test_a_job_and_a_change_get_every_link_the_person_gave_that_they_do_not_have():
    scene = Scene(LONG, LONG)
    await scene.connect()
    other = "www.example.com/cv"
    await scene.ended(f"this is the form: {FORM}.", typed=True)
    await scene.desk.start(scene.ctx("fill in the form I sent"), "both", "Fill in the form they sent", "ask")
    await scene.ended("fill in the form I sent")
    said = f"fill in the form I sent\nLinks the person gave: {FORM}"
    assert scene.worker._job.goal == f"{said}\n(The voice assistant understood: Fill in the form they sent)"
    await scene.desk.change(scene.ctx("and my name is Sara"), "caller", "")
    await scene.ended("and my name is Sara")
    await scene.ended(f"my CV: {other}", typed=True)
    await scene.desk.change(scene.ctx("use my CV too"), "caller", "")
    await scene.ended("use my CV too")
    await scene.desk.change(scene.ctx(f"here it is again {other}"), "caller", "")
    await scene.ended(f"here it is again {other}", typed=True)
    assert changes(scene) == ["and my name is Sara", f"use my CV too\nLinks the person gave: {other}",
                              f"here it is again {other}"]
    await scene.desk.start(scene.ctx("find a lamp after it"), "caller", "", "after")
    await scene.ended("find a lamp after it")
    assert scene.desk.jobs.next_up == f"find a lamp after it\nLinks the person gave: {FORM} {other}"
    assert 'Starts after it: "find a lamp after it' in scene.board("ok")


# ---------------------------------------------------------------- questions, steps and stop

@in_a_loop
async def test_an_answer_begun_before_the_question_is_refused():
    scene = Scene([Ask("Which city?"), Ask("What name?"), Finish("Booked.")])
    await scene.connect()
    await scene.worker.start("book a hotel")
    await scene.clock.advance(5)
    scene.board("Jeddah")   # they answer the first as a button settles it
    await scene.worker.answer(1, "Riyadh")
    await settle()
    with pytest.raises(ToolError, match='question 2: "What name\\?"'):
        await scene.desk.answer(scene.ctx("Jeddah"), "caller", "")


@in_a_loop
async def test_words_typed_under_the_old_question_do_not_answer_the_new_one():
    scene = Scene([Ask("Which city?"), Ask("What name?")])
    await scene.connect()
    await scene.worker.start("book a hotel")
    await settle()
    await scene.worker.answer(1, "Riyadh")
    await scene.clock.advance(30)
    assert scene.desk.typed("Jeddah", 1)
    with pytest.raises(ToolError, match="question 2"):
        await scene.desk.answer(scene.ctx("Jeddah"), "caller", "")
    await settle()
    assert scene.live.words == ["Jeddah"]


@in_a_loop
async def test_a_button_settles_a_step_in_the_call_too():
    scene = Scene([NeedsYes("send the form"), Finish("Sent.")])
    await scene.connect()
    scene.live.held = asyncio.Event()
    await scene.worker.start("fill the form")
    await settle()
    assert "Call approve_step" in scene.board("hm")
    await scene.worker.approve(1)
    await settle()
    assert scene.live.withdrawn == 1 and "step 1" not in scene.board("what?")
    with pytest.raises(RefusedError):
        await scene.desk.approve_spoken(1)


@in_a_loop
async def test_a_step_that_spends_money_takes_the_button_alone():
    scene = Scene([NeedsYes("order the lamp for 150 riyals", pays=True)])
    await scene.worker.start("buy a lamp")
    await settle()
    with pytest.raises(ToolError, match="Approve button"):
        scene.desk.step_to_approve()
    assert "only the Approve button" in scene.board("hm")


@pytest.mark.parametrize("first", ["cut", "turn"])
@in_a_loop
async def test_a_stop_that_cut_a_reply_pauses_the_job_whichever_event_comes_first(first):
    scene = Scene(LONG)
    await scene.connect()
    await scene.worker.start("find a laptop")
    answered = await scene.ended("how is it going")
    if first == "cut":
        await scene.cut(answered, by="stop", played=0.4)
    await scene.ended("stop")
    if first == "turn":
        await scene.cut(answered, by="stop", played=0.4)
    assert scene.worker.snapshot().state == "paused"
    [(urgent, note)] = scene.live.rung
    assert urgent and note.endswith(f"NOT TOLD YET: {STOPPED}")


@in_a_loop
async def test_stop_alone_cancels_nothing_that_still_runs():
    scene = Scene(LONG)
    await scene.connect()
    await scene.worker.start("find a lamp")
    with pytest.raises(ToolError, match="pause_task"):
        await scene.desk.cancel(scene.ctx("Stop."), "current")


# ---------------------------------------------------------------- a job beside a job

@in_a_loop
async def test_a_job_beside_one_changes_nothing_until_they_chose_and_then_begins_after_it():
    scene = Scene(LONG, [Finish("It is 3.75.")])
    await scene.connect()
    await scene.worker.start("compare laptops")
    with pytest.raises(ToolError, match="Nothing was changed"):
        await scene.desk.start(scene.ctx("what is the dollar rate"), "both", "The dollar rate", "ask")
    await scene.answered(await scene.ended("what is the dollar rate"), "Instead of it, or after it?")
    assert scene.worker.snapshot().state == "working" and scene.desk.jobs.next_up is None
    assert "choose_job" in scene.board("After it.")
    await scene.desk.choose(scene.ctx("After it."), "after")
    await scene.ended("After it.")
    waits = scene.desk.jobs.next_up
    assert as_said(waits) == "what is the dollar rate" and "The dollar rate)" in waits
    with pytest.raises(ToolError, match="already waits"):
        await scene.desk.start(scene.ctx("and the weather after"), "caller", "", "after")
    await scene.worker.stop()
    await settle()
    assert scene.worker.snapshot().goal == waits and scene.desk.jobs.next_up is None


@in_a_loop
async def test_a_job_that_waited_and_could_not_begin_is_told():
    scene = Scene([Step("a", 2), Finish("Found.")])
    await scene.connect()
    await scene.worker.start("compare laptops")
    scene.desk.jobs.next_up = "the dollar rate"

    async def no_queue(request):
        raise RefusedError("the task queue is not reachable")

    scene.worker.start = no_queue
    await scene.clock.advance(5)
    _, note = scene.live.rung[-1]
    assert 'The job that waited, "the dollar rate", did not begin: the task queue is not reachable' in note


# ---------------------------------------------------------------- the talker as declared

def test_the_prompt_is_short_and_every_answer_is_a_tool():
    assert len(PROMPT.split()) < 400
    agent = talker(Desks(lambda conv, owner: None))
    tools = {tool.name: tool for tool in agent.tools if isinstance(tool, Tool)}
    assert tools.pop("task_status").read_only and tools.pop("just_talk").on_interrupt == "cancel"
    assert {tool.on_interrupt for tool in tools.values()} == {"finish"}   # each one writes
    assert statements("Sure, looking now. Which colour do you want?") == "Sure, looking now."


def test_a_job_that_is_over_with_no_result_says_only_how_it_ended():
    assert status(Snapshot(state="stopped", goal="a lamp")) == '"a lamp": cancelled by the person.'


# ---------------------------------------------------------------- whole calls

FIND = "find me a desk lamp"
START = {FIND: ("start_task", {"message": FIND})}
RESULT = "The best is the Oslo lamp, 149 riyals at Jarir."
OPENING = Step("Opening the shops", 4)
SEND = NeedsYes("send the form to the clinic", text_ar="إرسال النموذج")


@in_a_loop
async def test_a_job_is_started_its_question_told_once_and_answered_and_its_result_told_once():
    ask = Ask("Which city are you in?")
    orders = {**START, "Jeddah": ("answer_question", {"message": "Jeddah"})}
    async with DeskCall([OPENING, ask, Step("Looking", 2), Finish(RESULT)], orders=orders) as call:
        await call.user(FIND)
        await call.advance(12)
        assert call.told(ask.text) == 1 and call.state == "waiting" and call.told(DONE) == 1
        await call.user("Jeddah")
        await call.advance(90)
        assert call.state == "done" and call.player_heard("The person answered: Jeddah")
        assert call.told(ask.text) == 1 and call.told(RESULT) == 1 and call.violations == ()


@in_a_loop
async def test_a_change_goes_in_the_middle_of_a_long_job():
    change = "only black ones"
    moves = [Step("Opening the shops", 16), Step("Comparing the black ones", 4), Finish(RESULT)]
    orders = {**START, change: ("change_task", {"message": "Only black lamps"})}
    async with DeskCall(moves, orders=orders) as call:
        await call.user(FIND)
        await call.advance(14)
        assert call.told(PROGRESS) == 1
        await call.user(change)
        await call.advance(30)
        assert call.job.goal == f"{FIND}. {change}\n(The voice assistant understood: Only black lamps)"
        assert (call.told(DONE), call.told(RESULT)) == (2, 1)


@in_a_loop
async def test_an_answer_begun_before_the_question_opened_has_the_question_asked():
    city, name = Ask("Which city are you in?"), Ask("Which name shall I give?")
    late = "well I am in the city of Jeddah"
    orders = {**START, late: ("answer_question", {"message": "Jeddah"}),
              "Sara": ("answer_question", {"message": "Sara"})}
    async with DeskCall([OPENING, city, name, Finish(RESULT)], orders=orders) as call:
        await call.user(FIND)
        await call.advance(12)
        speaking = asyncio.ensure_future(call.user(late))
        await asyncio.sleep(0)
        await call.worker.answer(1, "Jeddah")
        await speaking
        await call.advance(12)
        assert call.state == "waiting" and call.told(name.text) == 1
        await call.user("Sara")
        await call.advance(20)
        assert call.player_heard("The person answered: Sara") and call.told(RESULT) == 1


@pytest.mark.parametrize(("which", "goal", "waits"), [
    ("after it", FIND, "what is the weather"), ("instead of it", "what is the weather", None), ("neither", FIND, None)])
@in_a_loop
async def test_the_choice_about_a_new_job_carries_what_was_asked(which, goal, waits):
    orders = {**START, "what is the weather": ("start_task", {"message": "what is the weather"}),
              "that one": ("choose_job", {"which": which})}
    async with DeskCall([Step("Opening the shop", 60)], orders=orders) as call:
        await call.user(FIND)
        await call.user("what is the weather")
        assert call.job.goal == FIND and call.desk.jobs.next_up is None
        await call.user("that one")
        await call.advance(1)
        assert (call.job.goal, call.desk.jobs.next_up) == (goal, waits)


@in_a_loop
async def test_stop_pauses_and_carry_on_goes_on():
    orders = {**START, "stop": ("pause_task", {}), "carry on": ("resume_task", {})}
    async with DeskCall([Step("Opening the shops", 9), Finish(RESULT)], orders=orders) as call:
        await call.user(FIND)
        await call.advance(6)
        await call.user("stop")
        await call.advance(20)
        assert call.state == "paused" and call.told(CHOICE) == 1
        await call.user("carry on")
        await call.advance(20)
        assert call.state == "done" and call.told(RESULT) == 1


@in_a_loop
async def test_one_spoken_yes_approves_the_step_the_talker_brought_up_itself():
    sent = "The clinic has the form."
    async with DeskCall([OPENING, SEND, Finish(sent)], orders=START) as call:
        await call.user(FIND)
        await call.advance(15)
        assert call.told(SEND.text) == 1 and call.state == "waiting"
        yes = await call.user("Yes, go ahead.")
        await call.advance(30)
        yes.expect.action_completed("approve_step")
        assert call.told(SEND.text) == 1 and call.told(sent) == 1 and call.violations == ()


@in_a_loop
async def test_the_button_approves_the_step_and_a_late_yes_does_nothing():
    sent = "The clinic has the form."
    async with DeskCall([OPENING, SEND, Finish(sent)], orders=START) as call:
        await call.user(FIND)
        await call.advance(15)
        await call.worker.approve(1)
        await call.advance(30)
        assert call.told(SEND.text) == 1 and call.told(sent) == 1
        late = await call.user("Yes, go ahead.")
        late.expect.no_action()


@in_a_loop
async def test_a_spoken_yes_never_spends_money():
    orders = {**START, "yes buy it": ("approve_step", {})}
    async with DeskCall([NeedsYes("order the lamp", pays=True), Finish("The lamp is ordered.")], orders=orders) as call:
        await call.user(FIND)
        await call.advance(15)
        turn = await call.user("yes buy it")
        await call.advance(10)
        turn.expect.no_read_back()
        assert call.state == "waiting"
        await call.worker.approve(1)
        await call.advance(20)
        assert call.told("The lamp is ordered.") == 1 and not any(line in call.said for line in notices())


@in_a_loop
async def test_a_result_cut_at_its_start_is_told_again_and_then_never():
    async with DeskCall([OPENING, Finish(RESULT)], orders=START) as call:
        await call.user(FIND)
        await call.until_saying(RESULT)
        await call.advance(1)
        await call.stop()   # the page's Stop, before the lamp was named
        await call.advance(30)
        assert call.told("is done.") == 2 and call.told(RESULT) == 1
        await call.advance(90)
        assert call.told(RESULT) == 1


@in_a_loop
async def test_words_typed_over_a_reply_stop_it_and_are_answered_in_the_same_conversation():
    typed = "my email is sara@example.com"
    orders = {**START, typed: ("change_task", {"message": typed})}
    says = {"how is it going": ("It looks at four shops now. " * 4).strip()}
    async with DeskCall([Step("Opening", 30), Finish(RESULT)], orders=orders, says=says) as call:
        await call.user(FIND)
        await call.advance(4)
        await call.user("how is it going")
        await call.advance(2)
        assert call.desk.typed(typed)
        await call.advance(8)
        assert call.job.goal == f"{FIND}. {typed}" and call.told("It looks at four shops now.") < 4
        assert [(who, text) for _, who, text in call.desks.kept if text == typed] == [("typed", typed)]
