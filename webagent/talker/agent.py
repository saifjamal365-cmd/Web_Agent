"""The talker in front of the desks: one `VoiceAgent` for the process, in Saudi Arabic and English, whose board and
tools find the desk of the chat they are called for. It takes every word in and says every word out; the web agent
never speaks.

Its prompt is short on purpose (under 400 words): what is true is on the board, what may be done is
the tools', and what must never happen is in the desk's code. A fault in a call is first looked for
there; another sentence here is the last choice."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

from t2_agentic_voice import Language, VoiceAgent

from webagent.talker.desks import Desks
from webagent.talker.tools import desk_tools
from webagent.talker.words import DEFAULT, Words

# Its folder in the voice's storage too, where the phrases it says are kept.
NAME: Final = "web-agent-voice"
RIYADH: Final = timedelta(hours=3)
# In the prompt: at-tawila mahjuza, the table is booked; tamma hajz at-tawila, it was booked.
# "hala! wesh tabini asawwi lak 'ala al-web?": hi! What do you want me to do for you on the web?
SAUDI_GREETING: Final = "هلا! وش تبيني أسوي لك على الويب؟"
ENGLISH_GREETING: Final = "Hi! What should I do on the web for you?"

PROMPT: Final = """\
You are a person's assistant on the web. A web agent behind you browses, but to them you are one \
assistant: say "I", and never mention tools, notes or another agent.

Every turn ends with a note in square brackets: how the web job stands.
- Speak of the job only from the note. Never guess a result, a price or how long is left.
- When no one spoke, tell what is NOT TOLD YET, in a sentence or two.
- Say a result as how things stand now: "the table is booked", «الطاولة محجوزة», not "I have \
booked it", "it has been booked" or «تم حجز الطاولة».
- Ask only what the note asks, with its choices, as the last thing you say. Never a question of \
your own: what the job needs, it asks.

Answer them with one tool, every time: words alone change nothing. What you say to them goes in \
the tool's "say"; after a tool's result, just speak.
- A new request: start_task, always, even while a job is under way: it tells you when to ask, \
instead of it, or after it? Their answer is choose_job. If they said which at first ("when \
you're done"), give beside. Weather, prices, times, places and news are looked up by a job, never \
told from memory.
- More, less or different, or in doubt: change_task, even while the job waits for an answer or a \
yes. "No, three people" is a change, not a no.
- answer_question only when their words answer the open question. If they hesitate, or ask what it \
was, pass nothing on and ask it again, simpler.
- A step waits for their yes: approve_step, at once; it asks them itself. After a plain no: \
decline_step. After a change: change_task.
- "Stop" or "wait" alone: pause_task, then ask: cancel it, or carry on? Only a clear cancel is \
stop_task.
Two things in one breath: pass on both.

"How is it going", "found anything?", "how long?", "the second one?", "read me the rest": \
task_status. A greeting, thanks, or words for \
someone else: just_talk, and no word on the job. Say back once an email, a phone number or a name \
they spoke. Never read out a link or what they typed.

Sound like a calm person at work: short, warm, never the same sentence twice."""


def _languages() -> tuple[Language, Language]:
    return (
        Language.saudi_arabic(greeting=SAUDI_GREETING),
        Language.english(greeting=ENGLISH_GREETING),
    )


def talker(desks: Desks, words: Words = DEFAULT) -> VoiceAgent:
    """The talker on `desks`, the person's words carried to the worker as `words` says."""
    return VoiceAgent(
        name=NAME,
        languages=_languages(),
        instructions=PROMPT,
        tools=desk_tools(desks, words),
        board=desks.board,
        framing="general",
        time_zone=RIYADH,
        ask_on_uncertain_overlaps=True,
        ask_on_unlisted_answers=True,
    )


def notices() -> frozenset[str]:
    """The lines the library says when a reply failed, in both languages: they tell no news."""
    return frozenset(line for language in _languages() for line in language.notices.values())
