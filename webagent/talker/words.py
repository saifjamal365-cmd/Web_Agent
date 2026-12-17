"""How the person's words reach the worker, in three ways behind one switch: speech-to-text is not perfect, so the
talker may word a request better than it was heard; and a talker may add what nobody said. And `only_stop`, whether
they are nothing but a stop.

- `caller`: the words as heard. The tools take no text.
- `talker`: the talker's own wording alone.
- `both` (what is served): the words as heard, then the talker's reading on a line of its own, when it differs. The
  mark before it is the one the web agent and the page know (runner.py's HEARD, the page's spokenOnly).

`with_links` puts the links the person gave earlier with them: a voice cannot say a link, and a model drops one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Final, Literal

from t2_agentic_voice import Phrases
from t2_agentic_voice.languages import whole_command

from webagent.talker.numbers import spoken

Words = Literal["caller", "talker", "both"]
DEFAULT: Final[Words] = "both"
READING: Final = "\n(The voice assistant understood: "
_GIVEN: Final = "Links the person gave:"
_GIVEN_LINE = re.compile(rf"\s*{_GIVEN}(?:\s+(?:https?://|www\.)\S+)*")
_COMMANDS: Final = tuple(Phrases.defaults().words(code) for code in ("ar", "en"))


def plain(text: str) -> str:
    """`text` as its letters and digits alone, to tell whether two are the same words."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def carried(words: Words, heard: str, message: str) -> str:
    """What the worker is sent of a turn heard as `heard` that the talker worded as `message`."""
    heard, message = heard.strip(), message.strip()
    if words == "caller" or not message:
        return heard
    if words == "talker" or not heard:
        return message
    if plain(heard) == plain(message) or _another_number(heard, message):
        return heard
    return f"{heard}{READING}{message})"


def _another_number(heard: str, message: str) -> bool:
    """Whether the talker's reading holds a number the person did not say (live 17 Dec: "عيار واحد وعشرين" was read as
    22, and the web agent went by the reading). The digits of a phone number may be said one by one."""
    said = spoken(heard)
    if not set(said) - {"1"}:   # "after it", "try that again": the number is of something said before
        return False
    together = "".join(said)
    return any(number not in said and (len(number) < 3 or number not in together)
               for number in spoken(message) if number != "1")   # "one" counts nothing in "the cheaper one"


def with_more(text: str, heard: str, also: str) -> str:
    """The `text` of a new job that waited for their choice, and what they added to it as they chose, heard as `heard`
    and worded by the talker as `also`."""
    said, mark, reading = text.partition(READING)
    if mark and not _another_number(heard, also):
        reading = f"{reading[:-1]}. Also: {also.strip()})"
    return f"{said}\n{heard.strip()}{mark}{reading}"


def with_links(text: str, links: Iterable[str]) -> str:
    """`text` as it is sent, with `links` on a line of their own, before the talker's reading: the reading's mark is
    known by being the last thing there."""
    given = " ".join(links)
    if not given:
        return text
    said, mark, reading = text.partition(READING)
    return f"{said}\n{_GIVEN} {given}{mark}{reading}"


def as_said(text: str) -> str:
    """What the person themselves said of a `text` that was sent: what code added to it left out."""
    return _GIVEN_LINE.sub("", text.partition(READING)[0])


def only_stop(heard: str) -> bool:
    """Whether `heard` asks to stop or wait and for nothing more, in either language, as the
    library reads a whole turn."""
    return any(whole_command(heard, words=words) == "stop" for words in _COMMANDS)
