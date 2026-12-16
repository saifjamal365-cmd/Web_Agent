"""The lines of the conversation the desk keeps (`Chat`), for the board, and every link the person gave."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

# The least of a reply that must have played for its news to count as told.
HEARD: Final = 0.5
_LINK = re.compile(r"(?:https?://|www\.)\S+")
_LINES = 60


def links_in(text: str) -> list[str]:
    """The links in `text`, without the full stop or comma a sentence puts after one."""
    return [link.rstrip(".,;:!?)،؛؟") for link in _LINK.findall(text)]


@dataclass(frozen=True)
class Line:
    """One line of the conversation: who said it, and whether it was spoken or typed."""

    who: Literal["person", "talker"]
    how: Literal["spoken", "typed"]
    text: str


class Chat:
    """The conversation's lines, oldest first."""

    def __init__(self) -> None:
        self.lines: deque[Line] = deque(maxlen=_LINES)
        self._links: dict[str, None] = {}  # kept however long the conversation gets

    def said(
        self, who: Literal["person", "talker"], how: Literal["spoken", "typed"], text: str
    ) -> None:
        """Keep a line, unless it says nothing."""
        if text.strip():
            self.lines.append(Line(who, how, text.strip()))
            if who == "person":
                self._links.update(dict.fromkeys(links_in(text)))

    def links(self) -> list[str]:
        """Every link the person gave, once each."""
        return list(self._links)

    def given(self) -> Sequence[str]:
        """What the person already gave, for the board: their links, then what they typed last."""
        typed = [line.text for line in self.lines if line.how == "typed" and len(line.text) <= 80]
        return list(dict.fromkeys([*self.links(), *typed[-3:]]))
