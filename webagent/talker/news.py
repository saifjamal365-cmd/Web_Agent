"""What the person has not been told yet (`News`): a question, a step that waits for their yes, an
end, an order that could not be carried out, a job the desk paused on their "stop". An item leaves
the list when a reply that had it on its board was really heard, or when it no longer holds (a
question answered by a button), never because a reply was written. What is told once is not told
again."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

Kind = Literal["question", "step", "end", "refused", "paused"]
# After this many turns of our own that did not get an item told, it waits for the person's turn.
MOST_TRIES = 3


@dataclass
class Item:
    """One piece of news, by its `key`: its line on the board; the number of the question or step
    it is about (`ref`); and how often a turn of ours failed to tell it."""

    key: int
    kind: Kind
    text: str
    ref: int | None = None
    tries: int = 0

    @property
    def urgent(self) -> bool:
        """Whether the worker waits on it."""
        return self.kind in ("question", "step", "paused")


class News:
    """The untold items, oldest first (the module's docstring)."""

    def __init__(self) -> None:
        self._items: dict[int, Item] = {}
        self._count = 0

    def add(self, kind: Kind, text: str, *, ref: int | None = None) -> Item:
        """A new item, to be told."""
        self._count += 1
        item = self._items[self._count] = Item(key=self._count, kind=kind, text=text, ref=ref)
        return item

    def untold(self) -> tuple[Item, ...]:
        """What is still to be told."""
        return tuple(self._items.values())

    def told(self, keys: Iterable[int]) -> None:
        """The person heard a reply that had the items of `keys` on its board."""
        for key in keys:
            self._items.pop(key, None)

    def tried(self, keys: Iterable[int]) -> None:
        """A turn of ours had the items of `keys` on its board, and they were not heard."""
        for key in keys:
            if key in self._items:
                self._items[key].tries += 1

    def closed(self, ref: int) -> None:
        """The question or step `ref` is settled: there is nothing to tell of it."""
        self._items = {key: each for key, each in self._items.items() if each.ref != ref}

    def over(self, kind: Kind) -> None:
        """What the items of `kind` say no longer holds."""
        self._items = {key: each for key, each in self._items.items() if each.kind != kind}

    def worth_a_turn(self) -> tuple[Item, ...]:
        """The items the talker may still speak up for by itself."""
        return tuple(each for each in self._items.values() if each.tries < MOST_TRIES)
