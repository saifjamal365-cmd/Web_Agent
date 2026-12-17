"""What the desk and a worker say to each other: the worker's numbered events, the job as it stands
(`Snapshot`), and the commands it takes (`Worker`). A real web agent takes the pretend one's place
by meeting `Worker`; nothing here knows of a voice.

A question and a step that waits for a yes are both something `Open`, numbered in one count that
never starts again, so an answer or an approval names the one it is for, and a late one is refused
(`RefusedError`) rather than taken for the next."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

# How a job stands: at work, waiting for the person, paused by them, or over in one of three ways.
JobState = Literal["working", "waiting", "paused", "done", "stopped", "failed"]
OVER: frozenset[JobState] = frozenset({"done", "stopped", "failed"})
EventKind = Literal[
    "started",
    "step",
    "question",
    "approval",
    "closed",
    "changed",
    "paused",
    "resumed",
    "done",
    "stopped",
    "failed",
]


class Clock(Protocol):
    """The time the worker and the desk run on: the machine's, or a test's."""

    def now(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


class MachineClock:
    """The machine's own time."""

    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class RefusedError(Exception):
    """The worker did not take a command; `reason` says why, in words the talker can pass on."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Open(_Frozen):
    """What the worker waits for, by its `number`: the answer to a `question`, with its `options`
    when there are some; or a yes to a `step`, said as what it does ("send the form to the
    clinic"), in Arabic too (`text_ar`), and whether it `pays`, orders or books."""

    number: int
    kind: Literal["question", "step"]
    text: str
    text_ar: str = ""
    options: tuple[str, ...] = ()
    pays: bool = False


class WorkerEvent(_Frozen):
    """One thing that happened in the worker, by its `number`: its `text` (the step begun, the
    question, the result), and for what opened or closed, the number of it (`ref`)."""

    number: int
    kind: EventKind
    text: str = ""
    ref: int | None = None


class Snapshot(_Frozen):
    """The job as it stands: its state and goal, the steps done and the one under way, what it
    waits for, its result once done, what it noted on the way to it (`notes`), and the seconds since it began (to its end, once over)."""

    state: JobState
    goal: str
    steps: tuple[str, ...] = ()
    current: str = ""
    open: Open | None = None
    result: str = ""
    notes: tuple[str, ...] = ()
    seconds: float = Field(default=0.0, ge=0)

    @property
    def over(self) -> bool:
        """Whether the job has ended, however it did."""
        return self.state in OVER


# What is called with each event, at once; it must not wait.
type Listener = Callable[[WorkerEvent], None]


class Worker(Protocol):
    """A worker of one job at a time. Each command returns once it is taken, long before it is
    done, or raises `RefusedError`."""

    @property
    def events(self) -> Sequence[WorkerEvent]: ...

    @property
    def task_id(self) -> str | None: ...

    def snapshot(self) -> Snapshot | None: ...

    def listen(self, listener: Listener) -> None: ...

    async def start(self, request: str) -> None: ...

    async def change(self, text: str) -> None: ...

    async def answer(self, question_id: int, text: str) -> None: ...

    async def approve(self, step_id: int) -> None: ...

    async def decline(self, step_id: int) -> None: ...

    async def pause(self) -> None: ...

    async def resume(self) -> None: ...

    async def stop(self) -> None: ...

    async def aclose(self) -> None: ...
