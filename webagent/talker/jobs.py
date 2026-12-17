"""The one job under way and the one that may wait for it (`Jobs`), between the desk and the
worker, which knows one job alone: a new job beside another, the one that waits begun when that
one ends, and either of them, or both, cancelled."""

from __future__ import annotations

from typing import Literal

from webagent.talker.shapes import RefusedError, Snapshot, Worker

# What start_task does beside a job already under way.
type Beside = Literal["ask", "replace", "after"]
# Which job stop_task is for: the one under way, the one that waits for it, or both.
type Which = Literal["current", "next", "both"]


class Jobs:
    """The module's docstring; `next_up` is the request that waits, None for none, and `sent` is everything the desk
    sent of the job it began last, "" while it began none."""

    def __init__(self, worker: Worker) -> None:
        self._worker = worker
        self.next_up: str | None = None
        self.sent = ""

    @property
    def under_way(self) -> Snapshot | None:
        """The job under way, None when none is."""
        job = self._worker.snapshot()
        return None if job is None or job.over else job

    async def begin(self, request: str, beside: Beside) -> None:
        """Start `request`, or have it wait or take the place of the job under way."""
        if self.under_way is None:
            await self._start(request)
        elif beside == "ask":
            raise RefusedError("another job had begun meanwhile")
        elif beside == "after":
            if self.next_up is not None:
                raise RefusedError("another job already waits for the one under way")
            self.next_up = request
        else:
            waits, self.next_up = self.next_up, None  # still the one after the new one
            try:
                await self._worker.stop()
            except RefusedError:   # it ended by itself this very moment
                if self.under_way is not None:
                    raise
            await self._start(request)
            self.next_up = waits

    async def begin_next(self) -> None:
        """The job ended: the one that waits begins."""
        request, self.next_up = self.next_up, None
        if request is not None:
            try:
                await self._start(request)
            except RefusedError:
                if self.under_way is None:  # else another began meanwhile: the person's newer word
                    raise

    async def change(self, text: str) -> None:
        """A change to the job under way."""
        await self._worker.change(text)
        self.sent += f"\n{text}"

    async def _start(self, request: str) -> None:
        await self._worker.start(request)
        self.sent = request

    async def drop_next(self, request: str | None = None) -> None:
        """The job that waits is not wanted; with `request`, only while it is still that one."""
        if self.next_up is None or request not in (None, self.next_up):
            raise RefusedError("no job waits any more: it has begun")
        self.next_up = None

    async def stop_both(self) -> None:
        """Cancel the job under way, and the one that waits never begins."""
        self.next_up = None
        await self._worker.stop()
