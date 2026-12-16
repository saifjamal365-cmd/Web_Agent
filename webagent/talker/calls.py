"""The live calls of this process (`Calls`): the voice library's one runtime with the one talker in front of everybody's
web agent, the join tokens the page starts a call with, and the desks (desks.py).

Off with WA_VOICE_CALL=0, without a Groq key, or where the library is not installed: so nothing of it is imported
before a `Calls` is made."""
from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING, Any

from webagent import auth
from webagent.config import settings
from webagent.talker import settings as voice_settings

if TYPE_CHECKING:
    from fastapi import APIRouter
    from t2_agentic_voice import VoiceSettings

    from webagent.talker.desks import ChatWorker, MakeWorker


def wanted() -> bool:
    """Calls are on unless WA_VOICE_CALL=0, and only with a Groq key."""
    return os.environ.get("WA_VOICE_CALL", "1") != "0" and bool(settings.groq_api_key)


def available() -> bool:
    if not wanted():
        return False
    try:
        import t2_agentic_voice  # noqa: F401
        return True
    except ImportError:
        return False


def caller_now() -> str:
    """Who asks: the signed-in account, or the one shared caller when accounts are off."""
    from webagent.talker.desks import LOCAL
    return auth.user_id() or LOCAL


def _web_agent(conversation_id: str, owner: str | None) -> ChatWorker:
    from webagent.talker.worker import WebAgentWorker
    return WebAgentWorker(conversation_id, owner)


class Calls:
    """The module's docstring. Making one is cheap; `running` starts it. `voice` and `make_worker` are a test's."""

    def __init__(self, voice: VoiceSettings | None = None, make_worker: MakeWorker = _web_agent) -> None:
        from t2_agentic_voice import VoiceRuntime
        from t2_agentic_voice.identity import SignedJoinTokens

        from webagent.talker.agent import notices, talker
        from webagent.talker.desk import OBSERVED
        from webagent.talker.desks import Desks

        self.settings = voice or voice_settings.load()
        self._tokens = SignedJoinTokens.from_settings(self.settings.join)
        self.desks = Desks(make_worker, notices=notices())
        self.runtime = VoiceRuntime(talker(self.desks), settings=self.settings, identity=self._tokens)
        self.desks.live = self.runtime.live_call
        for kind in OBSERVED:
            self.runtime.on(kind)(self.desks.observed)

    def router(self) -> APIRouter:
        """The library's own routes and its page client. Started by `running`, not by FastAPI, so that a voice that
        cannot start never stops the API."""
        router = self.runtime.router()
        router.lifespan_context = lambda _app: nullcontext()
        return router

    @asynccontextmanager
    async def running(self, app: object) -> AsyncIterator[None]:
        """The voice, up and looking at the jobs of its calls (the start takes a few seconds)."""
        try:
            async with self.runtime.lifespan(app):
                looking = asyncio.create_task(self.desks.run())
                try:
                    yield
                finally:
                    looking.cancel()
                    await asyncio.gather(looking, return_exceptions=True)
        finally:
            await self.desks.aclose()

    def mint_token(self, conversation_id: str, language: str | None = None) -> str:
        """A join token (one use, 60 s) for the person who asks, for a call in this chat of theirs."""
        from t2_agentic_voice import Caller, Consent

        locale = {"ar": "ar-SA", "en": "en"}.get((language or "")[:2])
        caller = Caller(subject=caller_now(), display_name=(auth.current() or {}).get("name") or None, locale=locale,
                        attributes={"conv": conversation_id})
        return self._tokens.mint(caller, consent=Consent(version=None, record_audio=False))

    def describe(self) -> dict[str, Any]:
        """What hears, thinks and speaks (for /api/health)."""
        return voice_settings.describe(self.settings)
