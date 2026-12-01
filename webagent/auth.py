"""User accounts (WA_ACCOUNTS=1): sign up, sign in, and who is asking.

- Passwords are kept only as a salted PBKDF2-SHA256 hash (standard library, no new package).
- Signing in sets an http-only cookie with a random token; the database keeps only its SHA-256, so a copy of
  the database cannot be used to sign in.
- Every /api route except sign-in and health needs a signed-in person (AuthMiddleware). The person is kept in a
  context variable for the request, so routes ask `auth.user_id()`.
- With accounts off (a PC, one person) nothing changes: no sign-in, `user_id()` is None and nothing is filtered.
"""
from __future__ import annotations

import base64
import contextvars
import hashlib
import hmac
import secrets
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

from webagent.config import settings
from webagent.store import db

COOKIE = "wa_session"
ITERATIONS = 240_000
_current: contextvars.ContextVar[dict | None] = contextvars.ContextVar("wa_user", default=None)

# Routes that work without signing in.
OPEN_PATHS = ("/api/auth/", "/api/health")


def enabled() -> bool:
    return settings.accounts


def email_allowed(email: str | None) -> bool:
    """May this email have an account? Its domain is in WA_SIGNUP_DOMAINS (or a subdomain of one), or the address
    is in WA_SIGNUP_EMAILS. "*" in the domains lets anyone in."""
    email = (email or "").strip().lower()
    _, at, domain = email.rpartition("@")
    if not at or not domain:
        return False
    if email in settings.signup_emails or "*" in settings.signup_domains:
        return True
    return any(domain == d or domain.endswith("." + d) for d in settings.signup_domains)


def who_may_sign_up() -> str:
    """For the sign-up page (the single allowed addresses are never shown)."""
    if "*" in settings.signup_domains:
        return ""
    return " or ".join("@" + d for d in settings.signup_domains)


# ---------------------------------------------------------------- passwords and tokens

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    return "pbkdf2_sha256${}${}${}".format(ITERATIONS, base64.b64encode(salt).decode(), base64.b64encode(digest).decode())


def check_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        got = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), base64.b64decode(salt), int(iters))
        return hmac.compare_digest(got, base64.b64decode(digest))
    except (ValueError, TypeError):
        return False


# Spend the same time on an unknown email as on a wrong password (no hint which emails have accounts).
_DUMMY = hash_password(secrets.token_hex(8))


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def start_session(user_id: str) -> tuple[str, int]:
    """A new random token for the cookie, and its lifetime in seconds."""
    token = secrets.token_urlsafe(32)
    days = max(1, settings.session_days)
    db.add_auth_session(token_hash(token), user_id, datetime.now(timezone.utc) + timedelta(days=days))
    return token, days * 86400


def user_for_token(token: str | None) -> dict | None:
    if not token or len(token) > 200:
        return None
    return db.user_for_session(token_hash(token))


# ---------------------------------------------------------------- too many wrong passwords

_FAILS: dict[str, deque] = defaultdict(deque)
FAIL_WINDOW, FAIL_MAX = 15 * 60, 8


def too_many_fails(key: str) -> bool:
    q, now = _FAILS[key], time.time()
    while q and now - q[0] > FAIL_WINDOW:
        q.popleft()
    return len(q) >= FAIL_MAX


def note_fail(key: str) -> None:
    _FAILS[key].append(time.time())


def clear_fails(key: str) -> None:
    _FAILS.pop(key, None)


# ---------------------------------------------------------------- the person asking

def current() -> dict | None:
    return _current.get()


def user_id() -> str | None:
    """The signed-in account's id, or None when accounts are off."""
    u = _current.get()
    return u["id"] if u else None


def owner_filter():
    """For db.list_tasks / list_watches: this account only, or everyone when accounts are off."""
    return user_id() if enabled() else db.ANYONE


def can_see(owner: str | None) -> bool:
    """May the person asking see something that belongs to `owner`?"""
    return not enabled() or (owner is not None and owner == user_id())


def _cookie(scope) -> str | None:
    for name, value in scope.get("headers") or []:
        if name == b"cookie":
            for part in value.decode("latin-1").split(";"):
                k, _, v = part.strip().partition("=")
                if k == COOKIE:
                    return v
    return None


class AuthMiddleware:
    """Pure ASGI middleware: finds the signed-in person and refuses /api calls without one (accounts on)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not enabled():
            return await self.app(scope, receive, send)
        from anyio import to_thread

        user = None
        token = _cookie(scope)
        if token:
            user = await to_thread.run_sync(user_for_token, token)
            if user and not email_allowed(user.get("email")):   # the rule was made stricter after signing in
                user = None
        path = scope.get("path") or ""
        if path.startswith("/api/") and not path.startswith(OPEN_PATHS) and user is None:
            body = b'{"detail":"Please sign in."}'
            await send({"type": "http.response.start", "status": 401,
                        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})
            return
        tok = _current.set(user)
        try:
            await self.app(scope, receive, send)
        finally:
            _current.reset(tok)
