"""Database: tasks, steps, interactions (approvals and questions) and learned skills.

Works on SQLite (local) and PostgreSQL (production). On PostgreSQL with the pgvector
extension the skill embeddings use a real `vector` column; elsewhere they are JSON.
"""
from __future__ import annotations

import json
import math
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from sqlalchemy import (JSON, Boolean, DateTime, ForeignKey, Integer, String, Text, create_engine, event, func,
                        select, text, update)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from webagent.config import settings

EMBED_DIM = 256
ACTIVE = ("queued", "running", "paused", "waiting_approval", "waiting_user")
FINAL = ("done", "partial", "failed", "cancelled")   # partial: some of it was found (outcome.py)


def now() -> datetime:
    return datetime.now(timezone.utc)


def _vector_type():
    if settings.is_postgres:
        try:
            from pgvector.sqlalchemy import Vector

            return Vector(EMBED_DIM)
        except ImportError:  # pragma: no cover
            pass
    return JSON


class Base(DeclarativeBase):
    pass


class Task(Base):
    __tablename__ = "tasks"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: uuid.uuid4().hex[:12])
    conversation_id: Mapped[str] = mapped_column(String(36), index=True)
    request: Mapped[str] = mapped_column(Text)
    start_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    sources: Mapped[list] = mapped_column(JSON, default=list)
    plan: Mapped[list] = mapped_column(JSON, default=list)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    steps_count: Mapped[int] = mapped_column(Integer, default=0)
    tokens: Mapped[int] = mapped_column(Integer, default=0)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    # The person said "stop" while it ran: the agent waits before its next step (browser kept) until resume.
    pause_requested: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=False)
    current_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    watch_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    # Who asked: "user" (dashboard, API), "eval" (scripts/eval*.py), "watch" (a scheduled repeat). Decides the MLflow
    # experiment the trace goes to, so test runs do not mix with real use.
    source: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # The account that asked (accounts on). None: made before accounts, or accounts are off (one person).
    user_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    # The person controls the browser themselves (to sign in): None, "requested" (the agent stops at its next
    # step), "active" (the worker plays their clicks and keys; the agent is stopped).
    takeover: Mapped[str | None] = mapped_column(String(12), nullable=True)
    # The live browser's size the person picked ("900p", see browser.session.DISPLAY_SIZES). None: the default.
    display: Mapped[str | None] = mapped_column(String(12), nullable=True)
    # What the task had done when it ended or stopped (its plan, notes, the person's answers and words, its last
    # page), so the next message in the chat goes on from there (user 16 Dec: a new message dropped the whole plan).
    handover: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Step(Base):
    __tablename__ = "steps"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), index=True)
    n: Mapped[int] = mapped_column(Integer)
    node: Mapped[str] = mapped_column(String(20))
    tool: Mapped[str | None] = mapped_column(String(40), nullable=True)
    args: Mapped[dict] = mapped_column(JSON, default=dict)
    why: Mapped[str | None] = mapped_column(Text, nullable=True)
    result: Mapped[str | None] = mapped_column(Text, nullable=True)
    ok: Mapped[bool] = mapped_column(Boolean, default=True)
    url: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Interaction(Base):
    """A question to the person: approve a risky action, or answer the agent."""
    __tablename__ = "interactions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20))  # approval | question
    message: Mapped[str] = mapped_column(Text)
    action: Mapped[dict] = mapped_column(JSON, default=dict)
    answer: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # True: no worker holds the task while it waits; the answer must start it again (see runner.PARKED).
    parked: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=False)


class Instruction(Base):
    """Something the person said while the task ran ("go back to the previous tab"). The agent reads it before
    its next step and it comes before the plan."""
    __tablename__ = "instructions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), index=True)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    taken_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CallLine(Base):
    """One thing said on the live voice call while it worked on a task: the person's words, spoken or typed, or the
    voice's reply. The chat shows them, so the chat and the call are one conversation."""
    __tablename__ = "call_lines"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), index=True)
    who: Mapped[str] = mapped_column(String(10))   # caller | typed | voice
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Skill(Base):
    """Something the agent learned about a website ("search box is at the top, results show price under title")."""
    __tablename__ = "skills"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    domain: Mapped[str] = mapped_column(String(200), index=True)
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[Any] = mapped_column(_vector_type(), nullable=True)
    uses: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class Watch(Base):
    """A task that runs again on a schedule (monitoring), and notices when its answer changes."""
    __tablename__ = "watches"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: uuid.uuid4().hex[:10])
    conversation_id: Mapped[str] = mapped_column(String(36), index=True)
    request: Mapped[str] = mapped_column(Text)
    every_minutes: Mapped[int] = mapped_column(Integer)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    runs: Mapped[int] = mapped_column(Integer, default=0)
    last_task_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    last_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    changed: Mapped[bool] = mapped_column(Boolean, default=False)
    changed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    next_run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    user_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Chat(Base):
    """A chat's own settings: a name the person gave it and whether it is pinned. Its messages are the tasks (and
    watches) with this conversation id. A chat without a row here still exists; it is named after its first task."""
    __tablename__ = "chats"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)   # = the conversation id
    title: Mapped[str | None] = mapped_column(String(200), nullable=True)
    pinned: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=False)
    user_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class User(Base):
    """An account (accounts on). The password is kept only as a salted PBKDF2 hash (webagent/auth.py)."""
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: uuid.uuid4().hex[:12])
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120), default="")
    password_hash: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class AuthSession(Base):
    """A signed-in browser. Only a SHA-256 of the cookie's random token is stored."""
    __tablename__ = "auth_sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# ---------------------------------------------------------------- engine

def _make_engine(url: str):
    if url.startswith("sqlite"):
        eng = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(eng, "connect")
        def _pragmas(conn, _):  # WAL: the API reads while the worker writes
            cur = conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        return eng
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5)


engine = _make_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
_ready = False


def init_db() -> None:
    global _ready
    if _ready:
        return
    if settings.is_postgres:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    _add_missing_columns()
    _ready = True


def _add_missing_columns() -> None:
    """Tiny migration: add columns that newer versions added to existing tables (nullable only)."""
    from sqlalchemy import inspect

    insp = inspect(engine)
    for table in Base.metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        have = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name not in have and col.nullable:
                ddl = col.type.compile(dialect=engine.dialect)
                with engine.begin() as conn:
                    conn.execute(text(f'ALTER TABLE {table.name} ADD COLUMN "{col.name}" {ddl}'))


@contextmanager
def session() -> Iterator[Session]:
    init_db()
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


# ---------------------------------------------------------------- tasks

def task_dict(t: Task) -> dict:
    return {
        "id": t.id, "conversation_id": t.conversation_id, "request": t.request, "start_url": t.start_url,
        "status": t.status, "answer": t.answer, "sources": t.sources or [], "plan": t.plan or [],
        "error": t.error, "paused": bool(t.pause_requested),
        "cancel_requested": bool(t.cancel_requested), "steps_count": t.steps_count, "tokens": t.tokens, "current_url": t.current_url,
        "watch_id": t.watch_id, "source": t.source or ("watch" if t.watch_id else "user"),
        "user_id": t.user_id, "takeover": t.takeover, "display": t.display, "handover": t.handover or None,
        "created_at": t.created_at.isoformat() if t.created_at else None,
        "updated_at": t.updated_at.isoformat() if t.updated_at else None,
        "finished_at": t.finished_at.isoformat() if t.finished_at else None,
    }


def create_task(request: str, conversation_id: str | None = None, start_url: str | None = None,
                watch_id: str | None = None, source: str | None = None, user_id: str | None = None,
                display: str | None = None) -> dict:
    with session() as s:
        t = Task(request=request, conversation_id=conversation_id or uuid.uuid4().hex[:12], start_url=start_url,
                 sources=[], plan=[], watch_id=watch_id, source=source or ("watch" if watch_id else "user"),
                 user_id=user_id, display=display)
        s.add(t)
        _touch(s, t.conversation_id, user_id)
        s.flush()
        return task_dict(t)


def _touch(s: Session, conversation_id: str, user_id: str | None) -> None:
    ch = s.get(Chat, conversation_id)
    if ch:
        ch.updated_at = now()
    else:
        s.add(Chat(id=conversation_id, user_id=user_id))


def delete_task(task_id: str) -> bool:
    """Remove one finished message (its steps, questions and instructions go with it)."""
    with session() as s:
        t = s.get(Task, task_id)
        if not t:
            return False
        for model in (Step, Interaction, Instruction, CallLine):   # also where the database does not cascade
            s.execute(model.__table__.delete().where(model.task_id == task_id))
        s.delete(t)
        return True


def get_task(task_id: str) -> dict | None:
    with session() as s:
        t = s.get(Task, task_id)
        return task_dict(t) if t else None


ANYONE = object()   # list_tasks / list_watches: do not filter by account (accounts off, or the scheduler)


def list_tasks(conversation_id: str | None = None, limit: int = 50, user_id=ANYONE) -> list[dict]:
    with session() as s:
        q = select(Task).order_by(Task.created_at.desc()).limit(limit)
        if conversation_id:
            q = q.where(Task.conversation_id == conversation_id)
        if user_id is not ANYONE:
            q = q.where(Task.user_id == user_id)
        return [task_dict(t) for t in s.scalars(q)]


def running_count(user_id: str | None, except_id: str | None = None) -> int:
    """Tasks of this account that hold a browser now (Celery mode: the WA_PER_USER limit)."""
    with session() as s:
        q = select(func.count()).select_from(Task).where(Task.status.in_(("running", "paused")))
        q = q.where(Task.user_id.is_(None) if user_id is None else Task.user_id == user_id)
        if except_id:
            q = q.where(Task.id != except_id)
        return int(s.scalar(q) or 0)


def queue_position(task_id: str) -> int | None:
    """Place in the waiting line (1 = next) from the database: queued tasks made before this one, plus one."""
    with session() as s:
        t = s.get(Task, task_id)
        if not t or t.status != "queued":
            return None
        q = select(func.count()).select_from(Task).where(Task.status == "queued", Task.created_at < t.created_at)
        return int(s.scalar(q) or 0) + 1

def conversation_owners(conversation_id: str) -> set:
    """The accounts that have tasks or watches in this chat (a chat belongs to one account)."""
    with session() as s:
        owners = set(s.scalars(select(Task.user_id).where(Task.conversation_id == conversation_id).distinct()))
        owners |= set(s.scalars(select(Watch.user_id).where(Watch.conversation_id == conversation_id).distinct()))
        return owners


def takeover_state(task_id: str) -> str | None:
    with session() as s:
        return s.scalar(select(Task.takeover).where(Task.id == task_id))


def task_display(task_id: str) -> str | None:
    """The display size the person picked for this task's browser (read often while it runs: one column only)."""
    with session() as s:
        return s.scalar(select(Task.display).where(Task.id == task_id))


def update_task(task_id: str, **fields) -> None:
    if fields.get("status") in FINAL:
        fields.setdefault("finished_at", now())
    fields["updated_at"] = now()
    with session() as s:
        s.execute(update(Task).where(Task.id == task_id).values(**fields))


def add_tokens(task_id: str, n: int) -> None:
    if n:
        with session() as s:
            s.execute(update(Task).where(Task.id == task_id).values(tokens=Task.tokens + n))


def cancel_requested(task_id: str) -> bool:
    with session() as s:
        t = s.get(Task, task_id)
        return bool(t and t.cancel_requested)


def pause_requested(task_id: str) -> bool:
    with session() as s:
        t = s.get(Task, task_id)
        return bool(t and t.pause_requested)


def add_instruction(task_id: str, text_: str) -> int:
    """The person spoke during the task. A new instruction also ends a pause: it says what to do next."""
    with session() as s:
        i = Instruction(task_id=task_id, text=text_)
        s.add(i)
        s.execute(update(Task).where(Task.id == task_id).values(pause_requested=False, updated_at=now()))
        s.flush()
        return i.id


def has_instructions(task_id: str) -> bool:
    with session() as s:
        return s.scalar(select(Instruction.id).where(Instruction.task_id == task_id,
                                                     Instruction.taken_at.is_(None)).limit(1)) is not None


def instructions(task_id: str) -> list[dict]:
    """Everything the person said while the task ran, oldest first, read by the agent (`taken`) or not."""
    with session() as s:
        q = (select(Instruction.id, Instruction.text, Instruction.taken_at).where(Instruction.task_id == task_id)
             .order_by(Instruction.id))
        return [{"id": i, "text": text_, "taken": at is not None} for i, text_, at in s.execute(q)]


def take_instructions(task_id: str) -> list[str]:
    """New instructions, oldest first; they are marked as read."""
    with session() as s:
        rows = list(s.scalars(select(Instruction).where(Instruction.task_id == task_id, Instruction.taken_at.is_(None))
                              .order_by(Instruction.id)))
        for r in rows:
            r.taken_at = now()
        return [r.text for r in rows]


# A task that stopped to wait for the person: it is part of the chat even though it has not finished.
WAITING = ("waiting_user", "waiting_approval", "paused")


def conversation_history(conversation_id: str, before_task: str, limit: int = 5) -> list[dict]:
    """Earlier tasks in the same chat, oldest first (for follow-up questions). Failed and stopped ones too:
    live 3 Dec, "send to Aymen a message" failed, then "what is the issue" had no history and searched the web.
    Tasks still waiting for the person (a question, an approval, a pause) too: live 3 Dec, Amazon showed a bot check,
    the task asked the person, and the next message "try again." asked "which website?"."""
    with session() as s:
        q = (select(Task).where(Task.conversation_id == conversation_id, Task.id != before_task,
                                Task.status.in_(FINAL + WAITING))
             .order_by(Task.created_at.desc()).limit(limit))
        rows = [task_dict(t) for t in s.scalars(q)]
    return list(reversed(rows))


def older_requests(conversation_id: str, before_task: str, skip: int = 5, limit: int = 10) -> list[dict]:
    """The chat's messages before the last `skip` ones (newest first in the database), oldest first: what was asked
    and how it ended, for a short summary of the older part of a long chat."""
    with session() as s:
        q = (select(Task.request, Task.status).where(Task.conversation_id == conversation_id, Task.id != before_task,
                                                     Task.status.in_(FINAL + WAITING))
             .order_by(Task.created_at.desc()).offset(skip).limit(limit))
        rows = [{"request": r, "status": st} for r, st in s.execute(q)]
    return list(reversed(rows))


def recover_stale_tasks() -> int:
    """Tasks left 'running' by a crashed worker are marked failed at start-up (one worker per browser)."""
    with session() as s:
        res = s.execute(update(Task).where(Task.status.in_(("running", "paused", "waiting_approval", "waiting_user")))
                        .values(status="failed", error="The worker stopped while this task was running.",
                                finished_at=now(), updated_at=now()))
        return res.rowcount or 0


# ---------------------------------------------------------------- steps

def add_step(task_id: str, node: str, tool: str | None = None, args: dict | None = None, why: str | None = None,
             result: str | None = None, ok: bool = True, url: str | None = None) -> int:
    with session() as s:
        t = s.get(Task, task_id)
        n = (t.steps_count if t else 0) + 1
        s.add(Step(task_id=task_id, n=n, node=node, tool=tool, args=args or {}, why=why,
                   result=(result or "")[:4000], ok=ok, url=url))
        if t:
            t.steps_count = n
            t.updated_at = now()
            if url:
                t.current_url = url
        return n


def get_steps(task_id: str) -> list[dict]:
    with session() as s:
        q = select(Step).where(Step.task_id == task_id).order_by(Step.n)
        return [{"n": r.n, "node": r.node, "tool": r.tool, "args": r.args, "why": r.why, "result": r.result,
                 "ok": r.ok, "url": r.url, "at": r.created_at.isoformat()} for r in s.scalars(q)]


def add_call_line(task_id: str, who: str, text_: str) -> None:
    with session() as s:
        if s.get(Task, task_id):
            s.add(CallLine(task_id=task_id, who=who, text=(text_ or "")[:1000]))


def call_lines(task_id: str, limit: int = 60) -> list[dict]:
    with session() as s:
        q = select(CallLine).where(CallLine.task_id == task_id).order_by(CallLine.id.desc()).limit(limit)
        return [{"who": r.who, "text": r.text, "at": r.created_at.isoformat()} for r in reversed(list(s.scalars(q)))]


# ---------------------------------------------------------------- interactions

def open_interaction(task_id: str, kind: str, message: str, action: dict | None = None) -> int:
    with session() as s:
        i = Interaction(task_id=task_id, kind=kind, message=message, action=action or {})
        s.add(i)
        s.flush()
        return i.id


def pending_interaction(task_id: str) -> dict | None:
    with session() as s:
        q = (select(Interaction).where(Interaction.task_id == task_id, Interaction.decided_at.is_(None))
             .order_by(Interaction.id.desc()).limit(1))
        i = s.scalars(q).first()
        if not i:
            return None
        return {"id": i.id, "kind": i.kind, "message": i.message, "action": i.action,
                "created_at": i.created_at.isoformat()}


def answer_interaction(task_id: str, answer: dict, kind: str | None = None, interaction_id: int | None = None) -> bool:
    """Settle the open question or approval. False when none is open, or when the open one is not `interaction_id`: a
    late answer is never taken for the next question. Of two answers at once only the first counts."""
    with session() as s:
        q = select(Interaction.id).where(Interaction.task_id == task_id, Interaction.decided_at.is_(None))
        if kind:
            q = q.where(Interaction.kind == kind)
        open_id = s.scalars(q.order_by(Interaction.id.desc()).limit(1)).first()
        if open_id is None or interaction_id not in (None, open_id):
            return False
        r = s.execute(update(Interaction).where(Interaction.id == open_id, Interaction.decided_at.is_(None))
                      .values(answer=answer, decided_at=now()))
        return r.rowcount == 1


def unpark_interaction(interaction_id: int) -> None:
    """A worker holds the task again (it was started so the person can take over): an answer must not start it
    a second time."""
    with session() as s:
        s.execute(update(Interaction).where(Interaction.id == interaction_id).values(parked=False))


def park_interaction(interaction_id: int) -> bool:
    """Mark an open question/approval as parked. False if the person answered in the meantime."""
    from sqlalchemy import update
    with session() as s:
        r = s.execute(update(Interaction).where(Interaction.id == interaction_id, Interaction.decided_at.is_(None))
                      .values(parked=True))
        return r.rowcount == 1


def last_interaction(task_id: str) -> dict | None:
    with session() as s:
        i = s.scalars(select(Interaction).where(Interaction.task_id == task_id)
                      .order_by(Interaction.id.desc()).limit(1)).first()
        if not i:
            return None
        return {"id": i.id, "kind": i.kind, "action": i.action or {}, "answer": i.answer, "parked": bool(i.parked),
                "created_at": i.created_at.isoformat(),
                "decided_at": i.decided_at.isoformat() if i.decided_at else None}


def interaction_answer(interaction_id: int) -> dict | None:
    with session() as s:
        i = s.get(Interaction, interaction_id)
        return i.answer if i and i.decided_at else None


# ---------------------------------------------------------------- skills

def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def save_skill(domain: str, text_: str, embedding: list[float]) -> None:
    domain = domain.lower()
    with session() as s:
        # Replace a near-duplicate instead of piling up copies of the same lesson.
        for sk in s.scalars(select(Skill).where(Skill.domain == domain)):
            emb = list(sk.embedding) if sk.embedding is not None else None
            if emb and _cosine(emb, embedding) > 0.92:
                sk.text, sk.embedding, sk.updated_at = text_, embedding, now()
                return
        s.add(Skill(domain=domain, text=text_, embedding=embedding))


def find_skills(domains: list[str], embedding: list[float], limit: int = 6) -> list[dict]:
    """Skills for the given websites first, then the most similar ones from any website."""
    domains = [d.lower() for d in domains]
    out: list[dict] = []
    with session() as s:
        if domains:
            for sk in s.scalars(select(Skill).where(Skill.domain.in_(domains)).order_by(Skill.updated_at.desc())
                                .limit(limit)):
                out.append({"id": sk.id, "domain": sk.domain, "text": sk.text, "score": 1.0})
        rest = limit - len(out)
        if rest > 0:
            seen = {o["id"] for o in out}
            if settings.is_postgres and hasattr(Skill.embedding.type, "dim"):
                q = select(Skill, Skill.embedding.cosine_distance(embedding).label("d")).order_by(text("d")).limit(rest + len(seen))
                for sk, d in s.execute(q):
                    if sk.id not in seen and 1 - d > 0.35:
                        out.append({"id": sk.id, "domain": sk.domain, "text": sk.text, "score": round(1 - d, 3)})
            else:
                scored = []
                for sk in s.scalars(select(Skill).order_by(Skill.updated_at.desc()).limit(500)):
                    if sk.id in seen or sk.embedding is None:
                        continue
                    scored.append((_cosine(list(sk.embedding), embedding), sk))
                for score, sk in sorted(scored, key=lambda x: -x[0])[:rest]:
                    if score > 0.35:
                        out.append({"id": sk.id, "domain": sk.domain, "text": sk.text, "score": round(score, 3)})
        ids = [o["id"] for o in out]
        if ids:
            s.execute(update(Skill).where(Skill.id.in_(ids)).values(uses=Skill.uses + 1))
    return out[:limit]


def list_skills(limit: int = 100) -> list[dict]:
    with session() as s:
        return [{"id": k.id, "domain": k.domain, "text": k.text, "uses": k.uses,
                 "updated_at": k.updated_at.isoformat()} for k in
                s.scalars(select(Skill).order_by(Skill.updated_at.desc()).limit(limit))]


# ---------------------------------------------------------------- watches

def watch_dict(w: Watch) -> dict:
    return {"id": w.id, "conversation_id": w.conversation_id, "request": w.request, "every_minutes": w.every_minutes,
            "active": w.active, "runs": w.runs, "last_task_id": w.last_task_id, "last_answer": w.last_answer,
            "last_status": w.last_status, "changed": w.changed,
            "changed_at": w.changed_at.isoformat() if w.changed_at else None,
            "next_run_at": w.next_run_at.isoformat() if w.next_run_at else None,
            "last_run_at": w.last_run_at.isoformat() if w.last_run_at else None, "user_id": w.user_id}


def create_watch(request: str, every_minutes: int, conversation_id: str | None = None,
                 user_id: str | None = None) -> dict:
    with session() as s:
        w = Watch(request=request, every_minutes=every_minutes, conversation_id=conversation_id or uuid.uuid4().hex[:12],
                  next_run_at=now(), user_id=user_id)
        s.add(w)
        _touch(s, w.conversation_id, user_id)
        s.flush()
        return watch_dict(w)


def list_watches(active_only: bool = True, user_id=ANYONE) -> list[dict]:
    with session() as s:
        q = select(Watch).order_by(Watch.created_at.desc())
        if active_only:
            q = q.where(Watch.active.is_(True))
        if user_id is not ANYONE:
            q = q.where(Watch.user_id == user_id)
        return [watch_dict(w) for w in s.scalars(q)]


def get_watch(watch_id: str) -> dict | None:
    with session() as s:
        w = s.get(Watch, watch_id)
        return watch_dict(w) if w else None


def stop_watch(watch_id: str) -> bool:
    with session() as s:
        w = s.get(Watch, watch_id)
        if not w:
            return False
        w.active = False
        return True


# ---------------------------------------------------------------- chats (a list of conversations)

def _chat_title(text_: str) -> str:
    text_ = (text_ or "").split("\n(A short follow-up")[0]   # notes the voice call adds to a request
    said, sep, understood = text_.partition("\n(The voice assistant understood: ")
    said = said.split("\nLinks the person gave:")[0]
    t = " ".join((understood.rstrip(")") if sep and understood.strip(" )") else said).split())
    return t if len(t) <= 80 else t[:79].rstrip() + "…"


def list_chats(user_id=ANYONE, q: str = "", limit: int = 200) -> list[dict]:
    """Every chat with its name, when it was last used, how many messages it has and whether something in it is
    still running or waits for the person. Pinned chats first, then the newest. `q` searches names, requests and
    answers (any case)."""
    with session() as s:
        tq = select(Task.conversation_id, Task.request, Task.answer, Task.status, Task.created_at, Task.updated_at,
                     Task.user_id).where(Task.source.is_(None) | (Task.source != "eval")).order_by(Task.created_at)
        wq = select(Watch.conversation_id, Watch.request, Watch.active, Watch.created_at, Watch.user_id)
        cq = select(Chat)
        if user_id is not ANYONE:
            tq, wq, cq = tq.where(Task.user_id == user_id), wq.where(Watch.user_id == user_id), cq.where(Chat.user_id == user_id)
        chats: dict[str, dict] = {}

        def row(cid, at):
            return chats.setdefault(cid, {"id": cid, "title": None, "auto_title": "", "pinned": False, "messages": 0,
                                          "running": 0, "waiting": 0, "watches": 0, "created_at": at, "updated_at": at,
                                          "_text": []})

        for cid, request, answer, status, created, updated, _ in s.execute(tq):
            c = row(cid, created)
            c["messages"] += 1
            c["auto_title"] = c["auto_title"] or _chat_title(request)
            c["running"] += status in ("queued", "running", "paused")
            c["waiting"] += status in ("waiting_approval", "waiting_user")
            c["updated_at"] = max(c["updated_at"], created)   # the last message, not the last status change
            c["_text"] += [request or "", answer or ""]
        for cid, request, active, created, _ in s.execute(wq):
            c = row(cid, created)
            c["watches"] += bool(active)
            c["auto_title"] = c["auto_title"] or _chat_title(request)
            c["_text"].append(request or "")
        for ch in s.scalars(cq):
            c = row(ch.id, ch.created_at)
            c["title"], c["pinned"] = ch.title, bool(ch.pinned)   # renaming or pinning does not make a chat newer
    needle = (q or "").strip().lower()
    out = []
    for c in chats.values():
        if not c["messages"] and not c["watches"] and not c["title"]:
            continue   # a name or pin left behind by a chat whose messages are gone
        text_ = c.pop("_text")
        if needle and needle not in " ".join([c["title"] or "", *text_]).lower():
            continue
        c["name"] = c["title"] or c["auto_title"] or "New chat"
        out.append(c)
    out.sort(key=lambda c: c["updated_at"], reverse=True)
    out.sort(key=lambda c: not c["pinned"])   # stable: pinned first, each part newest first
    for c in out:
        c["created_at"], c["updated_at"] = c["created_at"].isoformat(), c["updated_at"].isoformat()
    return out[:limit]


def update_chat(conversation_id: str, user_id: str | None = None, **fields) -> dict:
    """Rename (title; "" or None goes back to the first request) or pin/unpin a chat."""
    with session() as s:
        ch = s.get(Chat, conversation_id)
        if not ch:
            ch = Chat(id=conversation_id, user_id=user_id)
            s.add(ch)
        if "title" in fields:
            ch.title = _chat_title(fields["title"] or "") or None
        if "pinned" in fields:
            ch.pinned = bool(fields["pinned"])
        return {"id": ch.id, "title": ch.title, "pinned": bool(ch.pinned)}


def chat_active_tasks(conversation_id: str) -> list[str]:
    with session() as s:
        return list(s.scalars(select(Task.id).where(Task.conversation_id == conversation_id, Task.status.in_(ACTIVE))))


def delete_chat(conversation_id: str) -> list[str]:
    """Remove a chat: its messages (tasks with their steps), its watches and its name. Returns the task ids."""
    with session() as s:
        ids = list(s.scalars(select(Task.id).where(Task.conversation_id == conversation_id)))
        if ids:
            for model in (Step, Interaction, Instruction, CallLine):
                s.execute(model.__table__.delete().where(model.task_id.in_(ids)))
            s.execute(Task.__table__.delete().where(Task.id.in_(ids)))
        s.execute(Watch.__table__.delete().where(Watch.conversation_id == conversation_id))
        s.execute(Chat.__table__.delete().where(Chat.id == conversation_id))
        return ids


def claim_due_watches(limit: int = 10) -> list[dict]:
    """Watches whose time has come; their next run is moved forward so no other scheduler takes them."""
    from datetime import timedelta

    out = []
    with session() as s:
        q = (select(Watch).where(Watch.active.is_(True), Watch.next_run_at <= now()).order_by(Watch.next_run_at)
             .limit(limit))
        if settings.is_postgres:
            q = q.with_for_update(skip_locked=True)
        for w in s.scalars(q):
            # Skip if the previous run is still going.
            if w.last_task_id:
                last = s.get(Task, w.last_task_id)
                if last and last.status in ACTIVE:
                    w.next_run_at = now() + timedelta(minutes=1)
                    continue
            w.next_run_at = now() + timedelta(minutes=w.every_minutes)
            w.last_run_at = now()
            w.runs += 1
            out.append(watch_dict(w))
    return out


def set_watch_task(watch_id: str, task_id: str) -> None:
    with session() as s:
        w = s.get(Watch, watch_id)
        if w:
            w.last_task_id = task_id


def record_watch_result(watch_id: str, status: str, answer: str) -> None:
    with session() as s:
        w = s.get(Watch, watch_id)
        if not w:
            return
        changed = status == "done" and answer.strip().upper().startswith("CHANGED")
        w.last_status = status
        if status == "done":
            w.last_answer = answer
        if changed:
            w.changed, w.changed_at = True, now()


def health() -> str:
    try:
        with session() as s:
            s.execute(text("SELECT 1"))
        return "ok"
    except Exception as exc:  # pragma: no cover
        return f"error: {type(exc).__name__}"


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def delete_skills(domain: str) -> int:
    """Forget what was learned about one website (the eval clears its own lab site before a run)."""
    from sqlalchemy import delete
    with session() as s:
        n = s.execute(delete(Skill).where(Skill.domain == domain.lower())).rowcount or 0
        s.commit()
        return n


# ---------------------------------------------------------------- accounts

def user_dict(u: User) -> dict:
    return {"id": u.id, "email": u.email, "name": u.name or "",
            "created_at": u.created_at.isoformat() if u.created_at else None}


def create_user(email: str, name: str, password_hash: str) -> dict | None:
    """None if an account with this email already exists."""
    from sqlalchemy.exc import IntegrityError
    try:
        with session() as s:
            u = User(email=email.strip().lower(), name=name.strip(), password_hash=password_hash)
            s.add(u)
            s.flush()
            return user_dict(u)
    except IntegrityError:
        return None


def user_login(email: str) -> tuple[dict, str] | None:
    """The account and its password hash, to check a sign-in."""
    with session() as s:
        u = s.scalars(select(User).where(User.email == email.strip().lower())).first()
        return (user_dict(u), u.password_hash) if u else None


def get_user(user_id: str) -> dict | None:
    with session() as s:
        u = s.get(User, user_id)
        return user_dict(u) if u else None


def add_auth_session(token_hash: str, user_id: str, expires_at: datetime) -> None:
    with session() as s:
        s.add(AuthSession(token_hash=token_hash, user_id=user_id, expires_at=expires_at))


def user_for_session(token_hash: str) -> dict | None:
    with session() as s:
        a = s.get(AuthSession, token_hash)
        if not a:
            return None
        exp = a.expires_at if a.expires_at.tzinfo else a.expires_at.replace(tzinfo=timezone.utc)
        if exp < now():
            s.delete(a)
            return None
        u = s.get(User, a.user_id)
        return user_dict(u) if u else None


def delete_auth_session(token_hash: str) -> None:
    with session() as s:
        a = s.get(AuthSession, token_hash)
        if a:
            s.delete(a)
