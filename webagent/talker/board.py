"""The note the talker reads before every reply: the job's true state in a few lines, under `MOST` characters
(the library cuts a note at 2,000), written by code. It is facts, kept short on purpose: the more a board
says, the more a model guesses from it; only a result takes room, since a real job's is long. How far the work is
stays off it, and so does the rest of a long result (`status`, behind the tool `task_status`): measured, the talker
recited the steps in nearly every reply. What was not told yet comes last, where the model heeds it best."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from webagent.talker.news import Item
from webagent.talker.shapes import Open, Snapshot
from webagent.talker.words import as_said

MOST: Final = 1890
# The most of a result as it is told, then once it was, and in full behind `task_status`.
TOLD_NOW: Final = 700
TOLD: Final = 900
WHOLE: Final = 3000
_STATES: Final = {
    "working": "working on it",
    "waiting": "waiting for the person",
    "paused": "paused by the person; carry on with resume_task, or cancel with stop_task",
    "done": "done",
    "stopped": "cancelled by the person",
    "failed": "failed",
}
PROGRESS: Final = (
    "QUIET FOR A WHILE: say in under ten words what you are doing now, nothing else."
)
# Else a model may say "I'm on it" and pass nothing on.
UNSENT: Final = (
    "Answer with a tool. Did they just ask for, choose, change or answer something? Then it is "
    "never just_talk."
)
# And asked the question again over the very answer to it.
ANSWER: Final = (
    "If their words may answer the open question, even in a word: pass_on_answer with them now, "
    "and do not ask it again."
)
# And took "after it" for no answer to the job's question, so the new job was never queued.
CHOICE: Final = (
    'You just asked them, of a new job, "{}": instead of the job under way, or after it? One word '
    "is enough of an answer (later, now, never mind, «بعده», «بداله», «لا خلاص»): choose_job. "
    "Anything else they say is answered as ever, and chooses nothing."
)
BEGUN: Final = (
    'You had asked them, of "{}": after the other job, or instead of it? The other one ended, so it has begun by '
    "itself. If they answer that now: choose_job."
)
NEXT: Final = ' Then say you now go on with "{}".'
# News on the note of the person's own turn: a turn of ours tells it after their answer, so told
# in both it would be heard twice.
NEWS: Final = "NEW, and told by itself after your answer, so only say it if they ask about it"
# The end of a job, as it is told. "The job is done" was said as it stands, stiffly in Arabic; and in a list where one
# thing had no closing time, the talker made one up.
FOUND: Final = (
    'What you found for "{}". What it does not say is not known, so leave it out: {}'
)
FAILED: Final = 'You could not do "{}". What is known of it: {}'
UNKNOWN: Final = (  # live 17 Dec: asked for a closing time the result does not give, it made one up
    "Is what they ask written here? Then say it, with no other tool. If not, nobody knows it yet: call start_task to "
    "look it up, and never answer it yourself."
)
NOTHING: Final = "Nothing to tell: say nothing."


def cut(text: str, most: int) -> str:
    """`text` on one line, at most `most` characters, a cut one marked."""
    line = " ".join(text.split())
    return line if len(line) <= most else f"{line[: most - 3].rstrip()}..."


def state_line(job: Snapshot | None) -> str:
    """The job in one line, as a tool's answer gives it."""
    if job is None:
        return "No job yet."
    return f'"{cut(as_said(job.goal), 120)}": {_STATES[job.state]}.'


def question_line(asked: Open) -> str:
    """A question with its number and its choices."""
    choices = f" Choices: {', '.join(asked.options)}." if asked.options else ""
    return cut(f'question {asked.number}: "{cut(asked.text, 160)}"{choices}', 260)


def status(job: Snapshot | None) -> str:
    """How the work goes, for the one who asks (the tool `task_status`)."""
    if job is None:
        return state_line(job)
    if job.over:  # its lines kept: "the second one" is found by them
        result = job.result.strip()[:WHOLE]
        told = [state_line(job)] + ([f"Its whole result:\n{result}"] if result else [])
        told += [f"Noted on the way: {cut('; '.join(job.notes), 1000)}"] if job.notes else []
        return "\n".join([*told, UNKNOWN] if len(told) > 1 else told)
    done = "; ".join(cut(step, 70) for step in job.steps[-2:])
    parts = [f"Last done: {done}"] if done else []
    parts += [f"Now: {cut(job.current, 90)}"] if job.current else []
    parts += [f"Under way for {job.seconds:.0f} seconds", "No result yet, and no telling how long"]
    return f"{'. '.join(parts)}."


def step_line(step: Open) -> str:
    """A step that waits, and how it may be approved."""
    if step.pays:
        how = "It spends money: only the Approve button on the page approves it; tell them so"
    else:
        how = "Call approve_step, which asks them"
    return f'step {step.number} waits for their yes: "{cut(step.text, 160)}". {how}.'


def render(
    job: Snapshot | None,
    *,
    news: Sequence[Item],
    given: Sequence[str],
    next_up: str | None,
    app_turn: bool,
    progress: bool,
    unheard: bool = False,
    offered: str = "",
    begun: bool = False,
) -> str:
    """The note for one turn: `news`, not told yet; `given`, what the person already gave;
    `next_up`, the job that waits for this one; `progress`, whether a short line is due;
    `unheard`, whether the open question was not asked yet: the note leaves it out, since a model
    that reads it asks it over whatever the person just said; `offered`,
    the new job they were just asked about: instead of the one under way, or after it;
    `begun`, whether it began by itself since, as the other one ended."""
    untold = {item.ref for item in news if item.ref is not None}
    lines = ["The web job as it stands now. Facts, not the person's words."]
    if job is None:
        lines.append("No job yet.")
    else:
        ends = any(item.kind == "end" for item in news)
        shown = job.model_copy(update={"open": None, "state": "working"}) if unheard else job
        lines += _job(shown, untold=untold, ends=ends)
    if next_up is not None:
        lines.append(f'Starts after it: "{cut(next_up, 100)}".')
    if given:
        lines.append(f"They already gave: {cut('; '.join(given), 200)}.")
    if not app_turn:
        asked = None if job is None or job.over or unheard else job.open
        if offered and job is not None and not job.over:
            lines.append((BEGUN if begun else CHOICE).format(cut(as_said(offered), 160)))
        elif asked is not None and asked.kind == "question":
            lines.append(ANSWER)
        lines.append(UNSENT)
    if news:
        mark = "NOT TOLD YET" if app_turn else NEWS
        lines.append(f"{mark}: {cut(' '.join(item.text for item in news), 900)}")
    elif app_turn:
        lines.append(PROGRESS if progress else NOTHING)
    return cut_note("\n".join(lines))


def cut_note(note: str) -> str:
    """`note` within `MOST`, its first line and its end kept: the end says what to tell."""
    if len(note) <= MOST:
        return note
    head, _, rest = note.partition("\n")
    return f"{head}\n...{rest[-(MOST - len(head) - 4) :]}"


def _job(job: Snapshot, *, untold: set[int], ends: bool) -> list[str]:
    lines = [f'Job: "{cut(as_said(job.goal), 180)}". {_STATES[job.state]}.']
    if job.over:
        if not ends:  # told already: here for a question about it, never to be said again
            result = f" {cut(job.result, TOLD)}" if job.result else ""
            more = " The rest of it: task_status." if len(" ".join(job.result.split())) > TOLD else ""
            lines.append(f"Its end was told.{result}{more}")
            if job.notes:
                lines.append(f"Also found: {cut('; '.join(job.notes), 300)}")
        return lines
    if job.open is not None and job.open.number not in untold:
        line = question_line(job.open) if job.open.kind == "question" else step_line(job.open)
        lines.append(f"OPEN, told already: {line}")
    return lines
